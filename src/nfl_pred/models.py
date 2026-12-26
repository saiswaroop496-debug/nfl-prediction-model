"""Institutional 3-family stacked NFL ensemble (Ridge + Huber + LightGBM) with key-number discrete pricing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm, rankdata, spearmanr, t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Import LightGBM after scipy/sklearn so OpenMP runtime DLLs are already loaded on Windows
try:
    import lightgbm as lgb
except OSError:
    lgb = None

from nfl_pred.features import FOOTBALL_FEATURE_COLS


def _stable_seed(game_id: str) -> int:
    digest = hashlib.sha256(str(game_id).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


@dataclass
class ResidualCalibration:
    sigma_margin: float
    sigma_total: float
    corr_mt: float
    win_prob_scale: float
    margin_q05: float
    margin_q95: float
    total_q05: float
    total_q95: float
    # Empirical OOF residuals for exact NFL key-number (3, 7, 6, 10, 14) discrete distribution pricing
    oof_res_margin: np.ndarray
    oof_res_total: np.ndarray
    # Fitted 2D Student-t Copula parameters (fat tails & shootout/slugfest tail dependence)
    copula_df: float = 8.0
    copula_rho: float = 0.0
    oof_res_margin_sorted: np.ndarray | None = None
    oof_res_total_sorted: np.ndarray | None = None
    # Out-of-fold dispersion calibration parameters (market ~ intercept + slope * pred)
    dispersion_slope_margin: float = 1.0
    dispersion_intercept_margin: float = 0.0
    dispersion_slope_margin_se: float = 0.0
    dispersion_slope_total: float = 1.0
    dispersion_intercept_total: float = 0.0
    dispersion_slope_total_se: float = 0.0


def _fit_student_t_copula(res_m: np.ndarray, res_t: np.ndarray) -> tuple[float, float]:
    """Fit 2D Student-t Copula (df, rho) via Spearman rank correlation + exact copula MLE."""
    n = len(res_m)
    if n < 40:
        return 8.0, 0.0
    u = rankdata(res_m) / (n + 1.0)
    v = rankdata(res_t) / (n + 1.0)
    sr = spearmanr(res_m, res_t).statistic
    rho = float(np.clip(2.0 * np.sin(np.pi * sr / 6.0) if np.isfinite(sr) else 0.0, -0.55, 0.55))

    best_df, best_ll = 10.0, -np.inf
    one_minus_r2 = max(1e-6, 1.0 - rho * rho)
    for df in (4.0, 5.0, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0):
        x = student_t.ppf(u, df)
        y = student_t.ppf(v, df)
        q = (x * x - 2.0 * rho * x * y + y * y) / one_minus_r2
        # Log density of 2D Student-t minus sum of 1D marginal Student-t log densities
        ll_joint = (
            gammaln((df + 2.0) / 2.0)
            - gammaln(df / 2.0)
            - np.log(df * np.pi)
            - 0.5 * np.log(one_minus_r2)
            - ((df + 2.0) / 2.0) * np.log1p(q / df)
        )
        ll_marg = student_t.logpdf(x, df) + student_t.logpdf(y, df)
        ll = float(np.sum(ll_joint - ll_marg))
        if np.isfinite(ll) and ll > best_ll:
            best_ll = ll
            best_df = df
    return best_df, rho


class NFLEnsembleModel:
    """Pure-football 3-family stacked ensemble (Ridge + Huber + LightGBM) with key-number pricing."""

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        sim_paths: int = 50_000,
        random_state: int = 42,
    ) -> None:
        self.feature_cols = list(feature_cols or FOOTBALL_FEATURE_COLS)
        self.sim_paths = sim_paths
        self.random_state = random_state

        self.margin_ridge_: Pipeline | None = None
        self.total_ridge_: Pipeline | None = None
        self.margin_huber_: Pipeline | None = None
        self.total_huber_: Pipeline | None = None
        self.margin_lgb_ = None
        self.total_lgb_ = None
        self.lgb_imputer_: SimpleImputer | None = None

        # Learned non-negative stacking weights summing to 1: (ridge, huber, lgb)
        self.margin_weights_: tuple[float, float, float] = (0.45, 0.30, 0.25)
        self.total_weights_: tuple[float, float, float] = (0.45, 0.30, 0.25)
        self.calibration_: ResidualCalibration | None = None
        self.ridge_cv_diagnostics_: dict = {}

    def _make_ridge(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", RidgeCV(alphas=np.logspace(0.8, 4.2, 25), store_cv_results=True)),
            ]
        )

    @staticmethod
    def _extract_ridge_cv(pipe: Pipeline) -> dict:
        reg = pipe.named_steps["ridge"]
        info: dict = {
            "selected_alpha": float(reg.alpha_),
            "alphas": [float(a) for a in reg.alphas],
        }
        cv_arr = getattr(reg, "cv_results_", None)
        if cv_arr is None:
            cv_arr = getattr(reg, "cv_values_", None)
        if cv_arr is not None:
            mse = np.mean(np.asarray(cv_arr, dtype=float), axis=0)
            info["cv_mse"] = [float(x) for x in mse]
            min_mse = float(np.min(mse))
            info["min_cv_mse"] = min_mse
            # Plateau width: how many alphas sit within 1% of the minimum CV MSE
            info["plateau_count_1pct"] = int(np.sum(mse <= min_mse * 1.01))
        return info

    def _make_huber(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("huber", HuberRegressor(alpha=80.0, epsilon=1.5, max_iter=500)),
            ]
        )

    def _make_lgb(self):
        if lgb is not None:
            return lgb.LGBMRegressor(
                objective="regression",
                n_estimators=160,
                learning_rate=0.03,
                num_leaves=7,
                max_depth=3,
                min_child_samples=45,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=1.5,
                reg_lambda=18.0,
                random_state=self.random_state,
                n_jobs=1,
                verbose=-1,
            )
        return HistGradientBoostingRegressor(
            max_iter=160,
            learning_rate=0.03,
            max_leaf_nodes=7,
            max_depth=3,
            min_samples_leaf=45,
            l2_regularization=18.0,
            random_state=self.random_state,
        )

    def _prep_X(self, df: pd.DataFrame) -> np.ndarray:
        arr = df[self.feature_cols].to_numpy(dtype=float)
        # Guard against non-finite values under adversarial inputs
        arr = np.where(np.isfinite(arr), arr, np.nan)
        return arr

    @staticmethod
    def _opt_simplex_weights(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
        P = np.column_stack([p1, p2, p3])
        res = minimize(
            lambda w: float(np.mean((P @ w - y) ** 2)),
            x0=np.array([0.45, 0.30, 0.25]),
            bounds=[(0.10, 0.85), (0.05, 0.70), (0.05, 0.60)],
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        w = np.clip(res.x, 0.0, 1.0)
        w_sum = float(np.sum(w))
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            return (0.45, 0.30, 0.25)
        w = w / w_sum
        return (float(w[0]), float(w[1]), float(w[2]))

    def fit(self, train_df: pd.DataFrame) -> "NFLEnsembleModel":
        df = train_df.dropna(subset=["result", "total"]).sort_values(["season", "week", "gameday", "game_id"]).reset_index(drop=True).copy()
        if len(df) < 120:
            raise ValueError(f"Need at least 120 completed training games, got {len(df)}.")

        X = self._prep_X(df)
        y_margin = df["result"].to_numpy(dtype=float)
        y_total = df["total"].to_numpy(dtype=float)

        tscv = TimeSeriesSplit(n_splits=5)
        n = len(df)
        oof_m_r, oof_m_h, oof_m_l = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        oof_t_r, oof_t_h, oof_t_l = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)

        for tr_idx, va_idx in tscv.split(X):
            if len(tr_idx) < 100:
                continue
            mr = self._make_ridge().fit(X[tr_idx], y_margin[tr_idx])
            tr_r = self._make_ridge().fit(X[tr_idx], y_total[tr_idx])
            mh = self._make_huber().fit(X[tr_idx], y_margin[tr_idx])
            th = self._make_huber().fit(X[tr_idx], y_total[tr_idx])
            imp = SimpleImputer(strategy="median").fit(X[tr_idx])
            ml = self._make_lgb().fit(imp.transform(X[tr_idx]), y_margin[tr_idx])
            tl = self._make_lgb().fit(imp.transform(X[tr_idx]), y_total[tr_idx])

            oof_m_r[va_idx] = mr.predict(X[va_idx])
            oof_m_h[va_idx] = mh.predict(X[va_idx])
            oof_m_l[va_idx] = ml.predict(imp.transform(X[va_idx]))
            oof_t_r[va_idx] = tr_r.predict(X[va_idx])
            oof_t_h[va_idx] = th.predict(X[va_idx])
            oof_t_l[va_idx] = tl.predict(imp.transform(X[va_idx]))

        valid = np.isfinite(oof_m_r) & np.isfinite(oof_m_h) & np.isfinite(oof_m_l)
        if valid.sum() >= 60:
            self.margin_weights_ = self._opt_simplex_weights(oof_m_r[valid], oof_m_h[valid], oof_m_l[valid], y_margin[valid])
            self.total_weights_ = self._opt_simplex_weights(oof_t_r[valid], oof_t_h[valid], oof_t_l[valid], y_total[valid])

            wm = self.margin_weights_
            wt = self.total_weights_
            oof_m = wm[0] * oof_m_r[valid] + wm[1] * oof_m_h[valid] + wm[2] * oof_m_l[valid]
            oof_t = wt[0] * oof_t_r[valid] + wt[1] * oof_t_h[valid] + wt[2] * oof_t_l[valid]

            # Out-of-fold dispersion regression calibration against market spreads & totals
            disp_slope_m, disp_inc_m, disp_se_m = 1.0, 0.0, 0.0
            disp_slope_t, disp_inc_t, disp_se_t = 1.0, 0.0, 0.0

            if "market_spread" in df.columns:
                mkt_s = df.loc[valid, "market_spread"].to_numpy(dtype=float)
                v_m = np.isfinite(mkt_s) & np.isfinite(oof_m)
                if v_m.sum() >= 40:
                    reg_m = stats.linregress(oof_m[v_m], mkt_s[v_m])
                    if np.isfinite(reg_m.slope) and reg_m.slope > 0:
                        disp_slope_m = float(reg_m.slope)
                        disp_inc_m = float(reg_m.intercept)
                        disp_se_m = float(reg_m.stderr)

            if "market_total" in df.columns:
                mkt_t = df.loc[valid, "market_total"].to_numpy(dtype=float)
                v_t = np.isfinite(mkt_t) & np.isfinite(oof_t)
                if v_t.sum() >= 40:
                    reg_t = stats.linregress(oof_t[v_t], mkt_t[v_t])
                    if np.isfinite(reg_t.slope) and reg_t.slope > 0:
                        disp_slope_t = float(reg_t.slope)
                        disp_inc_t = float(reg_t.intercept)
                        disp_se_t = float(reg_t.stderr)

            oof_m_cal = np.clip(disp_inc_m + disp_slope_m * oof_m, -35.0, 35.0)
            oof_t_cal = np.clip(disp_inc_t + disp_slope_t * oof_t, 24.0, 72.0)

            res_m = y_margin[valid] - oof_m_cal
            res_t = y_total[valid] - oof_t_cal

            y_win_valid = (y_margin[valid] > 0).astype(float)
            no_tie = y_margin[valid] != 0

            def _win_nll(scale_arr: np.ndarray) -> float:
                s = max(float(scale_arr[0]), 5.0)
                p = np.clip(norm.cdf(oof_m_cal[no_tie] / s), 1e-6, 1.0 - 1e-6)
                y_w = y_win_valid[no_tie]
                return float(-np.mean(y_w * np.log(p) + (1.0 - y_w) * np.log(1.0 - p)))

            win_scale = float(minimize(_win_nll, x0=[float(np.std(res_m, ddof=1))], bounds=[(8.0, 20.0)]).x[0])
            corr = float(np.corrcoef(res_m, res_t)[0, 1]) if len(res_m) > 10 else 0.0
            corr = float(np.clip(corr if np.isfinite(corr) else 0.0, -0.5, 0.5))

            cop_df, cop_rho = _fit_student_t_copula(res_m, res_t)
            self.calibration_ = ResidualCalibration(
                sigma_margin=float(np.std(res_m, ddof=1)),
                sigma_total=float(np.std(res_t, ddof=1)),
                corr_mt=corr,
                win_prob_scale=win_scale,
                margin_q05=float(np.quantile(res_m, 0.05)),
                margin_q95=float(np.quantile(res_m, 0.95)),
                total_q05=float(np.quantile(res_t, 0.05)),
                total_q95=float(np.quantile(res_t, 0.95)),
                oof_res_margin=res_m.astype(float),
                oof_res_total=res_t.astype(float),
                copula_df=cop_df,
                copula_rho=cop_rho,
                oof_res_margin_sorted=np.sort(res_m.astype(float)),
                oof_res_total_sorted=np.sort(res_t.astype(float)),
                dispersion_slope_margin=disp_slope_m,
                dispersion_intercept_margin=disp_inc_m,
                dispersion_slope_margin_se=disp_se_m,
                dispersion_slope_total=disp_slope_t,
                dispersion_intercept_total=disp_inc_t,
                dispersion_slope_total_se=disp_se_t,
            )
        else:
            rng = np.random.default_rng(self.random_state)
            rm = rng.normal(0.0, 13.3, size=400)
            rt = rng.normal(0.0, 13.5, size=400)
            self.calibration_ = ResidualCalibration(
                sigma_margin=13.3,
                sigma_total=13.5,
                corr_mt=0.0,
                win_prob_scale=13.3,
                margin_q05=-22.0,
                margin_q95=22.0,
                total_q05=-21.5,
                total_q95=22.5,
                oof_res_margin=rm,
                oof_res_total=rt,
                copula_df=8.0,
                copula_rho=0.0,
                oof_res_margin_sorted=np.sort(rm),
                oof_res_total_sorted=np.sort(rt),
            )

        self.margin_ridge_ = self._make_ridge().fit(X, y_margin)
        self.total_ridge_ = self._make_ridge().fit(X, y_total)
        self.ridge_cv_diagnostics_ = {
            "margin": self._extract_ridge_cv(self.margin_ridge_),
            "total": self._extract_ridge_cv(self.total_ridge_),
        }
        self.margin_huber_ = self._make_huber().fit(X, y_margin)
        self.total_huber_ = self._make_huber().fit(X, y_total)
        self.lgb_imputer_ = SimpleImputer(strategy="median").fit(X)
        X_imp = self.lgb_imputer_.transform(X)
        self.margin_lgb_ = self._make_lgb().fit(X_imp, y_margin)
        self.total_lgb_ = self._make_lgb().fit(X_imp, y_total)
        return self

    def key_number_spread_probs(self, pred_margin: float, market_spread: float) -> tuple[float, float, float]:
        """Exact empirical-discrete NFL key-number probabilities: (p_home_cover, p_push, p_away_cover).

        Blends empirical discrete integer OOF margin distribution (preserving exact 3, 7, 6, 10 spikes)
        with smooth calibrated normal CDF to avoid small-sample roughness.
        """
        assert self.calibration_ is not None
        cal = self.calibration_
        if not np.isfinite(market_spread):
            return float("nan"), float("nan"), float("nan")

        # Empirical rounded integer margins centered on pred_margin
        sim_int = np.rint(pred_margin + cal.oof_res_margin)
        emp_cover = float(np.mean(sim_int > market_spread))
        emp_push = float(np.mean(sim_int == market_spread))

        # Smooth normal with half-point continuity correction around integer spreads
        is_int_spread = abs(market_spread - round(market_spread)) < 1e-6
        if is_int_spread:
            norm_cover = float(1.0 - norm.cdf((market_spread + 0.5 - pred_margin) / cal.sigma_margin))
            norm_push = float(
                norm.cdf((market_spread + 0.5 - pred_margin) / cal.sigma_margin)
                - norm.cdf((market_spread - 0.5 - pred_margin) / cal.sigma_margin)
            )
        else:
            norm_cover = float(1.0 - norm.cdf((market_spread - pred_margin) / cal.sigma_margin))
            norm_push = 0.0

        # 50/50 blend preserves real NFL key-number spikes (3, 7) while remaining smooth
        p_c = float(np.clip(0.5 * emp_cover + 0.5 * norm_cover, 0.005, 0.995))
        p_p = float(np.clip(0.5 * emp_push + 0.5 * norm_push, 0.0, 0.20)) if is_int_spread else 0.0
        p_a = float(np.clip(1.0 - p_c - p_p, 0.005, 0.995))
        tot_m = p_c + p_p + p_a
        return float(p_c / tot_m), float(p_p / tot_m), float(p_a / tot_m)

    def key_number_total_probs(self, pred_total: float, market_total: float) -> tuple[float, float, float]:
        """Empirical-discrete Over / Push / Under probabilities."""
        assert self.calibration_ is not None
        cal = self.calibration_
        if not np.isfinite(market_total):
            return float("nan"), float("nan"), float("nan")

        sim_int = np.rint(np.clip(pred_total + cal.oof_res_total, 3.0, 110.0))
        emp_over = float(np.mean(sim_int > market_total))
        emp_push = float(np.mean(sim_int == market_total))

        is_int_total = abs(market_total - round(market_total)) < 1e-6
        if is_int_total:
            norm_over = float(1.0 - norm.cdf((market_total + 0.5 - pred_total) / cal.sigma_total))
            norm_push = float(
                norm.cdf((market_total + 0.5 - pred_total) / cal.sigma_total)
                - norm.cdf((market_total - 0.5 - pred_total) / cal.sigma_total)
            )
        else:
            norm_over = float(1.0 - norm.cdf((market_total - pred_total) / cal.sigma_total))
            norm_push = 0.0

        p_o = float(np.clip(0.5 * emp_over + 0.5 * norm_over, 0.005, 0.995))
        p_p = float(np.clip(0.5 * emp_push + 0.5 * norm_push, 0.0, 0.15)) if is_int_total else 0.0
        p_u = float(np.clip(1.0 - p_o - p_p, 0.005, 0.995))
        tot_t = p_o + p_p + p_u
        return float(p_o / tot_t), float(p_p / tot_t), float(p_u / tot_t)

    def predict_components(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict margin, total, calibrated win prob, key-number cover/over probs, and 90% intervals."""
        assert self.margin_ridge_ is not None and self.calibration_ is not None
        X = self._prep_X(df)
        X_imp = self.lgb_imputer_.transform(X)

        m_r = self.margin_ridge_.predict(X)
        m_h = self.margin_huber_.predict(X)
        m_l = self.margin_lgb_.predict(X_imp)
        t_r = self.total_ridge_.predict(X)
        t_h = self.total_huber_.predict(X)
        t_l = self.total_lgb_.predict(X_imp)

        wm = self.margin_weights_
        wt = self.total_weights_
        raw_margin = wm[0] * m_r + wm[1] * m_h + wm[2] * m_l
        raw_total = wt[0] * t_r + wt[1] * t_h + wt[2] * t_l

        cal = self.calibration_
        if cal is not None and cal.dispersion_slope_margin != 1.0:
            cal_m = cal.dispersion_intercept_margin + cal.dispersion_slope_margin * raw_margin
            pred_margin = np.clip(cal_m, -35.0, 35.0)
        else:
            pred_margin = np.clip(raw_margin, -35.0, 35.0)

        if cal is not None and cal.dispersion_slope_total != 1.0:
            cal_t = cal.dispersion_intercept_total + cal.dispersion_slope_total * raw_total
            pred_total = np.clip(cal_t, 24.0, 72.0)
        else:
            pred_total = np.clip(raw_total, 24.0, 72.0)

        home_win_prob = np.clip(norm.cdf(pred_margin / cal.win_prob_scale), 0.01, 0.99)
        ridge_win_prob = np.clip(norm.cdf(m_r / cal.win_prob_scale), 0.01, 0.99)
        huber_win_prob = np.clip(norm.cdf(m_h / cal.win_prob_scale), 0.01, 0.99)
        lgb_win_prob = np.clip(norm.cdf(m_l / cal.win_prob_scale), 0.01, 0.99)

        pred_home_score = 0.5 * (pred_total + pred_margin)
        pred_away_score = 0.5 * (pred_total - pred_margin)

        # Epistemic uncertainty & Bayesian Kelly shrinkage multiplier
        ens_std = np.std(np.column_stack([m_r, m_h, m_l]), axis=1)
        early_f = df["early_season_flag"].to_numpy(dtype=float) if "early_season_flag" in df.columns else np.zeros(len(df))
        inj_tot = (
            (df["home_inj_off_nonqb"].fillna(0.0) + df["away_inj_off_nonqb"].fillna(0.0) + df["home_inj_def"].fillna(0.0) + df["away_inj_def"].fillna(0.0)).to_numpy(dtype=float)
            if "home_inj_off_nonqb" in df.columns
            else np.zeros(len(df))
        )
        qb_d = np.abs(df["qb_delta_diff"].fillna(0.0).to_numpy(dtype=float)) if "qb_delta_diff" in df.columns else np.zeros(len(df))
        unc_mult = np.clip(1.0 / (1.0 + 0.16 * ens_std + 0.30 * np.nan_to_num(early_f) + 0.04 * inj_tot + 0.60 * qb_d), 0.45, 1.0)

        out = pd.DataFrame(
            {
                "game_id": df["game_id"].to_numpy(),
                "pred_margin": pred_margin,
                "pred_total": pred_total,
                "uncalibrated_pred_margin": raw_margin,
                "uncalibrated_pred_total": raw_total,
                "pred_home_score": pred_home_score,
                "pred_away_score": pred_away_score,
                "pred_home_win_prob": home_win_prob,
                "pred_sigma_margin": np.full(len(df), cal.sigma_margin),
                "pred_sigma_total": np.full(len(df), cal.sigma_total),
                "model_disagreement_pts": ens_std,
                "uncertainty_multiplier": unc_mult,
                "ridge_margin": m_r,
                "huber_margin": m_h,
                "lgb_margin": m_l,
                "ridge_home_win_prob": ridge_win_prob,
                "huber_home_win_prob": huber_win_prob,
                "lgb_home_win_prob": lgb_win_prob,
                "margin_p05": pred_margin + cal.margin_q05,
                "margin_p95": pred_margin + cal.margin_q95,
                "total_p05": np.maximum(6.0, pred_total + cal.total_q05),
                "total_p95": pred_total + cal.total_q95,
            },
            index=df.index,
        )

        if "market_spread" in df.columns:
            mkt_spread = df["market_spread"].to_numpy(dtype=float)
            covers, pushes = [], []
            for pm, ms in zip(pred_margin, mkt_spread):
                c, p, _ = self.key_number_spread_probs(float(pm), float(ms))
                covers.append(c)
                pushes.append(p)
            out["home_cover_prob"] = covers
            out["spread_push_prob"] = pushes
            out["spread_edge"] = pred_margin - mkt_spread

        if "market_total" in df.columns:
            mkt_total = df["market_total"].to_numpy(dtype=float)
            overs, t_pushes = [], []
            for pt, mt in zip(pred_total, mkt_total):
                o, p, _ = self.key_number_total_probs(float(pt), float(mt))
                overs.append(o)
                t_pushes.append(p)
            out["over_prob"] = overs
            out["total_push_prob"] = t_pushes
            out["total_edge"] = pred_total - mkt_total

            # Fast vectorized Student-t Copula SGP joint prob: P(Home Win AND Over)
            sgp_hwo = []
            for gid, pm, pt, mt in zip(df["game_id"], pred_margin, pred_total, mkt_total):
                if np.isfinite(mt):
                    sim_s = self.simulate_game_scores(str(gid), float(pm), float(pt), market_total=float(mt), n_paths=3000)
                    sgp_hwo.append(sim_s["sgp_home_win_and_over"])
                else:
                    sgp_hwo.append(np.nan)
            out["sgp_home_win_and_over"] = sgp_hwo

        return out

    def simulate_game_scores(
        self,
        game_id: str,
        pred_margin: float,
        pred_total: float,
        market_spread: float | None = None,
        market_total: float | None = None,
        n_paths: int | None = None,
    ) -> dict[str, float]:
        """Deterministic Student-t Copula joint score simulation preserving empirical NFL fat tails & SGP correlation."""
        assert self.calibration_ is not None
        cal = self.calibration_
        k = int(n_paths or self.sim_paths)
        rng = np.random.default_rng(_stable_seed(game_id))

        # Draw 2D Student-t Copula pseudo-observations (fat tails & tail dependence)
        rho = float(cal.copula_rho)
        df = float(cal.copula_df)
        z1 = rng.standard_normal(k)
        z2 = rho * z1 + np.sqrt(max(1e-6, 1.0 - rho * rho)) * rng.standard_normal(k)
        w = rng.chisquare(df, size=k) / df
        t1 = z1 / np.sqrt(w)
        t2 = z2 / np.sqrt(w)
        u_m = np.clip(student_t.cdf(t1, df), 1e-4, 1.0 - 1e-4)
        u_t = np.clip(student_t.cdf(t2, df), 1e-4, 1.0 - 1e-4)

        # Transform through empirical OOF marginal residual CDFs (preserves real NFL skew/kurtosis)
        rm_sorted = cal.oof_res_margin_sorted if cal.oof_res_margin_sorted is not None else np.sort(cal.oof_res_margin)
        rt_sorted = cal.oof_res_total_sorted if cal.oof_res_total_sorted is not None else np.sort(cal.oof_res_total)
        grid = np.linspace(0.0, 1.0, len(rm_sorted))
        m_sim = pred_margin + np.interp(u_m, grid, rm_sorted)
        t_sim = np.clip(pred_total + np.interp(u_t, grid, rt_sorted), 3.0, 110.0)

        h_sim = np.rint(np.clip(0.5 * (t_sim + m_sim), 0.0, 75.0))
        a_sim = np.rint(np.clip(0.5 * (t_sim - m_sim), 0.0, 75.0))
        margin_int = h_sim - a_sim
        total_int = h_sim + a_sim

        out = {
            "sim_home_win_prob": float(np.mean(margin_int > 0) + 0.5 * np.mean(margin_int == 0)),
            "sim_tie_prob": float(np.mean(margin_int == 0)),
            "sim_home_mean": float(np.mean(h_sim)),
            "sim_away_mean": float(np.mean(a_sim)),
            "sim_margin_p10": float(np.quantile(margin_int, 0.10)),
            "sim_margin_p90": float(np.quantile(margin_int, 0.90)),
            "sim_total_p10": float(np.quantile(total_int, 0.10)),
            "sim_total_p90": float(np.quantile(total_int, 0.90)),
            "shootout_prob": float(np.mean(total_int >= 58.0)),
            "slugfest_prob": float(np.mean(total_int <= 30.0)),
            "blowout_prob": float(np.mean(np.abs(margin_int) >= 17.0)),
            "copula_df": df,
            "copula_rho": round(rho, 4),
        }
        if market_total is not None and np.isfinite(market_total):
            is_over = total_int > market_total
            is_under = total_int < market_total
            out["sgp_home_win_and_over"] = float(np.mean((margin_int > 0) & is_over))
            out["sgp_home_win_and_under"] = float(np.mean((margin_int > 0) & is_under))
            out["sgp_away_win_and_over"] = float(np.mean((margin_int < 0) & is_over))
            out["sgp_away_win_and_under"] = float(np.mean((margin_int < 0) & is_under))
            if market_spread is not None and np.isfinite(market_spread):
                out["sgp_home_cover_and_over"] = float(np.mean((margin_int > market_spread) & is_over))
        return out

    def explain_row(self, row_df: pd.DataFrame, top_k: int = 5) -> list[dict[str, float | str]]:
        """Return top interpretable Ridge feature contributions (in margin points) for a single game."""
        assert self.margin_ridge_ is not None
        X = self._prep_X(row_df.iloc[[0]])
        imp = self.margin_ridge_.named_steps["imputer"]
        scaler = self.margin_ridge_.named_steps["scaler"]
        ridge = self.margin_ridge_.named_steps["ridge"]
        z = scaler.transform(imp.transform(X))[0]
        contribs = z * ridge.coef_
        order = np.argsort(np.abs(contribs))[::-1][:top_k]
        return [
            {
                "feature": self.feature_cols[i],
                "margin_impact": round(float(contribs[i]), 2),
                "raw_value": round(float(X[0, i]), 3) if np.isfinite(X[0, i]) else 0.0,
            }
            for i in order
        ]

    def save(self, path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path) -> "NFLEnsembleModel":
        return joblib.load(path)
