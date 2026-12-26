"""Stage 2B: Heavily regularized Market-Residual Alpha Model (predicts closing-line error)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nfl_pred.config import ModelConfig
from nfl_pred.risk import crps_gaussian, paired_bootstrap_diff

# Orthogonal residual features: pure-model disagreement + turnover luck + injuries + weather + situational context
RESIDUAL_FEATURE_COLS: list[str] = [
    "pure_spread_disagreement",
    "pure_total_disagreement",
    "fumble_luck_diff",
    "qb_delta_diff",
    "inj_net_diff",
    "inj_qb_risk_diff",
    "rest_diff",
    "home_bye",
    "away_bye",
    "home_short_week",
    "away_short_week",
    "div_game",
    "is_neutral",
    "is_dome",
    "wind_eff",
    "cold_eff",
    "wind_x_pass_rate",
    "away_travel_k_miles",
    "away_tz_shift",
    "is_high_altitude",
    "pace_sum",
    "adj_lev_net_epa_diff",
    "adj_ed_net_epa_diff",
]


class MarketResidualModel:
    """Predicts residual = (actual - market_line) with strong L2 shrinkage toward the efficient market prior.

    When alpha is large, predictions stay tightly anchored to the market line and only tilt
    where strictly out-of-sample cross-validation confirms real residual signal.
    """

    def __init__(self) -> None:
        self.spread_pipe_: Pipeline | None = None
        self.total_pipe_: Pipeline | None = None
        self.sigma_margin_: float = 12.6
        self.sigma_total_: float = 13.0

    @staticmethod
    def _make_pipe() -> Pipeline:
        # Strong shrinkage grid [200 .. 200,000] prevents overfitting noisy closing-line residuals
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", RidgeCV(alphas=np.logspace(2.3, 5.3, 30))),
            ]
        )

    @staticmethod
    def _build_X(df: pd.DataFrame) -> np.ndarray:
        work = df.copy()
        work["pure_spread_disagreement"] = work["pred_margin"] - work["market_spread"]
        work["pure_total_disagreement"] = work["pred_total"] - work["market_total"]
        arr = work[RESIDUAL_FEATURE_COLS].to_numpy(dtype=float)
        return np.where(np.isfinite(arr), arr, np.nan)

    def fit(self, train_df: pd.DataFrame) -> "MarketResidualModel":
        df = train_df.dropna(subset=["result", "total", "market_spread", "market_total", "pred_margin", "pred_total"]).copy()
        X = self._build_X(df)
        y_res_m = (df["result"] - df["market_spread"]).to_numpy(dtype=float)
        y_res_t = (df["total"] - df["market_total"]).to_numpy(dtype=float)

        self.spread_pipe_ = self._make_pipe().fit(X, y_res_m)
        self.total_pipe_ = self._make_pipe().fit(X, y_res_t)

        # Calibrate residual dispersion
        self.sigma_margin_ = float(np.std(y_res_m - self.spread_pipe_.predict(X), ddof=1))
        self.sigma_total_ = float(np.std(y_res_t - self.total_pipe_.predict(X), ddof=1))
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.spread_pipe_ is not None and self.total_pipe_ is not None
        X = self._build_X(df)
        adj_m = np.clip(self.spread_pipe_.predict(X), -4.5, 4.5)
        adj_t = np.clip(self.total_pipe_.predict(X), -4.5, 4.5)

        mkt_s = df["market_spread"].to_numpy(dtype=float)
        mkt_t = df["market_total"].to_numpy(dtype=float)
        pure_m = df["pred_margin"].to_numpy(dtype=float)
        pure_t = df["pred_total"].to_numpy(dtype=float)

        # Fallback cleanly to pure model if market line is unavailable
        hybrid_m = np.where(np.isfinite(mkt_s), mkt_s + adj_m, pure_m)
        hybrid_t = np.where(np.isfinite(mkt_t), mkt_t + adj_t, pure_t)
        hybrid_p = np.clip(norm.cdf(hybrid_m / self.sigma_margin_), 0.01, 0.99)

        return pd.DataFrame(
            {
                "game_id": df["game_id"].to_numpy(),
                "residual_spread_adj": np.where(np.isfinite(mkt_s), adj_m, 0.0),
                "residual_total_adj": np.where(np.isfinite(mkt_t), adj_t, 0.0),
                "hybrid_margin": hybrid_m,
                "hybrid_total": hybrid_t,
                "hybrid_home_win_prob": hybrid_p,
            },
            index=df.index,
        )


def evaluate_market_residual_walk_forward(
    backtest_df: pd.DataFrame,
    features_df: pd.DataFrame,
    cfg: ModelConfig | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Strictly expanding-window walk-forward evaluation of Market-Residual Model vs Closing Lines."""
    # Join pure-football OOF predictions with orthogonal feature columns
    needed_cols = [c for c in RESIDUAL_FEATURE_COLS if c in features_df.columns and c not in backtest_df.columns]
    df = (
        backtest_df.merge(features_df[["game_id", *needed_cols]], on="game_id", how="left")
        .dropna(subset=["result", "total", "market_spread", "market_total", "pred_margin", "pred_total"])
        .sort_values(["season", "week", "gameday", "game_id"])
        .reset_index(drop=True)
    )

    seasons = sorted(df["season"].astype(int).unique().tolist())
    # Use first OOF season (e.g. 2020) as initial residual calibration burn-in, evaluate strictly on >= 2021
    eval_seasons = seasons[1:] if len(seasons) >= 2 else seasons
    preds_list: list[pd.DataFrame] = []

    for s in eval_seasons:
        tr = df[df["season"] < s]
        te = df[df["season"] == s]
        if len(tr) < 180 or te.empty:
            continue
        m = MarketResidualModel().fit(tr)
        p = m.predict(te)
        preds_list.append(te[["game_id", "season", "week", "result", "total", "home_win", "market_spread", "market_total", "market_home_prob"]].merge(p, on="game_id"))

    if not preds_list:
        return pd.DataFrame(), {"evaluated": False}

    res_df = pd.concat(preds_list, ignore_index=True)
    y_win = res_df["home_win"].to_numpy(dtype=float)
    y_m = res_df["result"].to_numpy(dtype=float)
    y_t = res_df["total"].to_numpy(dtype=float)

    def _ll(p):
        pc = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.where(np.isfinite(y_win) & np.isfinite(pc) & (y_win != 0.5), -(y_win * np.log(pc) + (1.0 - y_win) * np.log(1.0 - pc)), np.nan)

    ll_hyb = _ll(res_df["hybrid_home_win_prob"].to_numpy())
    ll_mkt = _ll(res_df["market_home_prob"].to_numpy())
    ae_m_hyb = np.abs(y_m - res_df["hybrid_margin"].to_numpy())
    ae_m_mkt = np.abs(y_m - res_df["market_spread"].to_numpy())
    ae_t_hyb = np.abs(y_t - res_df["hybrid_total"].to_numpy())
    ae_t_mkt = np.abs(y_t - res_df["market_total"].to_numpy())
    crps_hyb = crps_gaussian(y_m, res_df["hybrid_margin"].to_numpy(), np.full(len(res_df), 12.6))
    crps_mkt = crps_gaussian(y_m, res_df["market_spread"].to_numpy(), np.full(len(res_df), 12.6))

    summary = {
        "evaluated": True,
        "eval_seasons": eval_seasons,
        "n_games": int(len(res_df)),
        "hybrid_log_loss": round(float(np.nanmean(ll_hyb)), 5),
        "market_log_loss": round(float(np.nanmean(ll_mkt)), 5),
        "hybrid_margin_mae": round(float(np.nanmean(ae_m_hyb)), 3),
        "market_margin_mae": round(float(np.nanmean(ae_m_mkt)), 3),
        "hybrid_total_mae": round(float(np.nanmean(ae_t_hyb)), 3),
        "market_total_mae": round(float(np.nanmean(ae_t_mkt)), 3),
        "hybrid_margin_crps": round(float(np.nanmean(crps_hyb)), 3),
        "market_margin_crps": round(float(np.nanmean(crps_mkt)), 3),
        "bootstrap_vs_market": {
            "log_loss": paired_bootstrap_diff(ll_hyb, ll_mkt),
            "margin_abs_err": paired_bootstrap_diff(ae_m_hyb, ae_m_mkt),
            "total_abs_err": paired_bootstrap_diff(ae_t_hyb, ae_t_mkt),
        },
    }
    return res_df, summary
