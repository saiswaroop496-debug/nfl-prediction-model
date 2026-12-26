"""Walk-forward backtester with CRPS, paired bootstrap significance, calibration bins & portfolio risk."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_pred.config import ModelConfig, RiskConfig
from nfl_pred.models import NFLEnsembleModel
from nfl_pred.risk import crps_gaussian, paired_bootstrap_diff, simulate_historical_portfolio


def _log_loss_vec(y_true: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    out = -(y_true * np.log(pc) + (1.0 - y_true) * np.log(1.0 - pc))
    return np.where(np.isfinite(y_true) & np.isfinite(p) & (y_true != 0.5), out, np.nan)


def _brier_vec(y_true: np.ndarray, p: np.ndarray) -> np.ndarray:
    out = (p - y_true) ** 2
    return np.where(np.isfinite(y_true) & np.isfinite(p) & (y_true != 0.5), out, np.nan)


def _mean_finite(arr: np.ndarray) -> float:
    mask = np.isfinite(arr)
    return float(np.mean(arr[mask])) if mask.sum() else float("nan")


def _accuracy(y_true: np.ndarray, p: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(p) & (y_true != 0.5)
    return float(np.mean((p[mask] >= 0.5) == (y_true[mask] >= 0.5))) if mask.sum() else float("nan")


def _calibration_bins(y_true: np.ndarray, p: np.ndarray, n_bins: int = 8) -> tuple[float, list[dict]]:
    mask = np.isfinite(y_true) & np.isfinite(p) & (y_true != 0.5)
    if mask.sum() == 0:
        return float("nan"), []
    yt, pc = y_true[mask], p[mask]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict] = []
    n = len(yt)
    for i in range(n_bins):
        in_bin = (pc >= edges[i]) & (pc < edges[i + 1] if i < n_bins - 1 else pc <= edges[i + 1])
        cnt = int(in_bin.sum())
        if cnt > 0:
            pred_avg = float(np.mean(pc[in_bin]))
            obs_avg = float(np.mean(yt[in_bin]))
            ece += (cnt / n) * abs(obs_avg - pred_avg)
            bins_out.append(
                {
                    "bin": f"{int(edges[i]*100)}–{int(edges[i+1]*100)}%",
                    "count": cnt,
                    "pred_prob": round(pred_avg, 4),
                    "actual_win_rate": round(obs_avg, 4),
                }
            )
    return float(ece), bins_out


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]))) if mask.sum() else float("nan")


def week_block_bootstrap_diff(
    loss_model: np.ndarray,
    loss_baseline: np.ndarray,
    block_ids: np.ndarray | pd.Series,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Week-block paired bootstrap test for (model_loss - baseline_loss).

    Resamples whole (season, week) blocks with replacement to preserve within-week
    slate correlations. Negative mean_diff indicates the model has lower loss
    (outperforms the baseline); p_value_better = P(boot_mean >= 0.0).
    """
    loss_m = np.asarray(loss_model, dtype=float)
    loss_b = np.asarray(loss_baseline, dtype=float)
    blocks = np.asarray(block_ids)
    mask = np.isfinite(loss_m) & np.isfinite(loss_b)
    if int(mask.sum()) < 20:
        return {
            "n_games": int(mask.sum()),
            "n_weeks": 0,
            "mean_diff": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "p_value_better": float("nan"),
        }

    diff = loss_m[mask] - loss_b[mask]
    valid_blocks = blocks[mask]
    unique_blocks, inverse = np.unique(valid_blocks, return_inverse=True)
    n_weeks = len(unique_blocks)
    if n_weeks < 2:
        return {
            "n_games": int(len(diff)),
            "n_weeks": int(n_weeks),
            "mean_diff": round(float(np.mean(diff)), 5),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "p_value_better": float("nan"),
        }

    block_sums = np.bincount(inverse, weights=diff, minlength=n_weeks)
    block_counts = np.bincount(inverse, minlength=n_weeks).astype(float)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_weeks, size=(n_boot, n_weeks))
    boot_totals = np.sum(block_sums[idx], axis=1)
    boot_denoms = np.sum(block_counts[idx], axis=1)
    boot_means = boot_totals / np.maximum(boot_denoms, 1.0)

    return {
        "n_games": int(len(diff)),
        "n_weeks": int(n_weeks),
        "mean_diff": round(float(np.mean(diff)), 5),
        "ci95_low": round(float(np.quantile(boot_means, 0.025)), 5),
        "ci95_high": round(float(np.quantile(boot_means, 0.975)), 5),
        "p_value_better": round(float(np.mean(boot_means >= 0.0)), 4),
    }


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2))) if mask.sum() else float("nan")


def _ats_summary(eval_df: pd.DataFrame, edge_threshold: float) -> dict[str, float | int]:
    df = eval_df.dropna(subset=["result", "market_spread", "pred_margin"]).copy()
    bets = df[np.abs(df["pred_margin"] - df["market_spread"]) >= edge_threshold]
    if bets.empty:
        return {"bets": 0, "wins": 0, "losses": 0, "pushes": 0, "win_rate": float("nan"), "roi_pct": float("nan")}
    bet_home = (bets["pred_margin"] > bets["market_spread"]).to_numpy()
    bet_away = (bets["pred_margin"] < bets["market_spread"]).to_numpy()
    diff = (bets["result"] - bets["market_spread"]).to_numpy()
    wins = int(np.sum((bet_home & (diff > 0)) | (bet_away & (diff < 0))))
    losses = int(np.sum((bet_home & (diff < 0)) | (bet_away & (diff > 0))))
    pushes = int(np.sum((bet_home | bet_away) & (diff == 0)))
    graded = wins + losses
    win_rate = wins / graded if graded > 0 else float("nan")
    roi = ((wins * (100.0 / 110.0) - losses) / graded) * 100.0 if graded > 0 else float("nan")
    return {
        "bets": int(len(bets)),
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "win_rate": round(win_rate, 4) if np.isfinite(win_rate) else float("nan"),
        "roi_pct": round(roi, 2) if np.isfinite(roi) else float("nan"),
    }


def run_walk_forward_backtest(
    features_df: pd.DataFrame,
    cfg: ModelConfig | None = None,
    risk_cfg: RiskConfig | None = None,
    retrain_every_n_weeks: int = 2,
) -> tuple[pd.DataFrame, dict]:
    """Run strict expanding-window walk-forward evaluation across seasons >= eval_start_season."""
    cfg = cfg or ModelConfig()
    completed = (
        features_df[features_df["is_completed"]]
        .dropna(subset=["result", "total"])
        .sort_values(["season", "week", "gameday", "game_id"])
        .reset_index(drop=True)
    )

    eval_weeks = (
        completed[completed["season"] >= cfg.eval_start_season][["season", "week"]]
        .drop_duplicates()
        .sort_values(["season", "week"])
        .to_records(index=False)
    )

    pred_frames: list[pd.DataFrame] = []
    cached_model: NFLEnsembleModel | None = None
    last_train_idx = -999

    for idx, (season, week) in enumerate(eval_weeks):
        season_i, week_i = int(season), int(week)
        train_mask = (completed["season"] < season_i) | (
            (completed["season"] == season_i) & (completed["week"] < week_i)
        )
        test_mask = (completed["season"] == season_i) & (completed["week"] == week_i)

        train_df = completed.loc[train_mask]
        test_df = completed.loc[test_mask]
        if len(train_df) < 200 or test_df.empty:
            continue

        if cached_model is None or week_i == 1 or (idx - last_train_idx) >= retrain_every_n_weeks:
            cached_model = NFLEnsembleModel(sim_paths=cfg.sim_paths).fit(train_df)
            last_train_idx = idx

        preds = cached_model.predict_components(test_df)
        merged = test_df[
            [
                "game_id",
                "season",
                "week",
                "gameday",
                "home_team",
                "away_team",
                "home_score",
                "away_score",
                "result",
                "total",
                "home_win",
                "elo_home_prob",
                "elo_spread",
                "market_home_prob",
                "market_spread",
                "market_total",
            ]
        ].merge(preds, on="game_id", how="left")
        pred_frames.append(merged)

    if not pred_frames:
        raise RuntimeError("Walk-forward backtest produced no evaluation predictions.")

    eval_df = pd.concat(pred_frames, ignore_index=True)

    y_win = eval_df["home_win"].to_numpy(dtype=float)
    y_margin = eval_df["result"].to_numpy(dtype=float)
    y_total = eval_df["total"].to_numpy(dtype=float)

    p_ens = eval_df["pred_home_win_prob"].to_numpy(dtype=float)
    p_elo = eval_df["elo_home_prob"].to_numpy(dtype=float)
    p_mkt = eval_df["market_home_prob"].to_numpy(dtype=float)

    ll_ens = _log_loss_vec(y_win, p_ens)
    ll_elo = _log_loss_vec(y_win, p_elo)
    ll_mkt = _log_loss_vec(y_win, p_mkt)

    br_ens = _brier_vec(y_win, p_ens)
    br_elo = _brier_vec(y_win, p_elo)
    br_mkt = _brier_vec(y_win, p_mkt)

    # CRPS for margin & total (dynamically estimate empirical residual sigmas for Elo and Market)
    crps_m_ens = crps_gaussian(y_margin, eval_df["pred_margin"].to_numpy(), eval_df["pred_sigma_margin"].to_numpy())
    crps_t_ens = crps_gaussian(y_total, eval_df["pred_total"].to_numpy(), eval_df["pred_sigma_total"].to_numpy())
    elo_err = y_margin - eval_df["elo_spread"].to_numpy()
    sigma_elo = float(np.nanstd(elo_err)) if np.sum(np.isfinite(elo_err)) > 10 else 13.4
    crps_m_elo = crps_gaussian(y_margin, eval_df["elo_spread"].to_numpy(), np.full(len(eval_df), sigma_elo))
    mkt_m_mask = np.isfinite(eval_df["market_spread"].to_numpy())
    mkt_err = np.where(mkt_m_mask, y_margin - eval_df["market_spread"].to_numpy(), np.nan)
    sigma_mkt = float(np.nanstd(mkt_err)) if np.sum(np.isfinite(mkt_err)) > 10 else 12.8
    crps_m_mkt = np.where(
        mkt_m_mask,
        crps_gaussian(y_margin, np.nan_to_num(eval_df["market_spread"].to_numpy()), np.full(len(eval_df), sigma_mkt)),
        np.nan,
    )

    ece_ens, cal_bins = _calibration_bins(y_win, p_ens)
    ece_elo, _ = _calibration_bins(y_win, p_elo)
    ece_mkt, _ = _calibration_bins(y_win, p_mkt)

    margin_cov90 = float(
        np.mean((y_margin >= eval_df["margin_p05"].to_numpy()) & (y_margin <= eval_df["margin_p95"].to_numpy()))
    )
    total_cov90 = float(
        np.mean((y_total >= eval_df["total_p05"].to_numpy()) & (y_total <= eval_df["total_p95"].to_numpy()))
    )

    # Paired bootstrap statistical significance tests vs Elo
    ae_m_ens = np.abs(y_margin - eval_df["pred_margin"].to_numpy())
    ae_m_elo = np.abs(y_margin - eval_df["elo_spread"].to_numpy())
    ae_m_mkt = np.where(mkt_m_mask, np.abs(y_margin - eval_df["market_spread"].to_numpy()), np.nan)

    boot_vs_elo = {
        "log_loss": paired_bootstrap_diff(ll_ens, ll_elo),
        "brier": paired_bootstrap_diff(br_ens, br_elo),
        "margin_crps": paired_bootstrap_diff(crps_m_ens, crps_m_elo),
        "margin_abs_err": paired_bootstrap_diff(ae_m_ens, ae_m_elo),
    }

    # Week-block paired bootstrap comparison against closing market lines (market_closing_lines)
    week_blocks = (
        eval_df["season"].astype(int).astype(str) + "-W" + eval_df["week"].astype(int).astype(str).str.zfill(2)
    ).to_numpy()
    boot_vs_market = {
        "margin_mae": week_block_bootstrap_diff(ae_m_ens, ae_m_mkt, week_blocks),
        "margin_crps": week_block_bootstrap_diff(crps_m_ens, crps_m_mkt, week_blocks),
        "log_loss": week_block_bootstrap_diff(ll_ens, ll_mkt, week_blocks),
        "brier": week_block_bootstrap_diff(br_ens, br_mkt, week_blocks),
    }

    portfolio_bt = simulate_historical_portfolio(eval_df, risk_cfg=risk_cfg)

    # SGP Student-t Copula Verification: P(Home Win AND Over) vs Naive Independent Product
    sgp_verification: dict = {}
    if "sgp_home_win_and_over" in eval_df.columns and "over_prob" in eval_df.columns:
        sgp_df = eval_df.dropna(subset=["result", "total", "market_total", "sgp_home_win_and_over", "over_prob"]).copy()
        if not sgp_df.empty:
            y_sgp = ((sgp_df["result"] > 0) & (sgp_df["total"] > sgp_df["market_total"])).astype(float).to_numpy()
            p_cop = np.clip(sgp_df["sgp_home_win_and_over"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
            p_ind = np.clip(
                sgp_df["pred_home_win_prob"].to_numpy(dtype=float) * sgp_df["over_prob"].to_numpy(dtype=float),
                1e-4,
                1.0 - 1e-4,
            )
            sgp_verification = {
                "n_games": int(len(sgp_df)),
                "actual_hit_rate": round(float(np.mean(y_sgp)), 4),
                "copula_mean_prob": round(float(np.mean(p_cop)), 4),
                "copula_log_loss": round(float(-np.mean(y_sgp * np.log(p_cop) + (1.0 - y_sgp) * np.log(1.0 - p_cop))), 5),
                "copula_brier": round(float(np.mean((p_cop - y_sgp) ** 2)), 5),
                "naive_indep_log_loss": round(float(-np.mean(y_sgp * np.log(p_ind) + (1.0 - y_sgp) * np.log(1.0 - p_ind))), 5),
                "naive_indep_brier": round(float(np.mean((p_ind - y_sgp) ** 2)), 5),
            }

    summary = {
        "eval_seasons": sorted(eval_df["season"].astype(int).unique().tolist()),
        "n_games": int(len(eval_df)),
        "models": {
            "ensemble_pure_football": {
                "log_loss": round(_mean_finite(ll_ens), 5),
                "brier": round(_mean_finite(br_ens), 5),
                "accuracy": round(_accuracy(y_win, p_ens), 4),
                "ece": round(ece_ens, 4),
                "margin_mae": round(_mae(y_margin, eval_df["pred_margin"].to_numpy()), 3),
                "margin_rmse": round(_rmse(y_margin, eval_df["pred_margin"].to_numpy()), 3),
                "margin_crps": round(_mean_finite(crps_m_ens), 3),
                "total_mae": round(_mae(y_total, eval_df["pred_total"].to_numpy()), 3),
                "total_rmse": round(_rmse(y_total, eval_df["pred_total"].to_numpy()), 3),
                "total_crps": round(_mean_finite(crps_t_ens), 3),
                "margin_90ci_coverage": round(margin_cov90, 4),
                "total_90ci_coverage": round(total_cov90, 4),
            },
            "ridge_only": {
                "log_loss": round(_mean_finite(_log_loss_vec(y_win, eval_df["ridge_home_win_prob"].to_numpy())), 5),
                "brier": round(_mean_finite(_brier_vec(y_win, eval_df["ridge_home_win_prob"].to_numpy())), 5),
                "accuracy": round(_accuracy(y_win, eval_df["ridge_home_win_prob"].to_numpy()), 4),
                "margin_mae": round(_mae(y_margin, eval_df["ridge_margin"].to_numpy()), 3),
            },
            "huber_only": {
                "log_loss": round(_mean_finite(_log_loss_vec(y_win, eval_df["huber_home_win_prob"].to_numpy())), 5),
                "brier": round(_mean_finite(_brier_vec(y_win, eval_df["huber_home_win_prob"].to_numpy())), 5),
                "accuracy": round(_accuracy(y_win, eval_df["huber_home_win_prob"].to_numpy()), 4),
                "margin_mae": round(_mae(y_margin, eval_df["huber_margin"].to_numpy()), 3),
            },
            "lgb_only": {
                "log_loss": round(_mean_finite(_log_loss_vec(y_win, eval_df["lgb_home_win_prob"].to_numpy())), 5),
                "brier": round(_mean_finite(_brier_vec(y_win, eval_df["lgb_home_win_prob"].to_numpy())), 5),
                "accuracy": round(_accuracy(y_win, eval_df["lgb_home_win_prob"].to_numpy()), 4),
                "margin_mae": round(_mae(y_margin, eval_df["lgb_margin"].to_numpy()), 3),
            },
            "elo_baseline": {
                "log_loss": round(_mean_finite(ll_elo), 5),
                "brier": round(_mean_finite(br_elo), 5),
                "accuracy": round(_accuracy(y_win, p_elo), 4),
                "ece": round(ece_elo, 4),
                "margin_mae": round(_mae(y_margin, eval_df["elo_spread"].to_numpy()), 3),
                "margin_rmse": round(_rmse(y_margin, eval_df["elo_spread"].to_numpy()), 3),
                "margin_crps": round(_mean_finite(crps_m_elo), 3),
            },
            "market_closing_lines": {
                "log_loss": round(_mean_finite(ll_mkt), 5),
                "brier": round(_mean_finite(br_mkt), 5),
                "accuracy": round(_accuracy(y_win, p_mkt), 4),
                "ece": round(ece_mkt, 4),
                "margin_mae": round(_mae(y_margin, eval_df["market_spread"].to_numpy()), 3),
                "margin_rmse": round(_rmse(y_margin, eval_df["market_spread"].to_numpy()), 3),
                "margin_crps": round(_mean_finite(crps_m_mkt), 3),
                "total_mae": round(_mae(y_total, eval_df["market_total"].to_numpy()), 3),
                "total_rmse": round(_rmse(y_total, eval_df["market_total"].to_numpy()), 3),
            },
        },
        "bootstrap_vs_elo": boot_vs_elo,
        "bootstrap_vs_market": boot_vs_market,
        "calibration_bins": cal_bins,
        "ats_diagnostics": {
            "all_games": _ats_summary(eval_df, 0.0),
            "edge_ge_1_5": _ats_summary(eval_df, 1.5),
            "edge_ge_2_5": _ats_summary(eval_df, 2.5),
            "edge_ge_3_5": _ats_summary(eval_df, 3.5),
        },
        "portfolio_simulation": portfolio_bt,
        "sgp_copula_verification": sgp_verification,
        "beats_elo_log_loss": bool(_mean_finite(ll_ens) < _mean_finite(ll_elo)),
        "beats_elo_brier": bool(_mean_finite(br_ens) < _mean_finite(br_elo)),
        "beats_elo_margin_mae": bool(
            _mae(y_margin, eval_df["pred_margin"].to_numpy()) < _mae(y_margin, eval_df["elo_spread"].to_numpy())
        ),
        "beats_elo_crps": bool(_mean_finite(crps_m_ens) < _mean_finite(crps_m_elo)),
    }

    return eval_df, summary
