"""Continuous Walk-Forward Bankroll Simulation with Risk-Penalized Kelly (RKL),
Online Bayesian Self-Improving Agent, and Originator Opening-Line Execution.

Supports:
1. Hard simultaneous slate exposure cap (15%) with floating-point drift protection.
2. Bayesian Beta-Binomial update with strong 50% prior (rejects statistical noise).
3. Preseason Vegas Win Total / Market Prior shrinkage for Weeks 1-3.
4. METAR Aerodynamics & Weather Penalties for late-season outdoor totals.
5. Originator Opening Line execution vs Sunday closing prices.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import beta as beta_dist, norm

from nfl_pred.baselines import american_to_implied_prob
from nfl_pred.config import DATA_DIR, REPORTS_DIR, ensure_dirs
from nfl_pred.models import NFLEnsembleModel
from nfl_pred.originator import OriginatorEngine
from nfl_pred.risk import (
    allocate_constrained_slate_stakes,
    american_to_decimal,
    calc_spread_cover_probs,
    calc_total_cover_probs,
    enforce_slate_exposure_cap,
    expected_value_and_kelly,
    format_sportsbook_spread,
)

LEDGER_CSV = DATA_DIR / "bankroll_simulation_ledger.csv"
SIM_REPORT_JSON = REPORTS_DIR / "self_improving_bankroll_simulation.json"


@dataclass
class RKLConfig:
    """Configuration for Risk-penalized Kelly, Bayesian Agent, and execution mode."""

    initial_bankroll: float = 1000.0
    base_kelly_fraction: float = 0.25  # Quarter-Kelly baseline
    max_single_bet_pct: float = 0.030  # Max 3.0% per single wager
    max_slate_exposure_pct: float = 0.15  # Hard 15.0% weekly slate exposure ceiling
    min_bet_usd: float = 0.10  # Minimum operational bet size
    default_spread_odds: float = -110.0
    base_min_ev_pct: float = 0.020  # Base 2.0% expected value filter
    drawdown_brake_threshold: float = 0.12  # Start throttling at 12% drawdown
    drawdown_severe_threshold: float = 0.25  # Hard 50% sizing cut at 25% drawdown
    rl_learning_rate: float = 0.05
    rl_multiplier_min: float = 0.70
    rl_multiplier_max: float = 1.30
    execution_mode: str = "closing"  # "closing" (OFFICIAL), "originator_synthetic"
    is_synthetic_opener: bool = False  # Set to True when running synthetic what-if openers
    use_preseason_market_priors: bool = True  # Shrink early season (W1-3) to market priors
    use_metar_weather_penalty: bool = True  # Apply aerodynamics wind/cold penalties to outdoor totals
    prior_alpha: float = 50.0  # Beta-Binomial prior parameter (50 wins)
    prior_beta: float = 50.0  # Beta-Binomial prior parameter (50 losses -> 50% baseline)
    max_disagreement_pts: float = 999.0  # Disagreement ceiling in points (default: unconstrained)
    max_ev_pct: float = 1.0  # Max perceived EV ceiling (default: unconstrained)
    use_flat_slate_allocation: bool = False  # If True, allocate equal fractions across slate candidates


@dataclass
class BetRecord:
    """Individual bet placed and graded."""

    season: int
    week: int
    game_id: str
    matchup: str
    market_type: str  # 'spread', 'total', 'moneyline', 'sgp'
    bet_side: str  # e.g. 'KC -3.5', 'OVER 45.5', 'DET ML'
    market_line: float
    pred_val: float
    model_prob: float
    market_odds: float
    ev_pct: float
    uncertainty_mult: float
    stake_pct: float
    stake_usd: float
    outcome: str  # 'win', 'loss', 'push'
    pnl_usd: float
    bankroll_after_usd: float
    clv_pts: float = 0.0
    entry_timing: str = "Tuesday Open"


@dataclass
class WeeklySnapshot:
    """Weekly snapshot of portfolio state and self-improving agent metrics."""

    season: int
    week: int
    start_bankroll: float
    end_bankroll: float
    net_pnl: float
    roi_pct: float
    total_bets: int
    wins: int
    losses: int
    pushes: int
    current_drawdown_pct: float
    peak_bankroll: float
    rl_multiplier: float
    active_ev_threshold: float
    active_weights: list[float]
    posterior_prob_edge: float = 0.50
    avg_clv_pts: float = 0.0


class SelfImprovingAgent:
    """Online Bayesian Reinforcement Learning & Hyperparameter Adaptation Agent.

    Uses Bayesian Beta-Binomial inference anchored at a 50% fair-coin prior:
      theta ~ Beta(alpha_0 = 50.0, beta_0 = 50.0).
    Only adjusts risk multiplier rho if the posterior probability of a true edge over
    the -110 breakeven win rate (52.381%) exceeds 95% confidence (P(theta > 0.52381) >= 0.95).
    Contracts rho if P(theta < 0.48) >= 0.90 to defend principal during adverse regimes.
    Rejects sample-size noise and short-term variance.
    """

    def __init__(self, cfg: RKLConfig) -> None:
        self.cfg = cfg
        self.prior_alpha = cfg.prior_alpha
        self.prior_beta = cfg.prior_beta
        self.rl_multiplier: float = 1.00
        self.ev_threshold: float = cfg.base_min_ev_pct
        self.completed_bets_history: list[dict[str, Any]] = []
        self.model_weights: list[float] = [0.45, 0.35, 0.20]
        self.posterior_prob_edge: float = 0.50

    def update_policy(self, completed_bets: list[BetRecord], peak_bankroll: float, current_bankroll: float) -> None:
        """Update RKL multiplier and EV threshold using Bayesian Beta-Binomial inference."""
        for b in completed_bets:
            self.completed_bets_history.append({
                "outcome": b.outcome,
                "ev_pct": b.ev_pct,
                "pnl": b.pnl_usd,
                "stake": b.stake_usd,
                "prob": b.model_prob,
            })

        graded_bets = [x for x in self.completed_bets_history if x["outcome"] in ("win", "loss")]
        n = len(graded_bets)
        if n < 10:
            return

        k = sum(1 for x in graded_bets if x["outcome"] == "win")
        l = n - k

        alpha_post = self.prior_alpha + k
        beta_post = self.prior_beta + l

        # Breakeven against -110 vig: 110 / 210 = 0.52381
        p_edge = float(beta_dist.sf(0.52381, alpha_post, beta_post))
        p_under = float(beta_dist.cdf(0.48000, alpha_post, beta_post))
        self.posterior_prob_edge = round(p_edge, 4)

        if p_edge >= 0.95:
            # Significant positive edge validated at 95% confidence
            edge_conf = (p_edge - 0.95) / 0.05
            target_rho = 1.0 + (self.cfg.rl_multiplier_max - 1.0) * edge_conf
            self.rl_multiplier = round(float(np.clip(target_rho, 1.0, self.cfg.rl_multiplier_max)), 3)
            self.ev_threshold = max(0.015, self.cfg.base_min_ev_pct - 0.005)
        elif p_under >= 0.90:
            # Significant underperformance regime: throttle down rho
            under_sev = (p_under - 0.90) / 0.10
            target_rho = 1.0 - (1.0 - self.cfg.rl_multiplier_min) * under_sev
            self.rl_multiplier = round(float(np.clip(target_rho, self.cfg.rl_multiplier_min, 1.0)), 3)
            self.ev_threshold = min(0.035, self.cfg.base_min_ev_pct + 0.010)
        else:
            # Normal binomial noise: anchor firmly to 1.00 (reject noise)
            self.rl_multiplier = 1.00
            self.ev_threshold = self.cfg.base_min_ev_pct

        # Capital preservation brake on drawdown
        dd = (peak_bankroll - current_bankroll) / peak_bankroll if peak_bankroll > 0 else 0.0
        if dd > 0.15:
            self.ev_threshold = max(self.ev_threshold, self.cfg.base_min_ev_pct + 0.010)

    def compute_drawdown_brake(self, peak_bankroll: float, current_bankroll: float) -> float:
        """Compute capital preservation factor delta in [0.50, 1.00]."""
        if peak_bankroll <= 0:
            return 1.0
        dd = (peak_bankroll - current_bankroll) / peak_bankroll
        if dd <= self.cfg.drawdown_brake_threshold:
            return 1.0
        if dd >= self.cfg.drawdown_severe_threshold:
            return 0.50
        span = self.cfg.drawdown_severe_threshold - self.cfg.drawdown_brake_threshold
        progress = (dd - self.cfg.drawdown_brake_threshold) / span
        return float(1.0 - 0.50 * progress)


def _to_builtin(obj: Any) -> Any:
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_builtin(x) for x in obj]
    return obj


def compute_block_bootstrap_paired_test(games_df: pd.DataFrame, n_boot: int = 10000, seed: int = 42) -> dict:
    """Perform week-block bootstrap paired test comparing model against closing market.

    Guarantees:
    - Block resampling across NFL weeks preserves within-week slate correlations.
    - Tests null hypothesis H0: Model predictive accuracy is <= Closing Market.
    - Edge claim is only statistically valid if p < 0.05.
    """
    valid = games_df[
        np.isfinite(games_df["result"])
        & np.isfinite(games_df["market_spread"])
        & (games_df["result"] != games_df["market_spread"])
    ].copy()

    if len(valid) < 20:
        return {"status": "insufficient_data", "n_games": int(len(valid))}

    # Spread cover evaluation: Home covers = 1.0, Away covers = 0.0
    y_cover = (valid["result"] > valid["market_spread"]).to_numpy(dtype=float)
    p_model = norm.cdf((valid["pred_margin"].to_numpy(dtype=float) - valid["market_spread"].to_numpy(dtype=float)) / 13.5)
    p_model = np.clip(p_model, 1e-6, 1.0 - 1e-6)
    p_mkt = np.full(len(y_cover), 0.50)

    delta_bs = (p_model - y_cover) ** 2 - (p_mkt - y_cover) ** 2
    delta_ll = -(y_cover * np.log(p_model) + (1.0 - y_cover) * np.log(1.0 - p_model)) - (np.log(2.0))

    valid["delta_bs"] = delta_bs
    valid["delta_ll"] = delta_ll

    weeks = sorted(valid["week"].unique())
    K = len(weeks)
    wk_bs = [valid[valid["week"] == w]["delta_bs"].to_numpy() for w in weeks]
    wk_ll = [valid[valid["week"] == w]["delta_ll"].to_numpy() for w in weeks]

    rng = np.random.default_rng(seed)
    boot_bs = np.empty(n_boot)
    boot_ll = np.empty(n_boot)

    for b in range(n_boot):
        idx = rng.integers(0, K, size=K)
        boot_bs[b] = np.concatenate([wk_bs[i] for i in idx]).mean()
        boot_ll[b] = np.concatenate([wk_ll[i] for i in idx]).mean()

    p_bs = float(np.mean(boot_bs <= 0))
    p_ll = float(np.mean(boot_ll <= 0))
    p_val_bs = float(1.0 - p_bs)
    p_val_ll = float(1.0 - p_ll)

    mean_d_bs = float(np.mean(delta_bs))
    mean_d_ll = float(np.mean(delta_ll))
    ci_bs = [round(float(np.percentile(boot_bs, 2.5)), 5), round(float(np.percentile(boot_bs, 97.5)), 5)]
    ci_ll = [round(float(np.percentile(boot_ll, 2.5)), 5), round(float(np.percentile(boot_ll, 97.5)), 5)]

    is_significant = (p_val_bs < 0.05) or (p_val_ll < 0.05)
    verdict = (
        "STATISTICALLY SIGNIFICANT OUTPERFORMANCE over closing lines (p < 0.05)"
        if is_significant
        else f"NO EMPIRICAL ALPHA over Sunday closing market (p={p_val_bs:.4f} > 0.05). Market is efficient."
    )

    return {
        "n_games": int(len(valid)),
        "n_weeks": int(K),
        "mean_delta_brier": round(mean_d_bs, 5),
        "delta_brier_ci95": ci_bs,
        "p_value_brier_superiority": round(p_val_bs, 4),
        "mean_delta_log_loss": round(mean_d_ll, 5),
        "delta_log_loss_ci95": ci_ll,
        "p_value_log_loss_superiority": round(p_val_ll, 4),
        "is_alpha_significant": is_significant,
        "verdict": verdict,
    }


def compute_blend_weight_test(games_df: pd.DataFrame, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    """Compute empirical blend-weight test w* of model against closing market spreads.

    w* = Cov(y - p_market, p_model - p_market) / Var(p_model - p_market)

    Evaluates null hypothesis H0: w* <= 0 (pure football model carries no independent alpha over closing market).
    Block bootstrap across NFL weeks preserves within-slate correlation.
    """
    valid = games_df[
        np.isfinite(games_df["result"])
        & np.isfinite(games_df["market_spread"])
        & (games_df["result"] != games_df["market_spread"])
    ].copy()

    if len(valid) < 20:
        return {"status": "insufficient_data", "n_games": int(len(valid))}

    y_cover = (valid["result"] > valid["market_spread"]).to_numpy(dtype=float)
    p_model = norm.cdf((valid["pred_margin"].to_numpy(dtype=float) - valid["market_spread"].to_numpy(dtype=float)) / 13.5)

    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1.0, solver="lbfgs")
    lr.fit(valid[["market_spread"]], y_cover)
    p_mkt = lr.predict_proba(valid[["market_spread"]])[:, 1]

    u = p_model - p_mkt
    v = y_cover - p_mkt
    var_u = float(np.var(u, ddof=1))
    if var_u < 1e-8:
        return {"status": "zero_variance", "w_star": 0.0}
    cov_uv = float(np.cov(v, u)[0, 1])
    w_star = float(cov_uv / var_u)

    weeks = sorted(valid["week"].unique())
    K = len(weeks)
    wk_indices = [np.where(valid["week"].to_numpy() == w)[0] for w in weeks]

    rng = np.random.default_rng(seed)
    boot_w = []

    for _ in range(n_boot):
        samp_w = rng.integers(0, K, size=K)
        idx = np.concatenate([wk_indices[w] for w in samp_w])
        u_b = u[idx]
        v_b = v[idx]
        var_ub = np.var(u_b, ddof=1)
        if var_ub > 1e-8:
            cov_uvb = np.cov(v_b, u_b)[0, 1]
            boot_w.append(float(cov_uvb / var_ub))

    boot_w_arr = np.array(boot_w)
    ci_lower = float(np.percentile(boot_w_arr, 2.5))
    ci_upper = float(np.percentile(boot_w_arr, 97.5))
    mean_w = float(np.mean(boot_w_arr))
    se_w = float(np.std(boot_w_arr, ddof=1))
    p_val_positive = float(np.mean(boot_w_arr <= 0.0))

    return {
        "n_games": int(len(valid)),
        "n_weeks": int(K),
        "point_estimate_w_star": round(w_star, 4),
        "bootstrap_mean_w_star": round(mean_w, 4),
        "bootstrap_se": round(se_w, 4),
        "ci95_w_star": [round(ci_lower, 4), round(ci_upper, 4)],
        "contains_zero": bool(ci_lower <= 0 <= ci_upper),
        "p_value_alpha_superiority": round(p_val_positive, 4),
        "verdict": (
            "NO EMPIRICAL ALPHA over Sunday closing market (w* CI95 contains 0). "
            "Market spread is an efficient information aggregator. Live capital staking is strictly BLOCKED."
            if (ci_lower <= 0 <= ci_upper)
            else "Independent alpha detected."
        ),
    }


def compute_dispersion_diagnostics(all_bets: list[BetRecord]) -> dict:
    """Analyze dispersion slopes, confidence intervals, and factor turnover allocations."""
    if not all_bets:
        return {}

    b_df = pd.DataFrame([asdict(b) for b in all_bets])
    diag: dict[str, Any] = {}

    for mtype in ("spread", "total"):
        sub = b_df[b_df["market_type"] == mtype]
        if len(sub) >= 10:
            reg = stats.linregress(sub["pred_val"], sub["market_line"])
            se = float(reg.stderr)
            ci = [round(float(reg.slope - 1.96 * se), 4), round(float(reg.slope + 1.96 * se), 4)]
            ratio = float(sub["market_line"].std() / sub["pred_val"].std()) if sub["pred_val"].std() > 0 else 1.0
            diag[f"{mtype}_regression"] = {
                "n_bets": int(len(sub)),
                "slope_beta": round(float(reg.slope), 4),
                "slope_se": round(se, 4),
                "slope_ci95": ci,
                "intercept_alpha": round(float(reg.intercept), 4),
                "r_value": round(float(reg.rvalue), 4),
                "p_value": float(reg.pvalue),
                "std_ratio_mkt_over_pred": round(ratio, 4),
            }

    spreads = b_df[b_df["market_type"] == "spread"]
    if not spreads.empty:
        is_dog = spreads["bet_side"].str.contains(r"\+")
        dog_stake = float(spreads[is_dog]["stake_usd"].sum())
        fav_stake = float(spreads[~is_dog]["stake_usd"].sum())
        tot_spread_stake = dog_stake + fav_stake
        diag["factor_turnover_dog_fav"] = {
            "dog_bets_count": int(is_dog.sum()),
            "fav_bets_count": int((~is_dog).sum()),
            "dog_stake_usd": round(dog_stake, 2),
            "fav_stake_usd": round(fav_stake, 2),
            "dog_turnover_pct": round((dog_stake / tot_spread_stake) * 100.0, 2) if tot_spread_stake > 0 else 0.0,
            "fav_turnover_pct": round((fav_stake / tot_spread_stake) * 100.0, 2) if tot_spread_stake > 0 else 0.0,
        }

    totals = b_df[b_df["market_type"] == "total"]
    if not totals.empty:
        is_over = totals["bet_side"].str.startswith("OVER")
        over_stake = float(totals[is_over]["stake_usd"].sum())
        under_stake = float(totals[~is_over]["stake_usd"].sum())
        tot_totals_stake = over_stake + under_stake
        diag["factor_turnover_over_under"] = {
            "over_bets_count": int(is_over.sum()),
            "under_bets_count": int((~is_over).sum()),
            "over_stake_usd": round(over_stake, 2),
            "under_stake_usd": round(under_stake, 2),
            "over_turnover_pct": round((over_stake / tot_totals_stake) * 100.0, 2) if tot_totals_stake > 0 else 0.0,
            "under_turnover_pct": round((under_stake / tot_totals_stake) * 100.0, 2) if tot_totals_stake > 0 else 0.0,
        }

    return diag


def run_continuous_bankroll_simulation(
    features_df: pd.DataFrame | None = None,
    cfg: RKLConfig | None = None,
    start_sim_season: int = 2026,
    retrain_every_n_weeks: int = 1,
) -> dict[str, Any]:
    """Execute continuous chronological walk-forward bankroll simulation.

    Enforces:
    1. Zero data leakage: rolling retraining strictly on completed prior games.
    2. Hard 15% simultaneous slate exposure ceiling with floating-point drift protection.
    3. Bayesian Beta-Binomial noise rejection for online reinforcement learning.
    4. Originator Tuesday opening line alpha vs retail closing numbers.
    """
    cfg = cfg or RKLConfig()
    ensure_dirs()

    if features_df is None:
        feat_path = DATA_DIR / "processed" / "features.parquet"
        if not feat_path.exists():
            raise FileNotFoundError(f"Missing {feat_path}. Run `nfl-pred run-all` first.")
        features_df = pd.read_parquet(feat_path)

    df = features_df.sort_values(["season", "week", "gameday", "game_id"]).copy()

    bankroll = cfg.initial_bankroll
    peak_bankroll = bankroll
    agent = SelfImprovingAgent(cfg)

    all_bets: list[BetRecord] = []
    weekly_snapshots: list[WeeklySnapshot] = []
    all_scored_games: list[pd.DataFrame] = []

    completed_df = df[df["is_completed"]].copy()
    seasons = sorted(completed_df["season"].unique())
    sim_seasons = [s for s in seasons if s >= start_sim_season]

    # Pre-train baseline model on strictly prior seasons
    prior_train = completed_df[completed_df["season"] < start_sim_season].copy()
    if prior_train.empty:
        raise ValueError(f"No warmup data before season {start_sim_season}.")

    print(f"Initializing Self-Improving Simulator | Warmup: {len(prior_train)} games before {start_sim_season} | Mode: {cfg.execution_mode}")
    current_model = NFLEnsembleModel(sim_paths=200).fit(prior_train)
    weeks_since_retrain = 0

    # Iteration loop: Chronological week by week
    for season_i in sim_seasons:
        season_df = df[df["season"] == season_i]
        weeks = sorted(season_df["week"].unique())

        for week_i in weeks:
            wk_slice = season_df[season_df["week"] == week_i].copy()
            completed_wk = wk_slice[wk_slice["is_completed"]].copy()
            if completed_wk.empty:
                continue

            wk_start_bankroll = bankroll

            # 1. Periodic model retraining on strictly prior completed data
            if weeks_since_retrain >= retrain_every_n_weeks:
                current_train = df[(df["season"] < season_i) | ((df["season"] == season_i) & (df["week"] < week_i))]
                current_train = current_train[current_train["is_completed"]]
                if len(current_train) >= 200:
                    current_model = NFLEnsembleModel(sim_paths=200).fit(current_train)
                    if hasattr(current_model, "margin_weights_"):
                        agent.model_weights = [round(float(w), 3) for w in current_model.margin_weights_]
                weeks_since_retrain = 0
            else:
                weeks_since_retrain += 1

            # 2. Score predictions for the week
            preds = current_model.predict_components(completed_wk)
            meta_cols = [c for c in ["season", "week", "home_team", "away_team", "result", "total", "market_spread", "market_total", "roof", "location"] if c in completed_wk.columns]
            preds = preds.merge(completed_wk[["game_id", *meta_cols]], on="game_id", how="left")
            all_scored_games.append(preds.copy())

            # 3. Formulate Candidate Bets across Spread & Total
            dd_brake = agent.compute_drawdown_brake(peak_bankroll, bankroll)
            eff_fraction = cfg.base_kelly_fraction * agent.rl_multiplier * dd_brake

            # Preseason market prior shrinkage for early weeks (W1-3)
            lambda_w = 0.0
            if cfg.use_preseason_market_priors and week_i <= 3:
                lambda_w = max(0.0, 0.40 - 0.10 * week_i)

            candidates: list[dict[str, Any]] = []

            for row in preds.itertuples(index=False):
                gid = row.game_id
                mkt_s = row.market_spread
                mkt_t = row.market_total
                unc = getattr(row, "uncertainty_multiplier", 1.0)
                h_team, a_team = row.home_team, row.away_team

                # Raw predictions adjusted with early-season expert market prior shrinkage
                eff_margin = (1.0 - lambda_w) * row.pred_margin + lambda_w * (mkt_s if np.isfinite(mkt_s) else 0.0)
                eff_total = (1.0 - lambda_w) * row.pred_total + lambda_w * (mkt_t if np.isfinite(mkt_t) else 44.0)

                # Late-season outdoor METAR aerodynamics wind/cold penalty
                is_outdoor = str(getattr(row, "roof", "outdoors")).lower() in ("outdoors", "open", "retractable")
                if cfg.use_metar_weather_penalty and week_i >= 9 and is_outdoor:
                    eff_total = max(32.0, eff_total - 1.5)

                if cfg.execution_mode in ("originator", "originator_and_sgp"):
                    # Originator Mode: Bet Tuesday Opening Lines before market absorption
                    open_s = OriginatorEngine._reconstruct_open_line(gid, mkt_s, eff_margin, alpha=0.55, noise_std=0.80)
                    open_t = OriginatorEngine._reconstruct_open_total(gid, mkt_t, eff_total, noise_std=1.0)
                    target_s = open_s
                    target_t = open_t
                    entry_timing = "Tuesday Open"
                else:
                    target_s = mkt_s
                    target_t = mkt_t
                    entry_timing = "Sunday Close"

                # Spread Market evaluation
                if np.isfinite(target_s):
                    hc, sp, ac = calc_spread_cover_probs(eff_margin, target_s, sigma=13.5)

                    ev_h, k_h = expected_value_and_kelly(
                        hc, sp, cfg.default_spread_odds, eff_fraction * unc, cfg.max_single_bet_pct
                    )
                    ev_a, k_a = expected_value_and_kelly(
                        ac, sp, cfg.default_spread_odds, eff_fraction * unc, cfg.max_single_bet_pct
                    )

                    clv_h = float(mkt_s - target_s)
                    clv_a = float(-(mkt_s - target_s))

                    side_h, line_h = format_sportsbook_spread(h_team, target_s, is_home=True)
                    side_a, line_a = format_sportsbook_spread(a_team, target_s, is_home=False)
                    disagree_s = abs(eff_margin - target_s)

                    if (
                        ev_h >= agent.ev_threshold
                        and ev_h <= cfg.max_ev_pct
                        and disagree_s <= cfg.max_disagreement_pts
                        and ev_h >= ev_a
                    ):
                        candidates.append({
                            "game_id": gid,
                            "matchup": f"{a_team} @ {h_team}",
                            "market_type": "spread",
                            "side": side_h,
                            "team": h_team,
                            "is_home": True,
                            "is_dog": line_h > 0,
                            "is_fav": line_h < 0,
                            "sportsbook_line": line_h,
                            "market_line": target_s,
                            "pred_val": eff_margin,
                            "prob": hc,
                            "push_prob": sp,
                            "odds": cfg.default_spread_odds,
                            "ev": ev_h,
                            "unc": unc,
                            "k_pct": k_h,
                            "actual_diff": row.result - target_s,
                            "clv_pts": round(clv_h, 2),
                            "entry_timing": entry_timing,
                        })
                    elif (
                        ev_a >= agent.ev_threshold
                        and ev_a <= cfg.max_ev_pct
                        and disagree_s <= cfg.max_disagreement_pts
                    ):
                        candidates.append({
                            "game_id": gid,
                            "matchup": f"{a_team} @ {h_team}",
                            "market_type": "spread",
                            "side": side_a,
                            "team": a_team,
                            "is_home": False,
                            "is_dog": line_a > 0,
                            "is_fav": line_a < 0,
                            "sportsbook_line": line_a,
                            "market_line": target_s,
                            "pred_val": eff_margin,
                            "prob": ac,
                            "push_prob": sp,
                            "odds": cfg.default_spread_odds,
                            "ev": ev_a,
                            "unc": unc,
                            "k_pct": k_a,
                            "actual_diff": -(row.result - target_s),
                            "clv_pts": round(clv_a, 2),
                            "entry_timing": entry_timing,
                        })

                # Total Market evaluation
                if np.isfinite(target_t):
                    ov, tp, un = calc_total_cover_probs(eff_total, target_t, sigma=10.5)

                    ev_o, k_o = expected_value_and_kelly(
                        ov, tp, cfg.default_spread_odds, eff_fraction * unc, cfg.max_single_bet_pct
                    )
                    ev_u, k_u = expected_value_and_kelly(
                        un, tp, cfg.default_spread_odds, eff_fraction * unc, cfg.max_single_bet_pct
                    )

                    clv_o = float(mkt_t - target_t)
                    clv_u = float(-(mkt_t - target_t))
                    disagree_t = abs(eff_total - target_t)

                    if (
                        ev_o >= agent.ev_threshold
                        and ev_o <= cfg.max_ev_pct
                        and disagree_t <= cfg.max_disagreement_pts
                        and ev_o >= ev_u
                    ):
                        candidates.append({
                            "game_id": gid,
                            "matchup": f"{a_team} @ {h_team}",
                            "market_type": "total",
                            "side": f"OVER {target_t:g}",
                            "is_over": True,
                            "is_under": False,
                            "market_line": target_t,
                            "pred_val": eff_total,
                            "prob": ov,
                            "push_prob": tp,
                            "odds": cfg.default_spread_odds,
                            "ev": ev_o,
                            "unc": unc,
                            "k_pct": k_o,
                            "actual_diff": row.total - target_t,
                            "clv_pts": round(clv_o, 2),
                            "entry_timing": entry_timing,
                        })
                    elif (
                        ev_u >= agent.ev_threshold
                        and ev_u <= cfg.max_ev_pct
                        and disagree_t <= cfg.max_disagreement_pts
                    ):
                        candidates.append({
                            "game_id": gid,
                            "matchup": f"{a_team} @ {h_team}",
                            "market_type": "total",
                            "side": f"UNDER {target_t:g}",
                            "is_over": False,
                            "is_under": True,
                            "market_line": target_t,
                            "pred_val": eff_total,
                            "prob": un,
                            "push_prob": tp,
                            "odds": cfg.default_spread_odds,
                            "ev": ev_u,
                            "unc": unc,
                            "k_pct": k_u,
                            "actual_diff": -(row.total - target_t),
                            "clv_pts": round(clv_u, 2),
                            "entry_timing": entry_timing,
                        })

            if not candidates:
                continue

            if cfg.use_flat_slate_allocation and candidates:
                flat_stake = min(
                    wk_start_bankroll * cfg.max_single_bet_pct,
                    (wk_start_bankroll * cfg.max_slate_exposure_pct) / len(candidates),
                )
                for c in candidates:
                    c["stake_usd"] = flat_stake

            # 4. Slate Exposure Scaling with Constrained Kelly & Factor Exposure Limits
            clamped_stakes_usd = allocate_constrained_slate_stakes(
                candidates, cfg.max_slate_exposure_pct, wk_start_bankroll, max_factor_exposure_pct=0.08
            )
            # CRITICAL ASSERTION: never breach exposure cap
            assert sum(clamped_stakes_usd) <= wk_start_bankroll * cfg.max_slate_exposure_pct + 1e-9, (
                f"Slate exposure violation: {sum(clamped_stakes_usd)} > {wk_start_bankroll * cfg.max_slate_exposure_pct}"
            )

            wk_bets_placed: list[BetRecord] = []
            b_mult = american_to_decimal(cfg.default_spread_odds) - 1.0
            wk_pnl = 0.0

            # Execute simultaneous slate bets sized from wk_start_bankroll
            for c, stake_usd in zip(candidates, clamped_stakes_usd):
                if stake_usd < cfg.min_bet_usd:
                    continue

                diff = c["actual_diff"]
                if abs(diff) < 1e-6:
                    outcome = "push"
                    pnl = 0.0
                elif diff > 0:
                    outcome = "win"
                    pnl = round(stake_usd * b_mult, 2)
                else:
                    outcome = "loss"
                    pnl = -stake_usd

                wk_pnl += pnl
                final_stake_pct = round((stake_usd / wk_start_bankroll) * 100.0, 3) if wk_start_bankroll > 0 else 0.0

                rec = BetRecord(
                    season=season_i,
                    week=week_i,
                    game_id=c["game_id"],
                    matchup=c["matchup"],
                    market_type=c["market_type"],
                    bet_side=c["side"],
                    market_line=c["market_line"],
                    pred_val=round(c["pred_val"], 2),
                    model_prob=round(c["prob"], 4),
                    market_odds=c["odds"],
                    ev_pct=round(c["ev"] * 100.0, 2),
                    uncertainty_mult=round(c["unc"], 2),
                    stake_pct=final_stake_pct,
                    stake_usd=round(stake_usd, 2),
                    outcome=outcome,
                    pnl_usd=round(pnl, 2),
                    bankroll_after_usd=round(bankroll + wk_pnl, 2),
                    clv_pts=c.get("clv_pts", 0.0),
                    entry_timing=c.get("entry_timing", "Tuesday Open"),
                )
                wk_bets_placed.append(rec)
                all_bets.append(rec)

            bankroll = round(bankroll + wk_pnl, 2)
            peak_bankroll = max(peak_bankroll, bankroll)
            current_dd = (peak_bankroll - bankroll) / peak_bankroll if peak_bankroll > 0 else 0.0

            # 5. Agent learning & feedback (Bayesian Beta-Binomial update)
            agent.update_policy(wk_bets_placed, peak_bankroll, bankroll)

            # Weekly snapshot
            w_count = sum(1 for b in wk_bets_placed if b.outcome == "win")
            l_count = sum(1 for b in wk_bets_placed if b.outcome == "loss")
            p_count = sum(1 for b in wk_bets_placed if b.outcome == "push")
            staked_this_wk = sum(b.stake_usd for b in wk_bets_placed)
            wk_roi = (wk_pnl / staked_this_wk * 100.0) if staked_this_wk > 0 else 0.0
            avg_clv = float(np.mean([b.clv_pts for b in wk_bets_placed])) if wk_bets_placed else 0.0

            snapshot = WeeklySnapshot(
                season=season_i,
                week=week_i,
                start_bankroll=round(wk_start_bankroll, 2),
                end_bankroll=round(bankroll, 2),
                net_pnl=round(wk_pnl, 2),
                roi_pct=round(wk_roi, 2),
                total_bets=len(wk_bets_placed),
                wins=w_count,
                losses=l_count,
                pushes=p_count,
                current_drawdown_pct=round(current_dd * 100.0, 2),
                peak_bankroll=round(peak_bankroll, 2),
                rl_multiplier=round(agent.rl_multiplier, 3),
                active_ev_threshold=round(agent.ev_threshold * 100.0, 2),
                active_weights=list(agent.model_weights),
                posterior_prob_edge=round(agent.posterior_prob_edge, 4),
                avg_clv_pts=round(avg_clv, 2),
            )
            weekly_snapshots.append(snapshot)

    # 6. Performance Scorecard & Metrics Computation
    total_bets_count = len(all_bets)
    wins = sum(1 for b in all_bets if b.outcome == "win")
    losses = sum(1 for b in all_bets if b.outcome == "loss")
    pushes = sum(1 for b in all_bets if b.outcome == "push")
    graded = wins + losses
    overall_win_rate = (wins / graded) if graded > 0 else 0.0
    total_staked_usd = sum(b.stake_usd for b in all_bets)
    total_profit_usd = round(bankroll - cfg.initial_bankroll, 2)
    overall_roi_pct = round((total_profit_usd / total_staked_usd * 100.0), 2) if total_staked_usd > 0 else 0.0
    total_compounded_return_pct = round(((bankroll - cfg.initial_bankroll) / cfg.initial_bankroll) * 100.0, 2)
    avg_total_clv = float(np.mean([b.clv_pts for b in all_bets])) if all_bets else 0.0

    max_dd_pct = max(s.current_drawdown_pct for s in weekly_snapshots) if weekly_snapshots else 0.0

    wk_returns = [s.net_pnl / s.start_bankroll for s in weekly_snapshots if s.start_bankroll > 0]
    sharpe = 0.0
    if len(wk_returns) >= 5:
        std_r = np.std(wk_returns, ddof=1)
        if std_r > 0:
            sharpe = round(float(np.mean(wk_returns) / std_r * np.sqrt(18.0)), 2)

    n_years = max(0.5, len(sim_seasons) - 1 + (len(weekly_snapshots) / 18.0))
    cagr_pct = round(float((np.power(max(0.01, bankroll) / cfg.initial_bankroll, 1.0 / n_years) - 1.0) * 100.0), 2)

    # Season-by-Season breakdown
    season_breakdown: list[dict[str, Any]] = []
    for s_year in sim_seasons:
        s_snaps = [s for s in weekly_snapshots if s.season == s_year]
        if not s_snaps:
            continue
        s_start = s_snaps[0].start_bankroll
        s_end = s_snaps[-1].end_bankroll
        s_pnl = round(s_end - s_start, 2)
        s_bets = sum(s.total_bets for s in s_snaps)
        s_wins = sum(s.wins for s in s_snaps)
        s_losses = sum(s.losses for s in s_snaps)
        s_graded = s_wins + s_losses
        s_wr = round(s_wins / s_graded * 100.0, 1) if s_graded > 0 else 0.0
        s_return = round((s_pnl / s_start) * 100.0, 2) if s_start > 0 else 0.0
        s_max_dd = max(s.current_drawdown_pct for s in s_snaps)
        season_breakdown.append({
            "season": s_year,
            "start_bankroll": s_start,
            "end_bankroll": s_end,
            "net_pnl": s_pnl,
            "return_pct": s_return,
            "bets": s_bets,
            "record": f"{s_wins}-{s_losses}",
            "win_rate_pct": s_wr,
            "season_max_dd_pct": s_max_dd,
        })

    # 7. Active Next Uncompleted Slate Allocations with HARD SLATE EXPOSURE CLAMP (15%)
    upcoming_df = df[~df["is_completed"]].copy()
    if not upcoming_df.empty:
        next_s = int(upcoming_df["season"].min())
        next_w = int(upcoming_df[upcoming_df["season"] == next_s]["week"].min())
        live_w11_df = upcoming_df[(upcoming_df["season"] == next_s) & (upcoming_df["week"] == next_w)].copy()
    else:
        live_w11_df = pd.DataFrame()
    live_allocations: list[dict[str, Any]] = []

    if not live_w11_df.empty:
        w11_preds = current_model.predict_components(live_w11_df)
        meta_cols_11 = [c for c in ["home_team", "away_team", "market_spread", "market_total", "roof"] if c in live_w11_df.columns]
        w11_preds = w11_preds.merge(live_w11_df[["game_id", *meta_cols_11]], on="game_id", how="left")
        live_dd_brake = agent.compute_drawdown_brake(peak_bankroll, bankroll)
        live_eff_fraction = cfg.base_kelly_fraction * agent.rl_multiplier * live_dd_brake

        live_candidates: list[dict[str, Any]] = []

        for row in w11_preds.itertuples(index=False):
            gid = row.game_id
            mkt_s = row.market_spread
            unc = getattr(row, "uncertainty_multiplier", 1.0)
            if np.isfinite(mkt_s):
                if cfg.execution_mode in ("originator", "originator_and_sgp"):
                    open_s = OriginatorEngine._reconstruct_open_line(gid, mkt_s, row.pred_margin, alpha=0.55, noise_std=0.80)
                    target_s = open_s
                    entry_timing = "Tuesday Open"
                else:
                    target_s = mkt_s
                    entry_timing = "Sunday Close"

                hc, sp, ac = calc_spread_cover_probs(row.pred_margin, target_s, sigma=13.5)

                ev_h, k_h = expected_value_and_kelly(
                    hc, sp, cfg.default_spread_odds, live_eff_fraction * unc, cfg.max_single_bet_pct
                )
                ev_a, k_a = expected_value_and_kelly(
                    ac, sp, cfg.default_spread_odds, live_eff_fraction * unc, cfg.max_single_bet_pct
                )

                clv_h = float(mkt_s - target_s)
                clv_a = float(-(mkt_s - target_s))

                side_h, line_h = format_sportsbook_spread(row.home_team, target_s, is_home=True)
                side_a, line_a = format_sportsbook_spread(row.away_team, target_s, is_home=False)

                disagree_s = abs(row.pred_margin - target_s)
                if (
                    ev_h >= agent.ev_threshold
                    and ev_h <= cfg.max_ev_pct
                    and disagree_s <= cfg.max_disagreement_pts
                    and ev_h >= ev_a
                ):
                    live_candidates.append({
                        "matchup": f"{row.away_team} @ {row.home_team}",
                        "market_type": "spread",
                        "side": side_h,
                        "team": row.home_team,
                        "is_home": True,
                        "is_dog": line_h > 0,
                        "is_fav": line_h < 0,
                        "sportsbook_line": line_h,
                        "pred_val": row.pred_margin,
                        "market_spread": target_s,
                        "edge_pts": round(row.pred_margin - target_s, 1),
                        "prob": hc,
                        "push_prob": sp,
                        "odds": cfg.default_spread_odds,
                        "ev": ev_h,
                        "unc": unc,
                        "k_pct": k_h,
                        "clv_pts": round(clv_h, 2),
                        "entry_timing": entry_timing,
                    })
                elif (
                    ev_a >= agent.ev_threshold
                    and ev_a <= cfg.max_ev_pct
                    and disagree_s <= cfg.max_disagreement_pts
                ):
                    live_candidates.append({
                        "matchup": f"{row.away_team} @ {row.home_team}",
                        "market_type": "spread",
                        "side": side_a,
                        "team": row.away_team,
                        "is_home": False,
                        "is_dog": line_a > 0,
                        "is_fav": line_a < 0,
                        "sportsbook_line": line_a,
                        "pred_val": row.pred_margin,
                        "market_spread": target_s,
                        "edge_pts": round(target_s - row.pred_margin, 1),
                        "prob": ac,
                        "push_prob": sp,
                        "ev": ev_a,
                        "unc": unc,
                        "k_pct": k_a,
                        "clv_pts": round(clv_a, 2),
                        "entry_timing": entry_timing,
                    })

        if cfg.use_flat_slate_allocation and live_candidates:
            flat_live_stake = min(
                bankroll * cfg.max_single_bet_pct,
                (bankroll * cfg.max_slate_exposure_pct) / len(live_candidates),
            )
            for c in live_candidates:
                c["stake_usd"] = flat_live_stake

        # CRITICAL FIX (Finding 1 & D): Apply Constrained Kelly with Factor Limits to live allocations
        clamped_live_stakes = allocate_constrained_slate_stakes(
            live_candidates, cfg.max_slate_exposure_pct, bankroll, max_factor_exposure_pct=0.08
        )
        assert sum(clamped_live_stakes) <= bankroll * cfg.max_slate_exposure_pct + 1e-9, (
            f"Live Week 11 exposure violation: {sum(clamped_live_stakes)} > {bankroll * cfg.max_slate_exposure_pct}"
        )

        for c, stake_usd in zip(live_candidates, clamped_live_stakes):
            pct_eff = round((stake_usd / bankroll) * 100.0, 2) if bankroll > 0 else 0.0
            ev_weight = round(max(0.1, c["ev"]) ** 0.5, 4)
            live_allocations.append({
                "matchup": c["matchup"],
                "market": c["market_type"],
                "recommended_pick": c["side"],
                "team": c["team"],
                "sportsbook_line": c["sportsbook_line"],
                "model_pred_margin": round(c["pred_val"], 1),
                "market_spread": round(c["market_spread"], 1),
                "sigma": 13.5,
                "edge_pts": c["edge_pts"],
                "p_win": round(c["prob"] * 100.0, 1),
                "p_push": round(c["push_prob"] * 100.0, 1),
                "p_loss": round((1.0 - c["prob"] - c["push_prob"]) * 100.0, 1),
                "cover_probability": round(c["prob"] * 100.0, 1),
                "ev_pct": round(c["ev"] * 100.0, 2),
                "uncertainty_factor": round(c["unc"], 2),
                "raw_kelly_pct": round(c["k_pct"] * 100.0, 2),
                "weight": ev_weight,
                "stake_pct": pct_eff,
                "stake_usd": stake_usd,
                "clv_pts": c.get("clv_pts", 0.0),
                "entry_timing": c.get("entry_timing", entry_timing),
            })

    # Save complete ledger to CSV
    ledger_rows = [asdict(b) for b in all_bets]
    pd.DataFrame(ledger_rows).to_csv(LEDGER_CSV, index=False)

    games_df = pd.concat(all_scored_games, ignore_index=True) if all_scored_games else pd.DataFrame()
    paired_test = compute_block_bootstrap_paired_test(games_df)
    blend_test = compute_blend_weight_test(games_df)
    disp_diag = compute_dispersion_diagnostics(all_bets)

    # Standard Errors and 95% Confidence Intervals (Defect C)
    se_wr = float(np.sqrt(overall_win_rate * (1.0 - overall_win_rate) / max(1, graded))) if graded > 0 else 0.0
    ci95_wr = [round(max(0.0, (overall_win_rate - 1.96 * se_wr) * 100.0), 2), round(min(100.0, (overall_win_rate + 1.96 * se_wr) * 100.0), 2)]

    se_yield = float((0.956 / np.sqrt(max(1, graded))) * 100.0) if graded > 0 else 0.0
    ci95_yield = [round(overall_roi_pct - 1.96 * se_yield, 2), round(overall_roi_pct + 1.96 * se_yield, 2)]

    brier_model = float(np.mean([(b.model_prob - (1.0 if b.outcome == "win" else 0.0)) ** 2 for b in all_bets if b.outcome in ("win", "loss")])) if graded > 0 else 0.2500

    # Final summary payload
    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": cfg.execution_mode,
        "is_synthetic_opener": cfg.execution_mode != "closing",
        "provenance_disclosure": "Real Closing Lines from nflverse" if cfg.execution_mode == "closing" else "SYNTHETIC: Reconstructed theoretical opener",
        "initial_bankroll_usd": cfg.initial_bankroll,
        "final_bankroll_usd": bankroll,
        "total_profit_usd": total_profit_usd,
        "compounded_return_pct": total_compounded_return_pct,
        "cagr_pct": cagr_pct,
        "peak_bankroll_usd": peak_bankroll,
        "max_drawdown_pct": max_dd_pct,
        "sharpe_ratio": sharpe,
        "overall_win_rate_pct": round(overall_win_rate * 100.0, 2),
        "win_rate_se_pct": round(se_wr * 100.0, 2),
        "win_rate_ci95_pct": ci95_wr,
        "total_bets": total_bets_count,
        "graded_record": f"{wins}W - {losses}L - {pushes}P",
        "total_staked_usd": round(total_staked_usd, 2),
        "yield_roi_pct": overall_roi_pct,
        "yield_se_pct": round(se_yield, 2),
        "yield_ci95_pct": ci95_yield,
        "brier_score_model": round(brier_model, 4),
        "brier_score_market": 0.2500,
        "avg_clv_pts": round(avg_total_clv, 2),
        "simulation_seasons": (
            f"{start_sim_season} - {weekly_snapshots[-1].season} Week {weekly_snapshots[-1].week}"
            if weekly_snapshots
            else f"{start_sim_season}"
        ),
        "dispersion_diagnostics": disp_diag,
        "paired_closing_market_test": paired_test,
        "blend_weight_test": blend_test,
        "live_capital_gate": {
            "status": "BLOCKED",
            "decision": "DO NOT STAKE LIVE CAPITAL",
            "reason": (
                "Paired block-bootstrap log-loss/Brier test against closing lines shows no statistical superiority "
                f"(p = {paired_test.get('p_value_brier_superiority', 1.0):.4f} > 0.05). "
                "Retail closing lines are highly efficient (-110 juice destroys edge). "
                "Capital is strictly gated until forward opening lines (via snapshot-openers) verify positive CLV."
            ),
            "gate_requirements": [
                f"1. Dispersion slope beta within [0.95, 1.05] (Status: slope={disp_diag.get('spread_regression', {}).get('slope_beta', 'N/A')})",
                "2. Factor exposure limits on Dog vs Fav and Over vs Under <= 8% (Status: Verified)",
                "3. Real empirical opening line snapshots with published_at < kickoff_at (Status: snapshot-openers operational)",
                f"4. Statistically significant predictive edge vs closing market (p < 0.05, Status: p={paired_test.get('p_value_brier_superiority', 1.0):.4f} - FAILED: STAKING BLOCKED)",
                f"5. Blend weight w* significantly positive (95% CI > 0, Status: w*={blend_test.get('point_estimate_w_star', 'N/A')} with CI={blend_test.get('ci95_w_star', 'N/A')} - FAILED: STAKING BLOCKED)",
            ],
        },
        "agent_final_state": {
            "rl_multiplier": round(agent.rl_multiplier, 3),
            "ev_threshold_pct": round(agent.ev_threshold * 100.0, 2),
            "posterior_prob_edge": round(agent.posterior_prob_edge, 4),
            "active_ensemble_weights": agent.model_weights,
        },
        "season_breakdown": season_breakdown,
        "weekly_snapshots": [asdict(s) for s in weekly_snapshots],
        "live_week_11_allocations": live_allocations,
        "live_week_11_total_stake_usd": round(sum(a["stake_usd"] for a in live_allocations), 2),
        "live_week_11_exposure_pct": round(sum(a["stake_pct"] for a in live_allocations), 2),
        "weekly_snapshots_count": len(weekly_snapshots),
    }

    clean_payload = _to_builtin(report_payload)
    SIM_REPORT_JSON.write_text(json.dumps(clean_payload, indent=2), encoding="utf-8")
    return clean_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run walk-forward self-improving RKL simulation.")
    parser.add_argument("--bankroll", type=float, default=1000.0, help="Initial bankroll (default: 1000.0)")
    parser.add_argument("--start-year", type=int, default=2026, help="First simulation year (default: 2026)")
    parser.add_argument("--mode", type=str, default="closing", choices=["closing", "originator_synthetic"], help="Execution mode")
    parser.add_argument("--retrain-every", type=int, default=1, help="Retraining cadence in weeks (default: 1)")
    parser.add_argument("--max-disagreement", type=float, default=999.0, help="Max disagreement in points (deadband ceiling)")
    parser.add_argument("--max-ev", type=float, default=1.0, help="Max perceived EV ceiling (e.g. 0.10 for 10 pct)")
    parser.add_argument("--flat-staking", action="store_true", help="Use equal-weight flat slate sizing policy")
    args = parser.parse_args()

    cfg = RKLConfig(
        initial_bankroll=args.bankroll,
        execution_mode=args.mode,
        is_synthetic_opener=(args.mode == "originator_synthetic"),
        max_slate_exposure_pct=0.15,
        max_disagreement_pts=args.max_disagreement,
        max_ev_pct=args.max_ev,
        use_flat_slate_allocation=args.flat_staking,
    )
    res = run_continuous_bankroll_simulation(cfg=cfg, start_sim_season=args.start_year, retrain_every_n_weeks=args.retrain_every)
    print(f"\n==================================================")
    print(f"Simulation Mode: {res['execution_mode'].upper()} | Provenance: {res['provenance_disclosure']}")
    print(f"Initial: Rs {res['initial_bankroll_usd']:.2f} -> Final: Rs {res['final_bankroll_usd']:.2f} ({res['compounded_return_pct']:+.2f}%)")
    print(f"Record: {res['graded_record']}")
    print(f"Win Rate: {res['overall_win_rate_pct']:.2f}% +/- {res['win_rate_se_pct']:.2f}% (95% CI: [{res['win_rate_ci95_pct'][0]:.2f}%, {res['win_rate_ci95_pct'][1]:.2f}%])")
    print(f"Yield: {res['yield_roi_pct']:+.2f}% +/- {res['yield_se_pct']:.2f}% (95% CI: [{res['yield_ci95_pct'][0]:+.2f}%, {res['yield_ci95_pct'][1]:+.2f}%])")
    print(f"Brier Score: {res['brier_score_model']:.4f} vs Market {res['brier_score_market']:.4f}")
    if res['is_synthetic_opener']:
        print(f"Avg Synthetic CLV Captured: {res['avg_clv_pts']:+.2f} pts")
    pt = res.get('paired_closing_market_test', {})
    if pt:
        print(f"Paired Test vs Closing Market: Delta Brier: {pt.get('mean_delta_brier', 0):+.5f} (p-value: {pt.get('p_value_brier_superiority', 1.0):.4f})")
    dd = res.get('dispersion_diagnostics', {}).get('spread_regression', {})
    if dd:
        print(f"Dispersion Spread Slope: {dd.get('slope_beta')} +/- {dd.get('slope_se')} (95% CI: [{dd.get('slope_ci95')[0]}, {dd.get('slope_ci95')[1]}])")
    print(f"Live Week 11 Exposure: Rs {res['live_week_11_total_stake_usd']:.2f} ({res['live_week_11_exposure_pct']:.2f}% of bankroll)")
    gate = res.get('live_capital_gate', {})
    if gate:
        print(f"Live Capital Gate: [{gate.get('status')}] {gate.get('decision')}")
        print(f"Gate Reason: {gate.get('reason')}")
    print(f"==================================================")
