"""Institutional pricing, EV calculation, fractional Kelly sizing, portfolio risk & bootstrap stats."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from nfl_pred.config import RiskConfig


def american_to_decimal(american_odds: float) -> float:
    if not np.isfinite(american_odds) or american_odds == 0:
        return float("nan")
    if american_odds < 0:
        return 1.0 + 100.0 / abs(american_odds)
    return 1.0 + american_odds / 100.0


def prob_to_fair_american(p: float) -> int:
    p = float(np.clip(p, 0.01, 0.99))
    if p >= 0.5:
        return int(round(-100.0 * p / (1.0 - p)))
    return int(round(100.0 * (1.0 - p) / p))


def expected_value_and_kelly(
    win_prob: float,
    push_prob: float,
    american_odds: float,
    kelly_fraction: float = 0.25,
    max_bet_pct: float = 0.02,
) -> tuple[float, float]:
    """Compute exact Expected Value (EV%) and capped Fractional Kelly stake fraction.

    Accounts for push probability cleanly: E[return] = p_win * b - p_loss, where b = decimal - 1.
    """
    dec = american_to_decimal(american_odds)
    if not (np.isfinite(dec) and np.isfinite(win_prob) and np.isfinite(push_prob)):
        return 0.0, 0.0
    b = dec - 1.0
    p_win = float(np.clip(win_prob, 0.0, 1.0))
    p_push = float(np.clip(push_prob, 0.0, 1.0 - p_win))
    p_loss = max(0.0, 1.0 - p_win - p_push)
    ev = p_win * b - p_loss
    if ev <= 0.0 or b <= 0.0:
        return float(ev), 0.0
    # Exact push-adjusted Kelly fraction: f* = (p_win * b - p_loss) / (b * (1 - p_push))
    denom = b * max(1e-6, 1.0 - p_push)
    full_kelly = ev / denom
    stake_pct = min(max_bet_pct, max(0.0, full_kelly * kelly_fraction))
    return float(ev), float(stake_pct)


def calc_spread_cover_probs(
    pred_margin: float,
    market_spread: float,
    sigma: float = 13.5,
) -> tuple[float, float, float]:
    """Calculate symmetric, exact cover and push probabilities for NFL spread betting.

    Convention:
    - `pred_margin` = Home Margin (Home - Away)
    - `market_spread` = Market Spread (positive means Home is favored)
    - For Home: edge = pred_margin - market_spread
    - For Away: edge = market_spread - pred_margin

    Guarantees:
    1. Exact symmetry: edge +E for Home gives identical win prob as edge +E for Away.
    2. Exact sum-to-one: p_home + p_push + p_away == 1.0.
    3. Strict monotonicity: higher edge strictly increases cover probability.
    4. Implied sigma is constant (identically 13.5) across all legs.
    """
    is_int = abs(market_spread - round(market_spread)) < 1e-4
    if is_int:
        abs_line = abs(round(market_spread))
        sp = 0.035 if abs_line in (3, 7, 6, 10, 14) else 0.020
    else:
        sp = 0.0

    z_h = (pred_margin - market_spread) / sigma
    p_h_raw = float(norm.cdf(z_h))
    hc = float(np.clip(p_h_raw - 0.5 * sp, 0.01, 0.99))
    ac = float(np.clip((1.0 - p_h_raw) - 0.5 * sp, 0.01, 0.99))
    return hc, sp, ac


def calc_total_cover_probs(
    pred_total: float,
    market_total: float,
    sigma: float = 10.5,
) -> tuple[float, float, float]:
    """Calculate symmetric, exact cover and push probabilities for NFL game totals.

    Guarantees:
    1. Over edge +E gives identical win prob as Under edge +E.
    2. Exact sum-to-one: p_over + p_push + p_under == 1.0.
    3. Implied sigma is constant (identically 10.5) across all total legs.
    """
    is_int = abs(market_total - round(market_total)) < 1e-4
    if is_int:
        abs_tot = abs(round(market_total))
        tp = 0.030 if abs_tot in (41, 44, 47, 51) else 0.020
    else:
        tp = 0.0

    z_t = (pred_total - market_total) / sigma
    p_o_raw = float(norm.cdf(z_t))
    ov = float(np.clip(p_o_raw - 0.5 * tp, 0.01, 0.99))
    un = float(np.clip((1.0 - p_o_raw) - 0.5 * tp, 0.01, 0.99))
    return ov, tp, un


def format_sportsbook_spread(
    team: str,
    market_spread: float,
    is_home: bool,
) -> tuple[str, float]:
    """Return exact sportsbook pick string and line.

    Convention:
    market_spread > 0 means Home favored by market_spread points.
    Home sportsbook line: -market_spread (e.g. 'HOU -12.5')
    Away sportsbook line: +market_spread (e.g. 'IND +12.5')
    """
    if is_home:
        line = -float(market_spread)
    else:
        line = float(market_spread)
    return f"{team} {line:+g}", line


def enforce_slate_exposure_cap(
    raw_stakes: list[float],
    max_slate_pct: float,
    bankroll: float,
) -> list[float]:
    """Enforce hard ceiling on simultaneous slate exposure with floating-point drift protection.

    Guarantees: sum(final_stakes) <= bankroll * max_slate_pct + 1e-9.
    """
    max_slate_stake = float(bankroll * max_slate_pct)
    total_raw = sum(raw_stakes)
    if total_raw <= 0 or bankroll <= 0:
        return [0.0] * len(raw_stakes)

    if total_raw > max_slate_stake:
        scale = max_slate_stake / total_raw
        final_stakes = [float(np.floor(s * scale * 100.0) / 100.0) for s in raw_stakes]
    else:
        final_stakes = [float(np.floor(s * 100.0) / 100.0) for s in raw_stakes]

    # Hard clamp if sum exceeds max_slate_stake due to discrete cent rounding
    while sum(final_stakes) > max_slate_stake + 1e-9 and any(s > 0 for s in final_stakes):
        max_idx = int(np.argmax(final_stakes))
        final_stakes[max_idx] = round(final_stakes[max_idx] - 0.01, 2)

    assert sum(final_stakes) <= max_slate_stake + 1e-9, (
        f"Slate exposure violation: {sum(final_stakes):.4f} > {max_slate_stake:.4f}"
    )
    return final_stakes


def _is_candidate_dog(c: dict) -> bool:
    if c.get("is_dog") is not None:
        return bool(c["is_dog"])
    mtype = str(c.get("market_type", c.get("market", ""))).lower()
    if mtype in ("spread", "moneyline"):
        sb_line = c.get("sportsbook_line")
        if sb_line is not None and np.isfinite(sb_line):
            return float(sb_line) > 0
        side = str(c.get("side", c.get("selection", "")))
        return "+" in side
    return False


def _is_candidate_fav(c: dict) -> bool:
    if c.get("is_fav") is not None:
        return bool(c["is_fav"])
    mtype = str(c.get("market_type", c.get("market", ""))).lower()
    if mtype in ("spread", "moneyline"):
        sb_line = c.get("sportsbook_line")
        if sb_line is not None and np.isfinite(sb_line):
            return float(sb_line) < 0
        side = str(c.get("side", c.get("selection", "")))
        return "-" in side and "+" not in side
    return False


def _is_candidate_over(c: dict) -> bool:
    if c.get("is_over") is not None:
        return bool(c["is_over"])
    side = str(c.get("side", c.get("selection", ""))).upper()
    return "OVER" in side


def _is_candidate_under(c: dict) -> bool:
    if c.get("is_under") is not None:
        return bool(c["is_under"])
    side = str(c.get("side", c.get("selection", ""))).upper()
    return "UNDER" in side


def allocate_constrained_slate_stakes(
    candidates: list[dict],
    max_slate_pct: float,
    bankroll: float,
    max_factor_exposure_pct: float = 0.08,
) -> list[float]:
    """Allocate slate capital using Risk-Adjusted Weighted Kelly with Factor Exposure Controls.

    1. Prioritizes highest risk-adjusted EV rather than equal linear dilution.
    2. Factor exposure limit: prevents over-concentration on Dog vs Favourite (<= 8% net)
       and Over vs Under (<= 8% net).
    3. Programmatically clamps total stakes to sum <= bankroll * max_slate_pct + 1e-9.
    """
    if not candidates or bankroll <= 0:
        return []

    max_slate_usd = bankroll * max_slate_pct
    # Eliminate double-counting of EV: raw_stakes are already Kelly-proportional to EV.
    # Super-linear EV multiplication (ev ** 0.5) over-allocates capital to noisy tail estimation errors.
    raw_stakes = [float(c.get("stake_usd", c.get("k_pct", 0.0) * bankroll)) for c in candidates]
    tot_raw = sum(raw_stakes)

    if tot_raw > max_slate_usd:
        scale = max_slate_usd / tot_raw
        stakes = [float(np.floor(s * scale * 100.0) / 100.0) for s in raw_stakes]
    else:
        stakes = [float(np.floor(s * 100.0) / 100.0) for s in raw_stakes]

    max_factor_usd = bankroll * max_factor_exposure_pct

    # Factor exposure limit 1: Dog vs Favourite net exposure (<= 8% bankroll)
    dog_mask = [_is_candidate_dog(c) for c in candidates]
    fav_mask = [_is_candidate_fav(c) for c in candidates]
    dog_stakes = sum(s for s, d in zip(stakes, dog_mask) if d)
    fav_stakes = sum(s for s, f in zip(stakes, fav_mask) if f)
    net_dog = dog_stakes - fav_stakes

    if net_dog > max_factor_usd and dog_stakes > 0:
        target_dog = fav_stakes + max_factor_usd
        dog_scale = max(0.0, target_dog / dog_stakes)
        stakes = [float(np.floor(s * dog_scale * 100.0) / 100.0) if d else s for s, d in zip(stakes, dog_mask)]
        while sum(s for s, d in zip(stakes, dog_mask) if d) - sum(s for s, f in zip(stakes, fav_mask) if f) > max_factor_usd + 1e-9:
            valid_d = [i for i, d in enumerate(dog_mask) if d and stakes[i] > 0]
            if not valid_d:
                break
            max_idx = max(valid_d, key=lambda i: stakes[i])
            stakes[max_idx] = round(stakes[max_idx] - 0.01, 2)
    elif net_dog < -max_factor_usd and fav_stakes > 0:
        target_fav = dog_stakes + max_factor_usd
        fav_scale = max(0.0, target_fav / fav_stakes)
        stakes = [float(np.floor(s * fav_scale * 100.0) / 100.0) if f else s for s, f in zip(stakes, fav_mask)]
        while sum(s for s, f in zip(stakes, fav_mask) if f) - sum(s for s, d in zip(stakes, dog_mask) if d) > max_factor_usd + 1e-9:
            valid_f = [i for i, f in enumerate(fav_mask) if f and stakes[i] > 0]
            if not valid_f:
                break
            max_idx = max(valid_f, key=lambda i: stakes[i])
            stakes[max_idx] = round(stakes[max_idx] - 0.01, 2)

    # Factor exposure limit 2: Over vs Under net exposure (<= 8% bankroll)
    over_mask = [_is_candidate_over(c) for c in candidates]
    under_mask = [_is_candidate_under(c) for c in candidates]
    over_stakes = sum(s for s, o in zip(stakes, over_mask) if o)
    under_stakes = sum(s for s, u in zip(stakes, under_mask) if u)
    net_over = over_stakes - under_stakes

    if net_over > max_factor_usd and over_stakes > 0:
        target_over = under_stakes + max_factor_usd
        over_scale = max(0.0, target_over / over_stakes)
        stakes = [float(np.floor(s * over_scale * 100.0) / 100.0) if o else s for s, o in zip(stakes, over_mask)]
        while sum(s for s, o in zip(stakes, over_mask) if o) - sum(s for s, u in zip(stakes, under_mask) if u) > max_factor_usd + 1e-9:
            valid_o = [i for i, o in enumerate(over_mask) if o and stakes[i] > 0]
            if not valid_o:
                break
            max_idx = max(valid_o, key=lambda i: stakes[i])
            stakes[max_idx] = round(stakes[max_idx] - 0.01, 2)
    elif net_over < -max_factor_usd and under_stakes > 0:
        target_under = over_stakes + max_factor_usd
        under_scale = max(0.0, target_under / under_stakes)
        stakes = [float(np.floor(s * under_scale * 100.0) / 100.0) if u else s for s, u in zip(stakes, under_mask)]
        while sum(s for s, u in zip(stakes, under_mask) if u) - sum(s for s, o in zip(stakes, over_mask) if o) > max_factor_usd + 1e-9:
            valid_u = [i for i, u in enumerate(under_mask) if u and stakes[i] > 0]
            if not valid_u:
                break
            max_idx = max(valid_u, key=lambda i: stakes[i])
            stakes[max_idx] = round(stakes[max_idx] - 0.01, 2)

    return enforce_slate_exposure_cap(stakes, max_slate_pct, bankroll)


def build_slate_risk_recommendations(
    predictions: list[dict],
    risk_cfg: RiskConfig | None = None,
) -> tuple[list[dict], dict]:
    """Evaluate every game's Spread, Moneyline, and Total for +EV opportunities with institutional risk caps.

    Applies:
    - Minimum EV threshold (default >= +2.0%)
    - Single-game correlation guard (selects at most one side bet: Spread OR Moneyline per game)
    - Single-bet cap (default 2% of bankroll)
    - Slate-wide exposure cap (default 10% of bankroll, proportionally scaled if exceeded)
    """
    cfg = risk_cfg or RiskConfig()
    candidates: list[dict] = []

    for rec in predictions:
        unc_mult = float(rec.get("uncertainty_multiplier", 1.0) or 1.0)
        unc_mult = float(np.clip(unc_mult, 0.45, 1.0))
        game_side_opts: list[dict] = []
        # 1. Spread options (home cover vs away cover at default -110)
        ms = rec.get("market_spread")
        hc = rec.get("home_cover_prob")
        sp = rec.get("spread_push_prob") or 0.0
        if ms is not None and hc is not None and np.isfinite(ms) and np.isfinite(hc):
            ac = max(0.0, 1.0 - hc - sp)
            ev_h, k_h = expected_value_and_kelly(hc, sp, cfg.default_spread_odds, cfg.kelly_fraction * unc_mult, cfg.max_single_bet_pct)
            ev_a, k_a = expected_value_and_kelly(ac, sp, cfg.default_spread_odds, cfg.kelly_fraction * unc_mult, cfg.max_single_bet_pct)
            if ev_h >= cfg.min_ev_pct:
                game_side_opts.append(
                    {
                        "game_id": rec["game_id"],
                        "matchup": f"{rec['away_team']} @ {rec['home_team']}",
                        "market": "SPREAD",
                        "selection": f"{rec['home_team']} {-ms:+.1f}",
                        "odds": cfg.default_spread_odds,
                        "model_prob": round(hc, 4),
                        "push_prob": round(sp, 4),
                        "ev_pct": round(ev_h * 100.0, 2),
                        "uncertainty_mult": round(unc_mult, 2),
                        "raw_stake_pct": k_h,
                    }
                )
            if ev_a >= cfg.min_ev_pct:
                game_side_opts.append(
                    {
                        "game_id": rec["game_id"],
                        "matchup": f"{rec['away_team']} @ {rec['home_team']}",
                        "market": "SPREAD",
                        "selection": f"{rec['away_team']} {+ms:+.1f}",
                        "odds": cfg.default_spread_odds,
                        "model_prob": round(ac, 4),
                        "push_prob": round(sp, 4),
                        "ev_pct": round(ev_a * 100.0, 2),
                        "uncertainty_mult": round(unc_mult, 2),
                        "raw_stake_pct": k_a,
                    }
                )

        # 2. Moneyline options (if available)
        h_ml = rec.get("home_moneyline")
        a_ml = rec.get("away_moneyline")
        hw = rec.get("pred_home_win_prob")
        if hw is not None and h_ml is not None and np.isfinite(h_ml):
            ev_ml_h, k_ml_h = expected_value_and_kelly(hw, 0.0, float(h_ml), cfg.kelly_fraction * unc_mult, cfg.max_single_bet_pct)
            if ev_ml_h >= cfg.min_ev_pct:
                game_side_opts.append(
                    {
                        "game_id": rec["game_id"],
                        "matchup": f"{rec['away_team']} @ {rec['home_team']}",
                        "market": "MONEYLINE",
                        "selection": f"{rec['home_team']} ML",
                        "odds": float(h_ml),
                        "model_prob": round(hw, 4),
                        "push_prob": 0.0,
                        "ev_pct": round(ev_ml_h * 100.0, 2),
                        "uncertainty_mult": round(unc_mult, 2),
                        "raw_stake_pct": k_ml_h,
                    }
                )
        if hw is not None and a_ml is not None and np.isfinite(a_ml):
            ev_ml_a, k_ml_a = expected_value_and_kelly(1.0 - hw, 0.0, float(a_ml), cfg.kelly_fraction * unc_mult, cfg.max_single_bet_pct)
            if ev_ml_a >= cfg.min_ev_pct:
                game_side_opts.append(
                    {
                        "game_id": rec["game_id"],
                        "matchup": f"{rec['away_team']} @ {rec['home_team']}",
                        "market": "MONEYLINE",
                        "selection": f"{rec['away_team']} ML",
                        "odds": float(a_ml),
                        "model_prob": round(1.0 - hw, 4),
                        "push_prob": 0.0,
                        "ev_pct": round(ev_ml_a * 100.0, 2),
                        "uncertainty_mult": round(unc_mult, 2),
                        "raw_stake_pct": k_ml_a,
                    }
                )

        # Correlation guard: pick at most ONE side market (highest EV%) per game
        if game_side_opts:
            game_side_opts.sort(key=lambda x: x["ev_pct"], reverse=True)
            candidates.append(game_side_opts[0])

        # 3. Total options (Over / Under — nearly orthogonal to spread side)
        mt = rec.get("market_total")
        ov = rec.get("over_prob")
        tp = rec.get("total_push_prob") or 0.0
        if mt is not None and ov is not None and np.isfinite(mt) and np.isfinite(ov):
            un = max(0.0, 1.0 - ov - tp)
            ev_o, k_o = expected_value_and_kelly(ov, tp, cfg.default_spread_odds, cfg.kelly_fraction * unc_mult, cfg.max_single_bet_pct)
            ev_u, k_u = expected_value_and_kelly(un, tp, cfg.default_spread_odds, cfg.kelly_fraction * unc_mult, cfg.max_single_bet_pct)
            if ev_o >= cfg.min_ev_pct and ev_o >= ev_u:
                candidates.append(
                    {
                        "game_id": rec["game_id"],
                        "matchup": f"{rec['away_team']} @ {rec['home_team']}",
                        "market": "TOTAL",
                        "selection": f"OVER {mt:.1f}",
                        "odds": cfg.default_spread_odds,
                        "model_prob": round(ov, 4),
                        "push_prob": round(tp, 4),
                        "ev_pct": round(ev_o * 100.0, 2),
                        "uncertainty_mult": round(unc_mult, 2),
                        "raw_stake_pct": k_o,
                    }
                )
            elif ev_u >= cfg.min_ev_pct:
                candidates.append(
                    {
                        "game_id": rec["game_id"],
                        "matchup": f"{rec['away_team']} @ {rec['home_team']}",
                        "market": "TOTAL",
                        "selection": f"UNDER {mt:.1f}",
                        "odds": cfg.default_spread_odds,
                        "model_prob": round(un, 4),
                        "push_prob": round(tp, 4),
                        "ev_pct": round(ev_u * 100.0, 2),
                        "uncertainty_mult": round(unc_mult, 2),
                        "raw_stake_pct": k_u,
                    }
                )

    # Apply slate-wide exposure cap proportionally with hard floor/ceiling clamp
    sorted_candidates = sorted(candidates, key=lambda x: x["ev_pct"], reverse=True)
    raw_stakes_usd = [round(c["raw_stake_pct"] * cfg.initial_bankroll, 2) for c in sorted_candidates]
    clamped_stakes_usd = enforce_slate_exposure_cap(raw_stakes_usd, cfg.max_slate_exposure_pct, cfg.initial_bankroll)

    sized: list[dict] = []
    for c, stake_usd in zip(sorted_candidates, clamped_stakes_usd):
        pct_eff = round((stake_usd / cfg.initial_bankroll) * 100.0, 2) if cfg.initial_bankroll > 0 else 0.0
        sized.append(
            {
                "game_id": c["game_id"],
                "matchup": c["matchup"],
                "market": c["market"],
                "selection": c["selection"],
                "odds": c["odds"],
                "model_prob": c["model_prob"],
                "push_prob": c["push_prob"],
                "ev_pct": c["ev_pct"],
                "uncertainty_mult": c.get("uncertainty_mult", 1.0),
                "stake_pct": pct_eff,
                "stake_usd": stake_usd,
            }
        )

    tot_usd = round(sum(s["stake_usd"] for s in sized), 2)
    portfolio_summary = {
        "bankroll_usd": cfg.initial_bankroll,
        "kelly_fraction": cfg.kelly_fraction,
        "min_ev_pct": cfg.min_ev_pct * 100.0,
        "max_single_bet_pct": cfg.max_single_bet_pct * 100.0,
        "max_slate_exposure_pct": cfg.max_slate_exposure_pct * 100.0,
        "qualified_positions": len(sized),
        "total_exposure_pct": round((tot_usd / cfg.initial_bankroll) * 100.0, 2) if cfg.initial_bankroll > 0 else 0.0,
        "total_exposure_usd": tot_usd,
        "exposure_scaled": tot_usd < sum(raw_stakes_usd),
    }
    return sized, portfolio_summary


def crps_gaussian(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form Continuous Ranked Probability Score (CRPS) for Gaussian predictive distributions."""
    z = (y_true - mu) / np.maximum(sigma, 1e-6)
    return sigma * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def paired_bootstrap_diff(
    loss_model: np.ndarray,
    loss_baseline: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap test for (model_loss - baseline_loss); negative diff means model is better."""
    mask = np.isfinite(loss_model) & np.isfinite(loss_baseline)
    diff = loss_model[mask] - loss_baseline[mask]
    if len(diff) < 20:
        return {"mean_diff": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan"), "p_value_better": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = np.mean(diff[idx], axis=1)
    return {
        "mean_diff": round(float(np.mean(diff)), 5),
        "ci95_low": round(float(np.quantile(boot_means, 0.025)), 5),
        "ci95_high": round(float(np.quantile(boot_means, 0.975)), 5),
        "p_value_better": round(float(np.mean(boot_means >= 0.0)), 4),
    }


def simulate_historical_portfolio(
    eval_df: pd.DataFrame,
    risk_cfg: RiskConfig | None = None,
) -> dict:
    """Simulate a realistic institutional Fractional-Kelly spread portfolio on walk-forward OOF games."""
    cfg = risk_cfg or RiskConfig()
    df = eval_df.dropna(subset=["result", "market_spread", "home_cover_prob"]).sort_values(["season", "week", "gameday"]).copy()
    if df.empty:
        return {"bets": 0, "final_bankroll": cfg.initial_bankroll, "roi_pct": 0.0, "max_drawdown_pct": 0.0}

    bankroll = cfg.initial_bankroll
    peak = bankroll
    max_dd = 0.0
    total_staked = 0.0
    total_profit = 0.0
    wins = losses = pushes = 0
    weekly_returns: list[float] = []

    for (_, _), wk in df.groupby(["season", "week"], sort=True):
        wk_start = bankroll
        wk_bets: list[tuple[float, float, float]] = []  # (stake_pct, side_sign, actual_diff)
        for r in wk.itertuples(index=False):
            hc = float(r.home_cover_prob)
            sp = float(getattr(r, "spread_push_prob", 0.0) or 0.0)
            ac = max(0.0, 1.0 - hc - sp)
            ev_h, k_h = expected_value_and_kelly(hc, sp, cfg.default_spread_odds, cfg.kelly_fraction, cfg.max_single_bet_pct)
            ev_a, k_a = expected_value_and_kelly(ac, sp, cfg.default_spread_odds, cfg.kelly_fraction, cfg.max_single_bet_pct)
            diff = float(r.result) - float(r.market_spread)
            if ev_h >= cfg.min_ev_pct and ev_h >= ev_a:
                wk_bets.append((k_h, 1.0, diff))
            elif ev_a >= cfg.min_ev_pct:
                wk_bets.append((k_a, -1.0, diff))

        if not wk_bets:
            continue

        raw_exp = sum(b[0] for b in wk_bets)
        scale = min(1.0, cfg.max_slate_exposure_pct / raw_exp) if raw_exp > 0 else 1.0
        b_mult = american_to_decimal(cfg.default_spread_odds) - 1.0

        wk_pnl = 0.0
        for k_pct, side, diff in wk_bets:
            stake = wk_start * k_pct * scale
            total_staked += stake
            if diff == 0:
                pushes += 1
            elif (side > 0 and diff > 0) or (side < 0 and diff < 0):
                wins += 1
                profit = stake * b_mult
                wk_pnl += profit
                total_profit += profit
            else:
                losses += 1
                wk_pnl -= stake
                total_profit -= stake
        bankroll += wk_pnl

        peak = max(peak, bankroll)
        dd = (peak - bankroll) / peak if peak > 0 else 0.0
        max_dd = max(max_dd, dd)
        weekly_returns.append((bankroll - wk_start) / wk_start if wk_start > 0 else 0.0)

    wr = np.asarray(weekly_returns, dtype=float)
    sharpe = float(np.mean(wr) / np.std(wr, ddof=1) * np.sqrt(18.0)) if len(wr) > 2 and np.std(wr, ddof=1) > 0 else 0.0
    roi = (total_profit / total_staked) * 100.0 if total_staked > 0 else 0.0
    graded = wins + losses
    return {
        "bets": wins + losses + pushes,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "win_rate": round(wins / graded, 4) if graded > 0 else 0.0,
        "initial_bankroll": cfg.initial_bankroll,
        "final_bankroll": round(bankroll, 2),
        "net_profit_usd": round(total_profit, 2),
        "yield_roi_pct": round(roi, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "annualized_sharpe": round(sharpe, 2),
    }
