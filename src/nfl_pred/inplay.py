"""Real-time NFL In-Play Brownian-Bridge Conditional Prediction Engine.

Conditions audited Stage 2A pregame expectations (pred_margin, pred_total, sigma_m, sigma_t)
on live game state (home_score, away_score, quarter, clock_seconds, possession, yardline)
using exact Normal conditional transitions. Pregame artifacts remain strictly untouched.
"""

from __future__ import annotations

import math

from scipy.stats import norm

from nfl_pred.ot_bookset import estimate_live_ot_prob, estimate_pregame_ot_prob

REGULATION_SECONDS = 3600.0
QUARTER_SECONDS = 900.0


def compute_remaining_fraction(
    period: int,
    clock_seconds: float,
    state: str = "in",
) -> float:
    """Return fraction of game time remaining in [0.0, 1.0]."""
    st = str(state or "pre").lower().strip()
    if st == "pre":
        return 1.0
    if st == "post":
        return 0.0
    p = max(1, int(period))
    clk = max(0.0, min(QUARTER_SECONDS, float(clock_seconds)))
    if p <= 4:
        secs_left = (4 - p) * QUARTER_SECONDS + clk
        return max(0.0, min(1.0, secs_left / REGULATION_SECONDS))
    # Overtime: small non-zero uncertainty envelope so probabilities respond smoothly without collapse
    return max(0.02, min(0.12, (clk / 600.0) * 0.12))


def estimate_possession_ep(
    possession_side: str | None,
    yards_to_goal: float | None = None,
    down: int | None = None,
    distance: float | None = None,
) -> float:
    """Estimate signed Expected Points advantage for possession in home-minus-away convention.

    possession_side: 'home', 'away', or None.
    yards_to_goal: distance to opponent's end zone in [1, 99] (smaller = closer to scoring).
    """
    if possession_side not in ("home", "away"):
        return 0.0
    if yards_to_goal is None or not math.isfinite(float(yards_to_goal)):
        ep_raw = 1.5
    else:
        ytg = max(1.0, min(99.0, float(yards_to_goal)))
        # Smooth empirical NFL field-position EP curve: ~ +5.8 at opp 1, ~ +2.0 at midfield, ~ +0.2 at own 10
        ep_raw = 5.95 - 0.058 * ytg
        if down is not None and int(down) == 4:
            dist = 10.0 if distance is None else float(distance)
            ep_raw *= 0.45 if dist <= 2.0 else 0.15
        elif down is not None and int(down) == 3 and distance is not None and float(distance) >= 8.0:
            ep_raw *= 0.72
        ep_raw = max(-0.5, min(6.2, ep_raw))
    return ep_raw if possession_side == "home" else -ep_raw


def compute_inplay_projection(
    pregame_margin: float,
    pregame_total: float,
    home_score: float,
    away_score: float,
    frac_remaining: float,
    sigma_margin: float = 13.5,
    sigma_total: float = 13.5,
    market_spread: float | None = None,
    market_total: float | None = None,
    possession_ep: float = 0.0,
    period: int = 1,
) -> dict[str, float | None]:
    """Compute conditional live win %, cover %, projected final scores, and remaining uncertainty."""
    f = max(0.0, min(1.0, float(frac_remaining)))
    diff_now = float(home_score) - float(away_score)
    tot_now = float(home_score) + float(away_score)

    if f <= 0.0:
        # Final state
        hw = 1.0 if diff_now > 0 else (0.0 if diff_now < 0 else 0.5)
        h_cov = None
        if market_spread is not None and math.isfinite(float(market_spread)):
            ms = float(market_spread)
            h_cov = 1.0 if diff_now > ms else (0.0 if diff_now < ms else 0.5)
        over_p = None
        if market_total is not None and math.isfinite(float(market_total)):
            mt = float(market_total)
            over_p = 1.0 if tot_now > mt else (0.0 if tot_now < mt else 0.5)
        return {
            "live_home_win_prob": hw,
            "live_away_win_prob": 1.0 - hw,
            "live_margin": round(diff_now, 2),
            "live_total": round(tot_now, 2),
            "live_home_score_proj": round(float(home_score), 1),
            "live_away_score_proj": round(float(away_score), 1),
            "live_sigma_margin": 0.0,
            "live_home_cover_prob": h_cov,
            "live_over_prob": over_p,
            "live_p_ot": 1.0 if int(period) >= 5 or abs(diff_now) < 1e-6 else 0.0,
        }

    # Conditional Brownian-Bridge final margin & total given current score and possession
    # Slightly damp EP contribution when >75% of game remains so early possessions don't over-swing total
    ep_eff = float(possession_ep) * (0.65 + 0.35 * (1.0 - f))
    live_margin = diff_now + float(pregame_margin) * f + ep_eff
    live_sigma_m = max(0.75, float(sigma_margin) * math.sqrt(f))

    # Remaining total combines realized pace & pregame pace; possession adds modest near-term scoring
    live_total = max(tot_now, tot_now + float(pregame_total) * f)
    live_sigma_t = max(0.75, float(sigma_total) * math.sqrt(f))

    # Projected individual final scores consistent with live_total & live_margin, clamped >= current score
    proj_h = 0.5 * (live_total + live_margin)
    proj_a = 0.5 * (live_total - live_margin)
    if proj_h < float(home_score):
        proj_h = float(home_score)
        proj_a = proj_h - live_margin
    if proj_a < float(away_score):
        proj_a = float(away_score)
        proj_h = proj_a + live_margin
    proj_h = max(float(home_score), proj_h)
    proj_a = max(float(away_score), proj_a)

    hw_prob = float(max(0.001, min(0.999, norm.cdf(live_margin / live_sigma_m))))
    h_cov = None
    if market_spread is not None and math.isfinite(float(market_spread)):
        h_cov = float(max(0.001, min(0.999, norm.cdf((live_margin - float(market_spread)) / live_sigma_m))))
    over_p = None
    if market_total is not None and math.isfinite(float(market_total)):
        over_p = float(max(0.001, min(0.999, norm.cdf((live_total - float(market_total)) / live_sigma_t))))

    p_ot = estimate_live_ot_prob(
        pregame_margin=pregame_margin,
        pregame_total=pregame_total,
        home_score=home_score,
        away_score=away_score,
        frac_remaining=f,
        period=period,
        possession_ep=possession_ep,
        sigma_margin=sigma_margin,
    )
    return {
        "live_home_win_prob": round(hw_prob, 4),
        "live_away_win_prob": round(1.0 - hw_prob, 4),
        "live_margin": round(live_margin, 2),
        "live_total": round(proj_h + proj_a, 2),
        "live_home_score_proj": round(proj_h, 1),
        "live_away_score_proj": round(proj_a, 1),
        "live_sigma_margin": round(live_sigma_m, 2),
        "live_home_cover_prob": None if h_cov is None else round(h_cov, 4),
        "live_over_prob": None if over_p is None else round(over_p, 4),
        "live_p_ot": p_ot,
        "reg_draw_be_odds": round(1.0 / max(0.001, p_ot), 2),
    }
