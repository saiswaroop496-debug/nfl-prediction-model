"""Empirical NFL Overtime Probability Predictor, Regulation Totals Pricer & Bookset / Hedge Advisor.

All baseline parameters are measured from completed 2016-2026 NFL schedules (n=2,986 games, 169 OT):
- Base OT rate: 5.66% (post-OT final tie rate: 0.40%)
- Mean OT excess points above regulation total: +7.17 pts
- Calibrated OOF pregame OT logistic parameters (2016-2021 fit -> 2022-2026 OOF eval):
  logit(P_OT) = -2.6717 - 0.0677 * |pred_margin| + 0.0699 * (pred_total - 45.0)
"""

from __future__ import annotations

import math

from scipy.stats import norm

EMPIRICAL_NFL_OT_RATE = 0.0566
EMPIRICAL_NFL_OT_EXCESS_PTS = 7.17
EMPIRICAL_NFL_REG_SIGMA_TOTAL = 13.47


def estimate_pregame_ot_prob(pred_margin: float, pred_total: float = 45.0) -> float:
    """Predict pre-game NFL overtime probability from pure-football margin and total expectations."""
    z = -2.6717 - 0.0677 * abs(float(pred_margin)) + 0.0699 * max(-15.0, min(15.0, float(pred_total) - 45.0))
    p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
    return round(max(0.008, min(0.18, p)), 4)


def estimate_live_ot_prob(
    pregame_margin: float,
    pregame_total: float,
    home_score: float,
    away_score: float,
    frac_remaining: float,
    period: int = 1,
    possession_ep: float = 0.0,
    sigma_margin: float = 13.5,
) -> float:
    """Estimate live NFL probability that the game goes to Overtime (tied after 60:00).

    Blends calibrated pregame OT prior with Brownian-bridge half-integer tie density and
    late-game NFL key-score (|diff| in {0, 3, 6, 7, 8}) discrete attractor.
    """
    diff = float(home_score) - float(away_score)
    if int(period) >= 5:
        # Already in Overtime
        return 1.0
    f = max(0.0, min(1.0, float(frac_remaining)))
    if f <= 0.0:
        return 1.0 if abs(diff) < 1e-6 else 0.0
    if f >= 0.999 and home_score == 0 and away_score == 0:
        return estimate_pregame_ot_prob(pregame_margin, pregame_total)

    p_pre = estimate_pregame_ot_prob(pregame_margin, pregame_total)
    rem_mean = diff + float(pregame_margin) * f + float(possession_ep) * (0.65 + 0.35 * (1.0 - f))
    rem_sig = max(1.0, float(sigma_margin) * math.sqrt(f))

    # Band density [-0.5, +0.5] inflated by NFL discrete scoring clustering around 0 (FG/TD ties)
    band_prob = float(norm.cdf((0.5 - rem_mean) / rem_sig) - norm.cdf((-0.5 - rem_mean) / rem_sig))
    # Pregame calibration shows NFL scoring lattice yields ~1.44x higher OT than smooth continuous density
    p_dyn = min(0.65, 1.44 * band_prob)

    # Smooth Q4 key-score attractor when game is within one possession late (<= 30% game remaining)
    abs_d = abs(diff)
    if f <= 0.30 and abs_d in (0.0, 3.0, 6.0, 7.0, 8.0):
        late_wt = (0.30 - f) / 0.30
        if abs_d == 0.0:
            p_dyn = max(p_dyn, 0.16 + 0.28 * late_wt)
        elif abs_d == 3.0:
            p_dyn = max(p_dyn, 0.10 + 0.14 * late_wt)
        elif abs_d in (7.0, 8.0):
            p_dyn = max(p_dyn, 0.06 + 0.10 * late_wt)

    # Blend pregame prior out smoothly as clock runs down
    w_dyn = 1.0 - (f ** 0.75) * 0.45
    blended = (1.0 - w_dyn) * p_pre + w_dyn * p_dyn
    return round(max(0.001, min(0.75, blended)), 4)


def prob_over_regulation(
    pred_total_with_ot: float,
    line: float,
    p_ot: float | None = None,
    sigma_reg: float = EMPIRICAL_NFL_REG_SIGMA_TOTAL,
) -> float:
    """Compute regulation-only P(total_60m > line) by removing expected OT excess points.

    Never falls back to the OT-inclusive distribution; safe for 1xBet REG_ONLY markets.
    """
    if not math.isfinite(float(line)):
        return float("nan")
    pot = EMPIRICAL_NFL_OT_RATE if p_ot is None else max(0.0, min(0.5, float(p_ot)))
    mu_reg = float(pred_total_with_ot) - pot * EMPIRICAL_NFL_OT_EXCESS_PTS
    sig = max(2.0, float(sigma_reg))
    return float(max(0.005, min(0.995, 1.0 - norm.cdf((float(line) - mu_reg) / sig))))


def compute_nfl_ot_bookset_plan(
    *,
    p_ot: float,
    position_type: str = "under",
    stake: float = 100.0,
    entry_odds: float = 1.91,
    hedge_odds: float = 0.0,
    x_odds: float = 0.0,
    is_live: bool = False,
    frac_remaining: float = 1.0,
) -> dict:
    """Generate NFL OT Bookset & 1xBet 'X' (Reg Time Draw) Insurance recommendations.

    position_type: 'under', 'over', 'home_ml', 'away_ml', 'reg_home', 'reg_away', 'spread'
    """
    pot = max(0.001, min(0.999, float(p_ot)))
    stk = max(0.0, float(stake))
    ent = max(1.01, float(entry_odds))
    x_be = round(1.0 / pot, 2)
    x_ev_pct = round((pot * float(x_odds) - 1.0) * 100.0, 2) if x_odds > 1.0 else None

    if pot >= 0.12:
        tier = "BOOKSET ALERT" if (is_live and float(frac_remaining) <= 0.35) else "HIGH"
    elif pot >= 0.065:
        tier = "MEDIUM"
    else:
        tier = "LOW"

    # 1. Check BOOKSET_LOCK: opposite side hedge guarantees positive profit in both outcomes
    if stk > 0 and hedge_odds > 1.01:
        gross_win = stk * ent
        h_stake = gross_win / float(hedge_odds)
        guaranteed_pnl = gross_win - stk - h_stake
        if guaranteed_pnl > 0.01:
            return {
                "action": "BOOKSET_LOCK",
                "ot_risk_tier": tier,
                "p_ot_pct": round(pot * 100.0, 2),
                "x_breakeven_odds": x_be,
                "x_ev_pct": x_ev_pct,
                "hedge_stake": round(h_stake, 2),
                "guaranteed_min_pnl": round(guaranteed_pnl, 2),
                "ot_net_pnl": round(guaranteed_pnl, 2),
                "reg_net_pnl": round(guaranteed_pnl, 2),
                "reason": (
                    f"Lock guaranteed +{guaranteed_pnl:.2f} profit regardless of OT by staking "
                    f"{h_stake:.2f} on opposite side @ {float(hedge_odds):.2f}."
                ),
            }

    # 2. Check INSURE_X: Protect Unders & Reg-Only directional positions from OT blow-ups using 1xBet "X"
    ot_vulnerable = position_type.lower().strip() in ("under", "reg_home", "reg_away", "spread")
    if stk > 0 and ot_vulnerable and pot >= 0.095 and x_odds > 1.05:
        x_stake = stk / (float(x_odds) - 1.0)
        # If OT hits: "X" pays x_stake*(x_odds-1) == stk, recovering the threatened stake cleanly
        reg_win_net = stk * (ent - 1.0) - x_stake
        return {
            "action": "INSURE_X",
            "ot_risk_tier": tier,
            "p_ot_pct": round(pot * 100.0, 2),
            "x_breakeven_odds": x_be,
            "x_ev_pct": x_ev_pct,
            "hedge_stake": round(x_stake, 2),
            "guaranteed_min_pnl": 0.0,
            "ot_net_pnl": 0.0,
            "reg_net_pnl": round(reg_win_net, 2),
            "reason": (
                f"OT threat is {pot*100:.1f}% (+7.17 avg OT pts). Stake {x_stake:.2f} on 1xBet 'X' @ {float(x_odds):.2f} "
                f"so OT refunds 100% of stake (0.00 OT loss; Reg win net {reg_win_net:+.2f})."
            ),
        }

    # 3. Default HOLD with exact breakeven / X EV guidance
    return {
        "action": "HOLD",
        "ot_risk_tier": tier,
        "p_ot_pct": round(pot * 100.0, 2),
        "x_breakeven_odds": x_be,
        "x_ev_pct": x_ev_pct,
        "hedge_stake": 0.0,
        "guaranteed_min_pnl": round(-stk, 2),
        "ot_net_pnl": None,
        "reg_net_pnl": round(stk * (ent - 1.0), 2),
        "reason": (
            f"Live P(OT)={pot*100:.2f}% -> 1xBet 'X' fair breakeven is {x_be:.2f}. "
            + (f"Current X price {float(x_odds):.2f} yields EV {x_ev_pct:+.1f}%." if x_ev_pct is not None else "Watch Q4 tie/FG margins or enter X/hedge odds.")
        ),
    }
