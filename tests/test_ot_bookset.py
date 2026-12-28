"""Unit tests for NFL Overtime Predictor, 1xBet settlement rules, Reg-Only totals, & Bookset Advisor."""

from __future__ import annotations

import pytest

from nfl_pred.inplay import compute_inplay_projection
from nfl_pred.nfl_market_rules import (
    INCLUDES_OT,
    REG_ONLY,
    assert_rule_known,
    draw_prob_regular_time,
    model_prob_for_market,
)
from nfl_pred.ot_bookset import (
    compute_nfl_ot_bookset_plan,
    estimate_live_ot_prob,
    estimate_pregame_ot_prob,
    prob_over_regulation,
)


def test_nfl_settlement_convention_registry_fail_closed() -> None:
    assert assert_rule_known("total") == INCLUDES_OT
    assert assert_rule_known("player_passing_yards") == INCLUDES_OT
    assert assert_rule_known("1x2_regular_time") == REG_ONLY
    assert assert_rule_known("total_regular_time") == REG_ONLY
    with pytest.raises(PermissionError, match="UNKNOWN_NFL_SETTLEMENT_RULE"):
        assert_rule_known("exotic_unverified_market")


def test_model_prob_for_market_requires_both_and_selects_strictly() -> None:
    assert model_prob_for_market("total", p_reg=0.51, p_with_ot=0.54) == 0.54
    assert model_prob_for_market("total_regular_time", p_reg=0.51, p_with_ot=0.54) == 0.51
    with pytest.raises(ValueError):
        model_prob_for_market("total_regular_time", p_reg=None, p_with_ot=0.54)
    assert draw_prob_regular_time(0.062) == 0.062


def test_pregame_and_live_nfl_ot_probability_calibration() -> None:
    p_close = estimate_pregame_ot_prob(pred_margin=1.5, pred_total=46.0)
    p_blow = estimate_pregame_ot_prob(pred_margin=14.0, pred_total=46.0)
    assert 0.04 <= p_close <= 0.12
    assert p_blow < p_close

    # Tied late in Q4 -> higher OT prob than early; 14-pt lead late -> near 0; period >= 5 -> 1.0
    p_q2_tie = estimate_live_ot_prob(1.5, 46.0, 14, 14, frac_remaining=0.50, period=2)
    p_q4_tie = estimate_live_ot_prob(1.5, 46.0, 20, 20, frac_remaining=0.05, period=4)
    p_q4_lead = estimate_live_ot_prob(1.5, 46.0, 31, 17, frac_remaining=0.05, period=4)
    assert p_q4_tie > p_q2_tie > p_q4_lead
    assert estimate_live_ot_prob(1.5, 46.0, 20, 23, frac_remaining=0.04, period=5) == 1.0

    inplay = compute_inplay_projection(0.0, 45.0, 20, 20, frac_remaining=0.05, period=4)
    assert inplay["live_p_ot"] == p_q4_tie or abs(inplay["live_p_ot"] - p_q4_tie) < 0.02
    assert inplay["reg_draw_be_odds"] > 1.0


def test_prob_over_regulation_strictly_below_incl_ot_for_same_line() -> None:
    from scipy.stats import norm

    p_reg = prob_over_regulation(pred_total_with_ot=46.0, line=45.5, p_ot=0.07)
    p_with_ot_approx = float(1.0 - norm.cdf((45.5 - 46.0) / 13.47))
    assert p_reg < p_with_ot_approx


def test_nfl_ot_bookset_lock_insure_x_and_hold() -> None:
    # 1. BOOKSET_LOCK: lock guaranteed profit on Over/Under or ML hedge
    lock = compute_nfl_ot_bookset_plan(
        p_ot=0.22, position_type="under", stake=100.0, entry_odds=2.10, hedge_odds=2.30, x_odds=5.0, is_live=True, frac_remaining=0.10
    )
    assert lock["action"] == "BOOKSET_LOCK"
    assert lock["ot_risk_tier"] == "BOOKSET ALERT"
    assert abs(lock["hedge_stake"] - (210.0 / 2.30)) < 0.05
    assert lock["guaranteed_min_pnl"] > 18.0

    # 2. INSURE_X: high OT risk on Under/Reg bet without opposite lock -> stake X to recover 100% stake if OT hits
    ins = compute_nfl_ot_bookset_plan(
        p_ot=0.18, position_type="under", stake=100.0, entry_odds=1.95, hedge_odds=0.0, x_odds=6.0, is_live=True, frac_remaining=0.15
    )
    assert ins["action"] == "INSURE_X"
    assert abs(ins["hedge_stake"] - 20.0) < 0.01  # 100 / (6 - 1) = 20 -> 20*5 = 100 recovers stake!
    assert ins["ot_net_pnl"] == 0.0
    assert ins["reg_net_pnl"] == 75.0

    # 3. HOLD: check breakeven & EV
    hold = compute_nfl_ot_bookset_plan(p_ot=0.06, position_type="under", stake=100.0, entry_odds=1.91, x_odds=20.0)
    assert hold["action"] == "HOLD"
    assert abs(hold["x_breakeven_odds"] - 16.67) < 0.05
    assert abs(hold["x_ev_pct"] - 20.0) < 0.2
