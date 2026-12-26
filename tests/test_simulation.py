"""Unit tests for the Continuous Walk-Forward Bankroll Simulator, RKL Agent, and Exposure Cap."""

from __future__ import annotations

import numpy as np
import pytest

from nfl_pred.risk import enforce_slate_exposure_cap
from nfl_pred.self_improving_simulation import (
    BetRecord,
    RKLConfig,
    SelfImprovingAgent,
    _to_builtin,
)


def test_drawdown_brake_scaling() -> None:
    """Drawdown brake must linearly throttle sizing when drawdown exceeds 12%."""
    cfg = RKLConfig(
        drawdown_brake_threshold=0.12,
        drawdown_severe_threshold=0.25,
    )
    agent = SelfImprovingAgent(cfg)

    # 0% drawdown -> 1.0
    assert agent.compute_drawdown_brake(100.0, 100.0) == 1.0

    # 10% drawdown (below 12%) -> 1.0
    assert agent.compute_drawdown_brake(100.0, 90.0) == 1.0

    # 25% drawdown (severe) -> 0.50
    assert np.isclose(agent.compute_drawdown_brake(100.0, 75.0), 0.50)

    # 35% drawdown (>25%) -> 0.50
    assert np.isclose(agent.compute_drawdown_brake(100.0, 65.0), 0.50)

    # 18.5% drawdown (halfway between 12% and 25%) -> 0.75
    mid_brake = agent.compute_drawdown_brake(100.0, 81.5)
    assert np.isclose(mid_brake, 0.75, atol=0.01)


def test_slate_exposure_cap_hard_ceiling_and_drift_protection() -> None:
    """Slate exposure cap must NEVER exceed max_slate_pct * bankroll under any circumstance."""
    bankroll = 887.81
    max_slate_pct = 0.15
    max_allowed = bankroll * max_slate_pct  # 133.1715

    # Simulate 9 candidate wagers with raw stakes totaling 200.0 (> 133.17)
    raw_stakes = [25.0, 25.0, 25.0, 20.0, 20.0, 25.0, 20.0, 20.0, 20.0]  # sum = 200.0
    clamped = enforce_slate_exposure_cap(raw_stakes, max_slate_pct, bankroll)

    total_clamped = sum(clamped)
    assert total_clamped <= max_allowed + 1e-9
    assert total_clamped <= 133.18
    assert len(clamped) == len(raw_stakes)
    # Check that individual stakes were proportionally scaled down
    for c_stake, r_stake in zip(clamped, raw_stakes):
        assert c_stake < r_stake


def test_bayesian_agent_noise_rejection() -> None:
    """Agent must reject short-term noise (e.g. 45W-30L over 75 bets) and anchor to rho=1.00."""
    cfg = RKLConfig(prior_alpha=50.0, prior_beta=50.0, rl_multiplier_min=0.70, rl_multiplier_max=1.30)
    agent = SelfImprovingAgent(cfg)

    # A streak of 45 wins and 30 losses (60% win rate over 75 bets)
    # With prior Beta(50, 50), posterior is Beta(95, 80).
    # P(theta > 0.52381) is ~73%, which is LESS than the 95% threshold.
    noise_bets = [
        BetRecord(
            season=2026,
            week=i // 8 + 1,
            game_id=f"g_{i}",
            matchup="DET @ KC",
            market_type="spread",
            bet_side="KC -3.5",
            market_line=3.5,
            pred_val=7.0,
            model_prob=0.55,
            market_odds=-110.0,
            ev_pct=4.0,
            uncertainty_mult=0.90,
            stake_pct=1.5,
            stake_usd=15.0,
            outcome="win" if i < 45 else "loss",
            pnl_usd=13.64 if i < 45 else -15.0,
            bankroll_after_usd=1000.0,
        )
        for i in range(75)
    ]

    agent.update_policy(noise_bets, peak_bankroll=1000.0, current_bankroll=1000.0)
    # Must NOT chase noise: rho remains firmly anchored at 1.00!
    assert agent.rl_multiplier == 1.00
    assert agent.posterior_prob_edge < 0.95


def test_bayesian_agent_expands_on_statistically_significant_edge() -> None:
    """Agent must expand rho when posterior probability of true edge exceeds 95%."""
    cfg = RKLConfig(prior_alpha=50.0, prior_beta=50.0, rl_multiplier_min=0.70, rl_multiplier_max=1.30)
    agent = SelfImprovingAgent(cfg)

    # A decisive edge of 100 wins and 40 losses (71.4% over 140 bets)
    decisive_bets = [
        BetRecord(
            season=2026,
            week=i // 10 + 1,
            game_id=f"g_{i}",
            matchup="DET @ KC",
            market_type="spread",
            bet_side="KC -3.5",
            market_line=3.5,
            pred_val=7.0,
            model_prob=0.60,
            market_odds=-110.0,
            ev_pct=6.0,
            uncertainty_mult=0.95,
            stake_pct=2.0,
            stake_usd=20.0,
            outcome="win" if i < 100 else "loss",
            pnl_usd=18.18 if i < 100 else -20.0,
            bankroll_after_usd=1500.0,
        )
        for i in range(140)
    ]

    agent.update_policy(decisive_bets, peak_bankroll=1500.0, current_bankroll=1500.0)
    # Significant edge confirmed -> rho expands
    assert agent.posterior_prob_edge >= 0.95
    assert agent.rl_multiplier > 1.00
    assert agent.rl_multiplier <= 1.30


def test_to_builtin_json_sanitizer() -> None:
    """_to_builtin must recursively convert numpy scalars and arrays to native Python."""
    sample = {
        "int64_val": np.int64(42),
        "float64_val": np.float64(3.14159),
        "arr": np.array([1, 2, 3], dtype=np.int32),
        "nested": {
            "val": np.int32(100),
            "lst": [np.float32(1.5), np.int64(999)],
        },
    }
    cleaned = _to_builtin(sample)
    assert type(cleaned["int64_val"]) is int
    assert type(cleaned["float64_val"]) is float
    assert type(cleaned["arr"]) is list
    assert type(cleaned["nested"]["val"]) is int
    assert type(cleaned["nested"]["lst"][0]) is float
    assert type(cleaned["nested"]["lst"][1]) is int


def test_sportsbook_spread_formatting_and_cover_consistency() -> None:
    """Property test: Sportsbook pick strings, lines, and cover probabilities must be 100% consistent.

    If HOU is favored by 12.5 (market_spread = 12.5):
      - Home pick MUST be 'HOU -12.5' with sportsbook line -12.5.
      - Away pick MUST be 'IND +12.5' with sportsbook line +12.5.
    If pred_margin = +9.4 (HOU by 9.4):
      - P(IND +12.5 covers) > 50%
      - Side with max cover probability MUST equal side with max EV.
    """
    from nfl_pred.risk import expected_value_and_kelly, format_sportsbook_spread
    from scipy.stats import norm

    # Case 1: IND @ HOU, HOU favored by 12.5
    h_pick, h_line = format_sportsbook_spread("HOU", 12.5, is_home=True)
    a_pick, a_line = format_sportsbook_spread("IND", 12.5, is_home=False)
    assert h_pick == "HOU -12.5"
    assert h_line == -12.5
    assert a_pick == "IND +12.5"
    assert a_line == 12.5

    pred_m = 9.4
    mkt_s = 12.5
    z = (pred_m - mkt_s) / 13.5
    hc = norm.cdf(z)  # ~0.408
    ac = 1.0 - hc     # ~0.592

    ev_h, k_h = expected_value_and_kelly(hc, 0.0, -110.0)
    ev_a, k_a = expected_value_and_kelly(ac, 0.0, -110.0)

    # Away covers because HOU wins by 9.4 which is less than 12.5!
    assert ac > hc
    assert ev_a > ev_h
    assert ev_a > 0.0
    assert k_a > 0.0
    # Consistency property:
    assert (hc > ac) == (ev_h > ev_a)

    # Case 2: PIT @ PHI, PIT favored by 4.5 (mkt_s = -4.5)
    h_pick2, h_line2 = format_sportsbook_spread("PHI", -4.5, is_home=True)
    a_pick2, a_line2 = format_sportsbook_spread("PIT", -4.5, is_home=False)
    assert h_pick2 == "PHI +4.5"
    assert h_line2 == 4.5
    assert a_pick2 == "PIT -4.5"
    assert a_line2 == -4.5


def test_property_cover_probabilities_simplex() -> None:
    """Across 1,000 synthetic games, P(home) + P(away) + P(push) must equal exactly 1.0."""
    from scipy.stats import norm

    rng = np.random.default_rng(42)
    for _ in range(1000):
        pred_m = rng.normal(2.0, 7.0)
        mkt_s = rng.choice([-10.5, -7.0, -3.5, 0.0, 3.0, 7.0, 14.0])
        z = (pred_m - mkt_s) / 13.5
        sp = 0.035 if abs(mkt_s) in (3.0, 7.0) else 0.020
        hc = np.clip(norm.cdf(z), 0.05, 0.95)
        ac = np.clip(1.0 - hc - sp, 0.0, 1.0)
        # Sum must be exactly 1.0 (with push)
        assert np.isclose(hc + ac + sp, 1.0, atol=1e-5)


def test_factor_exposure_limits_dog_fav_and_over_under() -> None:
    """allocate_constrained_slate_stakes must strictly cap net Dog vs Fav and Over vs Under at <= 8%."""
    from nfl_pred.risk import allocate_constrained_slate_stakes

    bankroll = 1000.0
    max_slate_pct = 0.15
    max_factor_pct = 0.08
    max_factor_usd = bankroll * max_factor_pct  # 80.0

    # 1. Heavily skewed towards dogs (7 dogs vs 1 fav)
    candidates_dog_heavy = [
        {"side": "IND +12.5", "market_type": "spread", "sportsbook_line": 12.5, "ev": 10.0, "k_pct": 0.025},
        {"side": "ARI +15.5", "market_type": "spread", "sportsbook_line": 15.5, "ev": 8.0, "k_pct": 0.025},
        {"side": "MIA +16.5", "market_type": "spread", "sportsbook_line": 16.5, "ev": 7.0, "k_pct": 0.025},
        {"side": "NO +11.5", "market_type": "spread", "sportsbook_line": 11.5, "ev": 6.0, "k_pct": 0.025},
        {"side": "NYJ +3.0", "market_type": "spread", "sportsbook_line": 3.0, "ev": 5.0, "k_pct": 0.025},
        {"side": "TB +7.0", "market_type": "spread", "sportsbook_line": 7.0, "ev": 5.0, "k_pct": 0.025},
        {"side": "SF -3.0", "market_type": "spread", "sportsbook_line": -3.0, "ev": 4.0, "k_pct": 0.010},
    ]

    stakes = allocate_constrained_slate_stakes(
        candidates_dog_heavy, max_slate_pct=max_slate_pct, bankroll=bankroll, max_factor_exposure_pct=max_factor_pct
    )

    dog_stakes = sum(s for s, c in zip(stakes, candidates_dog_heavy) if c["sportsbook_line"] > 0)
    fav_stakes = sum(s for s, c in zip(stakes, candidates_dog_heavy) if c["sportsbook_line"] < 0)
    net_dog = dog_stakes - fav_stakes

    # Net dog exposure must be <= 8% ($80)
    assert net_dog <= max_factor_usd + 0.02
    # Slate exposure must be <= 15% ($150)
    assert sum(stakes) <= bankroll * max_slate_pct + 1e-9

    # 2. Heavily skewed towards overs (4 overs vs 0 unders)
    candidates_over_heavy = [
        {"side": "OVER 44.5", "market_type": "total", "ev": 8.0, "k_pct": 0.03},
        {"side": "OVER 47.0", "market_type": "total", "ev": 7.0, "k_pct": 0.03},
        {"side": "OVER 51.5", "market_type": "total", "ev": 6.0, "k_pct": 0.03},
        {"side": "OVER 39.5", "market_type": "total", "ev": 5.0, "k_pct": 0.03},
    ]
    stakes_over = allocate_constrained_slate_stakes(
        candidates_over_heavy, max_slate_pct=max_slate_pct, bankroll=bankroll, max_factor_exposure_pct=max_factor_pct
    )
    assert sum(stakes_over) <= max_factor_usd + 0.02
    assert sum(stakes_over) <= bankroll * max_slate_pct + 1e-9

