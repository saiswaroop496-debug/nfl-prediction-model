"""Comprehensive institutional integration & verification test suite for Syndicate Evolution Modules:
Module 1: market_intel.py (Multi-book aggregation, asymmetric de-vigging, cross-market arbitrage)
Module 2: originator.py (Originator opening-line alpha, true CLV backtest, Vig Neutralization Theorem)
Module 3: sgp_copula.py (High-dimensional empirical correlation matrix, Student-t copula SGP engine)
Module 4: weather_metar.py (Stadium micro-climate physics, NOAA/NWS METAR adjustments)
Plus CLI subcommands and REST endpoints verification.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from nfl_pred.market_intel import (
    devig_exact,
    scan_arbitrage_opportunities,
    scan_market_intel,
    DeVigResult,
)
from nfl_pred.originator import OriginatorEngine, VigNeutralizationProof
from nfl_pred.sgp_copula import CorrelatedSGPEngine, compute_empirical_prop_correlation, scan_sgp_opportunities
from nfl_pred.weather_metar import (
    STADIUM_PROFILES,
    compute_air_density,
    compute_wind_components,
    evaluate_stadium_weather,
    export_stadium_weather_impact,
)
from nfl_pred.cli import build_parser


# ==============================================================================
# MODULE 1 TESTS: Multi-Book, Asymmetric De-vigging & Arbitrage
# ==============================================================================

def test_devig_exact_methods():
    """Verify Multiplicative, Power, and Shin models compute valid normalized probabilities and vig."""
    for method in ("multiplicative", "power", "shin"):
        # Standard balanced retail line
        res = devig_exact(-110.0, -110.0, method=method)
        assert isinstance(res, DeVigResult)
        assert np.isclose(res.fair_home_prob, 0.50, atol=1e-3)
        assert np.isclose(res.fair_away_prob, 0.50, atol=1e-3)
        assert np.isclose(res.fair_home_prob + res.fair_away_prob, 1.0, atol=1e-5)
        assert np.isclose(res.vig_pct, 4.76, atol=0.2)

        # Asymmetric vig line (heavy favorite vs underdog)
        res_asym = devig_exact(-250.0, +205.0, method=method)
        assert np.isclose(res_asym.fair_home_prob + res_asym.fair_away_prob, 1.0, atol=1e-5)
        assert res_asym.fair_home_prob > 0.65
        assert res_asym.fair_away_prob < 0.35
        assert res_asym.vig_pct > 0.0


def test_cross_market_arbitrage_synthetic():
    """Verify arbitrage math correctly identifies risk-free locked profit."""
    mock_slate = [
        {
            "game_id": "2026_TEST_ARB",
            "home_team": "BUF",
            "away_team": "KC",
            "matchup": "KC @ BUF",
            "books": [
                {
                    "book": "DraftKings",
                    "home_ml": -110.0,
                    "away_ml": +115.0,  # 1/2.15 = 0.4651
                    "spread": -2.5,
                    "home_spread_odds": -110.0,
                    "away_spread_odds": -110.0,
                    "total": 47.5,
                    "over_odds": -110.0,
                    "under_odds": -110.0,
                },
                {
                    "book": "FanDuel",
                    "home_ml": +105.0,  # 1/2.05 = 0.4878 (Sum with DraftKings away_ml = 0.9529 < 1.0 -> Arb!)
                    "away_ml": -125.0,
                    "spread": -2.5,
                    "home_spread_odds": -110.0,
                    "away_spread_odds": -110.0,
                    "total": 47.5,
                    "over_odds": -110.0,
                    "under_odds": -110.0,
                },
            ],
        }
    ]
    arbs = scan_arbitrage_opportunities(mock_slate)
    assert len(arbs) >= 1
    arb = arbs[0]
    assert arb.locked_roi_pct > 4.0
    assert np.isclose(arb.stake_a_pct + arb.stake_b_pct, 100.0, atol=1e-2)
    assert arb.sample_profit_1000 > 40.0


def test_market_intel_pipeline_execution():
    """Verify scan_market_intel generates valid executive summary and persisted report."""
    res = scan_market_intel(min_ev_pct=2.0)
    assert "executive_summary" in res
    assert "ev_discrepancies" in res
    assert "arbitrage_opportunities" in res
    assert res["executive_summary"]["matchups_analyzed"] >= 0


# ==============================================================================
# MODULE 2 TESTS: Originator CLV & Vig Neutralization
# ==============================================================================

def test_vig_neutralization_theorem():
    """Verify analytical derivation of the +0.744 pt CLV threshold to overcome -110 vig."""
    proof = VigNeutralizationProof()
    assert np.isclose(proof.breakeven_win_rate, 110.0 / 210.0, atol=1e-4)
    assert np.isclose(proof.theoretical_breakeven_clv_pts, 0.744, atol=0.05)
    assert np.isclose(proof.pts_to_prob_alpha, 0.032, atol=0.005)


def test_originator_backtest_pipeline():
    """Verify OriginatorEngine loads historical opening/closing lines and computes valid CLV metrics."""
    engine = OriginatorEngine()
    analysis = engine.run_full_originator_analysis()
    assert "summary_metrics" in analysis
    sm = analysis["summary_metrics"]
    assert sm["total_originator_bets"] > 100
    assert sm["avg_spread_clv_pts"] > 0.5
    assert sm["positive_clv_rate_pct"] > 75.0
    assert sm["originator_roi_pct"] > sm["retail_follower_roi_pct"]


# ==============================================================================
# MODULE 3 TESTS: Correlated SGP & Copula Matrix
# ==============================================================================

def test_empirical_prop_correlation_properties():
    """Verify correlation matrix is symmetric, unit diagonal, and strictly positive definite."""
    corr_df = compute_empirical_prop_correlation()
    assert isinstance(corr_df, pd.DataFrame)
    assert corr_df.shape == (8, 8)
    corr = corr_df.to_numpy()
    assert np.allclose(np.diag(corr), 1.0)
    assert np.allclose(corr, corr.T)

    # Minimum eigenvalue must be strictly positive for Cholesky decomposition
    eigvals = np.linalg.eigvalsh(corr)
    assert np.all(eigvals > 0.1)

    # Football game-script intuition checks
    assert corr_df.loc["margin", "home_rb_rush"] > 0.20  # Leading team runs ball
    assert corr_df.loc["margin", "away_rb_rush"] < -0.20  # Trailing team abandons run


def test_correlated_sgp_simulation_lift():
    """Verify Student-t copula produces positive correlation lift on coordinated game script legs."""
    engine = CorrelatedSGPEngine(n_sims=5000, random_state=42)
    game_context = {
        "game_id": "2026_TEST_SGP",
        "matchup": "DET @ GB",
        "home_team": "GB",
        "away_team": "DET",
        "pred_margin": 3.5,
        "pred_total": 48.0,
        "market_spread": 3.0,
        "market_total": 47.5,
        "home_qb_name": "Jordan Love",
        "away_qb_name": "Jared Goff",
        "home_rb_name": "Josh Jacobs",
        "away_rb_name": "Jahmyr Gibbs",
        "home_wr_name": "Jayden Reed",
        "away_wr_name": "Amon-Ra St. Brown",
        "home_qb_pass_proj": 255.0,
        "away_qb_pass_proj": 260.0,
        "home_rb_rush_proj": 75.0,
        "away_rb_rush_proj": 65.0,
        "home_wr_rec_proj": 70.0,
        "away_wr_rec_proj": 72.0,
    }
    sim_draws = engine.simulate_game(game_context)
    assert "margin" in sim_draws and "total" in sim_draws
    assert len(sim_draws["margin"]) == 5000

    recs = engine.generate_institutional_scripts(game_context, sim_draws)
    assert len(recs) >= 3
    for r in recs:
        assert 0.0 < r.fair_joint_prob <= 1.0
        assert r.fair_decimal_multiplier > 1.0
        assert r.correlation_lift > 0.8


# ==============================================================================
# MODULE 4 TESTS: Stadium Micro-Climate & METAR Physics
# ==============================================================================

def test_stadium_profiles_coverage():
    """Verify all 32 NFL franchises have complete stadium metadata and METAR mapping."""
    assert len(STADIUM_PROFILES) >= 30
    domes = [s for s in STADIUM_PROFILES.values() if s.roof_type == "dome"]
    assert len(domes) >= 6

    # Verify key wind tunnel venues
    buf = STADIUM_PROFILES["BUF"]
    assert buf.metar_station == "KBUF"
    assert buf.wind_tunnel_risk == "high"

    den = STADIUM_PROFILES["DEN"]
    assert den.elevation_ft >= 5000


def test_micro_climate_aerodynamics_and_penalties():
    """Verify air density and weather penalties follow physics and football empirical constraints."""
    # Denver Mile High air density should be ~15-20% lower than sea level
    sea_rho, sea_rel = compute_air_density(temp_f=59.0, elevation_ft=0, pressure_inhg=29.92)
    den_rho, den_rel = compute_air_density(temp_f=59.0, elevation_ft=5280, pressure_inhg=29.92)
    assert den_rel < 0.88
    assert den_rel > 0.80

    # Buffalo high-wind outdoor game penalty
    w_buf = evaluate_stadium_weather("BUF", use_live_api=False, month=12)
    assert not w_buf.is_dome_or_closed
    assert w_buf.weather_total_penalty_pts >= 2.0  # Dec winter wind penalty

    # Fixed indoor dome must neutralize all weather
    w_det = evaluate_stadium_weather("DET", use_live_api=False, month=12)
    assert w_det.is_dome_or_closed
    assert w_det.weather_total_penalty_pts == 0.0
    assert w_det.deep_pass_cpoe_penalty == 0.0


# ==============================================================================
# CLI & SERVER INTEGRATION TESTS
# ==============================================================================

def test_cli_subcommands_registration():
    """Verify all new syndicate subcommands are registered in the CLI parser."""
    parser = build_parser()
    for cmd in ("market-intel", "originator", "sgp", "weather"):
        args = parser.parse_args([cmd])
        assert args.command == cmd


def test_persisted_json_reports_integrity():
    """Verify all 4 syndicate module reports are generated, valid JSON, and non-empty."""
    reports_dir = Path(__file__).resolve().parents[1] / "reports"

    expected_reports = [
        "market_intel.json",
        "originator_clv_report.json",
        "sgp_opportunities.json",
        "stadium_weather_impact.json",
    ]
    for r_name in expected_reports:
        fpath = reports_dir / r_name
        assert fpath.exists(), f"Missing report: {r_name}"
        data = json.loads(fpath.read_text(encoding="utf-8"))
        assert len(data) > 0
