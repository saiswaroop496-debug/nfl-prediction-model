"""Unit tests for High-Dimensional Correlated SGP & Prop Matrix Copula Engine."""

import json
from pathlib import Path

import numpy as np
import pytest

from nfl_pred.config import REPORTS_DIR
from nfl_pred.sgp_copula import (
    CorrelatedSGPEngine,
    SGPLeg,
    compute_empirical_prop_correlation,
    scan_sgp_opportunities,
    prob_to_american_odds,
    american_to_decimal_odds,
    DEFAULT_SPEARMAN_CORR,
    PROP_VARIABLES,
)


def test_prop_variables_and_matrix_structure():
    """Verify 8 canonical dimensions and empirical correlation matrix validity."""
    assert len(PROP_VARIABLES) == 8
    assert "margin" in PROP_VARIABLES
    assert "total" in PROP_VARIABLES
    assert "home_qb_pass" in PROP_VARIABLES
    assert "home_rb_rush" in PROP_VARIABLES

    corr_df = compute_empirical_prop_correlation()
    assert corr_df.shape == (8, 8)
    assert list(corr_df.columns) == PROP_VARIABLES

    # Verify symmetry and diagonal
    mat = corr_df.to_numpy()
    assert np.allclose(mat, mat.T, atol=1e-5)
    assert np.allclose(np.diag(mat), 1.0, atol=1e-5)


def test_copula_linear_correlation_positive_definiteness():
    """Verify that inverted linear correlation matrix is strictly positive definite."""
    r_copula = 2.0 * np.sin(np.pi * DEFAULT_SPEARMAN_CORR / 6.0)
    np.fill_diagonal(r_copula, 1.0)
    pos_def = CorrelatedSGPEngine._ensure_pos_def(r_copula)
    eigvals = np.linalg.eigvalsh(pos_def)
    assert np.all(eigvals > 0.0), "All eigenvalues must be positive for valid Cholesky decomposition"


def test_odds_conversions():
    """Verify exact probabilistic odds conversions."""
    assert prob_to_american_odds(0.50) == -100
    assert prob_to_american_odds(0.60) == -150
    assert prob_to_american_odds(0.40) == 150
    assert abs(american_to_decimal_odds(-110) - (1.0 + 100.0 / 110.0)) < 1e-4
    assert abs(american_to_decimal_odds(+150) - 2.5) < 1e-4


def test_correlated_sgp_engine_simulation():
    """Verify that CorrelatedSGPEngine generates 25,000 valid draws and preserves correlation."""
    engine = CorrelatedSGPEngine(n_sims=5000, df=7.0, random_state=42)
    ctx = {
        "game_id": "TEST_SIM",
        "home_team": "KC",
        "away_team": "BUF",
        "pred_margin": 3.0,
        "sigma_margin": 13.3,
        "pred_total": 49.0,
        "sigma_total": 13.5,
        "home_qb_pass": 275.0,
        "away_qb_pass": 260.0,
        "home_rb_rush": 70.0,
        "away_rb_rush": 65.0,
        "home_wr_rec": 80.0,
        "away_wr_rec": 75.0,
    }
    draws = engine.simulate_game(ctx)
    assert len(draws) == 8
    for var_name, arr in draws.items():
        assert len(arr) == 5000
        assert np.all(np.isfinite(arr))

    # Test correlation between margin and home_rb_rush
    corr_m_hrb = float(np.corrcoef(draws["margin"], draws["home_rb_rush"])[0, 1])
    assert corr_m_hrb > 0.20, f"Margin and Home RB rushing must have positive correlation, got {corr_m_hrb}"


def test_sgp_correlation_lift_and_ev():
    """Verify that positively correlated game script produces correlation lift > 1.0."""
    engine = CorrelatedSGPEngine(n_sims=5000, df=7.0, random_state=42)
    ctx = {
        "game_id": "TEST_LIFT",
        "home_team": "DET",
        "away_team": "GB",
        "pred_margin": 6.0,
        "sigma_margin": 13.3,
        "pred_total": 51.0,
        "sigma_total": 13.5,
        "home_qb_pass": 270.0,
        "away_qb_pass": 250.0,
        "home_rb_rush": 85.0,
        "away_rb_rush": 55.0,
        "home_wr_rec": 90.0,
        "away_wr_rec": 65.0,
    }
    draws = engine.simulate_game(ctx)

    legs = [
        SGPLeg("HOME_COVER", "DET -2.5", "margin", "HOME_COVER", 2.5),
        SGPLeg("HOME_RB_OVER", "J.Gibbs Over 75.5", "home_rb_rush", "OVER", 75.5),
    ]
    res = engine.evaluate_sgp(legs, draws)

    assert res["legs_count"] == 2
    assert res["fair_joint_prob"] > res["naive_indep_prob"]
    assert res["correlation_lift"] > 1.0
    assert "ev_pct" in res
    assert "fair_american_odds" in res
    assert "retail_american_odds" in res


def test_scan_sgp_opportunities_end_to_end():
    """Verify scan_sgp_opportunities produces structured report."""
    res = scan_sgp_opportunities(min_ev_pct=2.0, n_sims=2000)
    assert res["scanned_games"] > 0
    assert res["total_sgps_evaluated"] > 0
    assert "top_opportunities" in res

    out_file = REPORTS_DIR / "sgp_opportunities.json"
    assert out_file.exists()

    saved_data = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved_data["scanned_games"] == res["scanned_games"]
    assert len(saved_data["top_opportunities"]) == res["qualified_plus_ev_sgps"]
