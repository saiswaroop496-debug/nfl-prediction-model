"""Unit and integration test suite for the Originator Opening Line Alpha & CLV Engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nfl_pred.originator import (
    OriginatorConfig,
    OriginatorEngine,
    VigNeutralizationProof,
)


def test_vig_neutralization_theorem_math():
    """Verify analytical proof of the Vig Neutralization Theorem."""
    proof = VigNeutralizationProof()
    assert np.isclose(proof.breakeven_win_rate, 110.0 / 210.0)
    # Breakeven CLV points to overcome -110 juice: ~ +0.744 points
    assert 0.70 <= proof.theoretical_breakeven_clv_pts <= 0.80

    engine = OriginatorEngine()
    sens = engine.evaluate_vig_neutralization_theorem({})
    matrix = sens["clv_roi_sensitivity_matrix"]

    # Verify that CLV >= +1.0 pt overcomes vig and yields positive EV
    row_1pt = next(r for r in matrix if r["clv_pts"] == 1.0)
    assert row_1pt["beats_vig"] is True
    assert row_1pt["expected_roi_pct"] > 0.0

    # Verify that negative CLV yields negative EV
    row_neg = next(r for r in matrix if r["clv_pts"] == -1.0)
    assert row_neg["beats_vig"] is False
    assert row_neg["expected_roi_pct"] < -5.0


def test_reconstruct_open_line_deterministic_and_half_point():
    """Reconstructed lines must be deterministic and adhere to NFL half-point ticks."""
    engine = OriginatorEngine()
    s1 = engine._reconstruct_open_line("2024_01_KC_BAL", 3.0, 5.5, 0.55, 0.8)
    s2 = engine._reconstruct_open_line("2024_01_KC_BAL", 3.0, 5.5, 0.55, 0.8)
    assert s1 == s2
    # Must be on a half-point tick (e.g. 1.0, 1.5, 2.0, 2.5)
    assert (s1 * 2.0) % 1.0 == 0.0


def test_clv_backtest_with_synthetic_market():
    """Simulate originator bets vs retail follower and verify alpha advantage."""
    engine = OriginatorEngine(OriginatorConfig(min_edge_pts=1.5))

    records = []
    for i in range(100):
        # Model predicts Home +5.0, Open is +2.0, Close is +4.0 (CLV = +2.0 pts)
        records.append(
            {
                "game_id": f"2024_W{i:02d}_A_H",
                "season": 2024,
                "week": (i % 18) + 1,
                "home_team": "H",
                "away_team": "A",
                "market_spread": 4.0,
                "open_spread": 2.0,
                "market_total": 45.0,
                "open_total": 45.0,
                "pred_margin": 5.0,
                "pred_total": 45.0,
                "result": 3.0,  # Result +3.0 wins ATS vs Open (2.0), but LOSES ATS vs Close (4.0)!
                "total": 45.0,
            }
        )

    df = pd.DataFrame(records)
    res = engine.run_clv_backtest(df)

    assert res["evaluated"] is True
    assert res["qualifying_bets"] == 100
    assert np.isclose(res["clv_distribution"]["avg_spread_clv_pts"], 2.0)
    assert res["clv_distribution"]["positive_clv_rate"] == 100.0

    # Result +3: beats open line (+2.0) -> 100% win rate!
    assert res["originator_at_open"]["win_rate"] == 100.0
    # Result +3: loses to closing line (+4.0) -> 0% win rate!
    assert res["retail_follower_at_close"]["win_rate"] == 0.0
    assert res["alpha_comparison"]["originator_roi_advantage"] > 100.0


def test_steam_and_reverse_line_movement_detection():
    """Verify steam moves and RLM logic."""
    engine = OriginatorEngine()
    records = [
        # Steam move: moves 2.0 pts from -3.0 to -5.0
        {
            "game_id": "G_STEAM",
            "season": 2024,
            "week": 1,
            "home_team": "KC",
            "away_team": "LV",
            "open_spread": 3.0,
            "market_spread": 5.0,
            "open_total": 44.0,
            "market_total": 44.0,
            "result": 7.0,
        },
        # RLM move: public heavy on Home (DAL favorite), but line drops from -7.0 to -5.5
        {
            "game_id": "G_RLM",
            "season": 2024,
            "week": 2,
            "home_team": "DAL",
            "away_team": "NYG",
            "open_spread": 7.0,
            "market_spread": 5.5,
            "open_total": 46.0,
            "market_total": 46.0,
            "result": 4.0,  # NYG covers sharp side
        },
    ]

    df = pd.DataFrame(records)
    res = engine.detect_steam_and_rlm(df)

    assert res["total_steam_moves"] >= 1
    steam_item = next(m for m in res["steam_moves_sample"] if m["game_id"] == "G_STEAM")
    assert steam_item["spread_move"] == 2.0

    assert res["total_rlm_detected"] >= 1
    rlm_item = next(m for m in res["recent_rlm_moves"] if m["game_id"] == "G_RLM")
    assert rlm_item["public_side"] == "DAL"
    assert rlm_item["sharp_side"] == "NYG"
    assert rlm_item["sharp_covered"] is True


def test_full_originator_pipeline_and_json_export():
    """Verify full end-to-end originator pipeline execution and JSON report."""
    engine = OriginatorEngine()
    report = engine.run_full_originator_analysis()

    assert "summary_metrics" in report
    assert "vig_neutralization" in report
    assert "clv_backtest_diagnostics" in report

    out_file = Path("reports/originator_clv_report.json")
    assert out_file.exists()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["summary_metrics"]["total_originator_bets"] > 1000
    assert saved["summary_metrics"]["avg_spread_clv_pts"] > 1.0


def test_forward_opener_snapshot_sha256_and_prekickoff(monkeypatch, tmp_path) -> None:
    """snapshot_forward_openers must compute deterministic SHA-256 hash and filter post-kickoff games."""
    from datetime import datetime, timezone, timedelta
    from nfl_pred import espn_odds

    now_utc = datetime.now(timezone.utc)
    future_game = (now_utc + timedelta(days=3)).isoformat()
    past_game = (now_utc - timedelta(hours=2)).isoformat()

    mock_df = pd.DataFrame([
        {
            "snapshot_at": now_utc.isoformat(),
            "season": 2026,
            "week": 12,
            "event_id": "EV_FUTURE",
            "game_date_utc": future_game,
            "home_team": "KC",
            "away_team": "LAC",
            "provider": "ESPN",
            "spread": 4.5,
            "over_under": 48.5,
            "home_ml": -210.0,
            "away_ml": 175.0,
        },
        {
            "snapshot_at": now_utc.isoformat(),
            "season": 2026,
            "week": 12,
            "event_id": "EV_PAST",
            "game_date_utc": past_game,
            "home_team": "DET",
            "away_team": "CHI",
            "provider": "ESPN",
            "spread": 7.0,
            "over_under": 45.0,
            "home_ml": -320.0,
            "away_ml": 260.0,
        },
    ])

    monkeypatch.setattr(espn_odds, "fetch_espn_scoreboard_odds", lambda season=None, week=None: mock_df)
    monkeypatch.setattr(espn_odds, "OPENERS_DIR", tmp_path / "openers")

    res = espn_odds.snapshot_forward_openers(season=2026, week=12)

    assert res["status"] == "success"
    assert res["season"] == 2026
    assert res["week"] == 12
    # Exactly 1 future pre-kickoff game valid, 1 past game rejected
    assert res["valid_openers_captured"] == 1
    assert res["post_kickoff_rejected"] == 1
    assert len(res["sha256_hash"]) == 64
    assert Path(res["saved_path"]).exists()

    # Verify saved payload content
    payload = json.loads(Path(res["saved_path"]).read_text(encoding="utf-8"))
    assert len(payload) == 1
    assert payload[0]["event_id"] == "EV_FUTURE"
    assert payload[0]["is_valid_opener"] is True
