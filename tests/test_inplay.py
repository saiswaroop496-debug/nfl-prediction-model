"""Unit tests for the live in-play conditional prediction engine and report None-safety."""

from __future__ import annotations

import pandas as pd

from nfl_pred.inplay import (
    compute_inplay_projection,
    compute_remaining_fraction,
    estimate_possession_ep,
)
from nfl_pred.report import render_html_report


def test_remaining_fraction_monotonic_and_bounds() -> None:
    assert compute_remaining_fraction(1, 900.0, state="pre") == 1.0
    assert compute_remaining_fraction(4, 0.0, state="post") == 0.0
    f_q2 = compute_remaining_fraction(2, 462.0, state="in")  # 7:42 2nd qtr
    f_q4 = compute_remaining_fraction(4, 120.0, state="in")  # 2:00 4th qtr
    assert abs(f_q2 - (2262.0 / 3600.0)) < 1e-6
    assert 0.0 < f_q4 < f_q2 < 1.0


def test_inplay_monotonicity_in_lead_and_clock() -> None:
    # Pre-kickoff (f=1.0) matches pregame distribution
    pre = compute_inplay_projection(
        pregame_margin=3.5,
        pregame_total=45.5,
        home_score=0,
        away_score=0,
        frac_remaining=1.0,
        market_spread=3.0,
    )
    assert pre["live_margin"] == 3.5
    assert pre["live_home_win_prob"] > 0.58

    # Leading by 11 at halftime -> higher win probability than pregame, further rises late in Q4
    half = compute_inplay_projection(3.5, 45.5, home_score=17, away_score=6, frac_remaining=0.50, market_spread=3.0)
    late = compute_inplay_projection(3.5, 45.5, home_score=17, away_score=6, frac_remaining=0.10, market_spread=3.0)
    assert half["live_home_win_prob"] > pre["live_home_win_prob"]
    assert late["live_home_win_prob"] > half["live_home_win_prob"]
    assert half["live_home_score_proj"] >= 17.0
    assert half["live_away_score_proj"] >= 6.0


def test_inplay_possession_ep_and_final_settlement() -> None:
    ep_h = estimate_possession_ep("home", yards_to_goal=5.0, down=1, distance=5.0)
    ep_a = estimate_possession_ep("away", yards_to_goal=5.0, down=1, distance=5.0)
    assert ep_h > 4.0 and ep_a == -ep_h

    fin = compute_inplay_projection(
        pregame_margin=-3.0,
        pregame_total=44.0,
        home_score=24,
        away_score=20,
        frac_remaining=0.0,
        market_spread=3.5,
        market_total=44.0,
    )
    assert fin["live_home_win_prob"] == 1.0
    assert fin["live_home_cover_prob"] == 1.0  # 24-20 = +4 > +3.5
    assert fin["live_over_prob"] == 0.5        # 24+20 = 44 == 44.0 push


def test_render_html_report_handles_none_market_lines(tmp_path, monkeypatch) -> None:
    """Week 17/18 matches without market spreads (None cover/push probs) must render without TypeError."""
    import nfl_pred.report as rep

    monkeypatch.setattr(rep, "REPORTS_DIR", tmp_path)
    sample = [
        {
            "game_id": "2026_18_ATL_CAR",
            "season": 2026,
            "week": 18,
            "gameday": "2027-01-10",
            "gametime": "13:00",
            "away_team": "ATL",
            "home_team": "CAR",
            "away_qb_name": "QB1",
            "home_qb_name": "QB2",
            "pred_home_win_prob": 0.766,
            "pred_margin": 8.5,
            "pred_total": 46.4,
            "pred_home_score": 27.5,
            "pred_away_score": 18.9,
            "margin_p05": -13.5,
            "margin_p95": 30.5,
            "total_p05": 24.4,
            "total_p95": 68.4,
            "home_cover_prob": None,
            "spread_push_prob": None,
            "over_prob": None,
            "total_push_prob": None,
            "market_spread": None,
            "market_total": None,
            "actual_home_score": None,
            "actual_away_score": None,
            "top_drivers": [],
        }
    ]
    out = render_html_report(sample, backtest_summary=None)
    html_txt = out.read_text(encoding="utf-8")
    assert "Odds Pending" in html_txt
    assert "2026_18_ATL_CAR" in html_txt
    assert "espn.com/apis/site/v2/sports/football/nfl/scoreboard" in html_txt


def test_compute_clv_ignores_post_kickoff_and_live_snapshots() -> None:
    """Post-kickoff / live in-progress odds snapshots must NEVER enter CLV calculations."""
    from nfl_pred.espn_odds import compute_line_movement_and_clv

    odds_hist = pd.DataFrame(
        [
            {
                "snapshot_at": "2026-12-23T15:00:00+00:00",
                "season": 2026,
                "week": 16,
                "home_team": "DAL",
                "away_team": "JAX",
                "spread": 3.5,
                "over_under": 55.5,
                "status": "STATUS_SCHEDULED",
                "game_date_utc": "2026-12-28T01:15Z",
            },
            # Post-kickoff / live spike — MUST be ignored!
            {
                "snapshot_at": "2026-12-28T02:15:00+00:00",
                "season": 2026,
                "week": 16,
                "home_team": "DAL",
                "away_team": "JAX",
                "spread": -14.5,
                "over_under": 48.5,
                "status": "STATUS_IN_PROGRESS",
                "game_date_utc": "2026-12-28T01:15Z",
            },
        ]
    )
    res = compute_line_movement_and_clv(odds_hist)
    assert len(res["matchups"]) == 1
    assert res["matchups"][0]["current_spread"] == 3.5
    assert res["matchups"][0]["spread_move"] == 0.0

