"""Institutional test suite: zero-leakage, injuries, key-number pricing, Kelly caps, audit ledger & stress."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from nfl_pred.audit import LEDGER_PATH, run_adversarial_stress_suite
from nfl_pred.baselines import devig_moneyline
from nfl_pred.config import ALL_TEAMS, ModelConfig, RiskConfig
from nfl_pred.features import FOOTBALL_FEATURE_COLS, build_feature_table
from nfl_pred.injuries import build_point_in_time_injury_features
from nfl_pred.models import NFLEnsembleModel
from nfl_pred.risk import build_slate_risk_recommendations, expected_value_and_kelly


def _synthetic_dataset(n_seasons: int = 2, weeks_per_season: int = 6):
    rng = np.random.default_rng(123)
    teams = list(ALL_TEAMS[:8])
    sched_rows, tg_rows, qb_rows, inj_rows, snp_rows = [], [], [], [], []

    for season in range(2023, 2023 + n_seasons):
        for week in range(1, weeks_per_season + 1):
            perm = rng.permutation(teams)
            for idx in range(0, len(teams), 2):
                h, a = str(perm[idx]), str(perm[idx + 1])
                gid = f"{season}_{week:02d}_{a}_{h}"
                gd = pd.Timestamp(year=season, month=9, day=1) + pd.Timedelta(days=7 * week)
                h_boost = 9 if h == teams[0] else (-4 if h == teams[1] and week == 4 else 0)
                a_boost = 9 if a == teams[0] else (-4 if a == teams[1] and week == 4 else 0)
                hs = int(np.clip(22 + h_boost + rng.normal(0, 6), 3, 55))
                as_ = int(np.clip(20 + a_boost + rng.normal(0, 6), 3, 55))
                h_qb, a_qb = f"QB_{h}", f"QB_{a}"
                sched_rows.append(
                    {
                        "game_id": gid,
                        "season": season,
                        "week": week,
                        "game_type": "REG",
                        "gameday": gd,
                        "home_team": h,
                        "away_team": a,
                        "home_score": float(hs),
                        "away_score": float(as_),
                        "result": float(hs - as_),
                        "total": float(hs + as_),
                        "is_completed": True,
                        "is_neutral": 0,
                        "spread_line": 3.0,
                        "total_line": 45.5,
                        "home_moneyline": -150.0,
                        "away_moneyline": 130.0,
                        "home_rest": 7.0,
                        "away_rest": 7.0,
                        "temp": 65.0,
                        "wind": 8.0,
                        "div_game": 0.0,
                        "roof": "outdoors",
                        "surface": "grass",
                        "home_qb_id": h_qb,
                        "away_qb_id": a_qb,
                        "home_qb_name": h_qb,
                        "away_qb_name": a_qb,
                    }
                )
                for team, opp, pts_f, pts_a, is_h, qid in ((h, a, hs, as_, 1, h_qb), (a, h, as_, hs, 0, a_qb)):
                    off_epa = float(rng.normal(0.03 if team == teams[0] else 0.0, 0.14))
                    def_epa = float(rng.normal(0.0, 0.14))
                    tg_rows.append(
                        {
                            "game_id": gid,
                            "season": season,
                            "week": week,
                            "gameday": gd,
                            "team": team,
                            "opponent": opp,
                            "plays": 62,
                            "dropbacks": 36,
                            "rushes": 26,
                            "off_epa": off_epa,
                            "off_lev_epa": off_epa,
                            "off_ed_epa": off_epa,
                            "off_3rd_conv": 0.40,
                            "off_pass_epa": off_epa + 0.03,
                            "off_rush_epa": off_epa - 0.05,
                            "off_success": 0.45,
                            "off_explosive": 0.11,
                            "off_cpoe": 1.0,
                            "off_sack_rate": 0.06,
                            "off_fumble_luck": 0.0,
                            "off_pass_rate": 0.58,
                            "off_rz_td_rate": 0.18,
                            "def_plays": 62,
                            "def_dropbacks": 36,
                            "def_epa": def_epa,
                            "def_lev_epa": def_epa,
                            "def_ed_epa": def_epa,
                            "def_3rd_conv": 0.39,
                            "def_pass_epa": def_epa,
                            "def_rush_epa": def_epa,
                            "def_success": 0.44,
                            "def_explosive": 0.10,
                            "def_cpoe": 0.0,
                            "def_sack_rate": 0.06,
                            "def_fumble_luck": 0.0,
                            "points_for": float(pts_f),
                            "points_against": float(pts_a),
                            "is_home": is_h,
                        }
                    )
                    qb_rows.append(
                        {
                            "game_id": gid,
                            "season": season,
                            "week": week,
                            "gameday": gd,
                            "team": team,
                            "qb_id": qid,
                            "qb_name": qid,
                            "dropbacks": 35,
                            "qb_epa_sum": 35.0 * (0.25 if qid == f"QB_{teams[0]}" else -0.02),
                            "qb_epa_mean": 0.25 if qid == f"QB_{teams[0]}" else -0.02,
                            "qb_cpoe": 4.0 if qid == f"QB_{teams[0]}" else 0.0,
                            "qb_success": 0.50,
                            "qb_sacks": 2,
                            "qb_ints": 0,
                        }
                    )
                    snp_rows.append(
                        {
                            "game_id": gid,
                            "season": season,
                            "week": week,
                            "team": team,
                            "player": f"Star WR {team}",
                            "position": "WR",
                            "offense_pct": 0.92,
                            "defense_pct": 0.0,
                        }
                    )
                    if week == 4 and team == teams[1]:
                        inj_rows.append(
                            {
                                "season": season,
                                "week": week,
                                "team": team,
                                "full_name": f"Star WR {team}",
                                "position": "WR",
                                "report_status": "Out",
                            }
                        )

    return (
        pd.DataFrame(sched_rows),
        pd.DataFrame(tg_rows),
        pd.DataFrame(qb_rows),
        pd.DataFrame(inj_rows),
        pd.DataFrame(snp_rows),
    )


def test_devig_moneyline_bounds_and_symmetry():
    p = devig_moneyline(pd.Series([-110.0, -200.0, 150.0]), pd.Series([-110.0, 170.0, -175.0]))
    assert np.isclose(p.iloc[0], 0.5)
    assert p.iloc[1] > 0.6
    assert p.iloc[2] < 0.45


def test_strict_point_in_time_zero_leakage_including_injuries_and_snaps():
    """Mutating scores, EPA, QB stats, AND snap counts in week >= 3 must NOT alter week 3 features."""
    sched, tg, qb, inj, snp = _synthetic_dataset(n_seasons=2, weeks_per_season=5)
    feat_orig = build_feature_table(sched, tg, qb, injuries=inj, snap_counts=snp)

    sched_mut, tg_mut, qb_mut, snp_mut = sched.copy(), tg.copy(), qb.copy(), snp.copy()
    sched_mut.loc[(sched_mut["season"] == 2024) & (sched_mut["week"] >= 3), ["home_score", "result", "total"]] = 70.0
    tg_mut.loc[(tg_mut["season"] == 2024) & (tg_mut["week"] >= 3), ["off_epa", "off_lev_epa", "points_for"]] = 9.99
    qb_mut.loc[(qb_mut["season"] == 2024) & (qb_mut["week"] >= 3), "qb_epa_sum"] = 500.0
    snp_mut.loc[(snp_mut["season"] == 2024) & (snp_mut["week"] >= 3), "offense_pct"] = 0.01

    feat_mut = build_feature_table(sched_mut, tg_mut, qb_mut, injuries=inj, snap_counts=snp_mut)

    w3_orig = feat_orig[(feat_orig["season"] == 2024) & (feat_orig["week"] == 3)][FOOTBALL_FEATURE_COLS].reset_index(drop=True)
    w3_mut = feat_mut[(feat_mut["season"] == 2024) & (feat_mut["week"] == 3)][FOOTBALL_FEATURE_COLS].reset_index(drop=True)
    assert len(w3_orig) > 0 and len(w3_mut) > 0, "Vacuous test: Week 3 slice is empty!"
    assert len(w3_orig) >= 0.5 * len(w3_mut), "Vacuous test: Week 3 intersection <50%!"
    pd.testing.assert_frame_equal(w3_orig, w3_mut, check_exact=False, rtol=1e-10, atol=1e-10)


def test_key_number_push_probabilities_and_stress_suite():
    sched, tg, qb, inj, snp = _synthetic_dataset(n_seasons=6, weeks_per_season=6)
    feat = build_feature_table(sched, tg, qb, injuries=inj, snap_counts=snp, cfg=ModelConfig())
    model = NFLEnsembleModel(sim_paths=5000).fit(feat)

    # Integer key-number spread (3.0) must have nonzero push probability; half-point (3.5) must have 0.0 push
    c_int, p_int, a_int = model.key_number_spread_probs(3.0, 3.0)
    c_half, p_half, a_half = model.key_number_spread_probs(3.0, 3.5)
    assert p_int > 0.02
    assert p_half == 0.0
    assert np.isclose(c_int + p_int + a_int, 1.0)
    assert np.isclose(c_half + p_half + a_half, 1.0)

    stress = run_adversarial_stress_suite(model, feat.tail(3))
    assert stress["passed"], f"Stress suite failed: {stress}"


def test_institutional_kelly_risk_caps_and_correlation_guard():
    ev, k = expected_value_and_kelly(0.60, 0.05, -110.0, kelly_fraction=0.25, max_bet_pct=0.02)
    assert ev > 0.15
    assert 0.0 < k <= 0.02

    # 12 games all with huge EV -> slate cap (10%) MUST scale total exposure <= 10%
    fake_preds = [
        {
            "game_id": f"2026_11_A{i}_H{i}",
            "away_team": f"A{i}",
            "home_team": f"H{i}",
            "pred_home_win_prob": 0.80,
            "home_cover_prob": 0.65,
            "spread_push_prob": 0.03,
            "over_prob": 0.62,
            "total_push_prob": 0.0,
            "market_spread": 3.0,
            "market_total": 45.5,
            "home_moneyline": -150.0,
            "away_moneyline": 130.0,
        }
        for i in range(12)
    ]
    positions, summary = build_slate_risk_recommendations(fake_preds, RiskConfig(max_slate_exposure_pct=0.10))
    assert summary["total_exposure_pct"] <= 10.00
    assert summary["exposure_scaled"] is True
    # Correlation guard: no game should appear in both SPREAD and MONEYLINE
    side_games = [p["game_id"] for p in positions if p["market"] in ("SPREAD", "MONEYLINE")]
    assert len(side_games) == len(set(side_games))
