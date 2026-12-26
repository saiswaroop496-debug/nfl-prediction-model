"""Zero-leakage, finiteness, and signal correctness tests for Priority 2 feature upgrades."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_pred.config import ALL_TEAMS, ModelConfig
from nfl_pred.features import (
    FOOTBALL_FEATURE_COLS,
    _fit_opponent_adjusted_ratings,
    build_feature_table,
)


def _make_synthetic_data(n_seasons: int = 2, weeks_per_season: int = 6):
    rng = np.random.default_rng(77)
    teams = list(ALL_TEAMS[:8])
    sched_rows, tg_rows, qb_rows = [], [], []

    for season in range(2023, 2023 + n_seasons):
        for week in range(1, weeks_per_season + 1):
            perm = rng.permutation(teams)
            for idx in range(0, len(teams), 2):
                h, a = str(perm[idx]), str(perm[idx + 1])
                gid = f"{season}_{week:02d}_{a}_{h}"
                gd = pd.Timestamp(year=season, month=9, day=1) + pd.Timedelta(days=7 * week)
                hs = float(int(np.clip(22 + rng.normal(0, 7), 3, 55)))
                as_ = float(int(np.clip(20 + rng.normal(0, 7), 3, 55)))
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
                        "home_score": hs,
                        "away_score": as_,
                        "result": hs - as_,
                        "total": hs + as_,
                        "is_completed": True,
                        "is_neutral": 0,
                        "spread_line": 2.5,
                        "total_line": 44.5,
                        "home_moneyline": -135.0,
                        "away_moneyline": 115.0,
                        "home_rest": 7.0,
                        "away_rest": 7.0,
                        "temp": 64.0,
                        "wind": 7.0,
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
                    off_epa = float(rng.normal(0.05 if team == teams[0] else 0.0, 0.14))
                    def_epa = float(rng.normal(0.0, 0.14))
                    ints = int(rng.integers(0, 3))
                    fumbles = int(rng.integers(0, 3))
                    fumbles_lost = int(rng.integers(0, fumbles + 1))
                    tg_rows.append(
                        {
                            "game_id": gid,
                            "season": season,
                            "week": week,
                            "gameday": gd,
                            "team": team,
                            "opponent": opp,
                            "plays": 64,
                            "dropbacks": 35,
                            "rushes": 29,
                            "off_epa": off_epa,
                            "off_lev_epa": off_epa,
                            "off_ed_epa": off_epa,
                            "off_3rd_conv": 0.40,
                            "off_pass_epa": off_epa + 0.04,
                            "off_rush_epa": off_epa - 0.04,
                            "off_success": float(np.clip(0.44 + 0.25 * off_epa, 0.2, 0.7)),
                            "off_explosive": float(np.clip(0.11 + 0.10 * off_epa, 0.02, 0.3)),
                            "off_cpoe": 0.5,
                            "off_sack_rate": 0.06,
                            "off_ints": ints,
                            "off_fumbles": fumbles,
                            "off_fumbles_lost": fumbles_lost,
                            "off_fumble_luck": float(fumbles_lost - 0.5 * fumbles),
                            "off_pass_rate": 0.55,
                            "off_rz_td_rate": 0.17,
                            "def_plays": 64,
                            "def_dropbacks": 35,
                            "def_epa": def_epa,
                            "def_lev_epa": def_epa,
                            "def_ed_epa": def_epa,
                            "def_3rd_conv": 0.39,
                            "def_pass_epa": def_epa,
                            "def_rush_epa": def_epa,
                            "def_success": 0.44,
                            "def_explosive": 0.11,
                            "def_cpoe": 0.0,
                            "def_sack_rate": 0.06,
                            "def_fumble_luck": 0.0,
                            "def_ints": 1,
                            "points_for": pts_f,
                            "points_against": pts_a,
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
                            "qb_epa_sum": off_epa * 35.0,
                            "qb_epa_mean": off_epa,
                            "qb_cpoe": 0.5,
                            "qb_success": 0.45,
                            "qb_sacks": 2,
                            "qb_ints": ints,
                        }
                    )

    return pd.DataFrame(sched_rows), pd.DataFrame(tg_rows), pd.DataFrame(qb_rows)


def test_new_features_registered_and_finite():
    sched, tg, qb = _make_synthetic_data(n_seasons=2, weeks_per_season=6)
    cfg = ModelConfig(ridge_alpha=40.0)
    feats = build_feature_table(sched, tg, qb, cfg=cfg)

    expected_new = [
        "adj_clean_pass_epa",
        "adj_clean_net_epa_diff",
        "adj_sr_diff",
        "adj_expl_diff",
        "epa_sr_gap_diff",
        "inj_practice_traj_diff",
        "inj_snap_slope_diff",
    ]
    for col in expected_new:
        assert col in FOOTBALL_FEATURE_COLS, f"{col} missing from FOOTBALL_FEATURE_COLS"
        assert col in feats.columns, f"{col} missing from built feature table"

    # All football features must be strictly finite on every row
    vals = feats[FOOTBALL_FEATURE_COLS].to_numpy(dtype=float)
    assert np.all(np.isfinite(vals)), "Non-finite values found in FOOTBALL_FEATURE_COLS"


def test_clean_pass_epa_strips_interceptions_and_fumble_luck():
    sched, tg, _ = _make_synthetic_data(n_seasons=2, weeks_per_season=6)
    tg = tg.copy()
    tg["gameday"] = pd.to_datetime(tg["gameday"])
    ref_date = tg["gameday"].max() + pd.Timedelta(days=7)
    cfg = ModelConfig(ridge_alpha=20.0)

    # Zero out ints and fumble luck vs inject high ints for team 0
    tg_zero = tg.copy()
    tg_zero["off_ints"] = 0
    tg_zero["off_fumble_luck"] = 0.0

    tg_int = tg_zero.copy()
    t0_mask = tg_int["team"] == ALL_TEAMS[0]
    tg_int.loc[t0_mask, "off_ints"] = 2
    # Raw off_pass_epa depressed by -4.2 * 2 / 35
    tg_int.loc[t0_mask, "off_pass_epa"] = tg_int.loc[t0_mask, "off_pass_epa"] - (4.2 * 2.0 / 35.0)

    r_zero = _fit_opponent_adjusted_ratings(tg_zero, ref_date, cfg)
    r_int = _fit_opponent_adjusted_ratings(tg_int, ref_date, cfg)

    # Raw off_pass_epa drops for team 0, while clean_pass_epa stays invariant
    assert r_int[ALL_TEAMS[0]]["off_pass_epa"] < r_zero[ALL_TEAMS[0]]["off_pass_epa"] - 0.03
    assert np.isclose(
        r_int[ALL_TEAMS[0]]["off_clean_pass_epa"],
        r_zero[ALL_TEAMS[0]]["off_clean_pass_epa"],
        atol=1e-6,
    )


def test_zero_leakage_future_corruption_invariant():
    sched, tg, qb = _make_synthetic_data(n_seasons=2, weeks_per_season=6)
    cfg = ModelConfig(ridge_alpha=40.0)
    base_feats = build_feature_table(sched, tg, qb, cfg=cfg)

    # Corrupt all outcomes and stats for season 2024, weeks >= 5
    sched_c = sched.copy()
    tg_c = tg.copy()
    qb_c = qb.copy()
    s_mask = (sched_c["season"] == 2024) & (sched_c["week"] >= 5)
    t_mask = (tg_c["season"] == 2024) & (tg_c["week"] >= 5)
    q_mask = (qb_c["season"] == 2024) & (qb_c["week"] >= 5)

    sched_c.loc[s_mask, ["home_score", "away_score", "result", "total"]] = 999.0
    tg_c.loc[t_mask, ["off_epa", "off_pass_epa", "off_success", "off_explosive", "off_fumble_luck"]] = 9.9
    tg_c.loc[t_mask, "off_ints"] = 9
    qb_c.loc[q_mask, ["qb_epa_sum", "qb_epa_mean"]] = 9.9

    corrupt_feats = build_feature_table(sched_c, tg_c, qb_c, cfg=cfg)

    early_base = base_feats[(base_feats["season"] < 2024) | ((base_feats["season"] == 2024) & (base_feats["week"] < 5))]
    early_corr = corrupt_feats[(corrupt_feats["season"] < 2024) | ((corrupt_feats["season"] == 2024) & (corrupt_feats["week"] < 5))]
    common_games = early_base["game_id"].isin(early_corr["game_id"])
    assert len(early_base) > 0 and len(early_corr) > 0, "Vacuous test: early slice is empty!"
    assert int(common_games.sum()) >= 0.5 * len(early_corr), "Vacuous test: intersection <50% of early slice!"

    np.testing.assert_allclose(
        early_base[FOOTBALL_FEATURE_COLS].to_numpy(dtype=float),
        early_corr[FOOTBALL_FEATURE_COLS].to_numpy(dtype=float),
        rtol=0.0,
        atol=0.0,
    )
