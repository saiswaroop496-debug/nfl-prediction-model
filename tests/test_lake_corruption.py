"""End-to-end point-in-time integrity, team-normalization, and outcome-corruption tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_pred.config import DATA_DIR, TEAM_ALIASES
from nfl_pred.injuries import build_point_in_time_injury_features
from nfl_pred.player_features import (
    EXTERNAL_LAKE_DIR,
    PLAYER_FEATURE_COLS,
    build_player_week_features,
)


def test_player_features_point_in_time_no_leakage():
    """Verify Week 1 zero-prior invariant, strict w < W lagging, and OAK->LV / SD->LAC joins."""
    assert (EXTERNAL_LAKE_DIR / "player_week.parquet").exists()

    feat = build_player_week_features(min_season=2019)
    lake = pd.read_parquet(EXTERNAL_LAKE_DIR / "player_week.parquet")
    lake = lake[lake["season"] >= 2019].copy()

    # 1. No unnormalized team aliases remain
    bad_aliases = set(TEAM_ALIASES.keys())
    assert not (set(feat["team"].dropna().unique()) & bad_aliases)
    assert (feat["team"] == "LV").any()
    assert (feat["team"] == "LAC").any()

    # 2. Week 1 check across all seasons
    w1_feat = feat[feat["week"] == 1]
    assert len(w1_feat) > 0
    assert (w1_feat["games_played"] == 0).all(), "Week 1 games_played must all be 0.0"
    assert (
        w1_feat["std_targets"].isna() | (w1_feat["std_targets"] == 0)
    ).all(), "Week 1 std_targets must be NaN or 0 (no pre-kickoff stats)"

    # 3. Strict lagging audit for 2023-2024 across top targeted players
    for season in (2023, 2024):
        s_feat = feat[feat["season"] == season]
        s_lake = lake[lake["season"] == season]
        top_players = (
            s_lake.groupby("player_id")["targets"]
            .sum()
            .sort_values(ascending=False)
            .head(30)
            .index
        )
        for pid in top_players:
            p_feat = s_feat[s_feat["player_id"] == pid].sort_values("week")
            p_lake = s_lake[s_lake["player_id"] == pid].sort_values("week")
            lake_targets = dict(zip(p_lake["week"], p_lake["targets"]))
            for _, row in p_feat.iterrows():
                wk = int(row["week"])
                if wk == 1:
                    continue
                prior_targets = [
                    targets
                    for w, targets in lake_targets.items()
                    if w < wk and np.isfinite(targets)
                ]
                if not prior_targets:
                    continue
                expected_mean = float(np.mean(prior_targets))
                actual_std = float(row["std_targets"])
                if np.isfinite(actual_std):
                    assert abs(actual_std - expected_mean) < 1e-6, (
                        f"Leakage detected! Season {season} Week {wk} Player {pid}: "
                        f"feat={actual_std}, expected prior mean={expected_mean}"
                    )


def test_end_to_end_outcome_corruption_2024_week5_identical():
    """Corrupt ALL raw stats/outcomes for 2024 weeks >= 6 in memory and assert Week 5 is bit-identical."""
    pw = pd.read_parquet(EXTERNAL_LAKE_DIR / "player_week.parquet")
    sc = pd.read_parquet(EXTERNAL_LAKE_DIR / "snap_counts.parquet")
    inj = pd.read_parquet(EXTERNAL_LAKE_DIR / "injuries.parquet")
    ngs = pd.read_parquet(EXTERNAL_LAKE_DIR / "ngs_receiving.parquet")
    qbr = pd.read_parquet(EXTERNAL_LAKE_DIR / "qbr_week.parquet")
    sched = pd.read_parquet(DATA_DIR / "raw" / "schedules.parquet")

    # Restrict to 2023-2024 so prior-season (ps_*) and 2024 rolling/std features are fully exercised
    pw_sub = pw[pw["season"].isin([2023, 2024])].copy()
    sc_sub = sc[sc["season"].isin([2023, 2024])].copy()
    inj_sub = inj[inj["season"].isin([2023, 2024])].copy()
    ngs_sub = ngs[ngs["season"].isin([2023, 2024])].copy()
    qbr_sub = qbr[qbr["season"].isin([2023, 2024])].copy()
    sched_sub = sched[sched["season"].isin([2023, 2024])].copy()

    feat_clean = build_player_week_features(
        player_week=pw_sub,
        snap_counts=sc_sub,
        injuries=inj_sub,
        ngs_receiving=ngs_sub,
        qbr_week=qbr_sub,
        schedules=sched_sub,
        min_season=2024,
    )

    # Corrupt all raw stats/outcomes for season == 2024 and week >= 6
    pw_corrupt = pw_sub.copy()
    m_pw = (pw_corrupt["season"] == 2024) & (pw_corrupt["week"] >= 6)
    for col in (
        "targets",
        "carries",
        "receptions",
        "receiving_yards",
        "rushing_yards",
        "passing_yards",
        "attempts",
        "completions",
        "passing_tds",
        "rushing_tds",
        "receiving_tds",
        "passing_interceptions",
        "receiving_air_yards",
        "receiving_yards_after_catch",
        "fantasy_points",
        "fantasy_points_ppr",
        "target_share",
        "air_yards_share",
        "wopr",
        "receiving_epa",
        "rushing_epa",
        "passing_epa",
    ):
        if col in pw_corrupt.columns:
            pw_corrupt.loc[m_pw, col] = 9999

    sc_corrupt = sc_sub.copy()
    m_sc = (sc_corrupt["season"] == 2024) & (sc_corrupt["week"] >= 6)
    for col in ("offense_snaps", "offense_pct", "defense_snaps", "defense_pct"):
        if col in sc_corrupt.columns:
            sc_corrupt.loc[m_sc, col] = 999.0

    ngs_corrupt = ngs_sub.copy()
    m_ngs = (ngs_corrupt["season"] == 2024) & (ngs_corrupt["week"] >= 6)
    for col in (
        "avg_separation",
        "avg_cushion",
        "avg_yac_above_expectation",
        "catch_percentage",
        "percent_share_of_intended_air_yards",
    ):
        if col in ngs_corrupt.columns:
            ngs_corrupt.loc[m_ngs, col] = -999.0

    qbr_corrupt = qbr_sub.copy()
    m_qbr = (qbr_corrupt["season"] == 2024) & (qbr_corrupt["week_num"] >= 6)
    for col in ("qbr_total", "pts_added"):
        if col in qbr_corrupt.columns:
            qbr_corrupt.loc[m_qbr, col] = -999.0

    inj_corrupt = inj_sub.copy()
    m_inj = (inj_corrupt["season"] == 2024) & (inj_corrupt["week"] >= 6)
    inj_corrupt.loc[m_inj, "report_status"] = "Out"
    inj_corrupt.loc[m_inj, "practice_status"] = "Did Not Participate In Practice"

    feat_corrupt = build_player_week_features(
        player_week=pw_corrupt,
        snap_counts=sc_corrupt,
        injuries=inj_corrupt,
        ngs_receiving=ngs_corrupt,
        qbr_week=qbr_corrupt,
        schedules=sched_sub,
        min_season=2024,
    )

    w5_clean = (
        feat_clean[(feat_clean["season"] == 2024) & (feat_clean["week"] == 5)]
        .sort_values("player_id")
        .reset_index(drop=True)
    )
    w5_corrupt = (
        feat_corrupt[(feat_corrupt["season"] == 2024) & (feat_corrupt["week"] == 5)]
        .sort_values("player_id")
        .reset_index(drop=True)
    )

    assert len(w5_clean) > 0, "Vacuous test: w5_clean is empty!"
    assert len(w5_corrupt) > 0, "Vacuous test: w5_corrupt is empty!"
    assert len(w5_clean) == len(w5_corrupt)
    common_ids = set(w5_clean["player_id"]).intersection(set(w5_corrupt["player_id"]))
    assert len(common_ids) > 0, "Vacuous test: common player_id intersection is empty!"
    assert len(common_ids) >= 0.5 * len(w5_corrupt), "Vacuous test: intersection covers <50% of truncated slice!"
    assert (w5_clean["player_id"] == w5_corrupt["player_id"]).all()

    for col in PLAYER_FEATURE_COLS:
        np.testing.assert_allclose(
            w5_clean[col].to_numpy(dtype=float),
            w5_corrupt[col].to_numpy(dtype=float),
            rtol=0,
            atol=0,
            equal_nan=True,
            err_msg=f"Week 5 feature {col} changed under >= Week 6 corruption!",
        )


def test_injury_trajectories_and_pre_kickoff_filtering():
    """Verify practice_trajectory, snap_share_slope, and strict date_modified <= kickoff filtering."""
    sched = pd.DataFrame(
        [
            {
                "season": 2024,
                "week": w,
                "gameday": f"2024-09-{1 + 7 * (w - 1):02d}",
                "gametime": "13:00",
                "home_team": "LV",
                "away_team": "LAC",
            }
            for w in range(1, 5)
        ]
    )
    # Use OAK and SD aliases in snap_counts/injuries to verify normalization too
    snaps = pd.DataFrame(
        [
            {"season": 2024, "week": 1, "team": "OAK", "player": "Star WR", "offense_pct": 0.60, "defense_pct": 0.0},
            {"season": 2024, "week": 2, "team": "OAK", "player": "Star WR", "offense_pct": 0.75, "defense_pct": 0.0},
            {"season": 2024, "week": 3, "team": "OAK", "player": "Star WR", "offense_pct": 0.90, "defense_pct": 0.0},
        ]
    )
    inj = pd.DataFrame(
        [
            # Week 2 pre-kickoff DNP (from healthy 1.0 -> 0.0 => trajectory -1.0)
            {
                "season": 2024,
                "week": 2,
                "team": "OAK",
                "full_name": "Star WR",
                "position": "WR",
                "report_status": "Questionable",
                "practice_status": "Did Not Participate In Practice",
                "date_modified": pd.Timestamp("2024-09-07 18:00:00+00:00"),
            },
            # Week 3 pre-kickoff LP (0.0 -> 0.5 => trajectory +0.5)
            {
                "season": 2024,
                "week": 3,
                "team": "OAK",
                "full_name": "Star WR",
                "position": "WR",
                "report_status": "Questionable",
                "practice_status": "Limited Participation in Practice",
                "date_modified": pd.Timestamp("2024-09-14 18:00:00+00:00"),
            },
            # Week 4 POST-kickoff report (must be filtered out!)
            {
                "season": 2024,
                "week": 4,
                "team": "OAK",
                "full_name": "Star WR",
                "position": "WR",
                "report_status": "Out",
                "practice_status": "Did Not Participate In Practice",
                "date_modified": pd.Timestamp("2024-09-23 02:00:00+00:00"),
            },
        ]
    )
    impact_map, _ = build_point_in_time_injury_features(inj, snaps, schedules=sched)

    assert (2024, 2, "LV") in impact_map
    assert np.isclose(impact_map[(2024, 2, "LV")]["practice_trajectory"], -1.0)
    assert np.isclose(impact_map[(2024, 2, "LV")]["snap_share_slope"], 0.0)  # only 1 prior game

    assert (2024, 3, "LV") in impact_map
    assert np.isclose(impact_map[(2024, 3, "LV")]["practice_trajectory"], 0.5)
    assert np.isclose(impact_map[(2024, 3, "LV")]["snap_share_slope"], 0.15)  # 0.60 -> 0.75

    # Week 4 post-kickoff report must have been dropped
    assert (2024, 4, "LV") not in impact_map
