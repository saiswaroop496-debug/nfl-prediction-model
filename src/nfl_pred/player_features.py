"""Strictly point-in-time in-repo player-week feature generator from raw lake tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nfl_pred.config import DATA_DIR, TEAM_ALIASES, normalize_team
from nfl_pred.injuries import (
    _build_kickoff_map,
    _filter_pre_kickoff_injuries,
    _norm_name,
    compute_player_injury_and_snap_trajectories,
)

EXTERNAL_LAKE_DIR = DATA_DIR / "external_lake" / "nfl_model" / "data" / "lake"

INJ_STATUS_NUM_MAP: dict[str, float] = {
    "out": 1.0,
    "doubtful": 0.78,
    "questionable": 0.25,
    "ir": 1.0,
    "pup": 1.0,
}

STAT_COLS: list[str] = [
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
    "tds_total",
    "passing_interceptions",
    "receiving_air_yards",
    "receiving_yards_after_catch",
    "fantasy_points",
    "fantasy_points_ppr",
    "fantasy_half",
    "offense_snaps",
    "offense_pct",
    "target_share",
    "air_yards_share",
    "wopr",
    "receiving_epa",
    "rushing_epa",
    "passing_epa",
    "qbr_total",
    "qbr_pts_added",
    "ngs_receiving_avg_separation",
    "ngs_receiving_avg_cushion",
    "ngs_receiving_avg_yac_above_expectation",
    "ngs_receiving_catch_percentage",
    "ngs_receiving_percent_share_of_intended_air_yards",
]

PLAYER_FEATURE_COLS: list[str] = (
    [
        "games_played",
        "ps_games",
        "inj_status_num",
        "practice_score",
        "practice_trajectory",
        "snap_share_slope",
    ]
    + [f"std_{c}" for c in STAT_COLS]
    + [f"r4_{c}" for c in STAT_COLS]
    + [f"ps_{c}" for c in STAT_COLS]
)


def _normalize_lake_teams(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = out[col].map(normalize_team)
    return out


def load_raw_lake_tables(lake_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load raw lake parquet tables and normalize team codes at the lake boundary."""
    base = lake_dir or EXTERNAL_LAKE_DIR
    pw = pd.read_parquet(base / "player_week.parquet")
    sc = pd.read_parquet(base / "snap_counts.parquet")
    inj = pd.read_parquet(base / "injuries.parquet")
    ngs = pd.read_parquet(base / "ngs_receiving.parquet")
    qbr = pd.read_parquet(base / "qbr_week.parquet")

    return {
        "player_week": _normalize_lake_teams(pw, ("team", "opponent_team")),
        "snap_counts": _normalize_lake_teams(sc, ("team", "opponent")),
        "injuries": _normalize_lake_teams(inj, ("team",)),
        "ngs_receiving": _normalize_lake_teams(ngs, ("team_abbr",)),
        "qbr_week": _normalize_lake_teams(qbr, ("team_abb", "opp_abb")),
    }


def _assert_join_completeness(
    pw: pd.DataFrame,
    merged: pd.DataFrame,
    snap_counts: pd.DataFrame,
    stage: str,
) -> None:
    """Assert zero row drops and verify OAK->LV / SD->LAC team normalization preserved joins."""
    if len(merged) != len(pw):
        raise AssertionError(
            f"Join completeness failure at {stage}: expected {len(pw)} rows, got {len(merged)}"
        )

    bad_aliases = set(TEAM_ALIASES.keys())
    found_bad = set(merged["team"].dropna().unique()) & bad_aliases
    if found_bad:
        raise AssertionError(f"Unnormalized team aliases found after lake boundary: {sorted(found_bad)}")

    if stage == "snap_counts" and "offense_snaps" in merged.columns:
        for reloc_team in ("LV", "LAC"):
            pw_has = (merged["team"] == reloc_team).any()
            sc_has = (snap_counts["team"] == reloc_team).any()
            if pw_has and sc_has:
                sub = merged[merged["team"] == reloc_team]
                match_rate = float(sub["offense_snaps"].notna().mean())
                if match_rate < 0.70:
                    raise AssertionError(
                        f"Relocated team {reloc_team} snap_counts join completeness too low: {match_rate:.3f}"
                    )


def build_player_week_features(
    player_week: pd.DataFrame | None = None,
    snap_counts: pd.DataFrame | None = None,
    injuries: pd.DataFrame | None = None,
    ngs_receiving: pd.DataFrame | None = None,
    qbr_week: pd.DataFrame | None = None,
    schedules: pd.DataFrame | None = None,
    lake_dir: Path | None = None,
    min_season: int | None = None,
) -> pd.DataFrame:
    """Build strictly point-in-time player-week features from raw lake tables.

    All rolling (r4_*) and season-to-date (std_*) features for week W are computed
    strictly from weeks w < W. Prior-season (ps_*) features come strictly from season - 1.
    Injury reports are filtered strictly pre-kickoff via `date_modified`.
    """
    base = lake_dir or EXTERNAL_LAKE_DIR

    pw = pd.read_parquet(base / "player_week.parquet") if player_week is None else player_week
    sc = pd.read_parquet(base / "snap_counts.parquet") if snap_counts is None else snap_counts
    inj = pd.read_parquet(base / "injuries.parquet") if injuries is None else injuries
    ngs = pd.read_parquet(base / "ngs_receiving.parquet") if ngs_receiving is None else ngs_receiving
    qbr = pd.read_parquet(base / "qbr_week.parquet") if qbr_week is None else qbr_week

    # Normalize team codes at the lake boundary
    pw = _normalize_lake_teams(pw, ("team", "opponent_team"))
    sc = _normalize_lake_teams(sc, ("team", "opponent"))
    inj = _normalize_lake_teams(inj, ("team",))
    ngs = _normalize_lake_teams(ngs, ("team_abbr",))
    qbr = _normalize_lake_teams(qbr, ("team_abb", "opp_abb"))

    if min_season is not None:
        # Keep min_season - 1 so ps_* features are populated for min_season
        pw = pw[pw["season"] >= (min_season - 1)].copy()
        sc = sc[sc["season"] >= (min_season - 1)].copy()
        inj = inj[inj["season"] >= (min_season - 1)].copy()
        ngs = ngs[ngs["season"] >= (min_season - 1)].copy()
        qbr = qbr[qbr["season"] >= (min_season - 1)].copy()

    pw = pw.dropna(subset=["player_id"]).copy()
    pw["season"] = pw["season"].astype(int)
    pw["week"] = pw["week"].astype(int)
    pw["_name_key"] = pw["player_display_name"].map(_norm_name)

    # 1. Join snap_counts on (season, week, team, _name_key)
    sc_prep = sc.copy()
    sc_prep["season"] = pd.to_numeric(sc_prep["season"], errors="coerce")
    sc_prep["week"] = pd.to_numeric(sc_prep["week"], errors="coerce")
    sc_prep = sc_prep.dropna(subset=["season", "week", "team"]).copy()
    sc_prep["season"] = sc_prep["season"].astype(int)
    sc_prep["week"] = sc_prep["week"].astype(int)
    sc_prep["_name_key"] = sc_prep["player"].map(_norm_name)
    sc_cols = ["season", "week", "team", "_name_key", "offense_snaps", "offense_pct"]
    sc_dedup = (
        sc_prep[sc_cols]
        .sort_values("offense_snaps", ascending=False)
        .drop_duplicates(subset=["season", "week", "team", "_name_key"], keep="first")
    )
    merged = pw.merge(sc_dedup, on=["season", "week", "team", "_name_key"], how="left")
    _assert_join_completeness(pw, merged, sc_prep, "snap_counts")

    # 2. Join ngs_receiving on (season, week, player_id == player_gsis_id)
    ngs_prep = ngs.copy()
    ngs_prep["season"] = pd.to_numeric(ngs_prep["season"], errors="coerce")
    ngs_prep["week"] = pd.to_numeric(ngs_prep["week"], errors="coerce")
    ngs_prep = ngs_prep.dropna(subset=["season", "week", "player_gsis_id"]).copy()
    ngs_prep["season"] = ngs_prep["season"].astype(int)
    ngs_prep["week"] = ngs_prep["week"].astype(int)
    ngs_rename = {
        "player_gsis_id": "player_id",
        "avg_separation": "ngs_receiving_avg_separation",
        "avg_cushion": "ngs_receiving_avg_cushion",
        "avg_yac_above_expectation": "ngs_receiving_avg_yac_above_expectation",
        "catch_percentage": "ngs_receiving_catch_percentage",
        "percent_share_of_intended_air_yards": "ngs_receiving_percent_share_of_intended_air_yards",
    }
    ngs_sub = (
        ngs_prep[list(ngs_rename.keys()) + ["season", "week"]]
        .rename(columns=ngs_rename)
        .drop_duplicates(subset=["season", "week", "player_id"], keep="first")
    )
    merged = merged.merge(ngs_sub, on=["season", "week", "player_id"], how="left")
    _assert_join_completeness(pw, merged, sc_prep, "ngs_receiving")

    # 3. Join qbr_week (Regular -> REG on week_num; Playoffs -> POST mapped in order)
    qbr_prep = qbr.copy()
    qbr_prep["season"] = pd.to_numeric(qbr_prep["season"], errors="coerce")
    qbr_prep["week_num"] = pd.to_numeric(qbr_prep["week_num"], errors="coerce")
    qbr_prep = qbr_prep.dropna(subset=["season", "week_num", "team_abb"]).copy()
    qbr_prep["season"] = qbr_prep["season"].astype(int)
    qbr_prep["week_num"] = qbr_prep["week_num"].astype(int)
    qbr_prep["team"] = qbr_prep["team_abb"]
    qbr_prep["_name_key"] = qbr_prep["name_display"].map(_norm_name)
    qbr_reg = qbr_prep[qbr_prep["season_type"] == "Regular"].copy()
    qbr_reg["week"] = qbr_reg["week_num"]
    qbr_reg_sub = (
        qbr_reg[["season", "week", "team", "_name_key", "qbr_total", "pts_added"]]
        .rename(columns={"pts_added": "qbr_pts_added"})
        .drop_duplicates(subset=["season", "week", "team", "_name_key"], keep="first")
    )
    merged = merged.merge(qbr_reg_sub, on=["season", "week", "team", "_name_key"], how="left")
    _assert_join_completeness(pw, merged, sc_prep, "qbr_week")

    # 4. Derived raw stats before strict lagging
    for col in ("passing_tds", "rushing_tds", "receiving_tds", "receptions", "fantasy_points"):
        if col not in merged.columns:
            merged[col] = 0.0
    merged["tds_total"] = (
        merged["passing_tds"].fillna(0.0)
        + merged["rushing_tds"].fillna(0.0)
        + merged["receiving_tds"].fillna(0.0)
    )
    merged["fantasy_half"] = merged["fantasy_points"].fillna(0.0) + 0.5 * merged["receptions"].fillna(0.0)

    # 5. Strictly pre-kickoff injury report status & point-in-time trajectories
    kickoff_map = _build_kickoff_map(schedules)
    inj_prep = inj.copy()
    inj_prep["season"] = pd.to_numeric(inj_prep["season"], errors="coerce")
    inj_prep["week"] = pd.to_numeric(inj_prep["week"], errors="coerce")
    inj_prep = inj_prep.dropna(subset=["season", "week", "team"]).copy()
    inj_prep["season"] = inj_prep["season"].astype(int)
    inj_prep["week"] = inj_prep["week"].astype(int)
    inj_prep = _filter_pre_kickoff_injuries(inj_prep, kickoff_map)
    inj_prep["_name_key"] = inj_prep["full_name"].map(_norm_name)
    if "date_modified" in inj_prep.columns:
        inj_prep["_dm"] = pd.to_datetime(inj_prep["date_modified"], utc=True, errors="coerce")
        inj_prep = inj_prep.sort_values("_dm", ascending=True, na_position="first")
    inj_dedup = inj_prep.drop_duplicates(subset=["season", "week", "team", "_name_key"], keep="last")
    inj_cols = ["season", "week", "team", "_name_key", "report_status", "practice_status", "report_primary_injury"]
    inj_sub = inj_dedup[[c for c in inj_cols if c in inj_dedup.columns]].rename(
        columns={
            "report_status": "inj_report_status",
            "practice_status": "inj_practice_status",
            "report_primary_injury": "inj_primary",
        }
    )
    merged = merged.merge(inj_sub, on=["season", "week", "team", "_name_key"], how="left")
    _assert_join_completeness(pw, merged, sc_prep, "injuries")

    merged["inj_status_num"] = (
        merged["inj_report_status"].fillna("").astype(str).str.lower().str.strip().map(INJ_STATUS_NUM_MAP).fillna(0.0)
    )

    traj_df = compute_player_injury_and_snap_trajectories(inj_prep, sc_prep, schedules=schedules)
    if not traj_df.empty:
        traj_sub = traj_df[
            ["season", "week", "team", "name_key", "practice_score", "practice_trajectory", "snap_share_slope"]
        ].rename(columns={"name_key": "_name_key"})
        merged = merged.merge(traj_sub, on=["season", "week", "team", "_name_key"], how="left")
    else:
        merged["practice_score"] = np.nan
        merged["practice_trajectory"] = 0.0
        merged["snap_share_slope"] = 0.0

    merged["practice_trajectory"] = merged["practice_trajectory"].fillna(0.0)
    merged["snap_share_slope"] = merged["snap_share_slope"].fillna(0.0)
    _assert_join_completeness(pw, merged, sc_prep, "trajectories")

    # 6. Sort strictly chronologically before computing lagged features (w < W)
    merged = merged.sort_values(["player_id", "season", "week"]).reset_index(drop=True)

    grp_ps = merged.groupby(["player_id", "season"], sort=False)
    merged["games_played"] = grp_ps.cumcount().astype(float)

    for c in STAT_COLS:
        if c not in merged.columns:
            merged[c] = np.nan
        merged[c] = pd.to_numeric(merged[c], errors="coerce")

    shifted = grp_ps[STAT_COLS].shift(1)
    shifted_grp = shifted.groupby([merged["player_id"], merged["season"]], sort=False)

    std_df = shifted_grp.expanding().mean().reset_index(level=[0, 1], drop=True)
    std_df.columns = [f"std_{c}" for c in STAT_COLS]

    r4_df = shifted_grp.rolling(4, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    r4_df.columns = [f"r4_{c}" for c in STAT_COLS]

    # 7. Prior-season (season - 1) regular-season averages
    reg_mask = merged["season_type"] == "REG" if "season_type" in merged.columns else pd.Series(True, index=merged.index)
    reg_df = merged.loc[reg_mask]
    ps_agg = reg_df.groupby(["player_id", "season"], sort=False)[STAT_COLS].mean().reset_index()
    ps_cnt = reg_df.groupby(["player_id", "season"], sort=False).size().rename("ps_games").reset_index()
    ps_agg = ps_agg.merge(ps_cnt, on=["player_id", "season"], how="left")
    ps_agg["season"] = ps_agg["season"] + 1  # Shift forward by 1 season so season S gets S-1 stats
    ps_agg = ps_agg.rename(columns={c: f"ps_{c}" for c in STAT_COLS})

    merged = pd.concat([merged, std_df, r4_df], axis=1)
    merged = merged.merge(ps_agg, on=["player_id", "season"], how="left")
    merged["ps_games"] = merged["ps_games"].fillna(0.0)

    merged = merged.drop(columns=["_name_key"])

    if min_season is not None:
        merged = merged[merged["season"] >= min_season].reset_index(drop=True)

    return merged
