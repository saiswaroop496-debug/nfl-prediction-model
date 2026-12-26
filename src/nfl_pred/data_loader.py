"""Data ingestion and caching from nflverse (via nflreadpy) with SHA-256 integrity manifests."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from nfl_pred.config import (
    DATA_RAW_DIR,
    DEFAULT_END_SEASON,
    DEFAULT_START_SEASON,
    ensure_dirs,
    normalize_team,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_pandas(df_obj) -> pd.DataFrame:
    if isinstance(df_obj, pd.DataFrame):
        return df_obj.copy()
    if hasattr(df_obj, "to_pandas"):
        return df_obj.to_pandas()
    return pd.DataFrame(df_obj)


def _available_seasons(start_season: int, end_season: int) -> list[int]:
    current_year = datetime.now(timezone.utc).year
    upper = min(end_season, current_year)
    return list(range(start_season, upper + 1))


def load_schedules_raw(seasons: Iterable[int]) -> pd.DataFrame:
    import nflreadpy as nfl

    season_list = list(seasons)
    frames: list[pd.DataFrame] = []
    try:
        frames.append(_to_pandas(nfl.load_schedules(season_list)))
    except Exception:
        for yr in season_list:
            try:
                frames.append(_to_pandas(nfl.load_schedules([yr])))
            except Exception:
                continue

    if not frames:
        raise RuntimeError("Failed to fetch any NFL schedule data from nflreadpy.")

    sched = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["game_id"])
    sched["home_team"] = sched["home_team"].map(normalize_team)
    sched["away_team"] = sched["away_team"].map(normalize_team)
    sched["season"] = pd.to_numeric(sched["season"], errors="coerce").astype("Int64")
    sched["week"] = pd.to_numeric(sched["week"], errors="coerce").astype("Int64")

    if "gameday" in sched.columns:
        sched["gameday"] = pd.to_datetime(sched["gameday"], errors="coerce")
    else:
        sched["gameday"] = pd.NaT

    for col in (
        "home_score",
        "away_score",
        "spread_line",
        "total_line",
        "home_moneyline",
        "away_moneyline",
        "home_rest",
        "away_rest",
        "temp",
        "wind",
        "div_game",
    ):
        if col in sched.columns:
            sched[col] = pd.to_numeric(sched[col], errors="coerce")
        else:
            sched[col] = np.nan

    sched["result"] = sched["home_score"] - sched["away_score"]
    sched["total"] = sched["home_score"] + sched["away_score"]
    sched["is_completed"] = sched["home_score"].notna() & sched["away_score"].notna()
    loc_col = sched["location"].astype(str) if "location" in sched.columns else pd.Series("Home", index=sched.index)
    sched["is_neutral"] = (loc_col.str.lower() == "neutral").astype(int)

    for qb_col in ("home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name", "roof", "surface", "game_type"):
        if qb_col not in sched.columns:
            sched[qb_col] = None

    sched = sched.sort_values(["season", "week", "gameday", "game_id"]).reset_index(drop=True)
    return sched


def _aggregate_pbp_season(pbp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate one season of play-by-play into clean team-game and QB-game tables.

    Includes garbage-time filtered (leverage) EPA and early-down neutral-script EPA.
    """
    if pbp.empty:
        return pd.DataFrame(), pd.DataFrame()

    df = pbp.copy()
    df["posteam"] = df["posteam"].map(normalize_team)
    df["defteam"] = df["defteam"].map(normalize_team)

    play_type = df["play_type"].astype(str) if "play_type" in df.columns else pd.Series("", index=df.index)
    pass_col = pd.to_numeric(df["pass"], errors="coerce").fillna(0) if "pass" in df.columns else pd.Series(0, index=df.index)
    rush_col = pd.to_numeric(df["rush"], errors="coerce").fillna(0) if "rush" in df.columns else pd.Series(0, index=df.index)
    kneel_col = pd.to_numeric(df["qb_kneel"], errors="coerce").fillna(0) if "qb_kneel" in df.columns else pd.Series(0, index=df.index)
    spike_col = pd.to_numeric(df["qb_spike"], errors="coerce").fillna(0) if "qb_spike" in df.columns else pd.Series(0, index=df.index)

    is_pass = (pass_col == 1) | (play_type == "pass")
    is_rush = (rush_col == 1) | (play_type == "run")
    is_qb_kneel = kneel_col == 1
    is_qb_spike = spike_col == 1

    scrimmage = df[
        df["posteam"].notna()
        & df["defteam"].notna()
        & (is_pass | is_rush)
        & (~is_qb_kneel)
        & (~is_qb_spike)
        & df["epa"].notna()
    ].copy()

    if scrimmage.empty:
        return pd.DataFrame(), pd.DataFrame()

    scrimmage_pt = scrimmage["play_type"].astype(str) if "play_type" in scrimmage.columns else pd.Series("", index=scrimmage.index)
    scrimmage_pass = pd.to_numeric(scrimmage["pass"], errors="coerce").fillna(0) if "pass" in scrimmage.columns else pd.Series(0, index=scrimmage.index)
    scrimmage_rush = pd.to_numeric(scrimmage["rush"], errors="coerce").fillna(0) if "rush" in scrimmage.columns else pd.Series(0, index=scrimmage.index)
    scrimmage["is_pass"] = ((scrimmage_pass == 1) | (scrimmage_pt == "pass")).astype(int)
    scrimmage["is_rush"] = ((scrimmage_rush == 1) | (scrimmage_pt == "run")).astype(int)
    db_col = pd.to_numeric(scrimmage["qb_dropback"], errors="coerce").fillna(scrimmage["is_pass"]) if "qb_dropback" in scrimmage.columns else scrimmage["is_pass"]
    scrimmage["is_dropback"] = (db_col == 1).astype(int)
    sack_col = pd.to_numeric(scrimmage["sack"], errors="coerce").fillna(0) if "sack" in scrimmage.columns else pd.Series(0, index=scrimmage.index)
    scrimmage["is_sack"] = (sack_col == 1).astype(int)
    scrimmage["is_success"] = (scrimmage["epa"] > 0).astype(float)
    scrimmage["yards_gained"] = pd.to_numeric(scrimmage["yards_gained"], errors="coerce").fillna(0.0) if "yards_gained" in scrimmage.columns else pd.Series(0.0, index=scrimmage.index)
    scrimmage["is_explosive"] = (
        ((scrimmage["is_pass"] == 1) & (scrimmage["yards_gained"] >= 20))
        | ((scrimmage["is_rush"] == 1) & (scrimmage["yards_gained"] >= 10))
    ).astype(float)
    scrimmage["cpoe"] = pd.to_numeric(scrimmage["cpoe"], errors="coerce") if "cpoe" in scrimmage.columns else pd.Series(np.nan, index=scrimmage.index)
    scrimmage["is_int"] = ((pd.to_numeric(scrimmage["interception"], errors="coerce").fillna(0) == 1).astype(int)) if "interception" in scrimmage.columns else pd.Series(0, index=scrimmage.index)
    scrimmage["is_fumble"] = ((pd.to_numeric(scrimmage["fumble"], errors="coerce").fillna(0) == 1).astype(int)) if "fumble" in scrimmage.columns else pd.Series(0, index=scrimmage.index)
    scrimmage["is_fumble_lost"] = ((pd.to_numeric(scrimmage["fumble_lost"], errors="coerce").fillna(0) == 1).astype(int)) if "fumble_lost" in scrimmage.columns else pd.Series(0, index=scrimmage.index)
    scrimmage["yardline_100"] = pd.to_numeric(scrimmage["yardline_100"], errors="coerce") if "yardline_100" in scrimmage.columns else pd.Series(np.nan, index=scrimmage.index)
    scrimmage["in_rz"] = (scrimmage["yardline_100"] <= 20).astype(int)
    scrimmage["is_td"] = ((pd.to_numeric(scrimmage["touchdown"], errors="coerce").fillna(0) == 1).astype(int)) if "touchdown" in scrimmage.columns else pd.Series(0, index=scrimmage.index)
    scrimmage["rz_td"] = ((scrimmage["in_rz"] == 1) & (scrimmage["is_td"] == 1)).astype(int)

    # Garbage-time filter & early-down neutral script (sharpest predictive splits in NFL analytics)
    wp = pd.to_numeric(scrimmage["wp"], errors="coerce").fillna(0.5) if "wp" in scrimmage.columns else pd.Series(0.5, index=scrimmage.index)
    down = pd.to_numeric(scrimmage["down"], errors="coerce") if "down" in scrimmage.columns else pd.Series(np.nan, index=scrimmage.index)
    in_competitive = (wp >= 0.05) & (wp <= 0.95)
    is_early_down = in_competitive & down.isin([1.0, 2.0])
    is_third_down = in_competitive & (down == 3.0)
    third_conv = pd.to_numeric(scrimmage["third_down_converted"], errors="coerce").fillna(0.0) if "third_down_converted" in scrimmage.columns else pd.Series(0.0, index=scrimmage.index)

    scrimmage["lev_epa_val"] = np.where(in_competitive, scrimmage["epa"], np.nan)
    scrimmage["ed_epa_val"] = np.where(is_early_down, scrimmage["epa"], np.nan)
    scrimmage["ed_pass_val"] = np.where(is_early_down, scrimmage["is_dropback"], np.nan)
    scrimmage["third_conv_val"] = np.where(is_third_down, third_conv, np.nan)
    scrimmage["pass_epa_val"] = np.where(scrimmage["is_dropback"] == 1, scrimmage["epa"], np.nan)
    scrimmage["rush_epa_val"] = np.where(scrimmage["is_dropback"] == 0, scrimmage["epa"], np.nan)

    group_cols_off = ["game_id", "season", "week", "posteam", "defteam"]
    off_agg = (
        scrimmage.groupby(group_cols_off, as_index=False)
        .agg(
            plays=("epa", "count"),
            dropbacks=("is_dropback", "sum"),
            rushes=("is_rush", "sum"),
            off_epa=("epa", "mean"),
            off_lev_epa=("lev_epa_val", "mean"),
            off_ed_epa=("ed_epa_val", "mean"),
            off_ed_pass_rate=("ed_pass_val", "mean"),
            off_3rd_conv=("third_conv_val", "mean"),
            off_pass_epa=("pass_epa_val", "mean"),
            off_rush_epa=("rush_epa_val", "mean"),
            off_success=("is_success", "mean"),
            off_explosive=("is_explosive", "mean"),
            off_cpoe=("cpoe", "mean"),
            off_sacks=("is_sack", "sum"),
            off_ints=("is_int", "sum"),
            off_fumbles=("is_fumble", "sum"),
            off_fumbles_lost=("is_fumble_lost", "sum"),
            rz_plays=("in_rz", "sum"),
            rz_tds=("rz_td", "sum"),
            yards_per_play=("yards_gained", "mean"),
        )
        .rename(columns={"posteam": "team", "defteam": "opponent"})
    )

    off_agg["off_lev_epa"] = off_agg["off_lev_epa"].fillna(off_agg["off_epa"])
    off_agg["off_ed_epa"] = off_agg["off_ed_epa"].fillna(off_agg["off_epa"])
    off_agg["off_pass_rate"] = off_agg["dropbacks"] / off_agg["plays"].clip(lower=1)
    off_agg["off_sack_rate"] = off_agg["off_sacks"] / off_agg["dropbacks"].clip(lower=1)
    off_agg["off_fumble_luck"] = off_agg["off_fumbles_lost"] - 0.5 * off_agg["off_fumbles"]
    off_agg["off_rz_td_rate"] = off_agg["rz_tds"] / off_agg["rz_plays"].clip(lower=1)

    def_cols = {
        "opponent": "team",
        "team": "opponent",
        "plays": "def_plays",
        "dropbacks": "def_dropbacks",
        "off_epa": "def_epa",
        "off_lev_epa": "def_lev_epa",
        "off_ed_epa": "def_ed_epa",
        "off_3rd_conv": "def_3rd_conv",
        "off_pass_epa": "def_pass_epa",
        "off_rush_epa": "def_rush_epa",
        "off_success": "def_success",
        "off_explosive": "def_explosive",
        "off_cpoe": "def_cpoe",
        "off_sack_rate": "def_sack_rate",
        "off_fumble_luck": "def_fumble_luck",
        "off_ints": "def_ints",
    }
    def_view = off_agg[["game_id", "season", "week", *def_cols.keys()]].rename(columns=def_cols)
    team_game = off_agg.merge(def_view, on=["game_id", "season", "week", "team", "opponent"], how="left")

    has_qb_id = ("passer_player_id" in scrimmage.columns) or ("passer_id" in scrimmage.columns)
    if has_qb_id:
        qb_id_col = "passer_player_id" if "passer_player_id" in scrimmage.columns else "passer_id"
        qb_name_col = "passer_player_name" if "passer_player_name" in scrimmage.columns else ("passer" if "passer" in scrimmage.columns else qb_id_col)
        qb_plays = scrimmage[scrimmage[qb_id_col].notna()].copy()
    else:
        qb_plays = pd.DataFrame()

    if not qb_plays.empty:
        qb_game = (
            qb_plays.groupby(["game_id", "season", "week", "posteam", qb_id_col], as_index=False)
            .agg(
                qb_name=(qb_name_col, "first"),
                dropbacks=("epa", "count"),
                qb_epa_sum=("epa", "sum"),
                qb_epa_mean=("epa", "mean"),
                qb_cpoe=("cpoe", "mean"),
                qb_success=("is_success", "mean"),
                qb_sacks=("is_sack", "sum"),
                qb_ints=("is_int", "sum"),
            )
            .rename(columns={"posteam": "team", qb_id_col: "qb_id"})
        )
    else:
        qb_game = pd.DataFrame()

    return team_game, qb_game


def _load_per_season_table(loader_fn, seasons: list[int]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for yr in seasons:
        try:
            df = _to_pandas(loader_fn([yr]))
            if not df.empty:
                frames.append(df)
        except Exception:
            continue
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def sync_nflverse_data(
    start_season: int = DEFAULT_START_SEASON,
    end_season: int = DEFAULT_END_SEASON,
    force: bool = False,
) -> dict:
    """Download/update nflverse schedules, PBP aggregates, injuries, and snap counts into data/raw/."""
    import nflreadpy as nfl

    ensure_dirs()
    seasons = _available_seasons(start_season, end_season)

    sched_path = DATA_RAW_DIR / "schedules.parquet"
    team_path = DATA_RAW_DIR / "team_game_stats.parquet"
    qb_path = DATA_RAW_DIR / "qb_game_stats.parquet"
    inj_path = DATA_RAW_DIR / "injuries.parquet"
    snap_path = DATA_RAW_DIR / "snap_counts.parquet"
    manifest_path = DATA_RAW_DIR / "data_manifest.json"

    all_exist = all(p.exists() for p in (sched_path, team_path, qb_path, inj_path, snap_path, manifest_path))
    if not force and all_exist:
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        # Ensure upgraded PBP columns exist
        existing_cols = set(pd.read_parquet(team_path).columns)
        if "off_lev_epa" in existing_cols and "injuries.parquet" in manifest.get("files", {}):
            return manifest

    sched = load_schedules_raw(seasons)
    sched_seasons = sorted(sched["season"].dropna().astype(int).unique().tolist())

    team_frames: list[pd.DataFrame] = []
    qb_frames: list[pd.DataFrame] = []
    loaded_pbp_seasons: list[int] = []

    for yr in sched_seasons:
        try:
            pbp_raw = _to_pandas(nfl.load_pbp([yr]))
            t_df, q_df = _aggregate_pbp_season(pbp_raw)
            if not t_df.empty:
                team_frames.append(t_df)
                loaded_pbp_seasons.append(yr)
            if not q_df.empty:
                qb_frames.append(q_df)
        except Exception:
            continue

    if not team_frames:
        raise RuntimeError("Failed to load play-by-play data for any requested season.")

    team_game = pd.concat(team_frames, ignore_index=True).drop_duplicates(subset=["game_id", "team"])
    qb_game = pd.concat(qb_frames, ignore_index=True).drop_duplicates(subset=["game_id", "team", "qb_id"])

    sched_meta = sched[["game_id", "gameday", "home_team", "away_team", "home_score", "away_score", "game_type"]]
    team_game = team_game.merge(sched_meta, on="game_id", how="left")
    team_game["points_for"] = np.where(
        team_game["team"] == team_game["home_team"], team_game["home_score"], team_game["away_score"]
    )
    team_game["points_against"] = np.where(
        team_game["team"] == team_game["home_team"], team_game["away_score"], team_game["home_score"]
    )
    team_game["is_home"] = (team_game["team"] == team_game["home_team"]).astype(int)
    team_game = team_game.drop(columns=["home_team", "away_team", "home_score", "away_score"])
    team_game = team_game.sort_values(["season", "week", "gameday", "game_id", "team"]).reset_index(drop=True)

    qb_game = qb_game.merge(sched[["game_id", "gameday"]], on="game_id", how="left")
    qb_game = qb_game.sort_values(
        ["season", "week", "gameday", "game_id", "dropbacks"], ascending=[True, True, True, True, False]
    ).reset_index(drop=True)

    # Historical pregame injury reports & snap counts for strictly point-in-time non-QB WAR valuation
    injuries = _load_per_season_table(nfl.load_injuries, sched_seasons)
    snap_counts = _load_per_season_table(nfl.load_snap_counts, sched_seasons)

    if not injuries.empty:
        keep_inj = [
            c
            for c in ("season", "game_type", "team", "week", "gsis_id", "position", "full_name", "report_status", "report_primary_injury")
            if c in injuries.columns
        ]
        injuries = injuries[keep_inj].copy()
        injuries["team"] = injuries["team"].map(normalize_team)
        # Resolve duplicate (season, week, team, gsis_id) rows deterministically by keeping highest severity status
        if {"season", "week", "team", "gsis_id"}.issubset(injuries.columns):
            _sev = {"out": 4, "ir": 4, "pup": 4, "doubtful": 3, "questionable": 2, "probable": 1}
            if "report_status" in injuries.columns:
                injuries["_sev"] = injuries["report_status"].fillna("").astype(str).str.lower().str.strip().map(_sev).fillna(0)
                injuries = injuries.sort_values("_sev", ascending=False).drop(columns=["_sev"])
            injuries = injuries.drop_duplicates(subset=["season", "week", "team", "gsis_id"], keep="first").reset_index(drop=True)
            assert len(injuries) == len(injuries.drop_duplicates(subset=["season", "week", "team", "gsis_id"])), (
                "Injuries grain violation: duplicate (season, week, team, gsis_id) rows remain!"
            )
    if not snap_counts.empty:
        keep_snp = [
            c
            for c in ("game_id", "season", "game_type", "week", "player", "position", "team", "offense_pct", "defense_pct")
            if c in snap_counts.columns
        ]
        snap_counts = snap_counts[keep_snp].copy()
        snap_counts["team"] = snap_counts["team"].map(normalize_team)

    sched.to_parquet(sched_path, index=False)
    team_game.to_parquet(team_path, index=False)
    qb_game.to_parquet(qb_path, index=False)
    injuries.to_parquet(inj_path, index=False)
    snap_counts.to_parquet(snap_path, index=False)

    manifest = {
        "synced_at_utc": datetime.now(timezone.utc).isoformat(),
        "schedule_seasons": sched_seasons,
        "pbp_seasons": loaded_pbp_seasons,
        "counts": {
            "schedules": int(len(sched)),
            "completed_games": int(sched["is_completed"].sum()),
            "upcoming_games": int((~sched["is_completed"]).sum()),
            "team_game_rows": int(len(team_game)),
            "qb_game_rows": int(len(qb_game)),
            "injury_rows": int(len(injuries)),
            "snap_count_rows": int(len(snap_counts)),
        },
        "files": {
            "schedules.parquet": _sha256_file(sched_path),
            "team_game_stats.parquet": _sha256_file(team_path),
            "qb_game_stats.parquet": _sha256_file(qb_path),
            "injuries.parquet": _sha256_file(inj_path),
            "snap_counts.parquet": _sha256_file(snap_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_cached_data(verify_hashes: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load cached schedules, team_game_stats, qb_game_stats, injuries, and snap_counts.

    Optionally validates SHA-256 digests against data_manifest.json to ensure data integrity.
    """
    sched_path = DATA_RAW_DIR / "schedules.parquet"
    team_path = DATA_RAW_DIR / "team_game_stats.parquet"
    qb_path = DATA_RAW_DIR / "qb_game_stats.parquet"
    inj_path = DATA_RAW_DIR / "injuries.parquet"
    snap_path = DATA_RAW_DIR / "snap_counts.parquet"
    manifest_path = DATA_RAW_DIR / "data_manifest.json"
    if not (sched_path.exists() and team_path.exists() and qb_path.exists()):
        raise FileNotFoundError(
            "Cached NFL datasets not found. Run `nfl-pred sync` first to download nflverse data."
        )
    if verify_hashes and manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = m.get("files", {})
            for fname, path in [
                ("schedules.parquet", sched_path),
                ("team_game_stats.parquet", team_path),
                ("qb_game_stats.parquet", qb_path),
            ]:
                if fname in expected and _sha256_file(path) != expected[fname]:
                    raise ValueError(f"Data integrity violation: SHA-256 mismatch for {fname}")
        except json.JSONDecodeError:
            pass
    inj = pd.read_parquet(inj_path) if inj_path.exists() else pd.DataFrame()
    snp = pd.read_parquet(snap_path) if snap_path.exists() else pd.DataFrame()
    return (
        pd.read_parquet(sched_path),
        pd.read_parquet(team_path),
        pd.read_parquet(qb_path),
        inj,
        snp,
    )
