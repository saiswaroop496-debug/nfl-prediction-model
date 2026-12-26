"""Strictly point-in-time snap-weighted non-QB injury valuation engine."""

from __future__ import annotations

import re
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from nfl_pred.config import DATA_RAW_DIR, normalize_team

STATUS_ABSENCE_PROB: dict[str, float] = {
    "out": 1.00,
    "doubtful": 0.78,
    "questionable": 0.28,
    "ir": 1.00,
    "pup": 1.00,
}

PRACTICE_STATUS_SCORE: dict[str, float] = {
    "full participation in practice": 1.0,
    "fp": 1.0,
    "limited participation in practice": 0.5,
    "lp": 0.5,
    "did not participate in practice": 0.0,
    "dnp": 0.0,
}

# Positional WAR-inspired weights (QB tracked explicitly in QBRatingTracker to prevent double-counting)
OFFENSE_POS_WEIGHTS: dict[str, float] = {
    "T": 1.35,
    "OT": 1.35,
    "LT": 1.45,
    "RT": 1.25,
    "WR": 1.25,
    "G": 0.90,
    "OG": 0.90,
    "C": 0.95,
    "OL": 1.00,
    "TE": 0.75,
    "RB": 0.65,
    "FB": 0.30,
}

DEFENSE_POS_WEIGHTS: dict[str, float] = {
    "CB": 1.35,
    "DE": 1.30,
    "EDGE": 1.35,
    "OLB": 1.20,
    "DT": 1.00,
    "NT": 0.95,
    "DL": 1.05,
    "S": 0.95,
    "FS": 0.95,
    "SS": 0.95,
    "DB": 1.05,
    "LB": 0.85,
    "ILB": 0.85,
    "MLB": 0.85,
}


def _norm_name(name: str | None) -> str:
    if not name or pd.isna(name):
        return ""
    s = str(name).lower().strip()
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", s)
    s = re.sub(r"[^a-z0-9 ]+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _parse_practice_score(val: object) -> float:
    if val is None or pd.isna(val):
        return float("nan")
    cleaned = re.sub(r"\s+", " ", str(val).strip().lower())
    return PRACTICE_STATUS_SCORE.get(cleaned, float("nan"))


def _rolling_slope(history: deque[float]) -> float:
    """Compute OLS slope over 2 to 4 prior snap share observations."""
    n = len(history)
    if n < 2:
        return 0.0
    y = np.asarray(history, dtype=float)
    x = np.arange(n, dtype=float)
    x_mean = x.mean()
    denom = float(np.sum((x - x_mean) ** 2))
    if denom <= 0.0:
        return 0.0
    return float(np.sum((x - x_mean) * (y - y.mean())) / denom)


def _build_kickoff_map(schedules: pd.DataFrame | None) -> dict[tuple[int, int, str], pd.Timestamp]:
    """Map (season, week, team) -> UTC kickoff timestamp for strict pre-kickoff filtering."""
    if schedules is None:
        default_sched = DATA_RAW_DIR / "schedules.parquet"
        if default_sched.exists():
            schedules = pd.read_parquet(default_sched)
        else:
            return {}
    if schedules is None or schedules.empty:
        return {}

    req = {"season", "week", "gameday", "home_team", "away_team"}
    if not req.issubset(schedules.columns):
        return {}

    sched = schedules.copy()
    sched["season"] = pd.to_numeric(sched["season"], errors="coerce")
    sched["week"] = pd.to_numeric(sched["week"], errors="coerce")
    sched = sched.dropna(subset=["season", "week", "gameday"]).copy()

    gametime = (
        sched["gametime"].fillna("13:00").astype(str).str.strip()
        if "gametime" in sched.columns
        else pd.Series("13:00", index=sched.index)
    )
    gametime = gametime.replace({"": "13:00", "nan": "13:00", "None": "13:00"})
    dt_str = sched["gameday"].astype(str).str.slice(0, 10) + " " + gametime
    kickoff_et = pd.to_datetime(dt_str, errors="coerce")
    if kickoff_et.dt.tz is None:
        kickoff_et = kickoff_et.dt.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous="NaT")
    kickoff_utc = kickoff_et.dt.tz_convert("UTC")

    kickoff_map: dict[tuple[int, int, str], pd.Timestamp] = {}
    for s, w, h, a, ko in zip(
        sched["season"].astype(int),
        sched["week"].astype(int),
        sched["home_team"].map(normalize_team),
        sched["away_team"].map(normalize_team),
        kickoff_utc,
    ):
        if pd.isna(ko):
            continue
        if h:
            kickoff_map[(s, w, h)] = ko
        if a:
            kickoff_map[(s, w, a)] = ko
    return kickoff_map


def _filter_pre_kickoff_injuries(
    inj: pd.DataFrame,
    kickoff_map: dict[tuple[int, int, str], pd.Timestamp],
) -> pd.DataFrame:
    """Drop injury rows whose date_modified is strictly after team kickoff."""
    if inj.empty or "date_modified" not in inj.columns or not kickoff_map:
        return inj
    dm = pd.to_datetime(inj["date_modified"], utc=True, errors="coerce")
    if dm.isna().all():
        return inj

    ko_series = pd.Series(
        [kickoff_map.get((int(s), int(w), t), pd.NaT) for s, w, t in zip(inj["season"], inj["week"], inj["team"])],
        index=inj.index,
    )
    keep = dm.isna() | ko_series.isna() | (dm <= ko_series)
    return inj.loc[keep].copy()


def _prepare_snaps_by_sw(snap_counts: pd.DataFrame | None) -> dict[tuple[int, int], pd.DataFrame]:
    if snap_counts is None or snap_counts.empty:
        return {}
    snp = snap_counts.copy()
    snp["team"] = snp["team"].map(normalize_team)
    snp["season"] = pd.to_numeric(snp["season"], errors="coerce").astype("Int64")
    snp["week"] = pd.to_numeric(snp["week"], errors="coerce").astype("Int64")
    snp = snp.dropna(subset=["season", "week", "team"]).copy()
    snp["name_key"] = snp["player"].map(_norm_name)
    snp["off_pct"] = pd.to_numeric(snp.get("offense_pct", 0.0), errors="coerce").fillna(0.0)
    snp["def_pct"] = pd.to_numeric(snp.get("defense_pct", 0.0), errors="coerce").fillna(0.0)
    return {k: v for k, v in snp.groupby(["season", "week"])}


def compute_player_injury_and_snap_trajectories(
    injuries: pd.DataFrame | None,
    snap_counts: pd.DataFrame | None,
    schedules: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute strictly point-in-time player-level practice_trajectory and snap_share_slope.

    Returns a DataFrame keyed by (season, week, team, name_key) with columns:
    practice_score, practice_trajectory, snap_share_slope, prior_off_snap_share, prior_def_snap_share.
    """
    cols = [
        "season",
        "week",
        "team",
        "name_key",
        "practice_score",
        "practice_trajectory",
        "snap_share_slope",
        "prior_off_snap_share",
        "prior_def_snap_share",
    ]
    if (injuries is None or injuries.empty) and (snap_counts is None or snap_counts.empty):
        return pd.DataFrame(columns=cols)

    kickoff_map = _build_kickoff_map(schedules)
    inj_by_sw: dict[tuple[int, int], pd.DataFrame] = {}
    if injuries is not None and not injuries.empty:
        inj = injuries.copy()
        inj["team"] = inj["team"].map(normalize_team)
        inj["season"] = pd.to_numeric(inj["season"], errors="coerce").astype("Int64")
        inj["week"] = pd.to_numeric(inj["week"], errors="coerce").astype("Int64")
        inj = inj.dropna(subset=["season", "week", "team"]).copy()
        inj = _filter_pre_kickoff_injuries(inj, kickoff_map)
        inj["name_key"] = inj["full_name"].map(_norm_name)
        if "practice_status" in inj.columns:
            inj["practice_score"] = inj["practice_status"].map(_parse_practice_score)
        else:
            inj["practice_score"] = float("nan")
        if "date_modified" in inj.columns:
            inj["_dm"] = pd.to_datetime(inj["date_modified"], utc=True, errors="coerce")
            inj = inj.sort_values("_dm", ascending=True, na_position="first")
        inj = inj.drop_duplicates(subset=["season", "week", "team", "name_key"], keep="last")
        inj_by_sw = {k: v for k, v in inj.groupby(["season", "week"])}

    snaps_by_sw = _prepare_snaps_by_sw(snap_counts)
    all_weeks = sorted(set(inj_by_sw.keys()) | set(snaps_by_sw.keys()))

    off_num: dict[tuple[str, str], float] = defaultdict(float)
    off_den: dict[tuple[str, str], float] = defaultdict(float)
    def_num: dict[tuple[str, str], float] = defaultdict(float)
    def_den: dict[tuple[str, str], float] = defaultdict(float)
    off_hist: dict[tuple[str, str], deque[float]] = defaultdict(lambda: deque(maxlen=4))
    def_hist: dict[tuple[str, str], deque[float]] = defaultdict(lambda: deque(maxlen=4))
    prev_practice: dict[tuple[str, str], float] = {}
    decay = 0.85
    last_season: int | None = None

    rows: list[dict] = []
    for season_i, week_i in all_weeks:
        if last_season is not None and season_i > last_season:
            for k in list(off_den.keys()):
                off_num[k] *= 0.40
                off_den[k] *= 0.40
            for k in list(def_den.keys()):
                def_num[k] *= 0.40
                def_den[k] *= 0.40
            prev_practice.clear()
        last_season = season_i

        wk_inj = inj_by_sw.get((season_i, week_i))
        wk_snp = snaps_by_sw.get((season_i, week_i))

        seen_keys: dict[tuple[str, str], float] = {}
        if wk_inj is not None and not wk_inj.empty:
            for r in wk_inj.itertuples(index=False):
                seen_keys[(r.team, r.name_key)] = float(r.practice_score)
        if wk_snp is not None and not wk_snp.empty:
            for r in wk_snp.itertuples(index=False):
                seen_keys.setdefault((r.team, r.name_key), float("nan"))

        for key, p_score in seen_keys.items():
            team, name_key = key
            prior_off = (off_num[key] / off_den[key]) if off_den[key] > 0.0 else float("nan")
            prior_def = (def_num[key] / def_den[key]) if def_den[key] > 0.0 else float("nan")
            if len(off_hist[key]) >= 2:
                slope = _rolling_slope(off_hist[key])
            elif len(def_hist[key]) >= 2:
                slope = _rolling_slope(def_hist[key])
            else:
                slope = 0.0

            if np.isfinite(p_score):
                prev_p = prev_practice.get(key, 1.0)
                traj = float(p_score - prev_p)
                prev_practice[key] = float(p_score)
            else:
                traj = 0.0
                prev_practice.pop(key, None)

            rows.append(
                {
                    "season": int(season_i),
                    "week": int(week_i),
                    "team": team,
                    "name_key": name_key,
                    "practice_score": p_score,
                    "practice_trajectory": traj,
                    "snap_share_slope": slope,
                    "prior_off_snap_share": prior_off,
                    "prior_def_snap_share": prior_def,
                }
            )

        if wk_snp is not None and not wk_snp.empty:
            for r in wk_snp.itertuples(index=False):
                key = (r.team, r.name_key)
                op = float(r.off_pct)
                dp = float(r.def_pct)
                if op > 0.0:
                    off_num[key] = off_num[key] * decay + op
                    off_den[key] = off_den[key] * decay + 1.0
                    off_hist[key].append(op)
                if dp > 0.0:
                    def_num[key] = def_num[key] * decay + dp
                    def_den[key] = def_den[key] * decay + 1.0
                    def_hist[key].append(dp)

    return pd.DataFrame(rows, columns=cols)


def build_point_in_time_injury_features(
    injuries: pd.DataFrame | None,
    snap_counts: pd.DataFrame | None,
    schedules: pd.DataFrame | None = None,
) -> tuple[dict[tuple[int, int, str], dict[str, float]], dict[tuple[int, int, str], list[dict]]]:
    """Compute strictly pregame snap-weighted non-QB injury impact per (season, week, team).

    Snap shares and snap share slopes used to value injured players in week (s, w) come
    EXCLUSIVELY from games strictly prior to (s, w), and injury reports are filtered
    strictly pre-kickoff via `date_modified`, preventing any lookahead leakage.
    """
    impact_map: dict[tuple[int, int, str], dict[str, float]] = {}
    detail_map: dict[tuple[int, int, str], list[dict]] = {}

    if injuries is None or injuries.empty:
        return impact_map, detail_map

    kickoff_map = _build_kickoff_map(schedules)

    inj = injuries.copy()
    inj["team"] = inj["team"].map(normalize_team)
    inj["season"] = pd.to_numeric(inj["season"], errors="coerce").astype("Int64")
    inj["week"] = pd.to_numeric(inj["week"], errors="coerce").astype("Int64")
    inj = inj.dropna(subset=["season", "week", "team", "report_status"]).copy()
    inj = _filter_pre_kickoff_injuries(inj, kickoff_map)
    inj["name_key"] = inj["full_name"].map(_norm_name)
    inj["pos_clean"] = inj["position"].fillna("").astype(str).str.upper().str.strip()
    inj["status_clean"] = inj["report_status"].fillna("").astype(str).str.lower().str.strip()
    inj["abs_prob"] = inj["status_clean"].map(STATUS_ABSENCE_PROB).fillna(0.0)
    if "practice_status" in inj.columns:
        inj["practice_score"] = inj["practice_status"].map(_parse_practice_score)
    else:
        inj["practice_score"] = float("nan")
    inj = inj[inj["abs_prob"] > 0.0]

    snaps_by_sw = _prepare_snaps_by_sw(snap_counts)
    inj_by_sw = {k: v for k, v in inj.groupby(["season", "week"])}
    all_weeks = sorted(set(inj_by_sw.keys()) | set(snaps_by_sw.keys()))

    # Rolling prior snap share per (team, name_key)
    off_num: dict[tuple[str, str], float] = defaultdict(float)
    off_den: dict[tuple[str, str], float] = defaultdict(float)
    def_num: dict[tuple[str, str], float] = defaultdict(float)
    def_den: dict[tuple[str, str], float] = defaultdict(float)
    off_hist: dict[tuple[str, str], deque[float]] = defaultdict(lambda: deque(maxlen=4))
    def_hist: dict[tuple[str, str], deque[float]] = defaultdict(lambda: deque(maxlen=4))
    prev_practice: dict[tuple[str, str], float] = {}
    decay = 0.85
    last_season: int | None = None

    for season_i, week_i in all_weeks:
        if last_season is not None and season_i > last_season:
            # Mild carryover into new season so Week 1 injured veterans retain prior starter snap value
            for k in list(off_den.keys()):
                off_num[k] *= 0.40
                off_den[k] *= 0.40
            for k in list(def_den.keys()):
                def_num[k] *= 0.40
                def_den[k] *= 0.40
            prev_practice.clear()
        last_season = season_i

        # 1. Score this week's injury report strictly using PRIOR snap shares
        wk_inj = inj_by_sw.get((season_i, week_i))
        if wk_inj is not None and not wk_inj.empty:
            for team, grp in wk_inj.groupby("team"):
                off_load = 0.0
                def_load = 0.0
                qb_risk = 0.0
                traj_num = 0.0
                traj_den = 0.0
                slope_num = 0.0
                slope_den = 0.0
                notable: list[dict] = []

                # Deduplicate same player listed twice in a week (keep highest absence prob)
                grp_dedup = grp.sort_values("abs_prob", ascending=False).drop_duplicates(subset=["name_key"])
                for row in grp_dedup.itertuples(index=False):
                    key = (team, row.name_key)
                    pos = row.pos_clean
                    prob = float(row.abs_prob)
                    p_score = float(row.practice_score)

                    if pos == "QB":
                        snap_share = (
                            (off_num[key] / off_den[key]) if off_den[key] > 0.0 else 0.50
                        )
                        player_slope = _rolling_slope(off_hist[key])
                        player_weight = prob * snap_share * 2.0
                        if snap_share >= 0.40:
                            qb_risk += prob * snap_share
                            notable.append(
                                {
                                    "player": row.full_name,
                                    "pos": pos,
                                    "status": row.report_status,
                                    "impact": round(prob * snap_share * 3.0, 2),
                                }
                            )
                    elif pos in OFFENSE_POS_WEIGHTS:
                        # Fallback 0.25 avoids inflating backup/practice-squad players with no snap history
                        snap_share = (off_num[key] / off_den[key]) if off_den[key] > 0.0 else 0.25
                        val = prob * OFFENSE_POS_WEIGHTS[pos] * snap_share
                        off_load += val
                        player_slope = _rolling_slope(off_hist[key])
                        player_weight = val
                        if val >= 0.35:
                            notable.append(
                                {
                                    "player": row.full_name,
                                    "pos": pos,
                                    "status": row.report_status,
                                    "impact": round(val, 2),
                                }
                            )
                    elif pos in DEFENSE_POS_WEIGHTS:
                        snap_share = (def_num[key] / def_den[key]) if def_den[key] > 0.0 else 0.25
                        val = prob * DEFENSE_POS_WEIGHTS[pos] * snap_share
                        def_load += val
                        player_slope = _rolling_slope(def_hist[key])
                        player_weight = val
                        if val >= 0.35:
                            notable.append(
                                {
                                    "player": row.full_name,
                                    "pos": pos,
                                    "status": row.report_status,
                                    "impact": round(val, 2),
                                }
                            )
                    else:
                        continue

                    if player_weight > 0.0:
                        slope_num += player_weight * player_slope
                        slope_den += player_weight
                        if np.isfinite(p_score):
                            prev_p = prev_practice.get(key, 1.0)
                            traj_num += player_weight * (p_score - prev_p)
                            traj_den += player_weight
                            prev_practice[key] = p_score

                # Diminishing-returns cap so extreme injury lists stay realistic
                impact_map[(season_i, week_i, team)] = {
                    "inj_off_nonqb": float(min(off_load, 6.0)),
                    "inj_def": float(min(def_load, 6.0)),
                    "inj_qb_risk": float(min(qb_risk, 1.0)),
                    "practice_trajectory": float(traj_num / traj_den) if traj_den > 0.0 else 0.0,
                    "snap_share_slope": float(slope_num / slope_den) if slope_den > 0.0 else 0.0,
                }
                notable.sort(key=lambda x: x["impact"], reverse=True)
                detail_map[(season_i, week_i, team)] = notable[:6]

        # 2. Strictly AFTER scoring week (s, w), ingest week (s, w) actual snap shares
        wk_snp = snaps_by_sw.get((season_i, week_i))
        if wk_snp is not None and not wk_snp.empty:
            for row in wk_snp.itertuples(index=False):
                key = (row.team, row.name_key)
                op = float(row.off_pct)
                dp = float(row.def_pct)
                if op > 0.0:
                    off_num[key] = off_num[key] * decay + op
                    off_den[key] = off_den[key] * decay + 1.0
                    off_hist[key].append(op)
                if dp > 0.0:
                    def_num[key] = def_num[key] * decay + dp
                    def_den[key] = def_den[key] * decay + 1.0
                    def_hist[key].append(dp)

    return impact_map, detail_map
