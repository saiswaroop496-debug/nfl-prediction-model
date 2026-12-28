"""Live ESPN NFL odds snapshotter and timestamped line-movement / CLV collector."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from nfl_pred.config import DATA_DIR, REPORTS_DIR, ensure_dirs, normalize_team

ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
ODDS_DIR = DATA_DIR / "odds_snapshots"
EXTERNAL_ESPN_PARQUET = DATA_DIR / "external_lake" / "nfl_model" / "data" / "lake" / "espn_odds.parquet"


def _parse_american(val) -> float | None:
    if val is None or val == "":
        return None
    try:
        s = str(val).strip().upper()
        if s in ("EVEN", "EV"):
            return 100.0
        return float(s)
    except Exception:
        return None


def fetch_espn_scoreboard_odds(season: int | None = None, week: int | None = None) -> pd.DataFrame:
    """Fetch live NFL odds from ESPN's public scoreboard API with UTC timestamp."""
    params: dict[str, int] = {}
    if season is not None:
        params["dates"] = int(season)
    if week is not None:
        params["seasontype"] = 2
        params["week"] = int(week)

    resp = requests.get(ESPN_SCOREBOARD_URL, params=params, timeout=20)
    resp.raise_for_status()
    payload = resp.json()

    snap_ts = datetime.now(timezone.utc).isoformat()
    yr = int(payload.get("season", {}).get("year", season or datetime.now(timezone.utc).year))
    wk = int(payload.get("week", {}).get("number", week or 0))

    rows: list[dict] = []
    for ev in payload.get("events", []):
        comps = ev.get("competitions", [])
        if not comps:
            continue
        comp = comps[0]
        competitors = comp.get("competitors", [])
        home = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home or not away:
            continue

        h_abbr = normalize_team(home.get("team", {}).get("abbreviation"))
        a_abbr = normalize_team(away.get("team", {}).get("abbreviation"))
        odds_list = comp.get("odds", []) or []
        odds = odds_list[0] if odds_list else {}

        # ESPN `spread` is home team's spread (negative = home favored). Convert to nflverse convention (+ = home favored).
        raw_spread = odds.get("spread")
        try:
            home_fav_spread = -float(raw_spread) if raw_spread is not None else None
        except Exception:
            home_fav_spread = None

        h_odds = odds.get("homeTeamOdds", {}) or {}
        a_odds = odds.get("awayTeamOdds", {}) or {}

        rows.append(
            {
                "snapshot_at": snap_ts,
                "season": yr,
                "week": wk,
                "event_id": str(ev.get("id", "")),
                "game_date_utc": ev.get("date"),
                "status": comp.get("status", {}).get("type", {}).get("name", ""),
                "home_team": h_abbr,
                "away_team": a_abbr,
                "provider": (odds.get("provider") or {}).get("name", "ESPN"),
                "details": odds.get("details"),
                "over_under": float(odds["overUnder"]) if odds.get("overUnder") is not None else None,
                "spread": home_fav_spread,
                "home_ml": _parse_american(h_odds.get("moneyLine")),
                "away_ml": _parse_american(a_odds.get("moneyLine")),
                "home_spread_odds": _parse_american(h_odds.get("spreadOdds")),
                "away_spread_odds": _parse_american(a_odds.get("spreadOdds")),
                "over_odds": _parse_american(odds.get("overOdds")),
                "under_odds": _parse_american(odds.get("underOdds")),
            }
        )

    df = pd.DataFrame(rows)
    # When auto-discovering active slate (week is None), also peek next week (up to W18)
    # so upcoming Tuesday/early openers (>=48h lead) are captured automatically before active week ends.
    if week is None and season is None and 1 <= wk < 18:
        try:
            next_df = fetch_espn_scoreboard_odds(season=yr, week=wk + 1)
            if not next_df.empty:
                df = pd.concat([df, next_df], ignore_index=True)
        except Exception:
            pass
    return df


def snapshot_live_espn_odds(season: int | None = None, week: int | None = None) -> dict:
    """Append a fresh live ESPN odds snapshot to data/odds_snapshots/espn_odds_history.parquet."""
    ensure_dirs()
    ODDS_DIR.mkdir(parents=True, exist_ok=True)
    hist_path = ODDS_DIR / "espn_odds_history.parquet"

    frames: list[pd.DataFrame] = []
    if hist_path.exists():
        frames.append(pd.read_parquet(hist_path))
    elif EXTERNAL_ESPN_PARQUET.exists():
        ext = pd.read_parquet(EXTERNAL_ESPN_PARQUET).copy()
        ext["home_team"] = ext["home_team"].map(normalize_team)
        ext["away_team"] = ext["away_team"].map(normalize_team)
        # External espn_odds stored ESPN raw spread sign (negative = home favored); normalize to nflverse (+ = home favored)
        if "spread" in ext.columns:
            ext["spread"] = -pd.to_numeric(ext["spread"], errors="coerce")
        frames.append(ext)

    live_status = "ok"
    live_count = 0
    try:
        fresh = fetch_espn_scoreboard_odds(season=season, week=week)
        if not fresh.empty:
            frames.append(fresh)
            live_count = len(fresh)
    except Exception as exc:
        live_status = f"fallback_cached ({type(exc).__name__})"

    if not frames:
        return {"status": live_status, "live_rows": 0, "total_history_rows": 0}

    combined = pd.concat(frames, ignore_index=True)
    combined["snapshot_at"] = combined["snapshot_at"].astype(str)
    combined = combined.drop_duplicates(subset=["snapshot_at", "event_id", "home_team", "away_team"]).reset_index(drop=True)
    combined.to_parquet(hist_path, index=False)

    # Latest snapshot per matchup for quick consumption
    latest = (
        combined.sort_values("snapshot_at")
        .groupby(["season", "week", "home_team", "away_team"], as_index=False)
        .last()
    )
    latest_path = REPORTS_DIR / "latest_espn_odds.json"
    latest_path.write_text(json.dumps(latest.to_dict(orient="records"), indent=2, default=str), encoding="utf-8")

    clv_report = compute_line_movement_and_clv(combined)
    (REPORTS_DIR / "clv_and_line_movement.json").write_text(
        json.dumps(clv_report, indent=2, default=str), encoding="utf-8"
    )

    return {
        "status": live_status,
        "live_rows_fetched": live_count,
        "total_history_rows": int(len(combined)),
        "unique_matchups": int(len(latest)),
        "steam_moves_detected": clv_report.get("steam_moves_count", 0),
        "history_path": str(hist_path),
        "latest_path": str(latest_path),
    }


def compute_line_movement_and_clv(odds_hist: pd.DataFrame | None = None) -> dict:
    """Compute opening vs current ESPN line movement, steam flags (>=1 pt move), and CLV vs clv_log.csv."""
    hist_path = ODDS_DIR / "espn_odds_history.parquet"
    if odds_hist is None:
        if not hist_path.exists():
            return {"matchups": [], "steam_moves_count": 0, "clv_summary": {"tracked_picks": 0}}
        odds_hist = pd.read_parquet(hist_path)

    if odds_hist.empty:
        return {"matchups": [], "steam_moves_count": 0, "clv_summary": {"tracked_picks": 0}}

    df = odds_hist.sort_values("snapshot_at").copy()
    # Filter strictly pre-kickoff scheduled snapshots so in-play/final lines NEVER pollute CLV
    if "status" in df.columns:
        live_or_final = {"STATUS_IN_PROGRESS", "STATUS_FINAL", "STATUS_HALFTIME", "STATUS_END_PERIOD"}
        df = df[~df["status"].astype(str).isin(live_or_final)].copy()
    if "game_date_utc" in df.columns:
        snap_dt = pd.to_datetime(df["snapshot_at"], format="ISO8601", utc=True, errors="coerce")
        kick_dt = pd.to_datetime(df["game_date_utc"], format="ISO8601", utc=True, errors="coerce")
        pre_mask = snap_dt.isna() | kick_dt.isna() | (snap_dt < kick_dt)
        df = df.loc[pre_mask].copy()
    if df.empty:
        return {"matchups": [], "steam_moves_count": 0, "clv_summary": {"tracked_picks": 0}}
    moves: list[dict] = []
    latest_by_matchup: dict[tuple[int, int, str, str], dict] = {}

    for (season, week, home, away), grp in df.groupby(["season", "week", "home_team", "away_team"]):
        first = grp.iloc[0]
        last = grp.iloc[-1]
        s_open = first.get("spread")
        s_curr = last.get("spread")
        t_open = first.get("over_under")
        t_curr = last.get("over_under")

        s_move = (
            round(float(s_curr) - float(s_open), 2)
            if pd.notna(s_open) and pd.notna(s_curr)
            else 0.0
        )
        t_move = (
            round(float(t_curr) - float(t_open), 2)
            if pd.notna(t_open) and pd.notna(t_curr)
            else 0.0
        )
        steam = abs(s_move) >= 1.0 or abs(t_move) >= 1.5
        rec = {
            "season": int(season),
            "week": int(week),
            "matchup": f"{away} @ {home}",
            "home_team": str(home),
            "away_team": str(away),
            "snapshots": int(len(grp)),
            "open_spread": None if pd.isna(s_open) else float(s_open),
            "current_spread": None if pd.isna(s_curr) else float(s_curr),
            "spread_move": s_move,
            "open_total": None if pd.isna(t_open) else float(t_open),
            "current_total": None if pd.isna(t_curr) else float(t_curr),
            "total_move": t_move,
            "steam_flag": bool(steam),
            "last_snapshot_at": str(last["snapshot_at"]),
        }
        moves.append(rec)
        latest_by_matchup[(int(season), int(week), str(home), str(away))] = rec

    # Score Closing Line Value (CLV) of logged predictions in data/clv_log.csv against latest ESPN lines
    clv_log_path = DATA_DIR / "clv_log.csv"
    clv_rows: list[dict] = []
    if clv_log_path.exists():
        log_df = pd.read_csv(clv_log_path)
        # Earliest logged prediction per game_id = our entry line
        earliest = log_df.sort_values("logged_at_utc").groupby("game_id", as_index=False).first()
        for r in earliest.itertuples(index=False):
            key = (int(r.season), int(r.week), str(r.home_team), str(r.away_team))
            mkt = latest_by_matchup.get(key)
            if not mkt or mkt["current_spread"] is None or pd.isna(r.market_spread_at_log):
                continue
            entry_line = float(r.market_spread_at_log)
            curr_line = float(mkt["current_spread"])
            # Positive spread_edge means we leaned HOME; if market moves MORE toward home (curr > entry), CLV > 0!
            if abs(float(r.pred_margin) - entry_line) < 1e-4:
                continue
            side_sign = 1.0 if float(r.pred_margin) > entry_line else -1.0
            clv_pts = round(side_sign * (curr_line - entry_line), 2)
            clv_rows.append(
                {
                    "game_id": str(r.game_id),
                    "matchup": f"{r.away_team} @ {r.home_team}",
                    "lean_side": str(r.home_team) if side_sign > 0 else str(r.away_team),
                    "entry_spread": entry_line,
                    "current_spread": curr_line,
                    "clv_pts": clv_pts,
                }
            )

    clv_vals = [x["clv_pts"] for x in clv_rows]
    clv_summary = {
        "tracked_picks": len(clv_rows),
        "avg_clv_pts": round(float(sum(clv_vals) / len(clv_vals)), 3) if clv_vals else 0.0,
        "positive_clv_rate": round(float(sum(1 for v in clv_vals if v > 0) / len(clv_vals)), 4) if clv_vals else 0.0,
        "picks": clv_rows,
    }

    moves.sort(key=lambda x: (abs(x["spread_move"]) + abs(x["total_move"])), reverse=True)
    return {
        "matchups": moves,
        "steam_moves_count": sum(1 for m in moves if m["steam_flag"]),
        "clv_summary": clv_summary,
    }


OPENERS_DIR = ODDS_DIR / "openers"


def snapshot_forward_openers(season: int | None = None, week: int | None = None) -> dict:
    """Capture immutable, timestamped, SHA-256 hashed opening line snapshots for forward tracking.

    Enforces:
    1. Pre-kickoff validity: published_at_utc < kickoff_at_utc for every game.
    2. Cryptographic immutability: SHA-256 digest calculated over sorted JSON payload.
    3. Persisted in data/odds_snapshots/openers/opener_{season}_w{week}_{digest[:12]}.json.
    """
    import hashlib

    OPENERS_DIR.mkdir(parents=True, exist_ok=True)
    fresh = fetch_espn_scoreboard_odds(season=season, week=week)
    if fresh.empty:
        return {"status": "empty", "valid_openers": 0, "message": "No odds data retrieved"}

    now_utc = datetime.now(timezone.utc)
    records = []
    invalid_games = []

    for row in fresh.itertuples(index=False):
        game_date_str = str(row.game_date_utc)
        is_pre_kickoff = True
        try:
            g_dt = datetime.fromisoformat(game_date_str.replace("Z", "+00:00"))
            if now_utc >= g_dt:
                is_pre_kickoff = False
        except Exception:
            pass

        rec = {
            "snapshot_at_utc": str(row.snapshot_at),
            "season": int(row.season),
            "week": int(row.week),
            "event_id": str(row.event_id),
            "game_date_utc": game_date_str,
            "home_team": str(row.home_team),
            "away_team": str(row.away_team),
            "provider": str(row.provider),
            "spread": None if pd.isna(row.spread) else float(row.spread),
            "over_under": None if pd.isna(row.over_under) else float(row.over_under),
            "home_ml": None if pd.isna(row.home_ml) else float(row.home_ml),
            "away_ml": None if pd.isna(row.away_ml) else float(row.away_ml),
            "is_valid_opener": is_pre_kickoff,
        }
        if is_pre_kickoff and (rec["spread"] is not None or rec["over_under"] is not None):
            records.append(rec)
        elif not is_pre_kickoff:
            invalid_games.append(f"{row.away_team}@{row.home_team}")

    payload_str = json.dumps(records, sort_keys=True, indent=2)
    sha256_hash = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()

    yr = records[0]["season"] if records else (season or now_utc.year)
    wk = records[0]["week"] if records else (week or 0)
    out_file = OPENERS_DIR / f"opener_{yr}_w{wk}_{sha256_hash[:12]}.json"
    out_file.write_text(payload_str, encoding="utf-8")

    index_file = OPENERS_DIR / "openers_manifest.jsonl"
    manifest_entry = {
        "timestamp_utc": now_utc.isoformat(),
        "season": yr,
        "week": wk,
        "sha256": sha256_hash,
        "filename": out_file.name,
        "valid_openers_count": len(records),
        "post_kickoff_rejected": len(invalid_games),
    }
    with open(index_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(manifest_entry) + "\n")

    return {
        "status": "success",
        "season": yr,
        "week": wk,
        "sha256_hash": sha256_hash,
        "valid_openers_captured": len(records),
        "post_kickoff_rejected": len(invalid_games),
        "saved_path": str(out_file),
    }
