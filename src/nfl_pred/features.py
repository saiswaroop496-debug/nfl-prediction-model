"""Strict point-in-time feature engineering: opponent-adjusted EPA, QB value, injuries & travel."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from nfl_pred.baselines import compute_elo_history, devig_moneyline
from nfl_pred.config import ALL_TEAMS, DOME_ROOFS, STADIUM_META, ModelConfig
from nfl_pred.injuries import build_point_in_time_injury_features

# Pure-football features (ZERO market odds used!)
FOOTBALL_FEATURE_COLS: list[str] = [
    # Opponent-adjusted Ridge efficiency (overall, leverage/non-garbage, early-down, pass, rush, scoring)
    "adj_net_epa_diff",
    "adj_lev_net_epa_diff",
    "adj_ed_net_epa_diff",
    "adj_off_epa_diff",
    "adj_def_epa_diff",
    "adj_pass_matchup_home",
    "adj_pass_matchup_away",
    "adj_rush_matchup_home",
    "adj_rush_matchup_away",
    "adj_pts_margin_est",
    "adj_pts_total_est",
    "adj_off_epa_sum",
    "adj_def_epa_sum",
    # Noise-stripped & stability-adjusted opponent-adjusted Ridge ratings
    "adj_clean_pass_epa",
    "adj_clean_net_epa_diff",
    "adj_sr_diff",
    "adj_expl_diff",
    "epa_sr_gap_diff",
    # Short-term & long-term exponentially weighted efficiency
    "short_net_epa_diff",
    "long_net_epa_diff",
    "short_lev_epa_diff",
    "long_ed_epa_diff",
    "short_pass_epa_diff",
    "long_pass_epa_diff",
    "short_rush_epa_diff",
    "long_rush_epa_diff",
    "short_success_diff",
    "long_success_diff",
    "short_explosive_diff",
    "long_cpoe_diff",
    "long_3rd_conv_diff",
    "pressure_matchup_home",
    "pressure_matchup_away",
    "fumble_luck_diff",
    "pace_sum",
    "rz_td_diff",
    # Starting QB explicit value & backup/injury delta
    "home_qb_rating",
    "away_qb_rating",
    "qb_rating_diff",
    "home_qb_delta",
    "away_qb_delta",
    "qb_delta_diff",
    "qb_cpoe_diff",
    # Snap-weighted non-QB & QB injury impact (strictly pregame)
    "home_inj_off_nonqb",
    "away_inj_off_nonqb",
    "home_inj_def",
    "away_inj_def",
    "inj_off_diff",
    "inj_def_diff",
    "inj_net_diff",
    "inj_qb_risk_diff",
    "inj_practice_traj_diff",
    "inj_snap_slope_diff",
    # Pure-football Elo summary
    "elo_diff",
    # Context, rest, travel, altitude & weather
    "is_neutral",
    "rest_diff",
    "home_bye",
    "away_bye",
    "home_short_week",
    "away_short_week",
    "div_game",
    "is_dome",
    "wind_eff",
    "cold_eff",
    "wind_x_pass_rate",
    "away_travel_k_miles",
    "away_tz_shift",
    "is_high_altitude",
    # Coach tendencies, referee bias & roster/QB continuity (strictly point-in-time)
    "coach_margin_diff",
    "coach_pass_rate_sum",
    "new_coach_diff",
    "ref_total_bias",
    "ref_home_margin_bias",
    "qb_returning_diff",
    "early_season_flag",
]

TEAM_TO_IDX = {t: i for i, t in enumerate(ALL_TEAMS)}
N_TEAMS = len(ALL_TEAMS)


def _haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _fit_opponent_adjusted_ratings(
    hist_team_games: pd.DataFrame,
    ref_date: pd.Timestamp,
    cfg: ModelConfig,
) -> dict[str, dict[str, float]]:
    """Fit recency-weighted opponent-adjusted Ridge ratings strictly on prior completed games."""
    default_entry = {
        "off_epa": 0.0,
        "def_epa": 0.0,
        "off_lev_epa": 0.0,
        "def_lev_epa": 0.0,
        "off_ed_epa": 0.0,
        "def_ed_epa": 0.0,
        "off_pass_epa": 0.0,
        "def_pass_epa": 0.0,
        "off_rush_epa": 0.0,
        "def_rush_epa": 0.0,
        "off_clean_pass_epa": 0.0,
        "def_clean_pass_epa": 0.0,
        "off_clean_epa": 0.0,
        "def_clean_epa": 0.0,
        "off_sr": 0.0,
        "def_sr": 0.0,
        "off_expl": 0.0,
        "def_expl": 0.0,
        "off_pts": 22.0,
        "def_pts": 22.0,
        "base_pts": 22.0,
    }
    if len(hist_team_games) < 64:
        return {t: dict(default_entry) for t in ALL_TEAMS}

    df = hist_team_games.dropna(subset=["team", "opponent", "off_epa", "gameday"]).copy()
    df = df[df["team"].isin(TEAM_TO_IDX) & df["opponent"].isin(TEAM_TO_IDX)]
    if len(df) < 64:
        return {t: dict(default_entry) for t in ALL_TEAMS}

    days_ago = (ref_date - df["gameday"]).dt.days.clip(lower=1).to_numpy(dtype=float)
    weights = np.power(0.5, days_ago / cfg.ridge_half_life_days)

    n = len(df)
    off_idx = df["team"].map(TEAM_TO_IDX).to_numpy(dtype=int)
    def_idx = df["opponent"].map(TEAM_TO_IDX).to_numpy(dtype=int)

    X = np.zeros((n, 2 * N_TEAMS + 1), dtype=float)
    rows = np.arange(n)
    X[rows, off_idx] = 1.0
    X[rows, N_TEAMS + def_idx] = 1.0
    X[rows, 2 * N_TEAMS] = df["is_home"].to_numpy(dtype=float)

    # Strip Interception EPA (+4.2 * ints / dropbacks) and fumble luck noise (+4.2 * fumble_luck / plays)
    ints = (
        pd.to_numeric(df["off_ints"], errors="coerce").fillna(0.0)
        if "off_ints" in df.columns
        else pd.Series(0.0, index=df.index)
    )
    if "off_pass_epa" in df.columns:
        db = (
            pd.to_numeric(df["dropbacks"], errors="coerce").fillna(1.0).clip(lower=1.0)
            if "dropbacks" in df.columns
            else pd.Series(1.0, index=df.index)
        )
        df["clean_pass_epa"] = pd.to_numeric(df["off_pass_epa"], errors="coerce") + 4.2 * (ints / db)
    if "off_epa" in df.columns:
        fluck = (
            pd.to_numeric(df["off_fumble_luck"], errors="coerce").fillna(0.0)
            if "off_fumble_luck" in df.columns
            else pd.Series(0.0, index=df.index)
        )
        plays = (
            pd.to_numeric(df["plays"], errors="coerce").fillna(1.0).clip(lower=1.0)
            if "plays" in df.columns
            else pd.Series(1.0, index=df.index)
        )
        df["clean_off_epa"] = pd.to_numeric(df["off_epa"], errors="coerce") + 4.2 * ((ints + fluck) / plays)

    targets = [
        ("off_epa", "off_epa", "def_epa"),
        ("off_lev_epa", "off_lev_epa", "def_lev_epa"),
        ("off_ed_epa", "off_ed_epa", "def_ed_epa"),
        ("off_pass_epa", "off_pass_epa", "def_pass_epa"),
        ("off_rush_epa", "off_rush_epa", "def_rush_epa"),
        ("clean_pass_epa", "off_clean_pass_epa", "def_clean_pass_epa"),
        ("clean_off_epa", "off_clean_epa", "def_clean_epa"),
        ("off_success", "off_sr", "def_sr"),
        ("off_explosive", "off_expl", "def_expl"),
        ("points_for", "off_pts", "def_pts"),
    ]

    out = {t: dict(default_entry) for t in ALL_TEAMS}
    for col, off_key, def_key in targets:
        if col not in df.columns:
            continue
        y = df[col].to_numpy(dtype=float)
        mask = np.isfinite(y)
        if mask.sum() < 64:
            continue
        model = Ridge(alpha=cfg.ridge_alpha, fit_intercept=True)
        model.fit(X[mask], y[mask], sample_weight=weights[mask])
        coef = model.coef_
        intercept = float(model.intercept_)
        off_c = coef[:N_TEAMS] - np.mean(coef[:N_TEAMS])
        def_c = coef[N_TEAMS : 2 * N_TEAMS] - np.mean(coef[N_TEAMS : 2 * N_TEAMS])
        base = intercept if col == "points_for" else 0.0
        for i, team in enumerate(ALL_TEAMS):
            out[team][off_key] = float(base + off_c[i]) if col == "points_for" else float(off_c[i])
            out[team][def_key] = float(base + def_c[i]) if col == "points_for" else float(def_c[i])
            if col == "points_for":
                out[team]["base_pts"] = float(intercept)

    return out


class _ExpMovingState:
    TRACKED_STATS = (
        "off_epa",
        "def_epa",
        "off_lev_epa",
        "def_lev_epa",
        "off_ed_epa",
        "def_ed_epa",
        "off_3rd_conv",
        "def_3rd_conv",
        "off_pass_epa",
        "def_pass_epa",
        "off_rush_epa",
        "def_rush_epa",
        "off_success",
        "def_success",
        "off_explosive",
        "def_explosive",
        "off_cpoe",
        "def_cpoe",
        "off_sack_rate",
        "def_sack_rate",
        "off_fumble_luck",
        "def_fumble_luck",
        "off_pass_rate",
        "plays",
        "off_rz_td_rate",
    )

    DEFAULTS = {
        "off_epa": 0.0,
        "def_epa": 0.0,
        "off_lev_epa": 0.0,
        "def_lev_epa": 0.0,
        "off_ed_epa": 0.0,
        "def_ed_epa": 0.0,
        "off_3rd_conv": 0.39,
        "def_3rd_conv": 0.39,
        "off_pass_epa": 0.02,
        "def_pass_epa": 0.02,
        "off_rush_epa": -0.05,
        "def_rush_epa": -0.05,
        "off_success": 0.44,
        "def_success": 0.44,
        "off_explosive": 0.11,
        "def_explosive": 0.11,
        "off_cpoe": 0.0,
        "def_cpoe": 0.0,
        "off_sack_rate": 0.065,
        "def_sack_rate": 0.065,
        "off_fumble_luck": 0.0,
        "def_fumble_luck": 0.0,
        "off_pass_rate": 0.57,
        "plays": 62.0,
        "off_rz_td_rate": 0.16,
    }

    def __init__(self, half_life: float, carryover: float) -> None:
        self.decay = math.pow(0.5, 1.0 / half_life)
        self.carryover = carryover
        self.num: dict[str, dict[str, float]] = {t: defaultdict(float) for t in ALL_TEAMS}
        self.den: dict[str, dict[str, float]] = {t: defaultdict(float) for t in ALL_TEAMS}

    def new_season(self) -> None:
        for t in self.num:
            for k in list(self.num[t].keys()):
                prior = self.DEFAULTS[k]
                cur = self.get(t, k)
                regressed = self.carryover * cur + (1.0 - self.carryover) * prior
                new_weight = min(self.den[t][k] * self.carryover, 6.0)
                self.num[t][k] = regressed * new_weight
                self.den[t][k] = new_weight

    def update_row(self, team: str, row: pd.Series) -> None:
        if team not in self.num:
            self.num[team] = defaultdict(float)
            self.den[team] = defaultdict(float)
        for col in self.TRACKED_STATS:
            val = row.get(col, np.nan)
            if pd.notna(val) and np.isfinite(val):
                self.num[team][col] = self.num[team][col] * self.decay + float(val)
                self.den[team][col] = self.den[team][col] * self.decay + 1.0

    def get(self, team: str, stat: str) -> float:
        prior = self.DEFAULTS[stat]
        w = self.den.get(team, {}).get(stat, 0.0)
        if w <= 0:
            return prior
        prior_w = 2.0
        return (self.num[team][stat] + prior_w * prior) / (w + prior_w)


class _QBRatingTracker:
    def __init__(self, cfg: ModelConfig) -> None:
        self.prior_db = cfg.qb_prior_dropbacks
        self.prior_epa = cfg.qb_replacement_epa
        self.decay = 0.94
        self.qb_epa_num: dict[str, float] = defaultdict(float)
        self.qb_cpoe_num: dict[str, float] = defaultdict(float)
        self.qb_db: dict[str, float] = defaultdict(float)
        self.qb_cpoe_db: dict[str, float] = defaultdict(float)
        self.team_last_qb: dict[str, str] = {}
        self.team_recent_qb_epa_num: dict[str, float] = defaultdict(float)
        self.team_recent_qb_den: dict[str, float] = defaultdict(float)

    def new_season(self) -> None:
        for team in list(self.team_recent_qb_den.keys()):
            self.team_recent_qb_epa_num[team] *= 0.45
            self.team_recent_qb_den[team] *= 0.45

    def get_qb_rating(self, qb_id: str | None) -> tuple[float, float]:
        if not qb_id or pd.isna(qb_id):
            return self.prior_epa, 0.0
        qid = str(qb_id)
        db = self.qb_db.get(qid, 0.0)
        epa = (self.qb_epa_num.get(qid, 0.0) + self.prior_db * self.prior_epa) / (db + self.prior_db)
        c_db = self.qb_cpoe_db.get(qid, 0.0)
        cpoe = self.qb_cpoe_num.get(qid, 0.0) / (c_db + 120.0)
        return float(epa), float(cpoe)

    def get_team_recent_qb_rating(self, team: str) -> float:
        den = self.team_recent_qb_den.get(team, 0.0)
        if den <= 0:
            return self.prior_epa
        return float(self.team_recent_qb_epa_num[team] / den)

    def resolve_qb_id(self, team: str, scheduled_qb_id: str | None, override_qb_id: str | None = None) -> str | None:
        if override_qb_id:
            return override_qb_id
        if scheduled_qb_id and not pd.isna(scheduled_qb_id) and str(scheduled_qb_id).strip():
            return str(scheduled_qb_id).strip()
        return self.team_last_qb.get(team)

    def update_from_qb_games(self, qb_rows: pd.DataFrame) -> None:
        if qb_rows.empty:
            return
        for (game_id, team), grp in qb_rows.groupby(["game_id", "team"]):
            top = grp.sort_values("dropbacks", ascending=False).iloc[0]
            top_qid = str(top["qb_id"])
            self.team_last_qb[team] = top_qid
            r_epa, _ = self.get_qb_rating(top_qid)
            self.team_recent_qb_epa_num[team] = self.team_recent_qb_epa_num[team] * 0.78 + r_epa
            self.team_recent_qb_den[team] = self.team_recent_qb_den[team] * 0.78 + 1.0

        for row in qb_rows.itertuples(index=False):
            qid = str(row.qb_id)
            db = float(row.dropbacks)
            if db <= 0:
                continue
            self.qb_epa_num[qid] = self.qb_epa_num[qid] * self.decay + float(row.qb_epa_sum)
            self.qb_db[qid] = self.qb_db[qid] * self.decay + db
            if pd.notna(row.qb_cpoe) and np.isfinite(row.qb_cpoe):
                self.qb_cpoe_num[qid] = self.qb_cpoe_num[qid] * self.decay + float(row.qb_cpoe) * db
                self.qb_cpoe_db[qid] = self.qb_cpoe_db[qid] * self.decay + db


class _CoachAndRefTracker:
    """Strictly point-in-time Empirical Bayes tracker for head coaches, referees, and returning QBs."""

    def __init__(self) -> None:
        self.coach_margin_num: dict[str, float] = defaultdict(float)
        self.coach_margin_den: dict[str, float] = defaultdict(float)
        self.coach_pass_num: dict[str, float] = defaultdict(float)
        self.coach_pass_den: dict[str, float] = defaultdict(float)
        self.team_last_coach: dict[str, str] = {}
        self.team_prev_season_qb: dict[str, str] = {}
        self.team_cur_season_qb_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

        self.ref_total_num: dict[str, float] = defaultdict(float)
        self.ref_margin_num: dict[str, float] = defaultdict(float)
        self.ref_games: dict[str, float] = defaultdict(float)
        self.league_total_sum: float = 0.0
        self.league_margin_sum: float = 0.0
        self.league_games: float = 0.0

    def new_season(self) -> None:
        for team, counts in self.team_cur_season_qb_counts.items():
            if counts:
                self.team_prev_season_qb[team] = max(counts.items(), key=lambda kv: kv[1])[0]
        self.team_cur_season_qb_counts.clear()

    def get_coach_margin(self, coach: str | None) -> float:
        if not coach or pd.isna(coach):
            return 0.0
        c = str(coach).strip()
        n = self.coach_margin_den.get(c, 0.0)
        return float(self.coach_margin_num.get(c, 0.0) / (n + 24.0))

    def get_coach_pass_rate(self, coach: str | None) -> float:
        if not coach or pd.isna(coach):
            return 0.57
        c = str(coach).strip()
        n = self.coach_pass_den.get(c, 0.0)
        return float((self.coach_pass_num.get(c, 0.0) + 12.0 * 0.57) / (n + 12.0))

    def is_new_coach(self, team: str, coach: str | None) -> float:
        if not coach or pd.isna(coach) or team not in self.team_last_coach:
            return 0.0
        return 1.0 if self.team_last_coach[team] != str(coach).strip() else 0.0

    def is_returning_qb(self, team: str, qb_id: str | None) -> float:
        prev = self.team_prev_season_qb.get(team)
        if not prev or not qb_id or pd.isna(qb_id):
            return 0.0
        return 1.0 if str(qb_id).strip() == prev else 0.0

    def get_ref_biases(self, ref: str | None) -> tuple[float, float]:
        if not ref or pd.isna(ref) or self.league_games < 32:
            return 0.0, 0.0
        r = str(ref).strip()
        n = self.ref_games.get(r, 0.0)
        if n <= 0:
            return 0.0, 0.0
        lg_tot = self.league_total_sum / self.league_games
        lg_m = self.league_margin_sum / self.league_games
        tot_bias = (self.ref_total_num[r] - n * lg_tot) / (n + 35.0)
        m_bias = (self.ref_margin_num[r] - n * lg_m) / (n + 35.0)
        return float(tot_bias), float(m_bias)

    def update_from_week(self, wk_games: pd.DataFrame, wk_tg: pd.DataFrame | None) -> None:
        pass_rate_by_gt: dict[tuple[str, str], float] = {}
        if wk_tg is not None and not wk_tg.empty:
            for r in wk_tg.itertuples(index=False):
                pr = getattr(r, "off_pass_rate", np.nan)
                if pd.notna(pr) and np.isfinite(pr):
                    pass_rate_by_gt[(str(r.game_id), str(r.team))] = float(pr)

        for g in wk_games.itertuples(index=False):
            if not bool(g.is_completed) or pd.isna(g.result) or pd.isna(g.total):
                continue
            res = float(g.result)
            tot = float(g.total)
            h, a = str(g.home_team), str(g.away_team)
            hc = getattr(g, "home_coach", None)
            ac = getattr(g, "away_coach", None)
            ref = getattr(g, "referee", None)

            if hc and pd.notna(hc):
                c = str(hc).strip()
                self.coach_margin_num[c] = self.coach_margin_num[c] * 0.98 + res
                self.coach_margin_den[c] = self.coach_margin_den[c] * 0.98 + 1.0
                self.team_last_coach[h] = c
                if (str(g.game_id), h) in pass_rate_by_gt:
                    self.coach_pass_num[c] = self.coach_pass_num[c] * 0.96 + pass_rate_by_gt[(str(g.game_id), h)]
                    self.coach_pass_den[c] = self.coach_pass_den[c] * 0.96 + 1.0
            if ac and pd.notna(ac):
                c = str(ac).strip()
                self.coach_margin_num[c] = self.coach_margin_num[c] * 0.98 - res
                self.coach_margin_den[c] = self.coach_margin_den[c] * 0.98 + 1.0
                self.team_last_coach[a] = c
                if (str(g.game_id), a) in pass_rate_by_gt:
                    self.coach_pass_num[c] = self.coach_pass_num[c] * 0.96 + pass_rate_by_gt[(str(g.game_id), a)]
                    self.coach_pass_den[c] = self.coach_pass_den[c] * 0.96 + 1.0

            hq = getattr(g, "home_qb_id", None)
            aq = getattr(g, "away_qb_id", None)
            if hq and pd.notna(hq):
                self.team_cur_season_qb_counts[h][str(hq).strip()] += 1
            if aq and pd.notna(aq):
                self.team_cur_season_qb_counts[a][str(aq).strip()] += 1

            self.league_total_sum += tot
            self.league_margin_sum += res
            self.league_games += 1.0
            if ref and pd.notna(ref):
                r = str(ref).strip()
                self.ref_total_num[r] += tot
                self.ref_margin_num[r] += res
                self.ref_games[r] += 1.0


def build_feature_table(
    schedules: pd.DataFrame,
    team_game_stats: pd.DataFrame,
    qb_game_stats: pd.DataFrame,
    injuries: pd.DataFrame | None = None,
    snap_counts: pd.DataFrame | None = None,
    cfg: ModelConfig | None = None,
    qb_overrides: dict[str, str] | None = None,
    target_season_week: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Build strictly point-in-time feature table for every scheduled game (zero leakage)."""
    cfg = cfg or ModelConfig()
    qb_overrides = qb_overrides or {}

    sched = schedules.sort_values(["season", "week", "gameday", "game_id"]).copy()
    elo_df = compute_elo_history(sched)
    sched = sched.merge(elo_df, on="game_id", how="left")
    sched["market_home_prob"] = devig_moneyline(sched["home_moneyline"], sched["away_moneyline"])

    try:
        inj_impact_map, _ = build_point_in_time_injury_features(injuries, snap_counts, schedules=sched)
    except TypeError:
        inj_impact_map, _ = build_point_in_time_injury_features(injuries, snap_counts)

    tg = team_game_stats.copy()
    tg["gameday"] = pd.to_datetime(tg["gameday"], errors="coerce")
    qb = qb_game_stats.copy()
    qb["gameday"] = pd.to_datetime(qb["gameday"], errors="coerce")

    short_state = _ExpMovingState(cfg.short_half_life, cfg.season_carryover)
    long_state = _ExpMovingState(cfg.long_half_life, cfg.season_carryover)
    qb_tracker = _QBRatingTracker(cfg)
    coach_ref_tracker = _CoachAndRefTracker()

    tg_by_sw = {k: v for k, v in tg.groupby(["season", "week"])}
    qb_by_sw = {k: v for k, v in qb.groupby(["season", "week"])}

    tg_sorted = tg.sort_values(["season", "week", "gameday"]).reset_index(drop=True)
    tg_sw_keys = list(zip(tg_sorted["season"].astype(int), tg_sorted["week"].astype(int)))

    feature_rows: list[dict] = []
    last_season: int | None = None
    zero_inj = {"inj_off_nonqb": 0.0, "inj_def": 0.0, "inj_qb_risk": 0.0}

    for (season, week), wk_games in sched.groupby(["season", "week"], sort=True):
        season_i, week_i = int(season), int(week)
        if last_season is not None and season_i > last_season:
            short_state.new_season()
            long_state.new_season()
            qb_tracker.new_season()
            coach_ref_tracker.new_season()
        last_season = season_i

        ref_date = wk_games["gameday"].dropna().min()
        if pd.isna(ref_date):
            ref_date = pd.Timestamp(year=season_i, month=9, day=1) + pd.Timedelta(days=7 * week_i)

        prior_mask = [(s < season_i) or (s == season_i and w < week_i) for s, w in tg_sw_keys]
        prior_tg = tg_sorted.loc[prior_mask]
        adj = _fit_opponent_adjusted_ratings(prior_tg, ref_date, cfg)

        for g in wk_games.itertuples(index=False):
            h = g.home_team
            a = g.away_team
            ah = adj.get(h, adj[ALL_TEAMS[0]])
            aa = adj.get(a, adj[ALL_TEAMS[0]])

            h_adj_net = ah["off_epa"] - ah["def_epa"]
            a_adj_net = aa["off_epa"] - aa["def_epa"]
            h_lev_net = ah["off_lev_epa"] - ah["def_lev_epa"]
            a_lev_net = aa["off_lev_epa"] - aa["def_lev_epa"]
            h_ed_net = ah["off_ed_epa"] - ah["def_ed_epa"]
            a_ed_net = aa["off_ed_epa"] - aa["def_ed_epa"]

            h_adj_sr = ah["off_sr"] - ah["def_sr"]
            a_adj_sr = aa["off_sr"] - aa["def_sr"]
            adj_sr_diff = h_adj_sr - a_adj_sr
            adj_expl_diff = (ah["off_expl"] - ah["def_expl"]) - (aa["off_expl"] - aa["def_expl"])
            adj_clean_pass_epa = (
                (ah["off_clean_pass_epa"] - ah["def_clean_pass_epa"])
                - (aa["off_clean_pass_epa"] - aa["def_clean_pass_epa"])
            )
            adj_clean_net_epa_diff = (
                (ah["off_clean_epa"] - ah["def_clean_epa"])
                - (aa["off_clean_epa"] - aa["def_clean_epa"])
            )
            epa_sr_gap_diff = (h_adj_net - a_adj_net) - 2.5 * adj_sr_diff

            adj_pass_matchup_home = ah["off_pass_epa"] + aa["def_pass_epa"]
            adj_pass_matchup_away = aa["off_pass_epa"] + ah["def_pass_epa"]
            adj_rush_matchup_home = ah["off_rush_epa"] + aa["def_rush_epa"]
            adj_rush_matchup_away = aa["off_rush_epa"] + ah["def_rush_epa"]

            base_pts = ah.get("base_pts", 22.0)
            h_pts_est = ah["off_pts"] + aa["def_pts"] - base_pts
            a_pts_est = aa["off_pts"] + ah["def_pts"] - base_pts

            hs_off, hs_def = short_state.get(h, "off_epa"), short_state.get(h, "def_epa")
            as_off, as_def = short_state.get(a, "off_epa"), short_state.get(a, "def_epa")
            hl_off, hl_def = long_state.get(h, "off_epa"), long_state.get(h, "def_epa")
            al_off, al_def = long_state.get(a, "off_epa"), long_state.get(a, "def_epa")

            apply_qb = (
                bool(qb_overrides)
                and (
                    (target_season_week is not None and (season_i, week_i) == target_season_week)
                    or (target_season_week is None and not bool(g.is_completed))
                )
            )
            h_qid = qb_tracker.resolve_qb_id(h, g.home_qb_id, qb_overrides.get(h) if apply_qb else None)
            a_qid = qb_tracker.resolve_qb_id(a, g.away_qb_id, qb_overrides.get(a) if apply_qb else None)
            h_qb_epa, h_qb_cpoe = qb_tracker.get_qb_rating(h_qid)
            a_qb_epa, a_qb_cpoe = qb_tracker.get_qb_rating(a_qid)
            h_qb_delta = h_qb_epa - qb_tracker.get_team_recent_qb_rating(h)
            a_qb_delta = a_qb_epa - qb_tracker.get_team_recent_qb_rating(a)

            # Pregame snap-weighted injuries (positive inj_off_diff means AWAY is MORE injured than HOME -> favors home)
            h_inj = inj_impact_map.get((season_i, week_i, h), zero_inj)
            a_inj = inj_impact_map.get((season_i, week_i, a), zero_inj)
            inj_off_diff = a_inj["inj_off_nonqb"] - h_inj["inj_off_nonqb"]
            inj_def_diff = a_inj["inj_def"] - h_inj["inj_def"]
            inj_net_diff = inj_off_diff + inj_def_diff
            inj_qb_risk_diff = a_inj["inj_qb_risk"] - h_inj["inj_qb_risk"]
            h_pt = float(h_inj.get("practice_trajectory", 0.0))
            a_pt = float(a_inj.get("practice_trajectory", 0.0))
            h_ss = float(h_inj.get("snap_share_slope", 0.0))
            a_ss = float(a_inj.get("snap_share_slope", 0.0))
            inj_practice_traj_diff = (h_pt if np.isfinite(h_pt) else 0.0) - (a_pt if np.isfinite(a_pt) else 0.0)
            inj_snap_slope_diff = (h_ss if np.isfinite(h_ss) else 0.0) - (a_ss if np.isfinite(a_ss) else 0.0)

            # Context, rest, travel, altitude, weather
            h_rest = float(g.home_rest) if pd.notna(g.home_rest) else 7.0
            a_rest = float(g.away_rest) if pd.notna(g.away_rest) else 7.0
            roof_str = str(g.roof).strip().lower() if pd.notna(g.roof) else ""
            is_dome = 1.0 if roof_str in DOME_ROOFS else 0.0
            raw_wind = float(g.wind) if pd.notna(g.wind) else 6.0
            raw_temp = float(g.temp) if pd.notna(g.temp) else 62.0
            wind_eff = 0.0 if is_dome else max(0.0, raw_wind - 8.0)
            cold_eff = 0.0 if is_dome else max(0.0, 40.0 - raw_temp)
            avg_pass_rate = 0.5 * (long_state.get(h, "off_pass_rate") + long_state.get(a, "off_pass_rate"))

            h_meta = STADIUM_META.get(h, (39.0, -94.0, -6, 500))
            a_meta = STADIUM_META.get(a, (39.0, -94.0, -6, 500))
            is_neutral = float(g.is_neutral)
            travel_miles = 0.0 if is_neutral else _haversine_miles(a_meta[0], a_meta[1], h_meta[0], h_meta[1])
            tz_shift = 0.0 if is_neutral else float(h_meta[2] - a_meta[2])  # +3 means West traveling East
            is_high_altitude = 1.0 if (not is_neutral and h_meta[3] >= 4500) else 0.0

            h_coach = getattr(g, "home_coach", None)
            a_coach = getattr(g, "away_coach", None)
            ref_name = getattr(g, "referee", None)
            coach_margin_diff = coach_ref_tracker.get_coach_margin(h_coach) - coach_ref_tracker.get_coach_margin(a_coach)
            coach_pass_rate_sum = coach_ref_tracker.get_coach_pass_rate(h_coach) + coach_ref_tracker.get_coach_pass_rate(a_coach)
            new_coach_diff = coach_ref_tracker.is_new_coach(a, a_coach) - coach_ref_tracker.is_new_coach(h, h_coach)
            ref_total_bias, ref_home_margin_bias = coach_ref_tracker.get_ref_biases(ref_name)
            qb_returning_diff = coach_ref_tracker.is_returning_qb(h, h_qid) - coach_ref_tracker.is_returning_qb(a, a_qid)
            early_season_flag = float(max(0.0, (5.0 - week_i) / 4.0))

            feature_rows.append(
                {
                    "game_id": g.game_id,
                    "season": season_i,
                    "week": week_i,
                    "game_type": g.game_type,
                    "gameday": g.gameday,
                    "home_team": h,
                    "away_team": a,
                    "home_qb_id": h_qid,
                    "away_qb_id": a_qid,
                    "home_qb_name": g.home_qb_name,
                    "away_qb_name": g.away_qb_name,
                    "is_completed": bool(g.is_completed),
                    "home_score": g.home_score,
                    "away_score": g.away_score,
                    "result": g.result,
                    "total": g.total,
                    "home_win": (
                        1.0 if (pd.notna(g.result) and g.result > 0)
                        else (0.5 if (pd.notna(g.result) and g.result == 0) else (0.0 if pd.notna(g.result) else np.nan))
                    ),
                    # Benchmarks (strictly excluded from FOOTBALL_FEATURE_COLS)
                    "elo_home_prob": g.elo_home_prob,
                    "elo_spread": g.elo_spread,
                    "market_spread": g.spread_line,
                    "market_total": g.total_line,
                    "market_home_prob": g.market_home_prob,
                    "home_moneyline": g.home_moneyline,
                    "away_moneyline": g.away_moneyline,
                    # --- Pure Football Features ---
                    "adj_net_epa_diff": h_adj_net - a_adj_net,
                    "adj_lev_net_epa_diff": h_lev_net - a_lev_net,
                    "adj_ed_net_epa_diff": h_ed_net - a_ed_net,
                    "adj_off_epa_diff": ah["off_epa"] - aa["off_epa"],
                    "adj_def_epa_diff": aa["def_epa"] - ah["def_epa"],
                    "adj_pass_matchup_home": adj_pass_matchup_home,
                    "adj_pass_matchup_away": adj_pass_matchup_away,
                    "adj_rush_matchup_home": adj_rush_matchup_home,
                    "adj_rush_matchup_away": adj_rush_matchup_away,
                    "adj_pts_margin_est": h_pts_est - a_pts_est,
                    "adj_pts_total_est": h_pts_est + a_pts_est,
                    "adj_off_epa_sum": ah["off_epa"] + aa["off_epa"],
                    "adj_def_epa_sum": ah["def_epa"] + aa["def_epa"],
                    "adj_clean_pass_epa": adj_clean_pass_epa,
                    "adj_clean_net_epa_diff": adj_clean_net_epa_diff,
                    "adj_sr_diff": adj_sr_diff,
                    "adj_expl_diff": adj_expl_diff,
                    "epa_sr_gap_diff": epa_sr_gap_diff,
                    "short_net_epa_diff": (hs_off - hs_def) - (as_off - as_def),
                    "long_net_epa_diff": (hl_off - hl_def) - (al_off - al_def),
                    "short_lev_epa_diff": (
                        (short_state.get(h, "off_lev_epa") - short_state.get(h, "def_lev_epa"))
                        - (short_state.get(a, "off_lev_epa") - short_state.get(a, "def_lev_epa"))
                    ),
                    "long_ed_epa_diff": (
                        (long_state.get(h, "off_ed_epa") - long_state.get(h, "def_ed_epa"))
                        - (long_state.get(a, "off_ed_epa") - long_state.get(a, "def_ed_epa"))
                    ),
                    "short_pass_epa_diff": (
                        (short_state.get(h, "off_pass_epa") - short_state.get(h, "def_pass_epa"))
                        - (short_state.get(a, "off_pass_epa") - short_state.get(a, "def_pass_epa"))
                    ),
                    "long_pass_epa_diff": (
                        (long_state.get(h, "off_pass_epa") - long_state.get(h, "def_pass_epa"))
                        - (long_state.get(a, "off_pass_epa") - long_state.get(a, "def_pass_epa"))
                    ),
                    "short_rush_epa_diff": (
                        (short_state.get(h, "off_rush_epa") - short_state.get(h, "def_rush_epa"))
                        - (short_state.get(a, "off_rush_epa") - short_state.get(a, "def_rush_epa"))
                    ),
                    "long_rush_epa_diff": (
                        (long_state.get(h, "off_rush_epa") - long_state.get(h, "def_rush_epa"))
                        - (long_state.get(a, "off_rush_epa") - long_state.get(a, "def_rush_epa"))
                    ),
                    "short_success_diff": (
                        (short_state.get(h, "off_success") - short_state.get(h, "def_success"))
                        - (short_state.get(a, "off_success") - short_state.get(a, "def_success"))
                    ),
                    "long_success_diff": (
                        (long_state.get(h, "off_success") - long_state.get(h, "def_success"))
                        - (long_state.get(a, "off_success") - long_state.get(a, "def_success"))
                    ),
                    "short_explosive_diff": (
                        (short_state.get(h, "off_explosive") - short_state.get(h, "def_explosive"))
                        - (short_state.get(a, "off_explosive") - short_state.get(a, "def_explosive"))
                    ),
                    "long_cpoe_diff": (
                        (long_state.get(h, "off_cpoe") - long_state.get(h, "def_cpoe"))
                        - (long_state.get(a, "off_cpoe") - long_state.get(a, "def_cpoe"))
                    ),
                    "long_3rd_conv_diff": (
                        (long_state.get(h, "off_3rd_conv") - long_state.get(h, "def_3rd_conv"))
                        - (long_state.get(a, "off_3rd_conv") - long_state.get(a, "def_3rd_conv"))
                    ),
                    # Home pass rush vs Away pass protection (positive favors home defense)
                    "pressure_matchup_home": long_state.get(h, "def_sack_rate") + long_state.get(a, "off_sack_rate") - 0.13,
                    # Away pass rush vs Home pass protection (positive favors away defense)
                    "pressure_matchup_away": long_state.get(a, "def_sack_rate") + long_state.get(h, "off_sack_rate") - 0.13,
                    "fumble_luck_diff": (
                        (short_state.get(h, "off_fumble_luck") - short_state.get(h, "def_fumble_luck"))
                        - (short_state.get(a, "off_fumble_luck") - short_state.get(a, "def_fumble_luck"))
                    ),
                    "pace_sum": long_state.get(h, "plays") + long_state.get(a, "plays"),
                    "rz_td_diff": long_state.get(h, "off_rz_td_rate") - long_state.get(a, "off_rz_td_rate"),
                    "home_qb_rating": h_qb_epa,
                    "away_qb_rating": a_qb_epa,
                    "qb_rating_diff": h_qb_epa - a_qb_epa,
                    "home_qb_delta": h_qb_delta,
                    "away_qb_delta": a_qb_delta,
                    "qb_delta_diff": h_qb_delta - a_qb_delta,
                    "qb_cpoe_diff": h_qb_cpoe - a_qb_cpoe,
                    "home_inj_off_nonqb": h_inj["inj_off_nonqb"],
                    "away_inj_off_nonqb": a_inj["inj_off_nonqb"],
                    "home_inj_def": h_inj["inj_def"],
                    "away_inj_def": a_inj["inj_def"],
                    "inj_off_diff": inj_off_diff,
                    "inj_def_diff": inj_def_diff,
                    "inj_net_diff": inj_net_diff,
                    "inj_qb_risk_diff": inj_qb_risk_diff,
                    "inj_practice_traj_diff": inj_practice_traj_diff,
                    "inj_snap_slope_diff": inj_snap_slope_diff,
                    "elo_diff": float(g.elo_diff) if pd.notna(g.elo_diff) else 0.0,
                    "is_neutral": is_neutral,
                    "rest_diff": h_rest - a_rest,
                    "home_bye": 1.0 if h_rest >= 12.0 else 0.0,
                    "away_bye": 1.0 if a_rest >= 12.0 else 0.0,
                    "home_short_week": 1.0 if h_rest <= 5.0 else 0.0,
                    "away_short_week": 1.0 if a_rest <= 5.0 else 0.0,
                    "div_game": float(g.div_game) if pd.notna(g.div_game) else 0.0,
                    "is_dome": is_dome,
                    "wind_eff": wind_eff,
                    "cold_eff": cold_eff,
                    "wind_x_pass_rate": wind_eff * avg_pass_rate,
                    "away_travel_k_miles": travel_miles / 1000.0,
                    "away_tz_shift": tz_shift,
                    "is_high_altitude": is_high_altitude,
                    "coach_margin_diff": coach_margin_diff,
                    "coach_pass_rate_sum": coach_pass_rate_sum,
                    "new_coach_diff": new_coach_diff,
                    "ref_total_bias": ref_total_bias,
                    "ref_home_margin_bias": ref_home_margin_bias,
                    "qb_returning_diff": qb_returning_diff,
                    "early_season_flag": early_season_flag,
                }
            )

        wk_tg = tg_by_sw.get((season_i, week_i))
        if wk_tg is not None and not wk_tg.empty:
            for _, row in wk_tg.iterrows():
                team = row["team"]
                short_state.update_row(team, row)
                long_state.update_row(team, row)

        wk_qb = qb_by_sw.get((season_i, week_i))
        if wk_qb is not None and not wk_qb.empty:
            qb_tracker.update_from_qb_games(wk_qb)

        coach_ref_tracker.update_from_week(wk_games, wk_tg)

    return pd.DataFrame(feature_rows)
