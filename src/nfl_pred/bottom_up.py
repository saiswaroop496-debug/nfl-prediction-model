"""Strictly point-in-time bottom-up team volume & implied margin composition from player projections."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_pred.config import ModelConfig, normalize_team
from nfl_pred.evaluation import week_block_bootstrap_diff
from nfl_pred.features import FOOTBALL_FEATURE_COLS
from nfl_pred.models import NFLEnsembleModel
from nfl_pred.player_features import build_player_week_features
from nfl_pred.risk import crps_gaussian

PROJ_STATS: tuple[str, ...] = (
    "passing_yards",
    "attempts",
    "passing_tds",
    "passing_interceptions",
    "passing_epa",
    "rushing_yards",
    "carries",
    "rushing_tds",
    "rushing_epa",
    "receiving_yards",
    "targets",
    "receiving_tds",
    "receiving_epa",
    "offense_pct",
)

BOTTOM_UP_FEATURE_COLS: list[str] = [
    "bu_pass_yards_diff",
    "bu_rush_yards_diff",
    "bu_rec_yards_diff",
    "bu_total_yards_diff",
    "bu_pass_epa_diff",
    "bu_rush_epa_diff",
    "bu_rec_epa_diff",
    "bu_total_epa_diff",
    "bu_pass_tds_diff",
    "bu_rush_tds_diff",
    "bu_avail_snap_share_diff",
    "bu_implied_margin",
    "bu_implied_total_yards",
]

OFFENSIVE_SKILL_POSITIONS: frozenset[str] = frozenset({"QB", "RB", "WR", "TE", "FB"})
RECEIVING_POSITIONS: frozenset[str] = frozenset({"WR", "TE", "RB", "FB"})


def _shrunk_projection(
    r4: np.ndarray,
    std: np.ndarray,
    ps: np.ndarray,
    games_played: np.ndarray,
) -> np.ndarray:
    """Empirical-Bayes blend of rolling-4, season-to-date, and prior-season lagged stats."""
    has_r4 = np.isfinite(r4)
    has_std = np.isfinite(std)
    has_ps = np.isfinite(ps)

    in_season = np.where(
        has_r4 & has_std,
        0.55 * r4 + 0.45 * std,
        np.where(has_r4, r4, np.where(has_std, std, np.nan)),
    )
    has_in = np.isfinite(in_season) & (games_played > 0)
    w_in = games_played / (games_played + 3.0)

    blended = np.where(
        has_in & has_ps,
        w_in * in_season + (1.0 - w_in) * ps,
        np.where(has_in, in_season, np.where(has_ps, ps, 0.0)),
    )
    return np.nan_to_num(blended, nan=0.0, posinf=0.0, neginf=0.0)


def project_player_week_volumes(player_feat_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly point-in-time expected player volumes & EPA from lagged features.

    Uses only lagged (`r4_*`, `std_*`, `ps_*`) and pre-kickoff injury/trajectory signals;
    never touches current-week realized stats or market lines.
    """
    df = player_feat_df.copy()
    df["team"] = df["team"].map(normalize_team)
    df["position"] = df["position"].fillna("").astype(str).str.upper().str.strip()

    games_played = pd.to_numeric(df.get("games_played", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    inj_num = pd.to_numeric(df.get("inj_status_num", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    prac_traj = pd.to_numeric(df.get("practice_trajectory", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    snap_slope = pd.to_numeric(df.get("snap_share_slope", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    avail_weight = np.clip(1.0 - inj_num + 0.05 * prac_traj, 0.0, 1.0)
    slope_mult = np.clip(1.0 + 0.5 * snap_slope, 0.85, 1.15)
    df["bu_avail_weight"] = avail_weight

    for stat in PROJ_STATS:
        r4_col = f"r4_{stat}"
        std_col = f"std_{stat}"
        ps_col = f"ps_{stat}"
        r4 = pd.to_numeric(df[r4_col], errors="coerce").to_numpy(dtype=float) if r4_col in df.columns else np.full(len(df), np.nan)
        std = pd.to_numeric(df[std_col], errors="coerce").to_numpy(dtype=float) if std_col in df.columns else np.full(len(df), np.nan)
        ps = pd.to_numeric(df[ps_col], errors="coerce").to_numpy(dtype=float) if ps_col in df.columns else np.full(len(df), np.nan)

        raw_proj = _shrunk_projection(r4, std, ps, games_played)
        # Apply snap-trend multiplier only to non-efficiency volume stats
        if stat in ("passing_epa", "rushing_epa", "receiving_epa", "offense_pct"):
            df[f"proj_{stat}"] = avail_weight * raw_proj
        else:
            df[f"proj_{stat}"] = avail_weight * slope_mult * raw_proj

    return df


def compose_team_week_projections(player_proj_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate point-in-time player projections to (season, week, team) expected volumes."""
    df = player_proj_df.copy()
    keys = ["season", "week", "team"]

    # QB passing volume & efficiency
    qb_df = df[df["position"] == "QB"]
    qb_agg = (
        qb_df.groupby(keys, as_index=False)
        .agg(
            bu_exp_pass_yards=("proj_passing_yards", "sum"),
            bu_exp_pass_attempts=("proj_attempts", "sum"),
            bu_exp_pass_tds=("proj_passing_tds", "sum"),
            bu_exp_pass_ints=("proj_passing_interceptions", "sum"),
            bu_exp_pass_epa=("proj_passing_epa", "sum"),
        )
    )

    # Pass-catcher receiving volume & efficiency
    rec_df = df[df["position"].isin(RECEIVING_POSITIONS)]
    rec_agg = (
        rec_df.groupby(keys, as_index=False)
        .agg(
            bu_exp_rec_yards=("proj_receiving_yards", "sum"),
            bu_exp_targets=("proj_targets", "sum"),
            bu_exp_rec_tds=("proj_receiving_tds", "sum"),
            bu_exp_rec_epa=("proj_receiving_epa", "sum"),
        )
    )

    # Rushing volume & efficiency across offensive skill players
    skill_df = df[df["position"].isin(OFFENSIVE_SKILL_POSITIONS)]
    rush_agg = (
        skill_df.groupby(keys, as_index=False)
        .agg(
            bu_exp_rush_yards=("proj_rushing_yards", "sum"),
            bu_exp_carries=("proj_carries", "sum"),
            bu_exp_rush_tds=("proj_rushing_tds", "sum"),
            bu_exp_rush_epa=("proj_rushing_epa", "sum"),
            bu_avail_snap_share=("proj_offense_pct", "sum"),
        )
    )

    base_keys = df[keys].dropna().drop_duplicates().reset_index(drop=True)
    team_df = (
        base_keys.merge(qb_agg, on=keys, how="left")
        .merge(rec_agg, on=keys, how="left")
        .merge(rush_agg, on=keys, how="left")
        .fillna(0.0)
    )

    team_df["bu_comp_pass_yards"] = 0.55 * team_df["bu_exp_pass_yards"] + 0.45 * team_df["bu_exp_rec_yards"]
    team_df["bu_exp_total_yards"] = team_df["bu_comp_pass_yards"] + team_df["bu_exp_rush_yards"]
    team_df["bu_exp_total_epa"] = (
        team_df["bu_exp_pass_epa"] + team_df["bu_exp_rush_epa"] + 0.5 * team_df["bu_exp_rec_epa"]
    )
    return team_df


def build_bottom_up_game_features(
    schedules: pd.DataFrame,
    player_feat_df: pd.DataFrame | None = None,
    min_season: int | None = None,
) -> pd.DataFrame:
    """Build game-level bottom-up expected passing/rushing volume and implied margin.

    Strictly point-in-time and free of any market odds or current-week outcomes.
    """
    sched = schedules.copy()
    sched["home_team"] = sched["home_team"].map(normalize_team)
    sched["away_team"] = sched["away_team"].map(normalize_team)
    sched["season"] = pd.to_numeric(sched["season"], errors="coerce").astype(int)
    sched["week"] = pd.to_numeric(sched["week"], errors="coerce").astype(int)
    if min_season is not None:
        sched = sched[sched["season"] >= min_season].copy()

    if player_feat_df is None:
        player_feat_df = build_player_week_features(schedules=schedules, min_season=min_season)

    proj_df = project_player_week_volumes(player_feat_df)
    team_df = compose_team_week_projections(proj_df)

    team_cols = [
        "bu_exp_pass_yards",
        "bu_exp_rec_yards",
        "bu_comp_pass_yards",
        "bu_exp_rush_yards",
        "bu_exp_total_yards",
        "bu_exp_pass_epa",
        "bu_exp_rush_epa",
        "bu_exp_rec_epa",
        "bu_exp_total_epa",
        "bu_exp_pass_tds",
        "bu_exp_rush_tds",
        "bu_avail_snap_share",
    ]

    home_rename = {c: f"home_{c}" for c in team_cols}
    away_rename = {c: f"away_{c}" for c in team_cols}

    home_sub = team_df[["season", "week", "team"] + team_cols].rename(columns={"team": "home_team", **home_rename})
    away_sub = team_df[["season", "week", "team"] + team_cols].rename(columns={"team": "away_team", **away_rename})

    out = sched[["game_id", "season", "week", "home_team", "away_team", "is_neutral"]].merge(
        home_sub, on=["season", "week", "home_team"], how="left"
    ).merge(
        away_sub, on=["season", "week", "away_team"], how="left"
    )

    for c in list(home_rename.values()) + list(away_rename.values()):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)

    out["bu_pass_yards_diff"] = out["home_bu_comp_pass_yards"] - out["away_bu_comp_pass_yards"]
    out["bu_rush_yards_diff"] = out["home_bu_exp_rush_yards"] - out["away_bu_exp_rush_yards"]
    out["bu_rec_yards_diff"] = out["home_bu_exp_rec_yards"] - out["away_bu_exp_rec_yards"]
    out["bu_total_yards_diff"] = out["home_bu_exp_total_yards"] - out["away_bu_exp_total_yards"]
    out["bu_pass_epa_diff"] = out["home_bu_exp_pass_epa"] - out["away_bu_exp_pass_epa"]
    out["bu_rush_epa_diff"] = out["home_bu_exp_rush_epa"] - out["away_bu_exp_rush_epa"]
    out["bu_rec_epa_diff"] = out["home_bu_exp_rec_epa"] - out["away_bu_exp_rec_epa"]
    out["bu_total_epa_diff"] = out["home_bu_exp_total_epa"] - out["away_bu_exp_total_epa"]
    out["bu_pass_tds_diff"] = out["home_bu_exp_pass_tds"] - out["away_bu_exp_pass_tds"]
    out["bu_rush_tds_diff"] = out["home_bu_exp_rush_tds"] - out["away_bu_exp_rush_tds"]
    out["bu_avail_snap_share_diff"] = out["home_bu_avail_snap_share"] - out["away_bu_avail_snap_share"]
    out["bu_implied_total_yards"] = out["home_bu_exp_total_yards"] + out["away_bu_exp_total_yards"]

    is_neutral = pd.to_numeric(out["is_neutral"], errors="coerce").fillna(0.0)
    out["bu_implied_margin"] = (
        0.040 * out["bu_total_yards_diff"]
        + 0.45 * out["bu_total_epa_diff"]
        + 1.8 * (1.0 - is_neutral)
    )

    return out


def evaluate_bottom_up_oof(
    features_df: pd.DataFrame,
    bu_game_df: pd.DataFrame,
    eval_start_season: int = 2022,
    eval_end_season: int = 2026,
    retrain_every_n_weeks: int = 2,
    sim_paths: int = 5000,
) -> dict:
    """Run paired walk-forward OOF evaluation comparing baseline vs bottom-up augmented model."""
    merged = features_df.merge(
        bu_game_df[["game_id"] + BOTTOM_UP_FEATURE_COLS],
        on="game_id",
        how="left",
    )
    for col in BOTTOM_UP_FEATURE_COLS:
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0)

    completed = (
        merged[merged["is_completed"]]
        .dropna(subset=["result", "total"])
        .sort_values(["season", "week", "gameday", "game_id"])
        .reset_index(drop=True)
    )

    eval_weeks = (
        completed[(completed["season"] >= eval_start_season) & (completed["season"] <= eval_end_season)][
            ["season", "week"]
        ]
        .drop_duplicates()
        .sort_values(["season", "week"])
        .to_records(index=False)
    )

    base_cols = [c for c in FOOTBALL_FEATURE_COLS if c in completed.columns]
    aug_cols = base_cols + BOTTOM_UP_FEATURE_COLS

    base_model: NFLEnsembleModel | None = None
    aug_model: NFLEnsembleModel | None = None
    last_train_idx = -999
    rows: list[pd.DataFrame] = []

    for idx, (season, week) in enumerate(eval_weeks):
        season_i, week_i = int(season), int(week)
        train_mask = (completed["season"] < season_i) | (
            (completed["season"] == season_i) & (completed["week"] < week_i)
        )
        test_mask = (completed["season"] == season_i) & (completed["week"] == week_i)
        train_df = completed.loc[train_mask]
        test_df = completed.loc[test_mask]
        if len(train_df) < 200 or test_df.empty:
            continue

        if base_model is None or week_i == 1 or (idx - last_train_idx) >= retrain_every_n_weeks:
            base_model = NFLEnsembleModel(feature_cols=base_cols, sim_paths=sim_paths).fit(train_df)
            aug_model = NFLEnsembleModel(feature_cols=aug_cols, sim_paths=sim_paths).fit(train_df)
            last_train_idx = idx

        p_base = base_model.predict_components(test_df)[["game_id", "pred_margin", "pred_sigma_margin"]].rename(
            columns={"pred_margin": "base_margin", "pred_sigma_margin": "base_sigma"}
        )
        p_aug = aug_model.predict_components(test_df)[["game_id", "pred_margin", "pred_sigma_margin"]].rename(
            columns={"pred_margin": "aug_margin", "pred_sigma_margin": "aug_sigma"}
        )
        wk_out = (
            test_df[["game_id", "season", "week", "result"]]
            .merge(p_base, on="game_id", how="left")
            .merge(p_aug, on="game_id", how="left")
        )
        rows.append(wk_out)

    eval_df = pd.concat(rows, ignore_index=True)
    y_margin = eval_df["result"].to_numpy(dtype=float)

    ae_base = np.abs(y_margin - eval_df["base_margin"].to_numpy(dtype=float))
    ae_aug = np.abs(y_margin - eval_df["aug_margin"].to_numpy(dtype=float))

    crps_base = crps_gaussian(
        y_margin,
        eval_df["base_margin"].to_numpy(dtype=float),
        eval_df["base_sigma"].to_numpy(dtype=float),
    )
    crps_aug = crps_gaussian(
        y_margin,
        eval_df["aug_margin"].to_numpy(dtype=float),
        eval_df["aug_sigma"].to_numpy(dtype=float),
    )

    week_blocks = (
        eval_df["season"].astype(int).astype(str) + "-W" + eval_df["week"].astype(int).astype(str).str.zfill(2)
    ).to_numpy()

    return {
        "eval_seasons": sorted(eval_df["season"].astype(int).unique().tolist()),
        "n_games": int(len(eval_df)),
        "baseline_margin_mae": round(float(np.mean(ae_base)), 4),
        "bottom_up_margin_mae": round(float(np.mean(ae_aug)), 4),
        "baseline_margin_crps": round(float(np.mean(crps_base)), 4),
        "bottom_up_margin_crps": round(float(np.mean(crps_aug)), 4),
        "bootstrap_margin_mae": week_block_bootstrap_diff(ae_aug, ae_base, week_blocks),
        "bootstrap_margin_crps": week_block_bootstrap_diff(crps_aug, crps_base, week_blocks),
    }
