"""Stage 3: Institutional Player & Props Projection Engine (NGS + Usage + Snap Share + Matchup Context)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nfl_pred.config import DATA_DIR, REPORTS_DIR, ensure_dirs, normalize_team
from nfl_pred.player_features import build_player_week_features

EXT_FEAT_PW = DATA_DIR / "external_lake" / "nfl_model" / "data" / "features" / "player_week.parquet"
EXT_LAKE_PW = DATA_DIR / "external_lake" / "nfl_model" / "data" / "lake" / "player_week.parquet"
EXT_INJURIES = DATA_DIR / "external_lake" / "nfl_model" / "data" / "lake" / "injuries.parquet"

# Core point-in-time player features (strictly pregame from external feature store + game environment)
BASE_PLAYER_FEATURES: list[str] = [
    "is_home",
    "games_played",
    "ps_games",
    "inj_status_num",
    "std_offense_snaps",
    "r4_offense_snaps",
    "std_offense_pct",
    "r4_offense_pct",
    "ps_offense_pct",
    "std_targets",
    "r4_targets",
    "ps_targets",
    "std_carries",
    "r4_carries",
    "ps_carries",
    "std_receptions",
    "r4_receptions",
    "ps_receptions",
    "std_receiving_yards",
    "r4_receiving_yards",
    "ps_receiving_yards",
    "std_rushing_yards",
    "r4_rushing_yards",
    "ps_rushing_yards",
    "std_passing_yards",
    "r4_passing_yards",
    "ps_passing_yards",
    "std_attempts",
    "r4_attempts",
    "ps_attempts",
    "std_tds_total",
    "r4_tds_total",
    "ps_tds_total",
    "std_fantasy_points_ppr",
    "r4_fantasy_points_ppr",
    "ps_fantasy_points_ppr",
    "std_target_share",
    "r4_target_share",
    "ps_target_share",
    "std_air_yards_share",
    "r4_air_yards_share",
    "std_wopr",
    "r4_wopr",
    "ps_wopr",
    "std_receiving_epa",
    "r4_receiving_epa",
    "std_rushing_epa",
    "r4_rushing_epa",
    "std_passing_epa",
    "r4_passing_epa",
    "std_qbr_total",
    "r4_qbr_total",
    "std_ngs_receiving_avg_separation",
    "r4_ngs_receiving_avg_separation",
    "std_ngs_receiving_avg_yac_above_expectation",
    "r4_ngs_receiving_catch_percentage",
    "std_ngs_passing_avg_time_to_throw",
    "std_ngs_passing_avg_intended_air_yards",
    "std_ngs_rushing_efficiency",
    "std_ngs_rushing_rush_yards_over_expected_per_att",
    # Game environment from Stage 2 (pure football projections — zero market leakage)
    "team_implied_pts",
    "opp_implied_pts",
    "game_pred_total",
    "team_pred_margin",
    "is_dome",
    "wind_eff",
]

# Position -> list of (target_col, baseline_r4_col, min_snaps_filter)
PROP_SPECS: dict[str, list[tuple[str, str]]] = {
    "QB": [
        ("passing_yards", "r4_passing_yards"),
        ("passing_tds", "r4_tds_total"),
        ("fantasy_points_ppr", "r4_fantasy_points_ppr"),
    ],
    "RB": [
        ("rushing_yards", "r4_rushing_yards"),
        ("receiving_yards", "r4_receiving_yards"),
        ("fantasy_points_ppr", "r4_fantasy_points_ppr"),
    ],
    "WR": [
        ("receiving_yards", "r4_receiving_yards"),
        ("receptions", "r4_receptions"),
        ("fantasy_points_ppr", "r4_fantasy_points_ppr"),
    ],
    "TE": [
        ("receiving_yards", "r4_receiving_yards"),
        ("receptions", "r4_receptions"),
        ("fantasy_points_ppr", "r4_fantasy_points_ppr"),
    ],
}

INJ_STATUS_MAP = {"out": 1.0, "doubtful": 0.78, "questionable": 0.25}


def _load_player_modeling_frame(game_features_df: pd.DataFrame) -> pd.DataFrame:
    if not EXT_LAKE_PW.exists():
        raise FileNotFoundError(
            "Raw player lake not found under data/external_lake/nfl_model/data/lake/player_week.parquet."
        )

    # Use the corruption-tested in-repo point-in-time generator (never the frozen external feature archive)
    pw = build_player_week_features(min_season=2016)
    pw = pw[pw["position"].isin(["QB", "RB", "WR", "TE"])].copy()
    pw["team"] = pw["team"].map(normalize_team)
    pw["opponent_team"] = pw["opponent_team"].map(normalize_team)
    if "inj_report_status" in pw.columns:
        pw["inj_status_num"] = (
            pw["inj_report_status"].fillna("").astype(str).str.lower().str.strip().map(INJ_STATUS_MAP).fillna(0.0)
        )
    elif "inj_status_num" not in pw.columns:
        pw["inj_status_num"] = 0.0

    # Join actual targets from raw weekly player stats (strictly on season, week, player_id)
    target_cols = ["season", "week", "player_id", "passing_yards", "passing_tds", "rushing_yards", "receiving_yards", "receptions", "fantasy_points_ppr"]
    raw_pw = pd.read_parquet(EXT_LAKE_PW, columns=target_cols).drop_duplicates(subset=["season", "week", "player_id"])
    drop_overlap = [c for c in target_cols if c not in ("season", "week", "player_id") and c in pw.columns]
    if drop_overlap:
        pw = pw.drop(columns=drop_overlap)

    df = pw.merge(raw_pw, on=["season", "week", "player_id"], how="left")

    # Attach team-level pregame environment (from game_features_df) without market leakage
    home_env = game_features_df[["season", "week", "home_team", "adj_pts_total_est", "adj_pts_margin_est", "is_dome", "wind_eff"]].rename(
        columns={"home_team": "team", "adj_pts_total_est": "game_pred_total", "adj_pts_margin_est": "team_pred_margin"}
    )
    away_env = game_features_df[["season", "week", "away_team", "adj_pts_total_est", "adj_pts_margin_est", "is_dome", "wind_eff"]].rename(
        columns={"away_team": "team", "adj_pts_total_est": "game_pred_total"}
    )
    away_env["team_pred_margin"] = -away_env["adj_pts_margin_est"]
    away_env = away_env.drop(columns=["adj_pts_margin_est"])

    env = pd.concat([home_env, away_env], ignore_index=True).drop_duplicates(subset=["season", "week", "team"])
    env["team_implied_pts"] = 0.5 * (env["game_pred_total"] + env["team_pred_margin"])
    env["opp_implied_pts"] = 0.5 * (env["game_pred_total"] - env["team_pred_margin"])

    df = df.merge(env, on=["season", "week", "team"], how="left")
    return df


def _fit_prop_ensemble(X_tr: np.ndarray, y_tr: np.ndarray):
    ridge = Pipeline(
        steps=[
            ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("sc", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(1.0, 4.0, 15))),
        ]
    ).fit(X_tr, y_tr)
    hgb = Pipeline(
        steps=[
            ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "hgb",
                HistGradientBoostingRegressor(
                    max_iter=140,
                    learning_rate=0.04,
                    max_depth=4,
                    max_leaf_nodes=15,
                    min_samples_leaf=40,
                    l2_regularization=10.0,
                    random_state=42,
                ),
            ),
        ]
    ).fit(X_tr, y_tr)
    return ridge, hgb


def _predict_prop_ensemble(models, X: np.ndarray) -> np.ndarray:
    ridge, hgb = models
    pred = 0.45 * ridge.predict(X) + 0.55 * hgb.predict(X)
    return np.clip(pred, 0.0, None)


def run_player_props_pipeline(
    game_features_df: pd.DataFrame,
    upcoming_predictions: list[dict],
    eval_start_season: int = 2022,
) -> tuple[dict, list[dict]]:
    """Run walk-forward backtest across QB/RB/WR/TE props and generate live upcoming-week projections."""
    ensure_dirs()
    df = _load_player_modeling_frame(game_features_df)
    avail_feats = [c for c in BASE_PLAYER_FEATURES if c in df.columns]

    # Filter to active skill-position players (avoiding 1-snap special-teamers distorting prop MAE)
    active_mask = (df["r4_offense_pct"].fillna(0.0) >= 0.20) | (df["std_offense_pct"].fillna(0.0) >= 0.25)
    df_active = df[active_mask].copy()

    backtest_summary: dict[str, dict] = {}
    fitted_models: dict[tuple[str, str], tuple] = {}
    residual_quantiles: dict[tuple[str, str], tuple[float, float]] = {}

    for pos, targets in PROP_SPECS.items():
        pos_df = df_active[df_active["position"] == pos].sort_values(["season", "week"]).copy()
        backtest_summary[pos] = {}
        eval_seasons = sorted([int(s) for s in pos_df["season"].dropna().unique() if int(s) >= eval_start_season])

        for target_col, base_col in targets:
            sub = pos_df.dropna(subset=[target_col]).copy()
            # Filter out tiny-role backup QBs (<10 pass attempts avg) for cleaner QB prop benchmarks
            if pos == "QB":
                sub = sub[(sub["r4_attempts"].fillna(0.0) >= 12.0) | (sub["std_attempts"].fillna(0.0) >= 12.0)]

            oof_y, oof_pred, oof_base = [], [], []
            for yr in eval_seasons:
                tr = sub[sub["season"] < yr]
                te = sub[sub["season"] == yr]
                if len(tr) < 150 or te.empty:
                    continue
                X_tr = np.where(np.isfinite(tr[avail_feats].to_numpy(dtype=float)), tr[avail_feats].to_numpy(dtype=float), np.nan)
                y_tr = tr[target_col].to_numpy(dtype=float)
                X_te = np.where(np.isfinite(te[avail_feats].to_numpy(dtype=float)), te[avail_feats].to_numpy(dtype=float), np.nan)
                y_te = te[target_col].to_numpy(dtype=float)

                mdl = _fit_prop_ensemble(X_tr, y_tr)
                p_te = _predict_prop_ensemble(mdl, X_te)
                b_te = te[base_col].fillna(tr[target_col].mean()).to_numpy(dtype=float)

                oof_y.append(y_te)
                oof_pred.append(p_te)
                oof_base.append(b_te)

            if oof_y:
                y_all = np.concatenate(oof_y)
                p_all = np.concatenate(oof_pred)
                b_all = np.concatenate(oof_base)
                res = y_all - p_all
                q10, q90 = float(np.quantile(res, 0.10)), float(np.quantile(res, 0.90))
                residual_quantiles[(pos, target_col)] = (q10, q90)

                mae_m = float(np.mean(np.abs(y_all - p_all)))
                mae_b = float(np.mean(np.abs(y_all - b_all)))
                rmse_m = float(np.sqrt(np.mean((y_all - p_all) ** 2)))
                ss_res = float(np.sum((y_all - p_all) ** 2))
                ss_tot = float(np.sum((y_all - np.mean(y_all)) ** 2))
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
                cov80 = float(np.mean((y_all >= np.maximum(0.0, p_all + q10)) & (y_all <= p_all + q90)))

                backtest_summary[pos][target_col] = {
                    "n_player_weeks": int(len(y_all)),
                    "model_mae": round(mae_m, 2),
                    "baseline_r4_mae": round(mae_b, 2),
                    "mae_improvement_pct": round(((mae_b - mae_m) / mae_b) * 100.0, 2) if mae_b > 0 else 0.0,
                    "model_rmse": round(rmse_m, 2),
                    "r2": round(r2, 3),
                    "cov80_actual": round(cov80, 4),
                }
            else:
                residual_quantiles[(pos, target_col)] = (-15.0, 15.0)

            # Fit final production prop model on all historical completed player-weeks
            if len(sub) >= 150:
                X_full = np.where(np.isfinite(sub[avail_feats].to_numpy(dtype=float)), sub[avail_feats].to_numpy(dtype=float), np.nan)
                y_full = sub[target_col].to_numpy(dtype=float)
                fitted_models[(pos, target_col)] = _fit_prop_ensemble(X_full, y_full)

    # Generate live upcoming-week projections by carrying forward each active player's latest season profile
    projections: list[dict] = []
    if upcoming_predictions:
        target_season = int(upcoming_predictions[0]["season"])
        target_week = int(upcoming_predictions[0]["week"])

        # Latest injury report statuses for target week (if available)
        wk_inj_status: dict[tuple[str, str], str] = {}
        if EXT_INJURIES.exists():
            inj_df = pd.read_parquet(EXT_INJURIES)
            wk_inj = inj_df[(inj_df["season"] == target_season) & (inj_df["week"] == target_week)]
            for r in wk_inj.itertuples(index=False):
                t = normalize_team(getattr(r, "team", None))
                nm = str(getattr(r, "full_name", "")).strip().lower()
                st = str(getattr(r, "report_status", "")).strip()
                if t and nm and st:
                    wk_inj_status[(t, nm)] = st

        # Build team -> upcoming game context map
        team_ctx: dict[str, dict] = {}
        for g in upcoming_predictions:
            team_ctx[g["home_team"]] = {
                "game_id": g["game_id"],
                "opponent": g["away_team"],
                "is_home": 1.0,
                "team_implied_pts": g["pred_home_score"],
                "opp_implied_pts": g["pred_away_score"],
                "game_pred_total": g["pred_total"],
                "team_pred_margin": g["pred_margin"],
            }
            team_ctx[g["away_team"]] = {
                "game_id": g["game_id"],
                "opponent": g["home_team"],
                "is_home": 0.0,
                "team_implied_pts": g["pred_away_score"],
                "opp_implied_pts": g["pred_home_score"],
                "game_pred_total": g["pred_total"],
                "team_pred_margin": -g["pred_margin"],
            }

        # Latest player row from current season (strictly prior to target_week)
        cur_season_pw = df_active[(df_active["season"] == target_season) & (df_active["week"] < target_week)].copy()
        if cur_season_pw.empty:
            cur_season_pw = df_active[df_active["season"] == df_active["season"].max()].copy()

        latest_players = (
            cur_season_pw.sort_values("week")
            .groupby("player_id", as_index=False)
            .last()
        )
        latest_players = latest_players[latest_players["team"].isin(team_ctx.keys())].copy()

        # Override game environment & current-week injury status for upcoming week
        for idx, row in latest_players.iterrows():
            t = row["team"]
            ctx = team_ctx[t]
            latest_players.at[idx, "is_home"] = ctx["is_home"]
            latest_players.at[idx, "team_implied_pts"] = ctx["team_implied_pts"]
            latest_players.at[idx, "opp_implied_pts"] = ctx["opp_implied_pts"]
            latest_players.at[idx, "game_pred_total"] = ctx["game_pred_total"]
            latest_players.at[idx, "team_pred_margin"] = ctx["team_pred_margin"]
            nm_key = str(row["player_display_name"]).strip().lower()
            st = wk_inj_status.get((t, nm_key), "")
            latest_players.at[idx, "inj_report_status"] = st
            latest_players.at[idx, "inj_status_num"] = INJ_STATUS_MAP.get(st.lower(), 0.0)

        for pos, targets in PROP_SPECS.items():
            sub = latest_players[latest_players["position"] == pos].copy()
            if pos == "QB":
                sub = sub[(sub["r4_attempts"].fillna(0.0) >= 12.0) | (sub["std_attempts"].fillna(0.0) >= 12.0)]
            if sub.empty:
                continue

            X_up = np.where(np.isfinite(sub[avail_feats].to_numpy(dtype=float)), sub[avail_feats].to_numpy(dtype=float), np.nan)
            preds_by_col: dict[str, np.ndarray] = {}
            for target_col, _ in targets:
                if (pos, target_col) in fitted_models:
                    preds_by_col[target_col] = _predict_prop_ensemble(fitted_models[(pos, target_col)], X_up)

            for i, (_, r) in enumerate(sub.iterrows()):
                t = str(r["team"])
                ctx = team_ctx[t]
                rec: dict = {
                    "season": target_season,
                    "week": target_week,
                    "game_id": ctx["game_id"],
                    "player_id": str(r["player_id"]),
                    "player_name": str(r["player_display_name"]),
                    "position": pos,
                    "team": t,
                    "opponent": ctx["opponent"],
                    "is_home": bool(ctx["is_home"]),
                    "injury_status": str(r["inj_report_status"] or "Active"),
                    "snap_pct_r4": round(float(r["r4_offense_pct"] or 0.0) * 100.0, 1),
                    "target_share_r4": round(float(r["r4_target_share"] or 0.0) * 100.0, 1) if pd.notna(r.get("r4_target_share")) else None,
                    "ngs_highlight": (
                        f"QBR {r['std_qbr_total']:.1f}" if pos == "QB" and pd.notna(r.get("std_qbr_total"))
                        else (
                            f"RYOE/att {r['std_ngs_rushing_rush_yards_over_expected_per_att']:+.2f}" if pos == "RB" and pd.notna(r.get("std_ngs_rushing_rush_yards_over_expected_per_att"))
                            else (
                                f"Sep {r['std_ngs_receiving_avg_separation']:.2f} yd" if pos in ("WR", "TE") and pd.notna(r.get("std_ngs_receiving_avg_separation"))
                                else "—"
                            )
                        )
                    ),
                }
                for target_col, _ in targets:
                    val = float(preds_by_col[target_col][i])
                    q10, q90 = residual_quantiles[(pos, target_col)]
                    rec[f"proj_{target_col}"] = round(val, 1)
                    rec[f"proj_{target_col}_p10"] = round(max(0.0, val + q10), 1)
                    rec[f"proj_{target_col}_p90"] = round(val + q90, 1)
                projections.append(rec)

        projections.sort(key=lambda x: x.get("proj_fantasy_points_ppr", 0.0), reverse=True)

    (REPORTS_DIR / "player_backtest_summary.json").write_text(json.dumps(backtest_summary, indent=2), encoding="utf-8")
    (REPORTS_DIR / "player_projections.json").write_text(json.dumps(projections, indent=2, default=str), encoding="utf-8")
    return backtest_summary, projections
