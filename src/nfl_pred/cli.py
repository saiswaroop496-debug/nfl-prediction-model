"""Command-line interface for the Total Institutional NFL Prediction Platform (Stages 1–3)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import pandas as pd
from rich.console import Console
from rich.table import Table

from nfl_pred.audit import append_audit_ledger, freeze_immutable_run, run_six_gate_audit
from nfl_pred.config import (
    DATA_PROCESSED_DIR,
    DEFAULT_END_SEASON,
    DEFAULT_START_SEASON,
    MODELS_DIR,
    REPORTS_DIR,
    ModelConfig,
    RiskConfig,
    ensure_dirs,
    normalize_team,
)
from nfl_pred.data_loader import load_cached_data, sync_nflverse_data
from nfl_pred.espn_odds import compute_line_movement_and_clv, snapshot_forward_openers, snapshot_live_espn_odds
from nfl_pred.evaluation import run_walk_forward_backtest
from nfl_pred.features import build_feature_table
from nfl_pred.injuries import build_point_in_time_injury_features
from nfl_pred.market_residual import MarketResidualModel, evaluate_market_residual_walk_forward
from nfl_pred.models import NFLEnsembleModel
from nfl_pred.ot_bookset import EMPIRICAL_NFL_OT_EXCESS_PTS, estimate_pregame_ot_prob, prob_over_regulation
from nfl_pred.player_props import run_player_props_pipeline
from nfl_pred.report import append_clv_log, render_html_report
from nfl_pred.risk import build_slate_risk_recommendations
from nfl_pred.server import run_server
from nfl_pred.sportsdata import SportsDataClient

console = Console()


def _parse_qb_overrides(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid --qb-override '{item}'. Expected format TEAM=QB_ID.")
        team, qid = item.split("=", 1)
        nt = normalize_team(team)
        if nt:
            out[nt] = qid.strip()
    return out


def _print_backtest_table(summary: dict, residual_summary: dict | None = None) -> None:
    table = Table(title=f"Walk-Forward Out-of-Sample Benchmark ({summary['n_games']} Games)")
    table.add_column("Model", style="bold")
    table.add_column("Log-Loss ↓", justify="right")
    table.add_column("Brier ↓", justify="right")
    table.add_column("Win Acc ↑", justify="right")
    table.add_column("ECE ↓", justify="right")
    table.add_column("Spread MAE ↓", justify="right")
    table.add_column("Margin CRPS ↓", justify="right")
    table.add_column("Total MAE ↓", justify="right")
    table.add_column("90% CI Cov", justify="right")

    order = [
        ("ensemble_pure_football", "Stage 2A: 3-Family Ensemble (Pure Football)"),
        ("ridge_only", "Ridge Only"),
        ("huber_only", "Huber Robust Only"),
        ("lgb_only", "LightGBM Only"),
        ("elo_baseline", "Dynamic Elo Baseline"),
        ("market_closing_lines", "Closing Market Lines"),
    ]
    for key, label in order:
        m = summary["models"][key]
        ece_s = f"{m['ece']:.4f}" if "ece" in m else "—"
        crps_s = f"{m['margin_crps']:.2f}" if "margin_crps" in m else "—"
        t_mae = f"{m['total_mae']:.2f}" if "total_mae" in m else "—"
        cov = (
            f"M:{m['margin_90ci_coverage']*100:.1f}% / T:{m['total_90ci_coverage']*100:.1f}%"
            if "margin_90ci_coverage" in m
            else "—"
        )
        table.add_row(
            label,
            f"{m['log_loss']:.4f}",
            f"{m['brier']:.4f}",
            f"{m['accuracy']*100:.1f}%",
            ece_s,
            f"{m['margin_mae']:.2f}",
            crps_s,
            t_mae,
            cov,
        )
    if residual_summary and residual_summary.get("evaluated"):
        table.add_row(
            f"Stage 2B: Market-Residual ({residual_summary['n_games']}g)",
            f"{residual_summary['hybrid_log_loss']:.4f}",
            "—",
            "—",
            "—",
            f"{residual_summary['hybrid_margin_mae']:.2f}",
            f"{residual_summary['hybrid_margin_crps']:.2f}",
            f"{residual_summary['hybrid_total_mae']:.2f}",
            "—",
        )
    console.print(table)
    boot = summary.get("bootstrap_vs_elo", {})
    if "log_loss" in boot:
        ll_b = boot["log_loss"]
        crps_b = boot.get("margin_crps", {})
        console.print(
            f"[bold]Paired Bootstrap vs Elo:[/bold] "
            f"Log-Loss Δ={ll_b['mean_diff']:+.5f} (95% CI [{ll_b['ci95_low']:+.5f}, {ll_b['ci95_high']:+.5f}], p={ll_b['p_value_better']}) · "
            f"CRPS Δ={crps_b.get('mean_diff', 0):+.4f} (p={crps_b.get('p_value_better', 'N/A')})"
        )
    sgp = summary.get("sgp_copula_verification", {})
    if sgp:
        console.print(
            f"[bold]Student-t Copula SGP Verification (Home Win & Over · {sgp['n_games']}g):[/bold] "
            f"Copula Log-Loss={sgp['copula_log_loss']:.4f} (Brier={sgp['copula_brier']:.4f}) vs "
            f"Naive Indep Log-Loss={sgp['naive_indep_log_loss']:.4f} (Brier={sgp['naive_indep_brier']:.4f}) · "
            f"Hit={sgp['actual_hit_rate']*100:.1f}% vs Pred={sgp['copula_mean_prob']*100:.1f}%"
        )


def _print_player_backtest_table(p_summary: dict) -> None:
    table = Table(title="Stage 3: Player & Props Walk-Forward Backtest (2022–2026 Out-of-Sample)")
    table.add_column("Pos", style="bold")
    table.add_column("Target Stat")
    table.add_column("Player-Weeks", justify="right")
    table.add_column("Model MAE ↓", justify="right")
    table.add_column("R4 Baseline MAE ↓", justify="right")
    table.add_column("Improvement", justify="right")
    table.add_column("R² ↑", justify="right")
    table.add_column("80% CI Cov", justify="right")
    for pos, stats in p_summary.items():
        for stat, m in stats.items():
            table.add_row(
                pos,
                stat,
                str(m["n_player_weeks"]),
                f"{m['model_mae']:.2f}",
                f"{m['baseline_r4_mae']:.2f}",
                f"[green]+{m['mae_improvement_pct']:.1f}%[/green]" if m["mae_improvement_pct"] >= 0 else f"{m['mae_improvement_pct']:.1f}%",
                f"{m['r2']:.3f}",
                f"{m['cov80_actual']*100:.1f}%",
            )
    console.print(table)


def cmd_sync(args: argparse.Namespace) -> None:
    console.print(f"[cyan]Syncing nflverse data (schedules, PBP, injuries, snap counts: {args.start_season}–{args.end_season})...[/cyan]")
    manifest = sync_nflverse_data(args.start_season, args.end_season, force=args.force)
    append_audit_ledger("DATA_SYNCED", {"counts": manifest["counts"], "synced_at_utc": manifest["synced_at_utc"]})
    console.print("[green]Sync complete![/green]")


def cmd_snapshot_odds(args: argparse.Namespace) -> dict:
    console.print("[cyan]Capturing live ESPN NFL odds snapshot...[/cyan]")
    res = snapshot_live_espn_odds(season=getattr(args, "season", None), week=getattr(args, "week", None))
    console.print(f"[green]ESPN Odds Snapshot:[/green] status={res['status']}, live={res.get('live_rows_fetched', 0)}, history={res['total_history_rows']}")
    return res


def cmd_snapshot_openers(args: argparse.Namespace) -> dict:
    console.print("[cyan]Capturing immutable forward opening lines (SHA-256 hashed, pre-kickoff assertion)...[/cyan]")
    res = snapshot_forward_openers(season=getattr(args, "season", None), week=getattr(args, "week", None))
    if res["status"] == "success":
        console.print(
            f"[green]Opener Snapshot Captured:[/green] Season {res['season']} W{res['week']} | "
            f"Valid={res['valid_openers_captured']} | Rejected Post-Kickoff={res['post_kickoff_rejected']} | "
            f"SHA256={res['sha256_hash'][:16]}..."
        )
        console.print(f"[dim]File: {res['saved_path']}[/dim]")
    else:
        console.print(f"[yellow]Opener Snapshot Status:[/yellow] {res['status']} - {res.get('message', '')}")
    return res


def cmd_backtest(args: argparse.Namespace) -> tuple[dict, dict]:
    ensure_dirs()
    cfg = ModelConfig(eval_start_season=args.eval_start)
    sched, tg, qb, inj, snp = load_cached_data()
    console.print("[cyan]Building strictly point-in-time institutional features (EPA + QB + Injuries + Travel)...[/cyan]")
    feat_df = build_feature_table(sched, tg, qb, injuries=inj, snap_counts=snp, cfg=cfg)
    feat_df.to_parquet(DATA_PROCESSED_DIR / "features.parquet", index=False)

    console.print(f"[cyan]Running Stage 2A expanding-window walk-forward backtest from {cfg.eval_start_season}...[/cyan]")
    eval_df, summary = run_walk_forward_backtest(feat_df, cfg=cfg)
    eval_df.to_parquet(REPORTS_DIR / "backtest_predictions.parquet", index=False)

    console.print("[cyan]Running Stage 2B Market-Residual Alpha walk-forward backtest vs Closing Lines...[/cyan]")
    _, res_summary = evaluate_market_residual_walk_forward(eval_df, feat_df, cfg=cfg)
    summary["market_residual_model"] = res_summary
    (REPORTS_DIR / "backtest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (REPORTS_DIR / "market_residual_summary.json").write_text(json.dumps(res_summary, indent=2), encoding="utf-8")

    append_audit_ledger(
        "WALK_FORWARD_BACKTEST",
        {
            "n_games": summary["n_games"],
            "ensemble_log_loss": summary["models"]["ensemble_pure_football"]["log_loss"],
            "elo_log_loss": summary["models"]["elo_baseline"]["log_loss"],
            "residual_log_loss": res_summary.get("hybrid_log_loss"),
            "beats_elo_all": bool(
                summary["beats_elo_log_loss"] and summary["beats_elo_brier"] and summary["beats_elo_crps"]
            ),
        },
    )

    _print_backtest_table(summary, res_summary)
    return summary, res_summary


def cmd_predict(args: argparse.Namespace, backtest_summary: dict | None = None) -> tuple[list[dict], pd.DataFrame]:
    ensure_dirs()
    cfg = ModelConfig()
    risk_cfg = RiskConfig()
    sched, tg, qb, inj, snp = load_cached_data()
    season_arg = getattr(args, "season", None)
    week_arg = getattr(args, "week", None)
    if (season_arg is None) ^ (week_arg is None):
        raise ValueError("Both --season and --week must be provided together.")

    target_season_week = (int(season_arg), int(week_arg)) if (season_arg is not None and week_arg is not None) else None

    overrides = _parse_qb_overrides(getattr(args, "qb_override", []))
    feat_df = build_feature_table(
        sched,
        tg,
        qb,
        injuries=inj,
        snap_counts=snp,
        cfg=cfg,
        qb_overrides=overrides,
        target_season_week=target_season_week,
    )
    feat_df.to_parquet(DATA_PROCESSED_DIR / "features.parquet", index=False)
    _, inj_details = build_point_in_time_injury_features(inj, snp)

    if target_season_week is not None:
        target_mask = (feat_df["season"] == target_season_week[0]) & (feat_df["week"] == target_season_week[1])
    else:
        upcoming = feat_df[~feat_df["is_completed"]]
        if not upcoming.empty:
            next_season = int(upcoming["season"].iloc[0])
            next_week = int(upcoming[upcoming["season"] == next_season]["week"].min())
            # Include all remaining upcoming games in the season (W16/W17/W18 — including matches after Dec 29)
            # plus completed games from the active week so FINAL badges render accurately.
            target_mask = (feat_df["season"] == next_season) & (
                (~feat_df["is_completed"]) | (feat_df["week"] == next_week)
            )
        else:
            latest_season = int(feat_df["season"].max())
            latest_week = int(feat_df[feat_df["season"] == latest_season]["week"].max())
            target_mask = (feat_df["season"] == latest_season) & (feat_df["week"] == latest_week)

    target_df = feat_df.loc[target_mask].copy()
    if target_df.empty:
        raise RuntimeError("No games matched the requested season/week.")

    target_season = int(target_df["season"].iloc[0])
    target_week = int(target_df["week"].iloc[0])

    train_mask = feat_df["is_completed"] & (
        (feat_df["season"] < target_season)
        | ((feat_df["season"] == target_season) & (feat_df["week"] < target_week))
    )
    train_df = feat_df.loc[train_mask]
    console.print(
        f"[cyan]Training Stage 2A 3-family ensemble on {len(train_df)} games prior to {target_season} Week {target_week}...[/cyan]"
    )
    model = NFLEnsembleModel(sim_paths=cfg.sim_paths).fit(train_df)
    model_path = MODELS_DIR / "latest_model.joblib"
    model.save(model_path)

    preds = model.predict_components(target_df)
    merged = target_df.merge(preds, on="game_id", how="left")

    # Stage 2B: Fit live Market-Residual model on OOF backtest predictions (if available) to attach residual tilt
    bt_pred_path = REPORTS_DIR / "backtest_predictions.parquet"
    if bt_pred_path.exists():
        bt_df = pd.read_parquet(bt_pred_path)
        needed = [c for c in feat_df.columns if c not in bt_df.columns]
        bt_full = bt_df.merge(feat_df[["game_id", *needed]], on="game_id", how="left")
        res_model = MarketResidualModel().fit(bt_full)
        res_preds = res_model.predict(merged)
        merged = merged.merge(res_preds, on="game_id", how="left")

    gt_map = dict(zip(sched["game_id"].astype(str), sched["gametime"])) if "gametime" in sched.columns else {}
    records: list[dict] = []
    table = Table(title=f"Institutional Predictions — {target_season} Week {target_week}")
    table.add_column("Matchup", style="bold")
    table.add_column("Home Win %", justify="right")
    table.add_column("Pred Score", justify="center")
    table.add_column("Pure Spread", justify="right")
    table.add_column("Hybrid Spread", justify="right")
    table.add_column("Mkt Spread", justify="right")
    table.add_column("Cover / Push", justify="right")
    table.add_column("Pure / Mkt Tot", justify="right")

    for idx, row in merged.iterrows():
        ms_val = None if pd.isna(row["market_spread"]) else float(row["market_spread"])
        mt_val = None if pd.isna(row["market_total"]) else float(row["market_total"])
        sim = model.simulate_game_scores(
            str(row["game_id"]),
            float(row["pred_margin"]),
            float(row["pred_total"]),
            market_spread=ms_val,
            market_total=mt_val,
        )
        drivers = model.explain_row(merged.loc[[idx]], top_k=5)
        hyb_m = None if pd.isna(row.get("hybrid_margin")) else round(float(row["hybrid_margin"]), 2)
        hyb_t = None if pd.isna(row.get("hybrid_total")) else round(float(row["hybrid_total"]), 2)
        p_ot_pre = estimate_pregame_ot_prob(float(row["pred_margin"]), float(row["pred_total"]))
        rec = {
            "game_id": str(row["game_id"]),
            "season": int(row["season"]),
            "week": int(row["week"]),
            "gameday": str(row["gameday"])[:10],
            "gametime": (
                None
                if pd.isna(gt_map.get(str(row["game_id"])))
                else str(gt_map.get(str(row["game_id"])))[:5]
            ),
            "away_team": str(row["away_team"]),
            "home_team": str(row["home_team"]),
            "away_qb_id": row["away_qb_id"],
            "home_qb_id": row["home_qb_id"],
            "away_qb_name": row["away_qb_name"],
            "home_qb_name": row["home_qb_name"],
            "pred_home_win_prob": round(float(row["pred_home_win_prob"]), 4),
            "sim_home_win_prob": round(sim["sim_home_win_prob"], 4),
            "pred_margin": round(float(row["pred_margin"]), 2),
            "pred_total": round(float(row["pred_total"]), 2),
            "pred_total_reg": round(float(row["pred_total"]) - p_ot_pre * EMPIRICAL_NFL_OT_EXCESS_PTS, 2),
            "p_ot": p_ot_pre,
            "reg_draw_be_odds": round(1.0 / max(0.001, p_ot_pre), 2),
            "hybrid_margin": hyb_m,
            "hybrid_total": hyb_t,
            "residual_spread_adj": None if pd.isna(row.get("residual_spread_adj")) else round(float(row["residual_spread_adj"]), 2),
            "residual_total_adj": None if pd.isna(row.get("residual_total_adj")) else round(float(row["residual_total_adj"]), 2),
            "model_disagreement_pts": round(float(row.get("model_disagreement_pts", 0.0)), 2),
            "uncertainty_multiplier": round(float(row.get("uncertainty_multiplier", 1.0)), 3),
            "shootout_prob": round(float(sim.get("shootout_prob", 0.0)), 4),
            "slugfest_prob": round(float(sim.get("slugfest_prob", 0.0)), 4),
            "blowout_prob": round(float(sim.get("blowout_prob", 0.0)), 4),
            "sgp_home_win_and_over": None if "sgp_home_win_and_over" not in sim else round(float(sim["sgp_home_win_and_over"]), 4),
            "sgp_home_cover_and_over": None if "sgp_home_cover_and_over" not in sim else round(float(sim["sgp_home_cover_and_over"]), 4),
            "copula_df": sim.get("copula_df"),
            "copula_rho": sim.get("copula_rho"),
            "pred_home_score": round(float(row["pred_home_score"]), 1),
            "pred_away_score": round(float(row["pred_away_score"]), 1),
            "margin_p05": round(float(row["margin_p05"]), 1),
            "margin_p95": round(float(row["margin_p95"]), 1),
            "total_p05": round(float(row["total_p05"]), 1),
            "total_p95": round(float(row["total_p95"]), 1),
            "home_cover_prob": None if pd.isna(row.get("home_cover_prob")) else round(float(row["home_cover_prob"]), 4),
            "spread_push_prob": None if pd.isna(row.get("spread_push_prob")) else round(float(row["spread_push_prob"]), 4),
            "over_prob": None if pd.isna(row.get("over_prob")) else round(float(row["over_prob"]), 4),
            "over_prob_reg": None if mt_val is None else round(prob_over_regulation(float(row["pred_total"]), mt_val, p_ot=p_ot_pre), 4),
            "total_push_prob": None if pd.isna(row.get("total_push_prob")) else round(float(row["total_push_prob"]), 4),
            "market_spread": None if pd.isna(row["market_spread"]) else float(row["market_spread"]),
            "market_total": None if pd.isna(row["market_total"]) else float(row["market_total"]),
            "home_moneyline": None if pd.isna(row["home_moneyline"]) else float(row["home_moneyline"]),
            "away_moneyline": None if pd.isna(row["away_moneyline"]) else float(row["away_moneyline"]),
            "spread_edge": None if pd.isna(row.get("spread_edge")) else round(float(row["spread_edge"]), 2),
            "actual_home_score": None if pd.isna(row["home_score"]) else float(row["home_score"]),
            "actual_away_score": None if pd.isna(row["away_score"]) else float(row["away_score"]),
            "home_notable_injuries": inj_details.get((int(row["season"]), int(row["week"]), str(row["home_team"])), []),
            "away_notable_injuries": inj_details.get((int(row["season"]), int(row["week"]), str(row["away_team"])), []),
            "top_drivers": drivers,
        }
        records.append(rec)

        mkt_s = "—" if rec["market_spread"] is None else f"{rec['market_spread']:+.1f}"
        hyb_s = "—" if hyb_m is None else f"{hyb_m:+.1f}"
        mkt_t = "—" if rec["market_total"] is None else f"{rec['market_total']:.1f}"
        cov_s = "—" if rec["home_cover_prob"] is None else f"{rec['home_cover_prob']*100:.1f}% / {(rec['spread_push_prob'] or 0)*100:.1f}%"
        table.add_row(
            f"{rec['away_team']} @ {rec['home_team']}",
            f"{rec['pred_home_win_prob']*100:.1f}%",
            f"{rec['pred_away_score']:.1f} - {rec['pred_home_score']:.1f}",
            f"{rec['pred_margin']:+.1f}",
            hyb_s,
            mkt_s,
            cov_s,
            f"{rec['pred_total']:.1f} / {mkt_t}",
        )

    console.print(table)

    from zoneinfo import ZoneInfo

    _et = ZoneInfo("America/New_York")
    _now_utc = datetime.now(timezone.utc)

    def _is_prekickoff(rec: dict) -> bool:
        if rec.get("actual_home_score") is not None:
            return False
        gd, gt = rec.get("gameday"), rec.get("gametime")
        if gd:
            try:
                t_str = str(gt)[:5] if gt and str(gt).strip() not in ("", "None", "nan") else "13:00"
                ko_utc = datetime.strptime(f"{str(gd)[:10]} {t_str}", "%Y-%m-%d %H:%M").replace(tzinfo=_et).astimezone(timezone.utc)
                return _now_utc < ko_utc
            except ValueError:
                pass
        return True

    risk_records = [r for r in records if _is_prekickoff(r)]
    if risk_records:
        first_open_week = min(int(r["week"]) for r in risk_records)
        active_slate_records = [r for r in risk_records if int(r["week"]) == first_open_week]
    else:
        active_slate_records = []
    risk_positions, portfolio_summary = build_slate_risk_recommendations(active_slate_records, risk_cfg=risk_cfg)
    run_id = f"{target_season}_w{target_week:02d}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = freeze_immutable_run(run_id, records, risk_positions, portfolio_summary, model_path)

    if backtest_summary is None:
        bt_path = REPORTS_DIR / "backtest_summary.json"
        if bt_path.exists():
            backtest_summary = json.loads(bt_path.read_text(encoding="utf-8"))

    # Stage 3: Player & Props Projection Engine (if external player feature store is present)
    player_summary, player_projs = None, None
    try:
        console.print("[cyan]Running Stage 3: Player & Props Walk-Forward Backtest & Week Projections (NGS + QBR + Usage)...[/cyan]")
        player_summary, player_projs = run_player_props_pipeline(feat_df, records)
        _print_player_backtest_table(player_summary)
        console.print(f"[green]Generated {len(player_projs)} active player prop projections for {target_season} Week {target_week}.[/green]")
    except FileNotFoundError:
        console.print("[yellow]Stage 3 skipped (player feature store not found in data/external_lake).[/yellow]")

    audit_res = run_six_gate_audit()
    rl_sim_path = REPORTS_DIR / "self_improving_bankroll_simulation.json"
    rl_sim_summary = json.loads(rl_sim_path.read_text(encoding="utf-8")) if rl_sim_path.exists() else None
    report_path = render_html_report(
        records,
        backtest_summary,
        risk_positions,
        portfolio_summary,
        audit_res,
        player_summary=player_summary,
        player_projections=player_projs,
        rl_sim_summary=rl_sim_summary,
    )
    clv_open_records = [
        r for r in records
        if _is_prekickoff(r) and r.get("market_spread") is not None
    ]
    clv_path = append_clv_log(clv_open_records)
    clv_summary = compute_line_movement_and_clv()
    (REPORTS_DIR / "clv_and_line_movement.json").write_text(json.dumps(clv_summary, indent=2, default=str), encoding="utf-8")

    console.print(f"[green]Immutable run frozen:[/green] {run_dir}")
    console.print(
        f"[green]Bayesian-Kelly Slate:[/green] {portfolio_summary['qualified_positions']} qualified positions "
        f"(Exposure: {portfolio_summary['total_exposure_pct']:.2f}% / ${portfolio_summary['total_exposure_usd']:.0f})"
    )
    console.print(f"[green]Institutional Audit:[/green] {audit_res['gates_passed_count']}/{audit_res['gates_total']} gates passed")
    console.print(f"[green]HTML report saved:[/green] {report_path}")
    console.print(f"[green]CLV log updated:[/green] {clv_path} (tracked={clv_summary['clv_summary']['tracked_picks']}, steam={clv_summary['steam_moves_count']})")
    return records, feat_df


def cmd_player_props(_args: argparse.Namespace) -> None:
    feat_df = pd.read_parquet(DATA_PROCESSED_DIR / "features.parquet")
    pred_path = REPORTS_DIR / "predictions.json"
    preds = json.loads(pred_path.read_text(encoding="utf-8")) if pred_path.exists() else []
    p_summary, p_projs = run_player_props_pipeline(feat_df, preds)
    _print_player_backtest_table(p_summary)
    console.print(f"[green]Saved {len(p_projs)} player projections to reports/player_projections.json[/green]")


def cmd_audit(_args: argparse.Namespace) -> None:
    res = run_six_gate_audit()
    table = Table(title=f"6-Gate Institutional Audit ({res['gates_passed_count']}/{res['gates_total']} PASSED)")
    table.add_column("Gate", style="bold")
    table.add_column("Status", justify="center")
    table.add_column("Details")
    for name, gate in res["gates"].items():
        status = "[green]PASS[/green]" if gate.get("passed") else "[red]FAIL[/red]"
        table.add_row(name, status, str(gate.get("detail", "")))
    console.print(table)


def cmd_serve(args: argparse.Namespace) -> None:
    run_server(host=args.host, port=args.port)


def cmd_sportsdata_sync(args: argparse.Namespace) -> None:
    client = SportsDataClient()
    paths = client.sync_week_context(args.season, args.week)
    console.print("[green]SportsData.io sync complete:[/green]")
    for k, v in paths.items():
        console.print(f"  {k}: {v}")


def cmd_market_intel(args: argparse.Namespace) -> dict:
    from nfl_pred.market_intel import scan_market_intel
    devig_method = getattr(args, "devig_method", "shin")
    res = scan_market_intel(
        season=args.season,
        week=args.week,
        min_ev_pct=args.min_ev,
        devig_method=devig_method,
    )
    summary = res.get("executive_summary", {})
    console.print(f"\n[bold cyan]=== MULTI-BOOK MARKET INTEL & CROSS-MARKET ARBITRAGE ===[/bold cyan]")
    console.print(f"Scanned: {summary.get('total_matchups', 0)} matchups · +EV Discrepancies: {summary.get('total_ev_discrepancies', 0)} (Max: +{summary.get('max_ev_pct', 0):.1f}%) · Arbitrage Plays: {summary.get('arbitrage_count', 0)}")
    disc = res.get("ev_discrepancies", [])
    if disc:
        t = Table(title="Top Soft Book +EV Mispricings vs Sharp Consensus")
        t.add_column("Matchup", style="bold")
        t.add_column("Market")
        t.add_column("Selection")
        t.add_column("Soft Book")
        t.add_column("Soft Line/Odds")
        t.add_column("Sharp Consensus")
        t.add_column("EV %", justify="right", style="green")
        t.add_column("Urgency", justify="center")
        for d in disc[:15]:
            t.add_row(
                str(d.get("matchup", "")),
                str(d.get("market", "")),
                str(d.get("selection", "")),
                str(d.get("soft_book", "")),
                f"{d.get('soft_line')} ({d.get('soft_odds')})",
                f"{d.get('sharp_line')} ({float(d.get('sharp_fair_prob', 0))*100:.1f}%)",
                f"+{float(d.get('ev_pct', 0)):.2f}%",
                f"[{'red' if d.get('urgency')=='CRITICAL' else 'yellow'}]{d.get('urgency')}[/]",
            )
        console.print(t)
    arbs = res.get("arbitrage_opportunities", [])
    if arbs:
        t_arb = Table(title="Risk-Free Cross-Market Arbitrage Opportunities")
        t_arb.add_column("Matchup", style="bold")
        t_arb.add_column("Market")
        t_arb.add_column("Book A")
        t_arb.add_column("Book B")
        t_arb.add_column("Locked ROI %", justify="right", style="bold green")
        for a in arbs:
            t_arb.add_row(
                str(a.get("matchup", "")),
                str(a.get("market", "")),
                f"{a.get('book_a')} ({a.get('selection_a')} {a.get('odds_a')})",
                f"{a.get('book_b')} ({a.get('selection_b')} {a.get('odds_b')})",
                f"+{float(a.get('locked_roi_pct', 0)):.2f}%",
            )
        console.print(t_arb)
    return res


def cmd_originator(args: argparse.Namespace) -> dict:
    from nfl_pred.originator import run_originator_cli
    res = run_originator_cli()
    return res


def cmd_sgp(args: argparse.Namespace) -> dict:
    from nfl_pred.sgp_copula import scan_sgp_opportunities
    min_ev = getattr(args, "min_ev", 2.0)
    sims = getattr(args, "sims", 25000)
    res = scan_sgp_opportunities(min_ev_pct=min_ev, n_sims=sims)
    top = res.get("top_opportunities", [])
    console.print(f"\n[bold cyan]=== CORRELATED SAME GAME PARLAY (SGP) ENGINE ===[/bold cyan]")
    console.print(f"Evaluated: {res.get('total_sgps_evaluated', 0)} SGPs across {res.get('scanned_games', 0)} games · Qualified +EV Plays: {res.get('qualified_plus_ev_sgps', 0)}")
    if top:
        t = Table(title="Top Mispriced SGP Opportunities (+EV Copula vs Retail Book)")
        t.add_column("Matchup", style="bold")
        t.add_column("Script / Archetype")
        t.add_column("Fair Multiplier", justify="right")
        t.add_column("Retail Multiplier", justify="right")
        t.add_column("Correlation Lift", justify="right")
        t.add_column("EV %", justify="right", style="bold green")
        for s in top[:15]:
            t.add_row(
                str(s.get("matchup", "")),
                str(s.get("script_name", "")),
                f"{float(s.get('fair_decimal_multiplier', 0)):.2f}x",
                f"{float(s.get('retail_decimal_multiplier', 0)):.2f}x",
                f"{float(s.get('correlation_lift', 1)):.2f}x",
                f"+{float(s.get('ev_pct', 0)):.1f}%",
            )
        console.print(t)
    return res


def cmd_weather(args: argparse.Namespace) -> dict:
    from nfl_pred.weather_metar import export_stadium_weather_impact
    use_live = getattr(args, "live", False)
    month = getattr(args, "month", 11)
    res = export_stadium_weather_impact(use_live_api=use_live, month=month)
    venues = res.get("venues", [])
    console.print(f"\n[bold cyan]=== STADIUM MICRO-CLIMATE & NOAA/NWS METAR WEATHER ===[/bold cyan]")
    console.print(f"Venues: {res.get('generated_venues_count', 0)} · Open: {res.get('open_venues_count', 0)} · Domes: {res.get('domes_or_closed_count', 0)} · High Wind: {res.get('high_wind_venues_count', 0)}")
    t = Table(title="Active Stadium Weather Impact & Micro-Climate Diagnostics")
    t.add_column("Team", style="bold")
    t.add_column("Stadium")
    t.add_column("Roof")
    t.add_column("Wind (mph)")
    t.add_column("Temp (°F)")
    t.add_column("Air Density")
    t.add_column("Total Penalty", justify="right", style="cyan")
    t.add_column("Deep Pass Penalty", justify="right", style="yellow")
    for v in venues[:16]:
        obs = v.get("observation", {})
        aero = v.get("aerodynamics", {})
        t.add_row(
            str(v.get("team", "")),
            str(v.get("stadium_name", "")),
            "Closed/Dome" if v.get("is_dome_or_closed") else "Open",
            f"{obs.get('wind_speed_mph', 0):.0f} G{obs.get('wind_gust_mph', 0):.0f}",
            f"{obs.get('temp_f', 0):.0f}°F",
            f"{aero.get('relative_density', 1.0):.3f}",
            f"{float(v.get('weather_total_penalty_pts', 0.0)):+.1f} pts",
            f"{float(v.get('deep_pass_cpoe_penalty', 0.0)):+.2f}",
        )
    console.print(t)
    return res


def cmd_simulate_bankroll(args: argparse.Namespace) -> dict:
    from nfl_pred.self_improving_simulation import RKLConfig, run_continuous_bankroll_simulation

    cfg = RKLConfig(
        initial_bankroll=float(getattr(args, "initial_bankroll", 100.0)),
        base_kelly_fraction=float(getattr(args, "base_kelly", 0.25)),
        base_min_ev_pct=float(getattr(args, "min_ev", 2.0)) / 100.0,
    )
    start_season = int(getattr(args, "start_season", 2017))
    res = run_continuous_bankroll_simulation(cfg=cfg, start_sim_season=start_season)
    console.print(f"\n[bold green]=== CONTINUOUS WALK-FORWARD BANKROLL SIMULATION ===[/bold green]")
    console.print(f"Initial: ${res['initial_bankroll_usd']:.2f} -> Final: [bold cyan]${res['final_bankroll_usd']:.2f}[/bold cyan] ({res['compounded_return_pct']:+.2f}%)")
    console.print(f"Net Profit: ${res['total_profit_usd']:.2f} · CAGR: {res['cagr_pct']:+.2f}% · Sharpe: {res['sharpe_ratio']:.2f}")
    console.print(f"Record: {res['graded_record']} ({res['overall_win_rate_pct']:.1f}%) · Max DD: {res['max_drawdown_pct']:.1f}%")
    return res


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nfl-pred", description="Total Institutional NFL Prediction Platform (Stages 1–3)")
    sub = p.add_subparsers(dest="command", required=True)

    s_sync = sub.add_parser("sync", help="Sync nflverse schedules, PBP aggregates, injuries & snap counts")
    s_sync.add_argument("--start-season", type=int, default=DEFAULT_START_SEASON)
    s_sync.add_argument("--end-season", type=int, default=DEFAULT_END_SEASON)
    s_sync.add_argument("--force", action="store_true")

    s_odds = sub.add_parser("snapshot-odds", help="Fetch timestamped live ESPN NFL odds snapshot for CLV tracking")
    s_odds.add_argument("--season", type=int, default=None)
    s_odds.add_argument("--week", type=int, default=None)

    s_openers = sub.add_parser("snapshot-openers", help="Capture immutable SHA-256 hashed forward opening lines")
    s_openers.add_argument("--season", type=int, default=None)
    s_openers.add_argument("--week", type=int, default=None)

    s_bt = sub.add_parser("backtest", help="Run Stage 2A & 2B walk-forward backtests (Pure Football + Market Residual)")
    s_bt.add_argument("--eval-start", type=int, default=2020)

    s_pred = sub.add_parser("predict", help="Train, forecast games & player props, freeze immutable run & audit")
    s_pred.add_argument("--season", type=int, default=None)
    s_pred.add_argument("--week", type=int, default=None)
    s_pred.add_argument("--qb-override", action="append", default=[])

    sub.add_parser("player-props", help="Run Stage 3 Player & Props walk-forward backtest + live projections")

    s_all = sub.add_parser("run-all", help="Run complete 3-stage pipeline: sync, ESPN odds, backtest, predict, props & audit")
    s_all.add_argument("--start-season", type=int, default=DEFAULT_START_SEASON)
    s_all.add_argument("--end-season", type=int, default=DEFAULT_END_SEASON)
    s_all.add_argument("--eval-start", type=int, default=2020)
    s_all.add_argument("--force", action="store_true")
    s_all.add_argument("--season", type=int, default=None)
    s_all.add_argument("--week", type=int, default=None)
    s_all.add_argument("--qb-override", action="append", default=[])

    sub.add_parser("audit", help="Run the 7-gate institutional integrity, calibration & stress audit")

    s_srv = sub.add_parser("serve", help="Start local institutional trading-desk web UI & what-if simulator")
    s_srv.add_argument("--host", type=str, default="127.0.0.1")
    s_srv.add_argument("--port", type=int, default=8765)

    s_sd = sub.add_parser("sportsdata-sync", help="Fetch live weekly context from SportsData.io (uses .env key)")
    s_sd.add_argument("--season", type=str, required=True)
    s_sd.add_argument("--week", type=int, required=True)

    s_mi = sub.add_parser("market-intel", help="Multi-book odds aggregation, asymmetric vig de-vigging & arbitrage scanner")
    s_mi.add_argument("--season", type=int, default=None)
    s_mi.add_argument("--week", type=int, default=None)
    s_mi.add_argument("--min-ev", type=float, default=2.0)
    s_mi.add_argument("--devig-method", choices=["multiplicative", "power", "shin"], default="shin")

    s_orig = sub.add_parser("originator", help="Originator vs Retail closing-line CLV backtest & Vig Neutralization proof")
    s_orig.add_argument("--min-edge", type=float, default=1.5)

    s_sgp = sub.add_parser("sgp", help="High-dimensional correlated SGP matrix & bookmaker mispricing exploitation")
    s_sgp.add_argument("--min-ev", type=float, default=2.0)
    s_sgp.add_argument("--sims", type=int, default=25000)

    s_wth = sub.add_parser("weather", help="Stadium micro-climate physics & NOAA/NWS METAR weather adjustments")
    s_wth.add_argument("--live", action="store_true", help="Fetch live NWS METAR API observations")
    s_wth.add_argument("--month", type=int, default=11)

    s_sim = sub.add_parser("simulate-bankroll", help="Continuous walk-forward bankroll simulation with Risk-Kelly (RKL) & self-improving agent")
    s_sim.add_argument("--initial-bankroll", type=float, default=100.0)
    s_sim.add_argument("--start-season", type=int, default=2017)
    s_sim.add_argument("--base-kelly", type=float, default=0.25)
    s_sim.add_argument("--min-ev", type=float, default=2.0)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "sync":
        cmd_sync(args)
    elif args.command == "snapshot-odds":
        cmd_snapshot_odds(args)
    elif args.command == "snapshot-openers":
        cmd_snapshot_openers(args)
    elif args.command == "backtest":
        cmd_backtest(args)
    elif args.command == "predict":
        cmd_predict(args)
    elif args.command == "player-props":
        cmd_player_props(args)
    elif args.command == "run-all":
        cmd_sync(args)
        cmd_snapshot_odds(args)
        summary, _ = cmd_backtest(args)
        cmd_predict(args, backtest_summary=summary)
    elif args.command == "audit":
        cmd_audit(args)
    elif args.command == "serve":
        cmd_serve(args)
    elif args.command == "sportsdata-sync":
        cmd_sportsdata_sync(args)
    elif args.command == "market-intel":
        cmd_market_intel(args)
    elif args.command == "originator":
        cmd_originator(args)
    elif args.command == "sgp":
        cmd_sgp(args)
    elif args.command == "weather":
        cmd_weather(args)
    elif args.command == "simulate-bankroll":
        cmd_simulate_bankroll(args)


if __name__ == "__main__":
    main()
