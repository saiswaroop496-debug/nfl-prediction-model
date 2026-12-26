"""Static institutional HTML report writer and CLV log updater."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from nfl_pred.config import DATA_DIR, REPORTS_DIR, ensure_dirs


def append_clv_log(predictions: list[dict]) -> Path:
    """Append generated predictions to data/clv_log.csv for Closing Line Value tracking."""
    ensure_dirs()
    log_path = DATA_DIR / "clv_log.csv"
    ts = datetime.now(timezone.utc).isoformat()
    rows = [
        {
            "logged_at_utc": ts,
            "game_id": p["game_id"],
            "season": p["season"],
            "week": p["week"],
            "away_team": p["away_team"],
            "home_team": p["home_team"],
            "pred_home_win_prob": p["pred_home_win_prob"],
            "pred_margin": p["pred_margin"],
            "pred_total": p["pred_total"],
            "home_cover_prob": p.get("home_cover_prob"),
            "spread_push_prob": p.get("spread_push_prob"),
            "market_spread_at_log": p.get("market_spread"),
            "market_total_at_log": p.get("market_total"),
            "spread_edge": p.get("spread_edge"),
        }
        for p in predictions
    ]
    new_df = pd.DataFrame(rows)
    if log_path.exists():
        old_df = pd.read_csv(log_path)
        pd.concat([old_df, new_df], ignore_index=True).to_csv(log_path, index=False)
    else:
        new_df.to_csv(log_path, index=False)
    return log_path


def _fmt_spread(val: float | None, home_team: str) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{home_team} -{val:.1f}" if val >= 0 else f"{home_team} +{abs(val):.1f}"


def render_html_report(
    predictions: list[dict],
    backtest_summary: dict | None,
    risk_positions: list[dict] | None = None,
    portfolio_summary: dict | None = None,
    audit_result: dict | None = None,
    player_summary: dict | None = None,
    player_projections: list[dict] | None = None,
    title: str = "NFL Quantitative Desk — Total Institutional Forecast & Props Report",
) -> Path:
    """Write a self-contained dark-mode institutional HTML report to reports/latest_report.html."""
    ensure_dirs()
    out_path = REPORTS_DIR / "latest_report.html"

    audit_html = ""
    if audit_result:
        gates_cards = "".join(
            f'<div class="gate {"ok" if g.get("passed") else "fail"}">'
            f'<strong>{html.escape(k.replace("_", " ").upper())}</strong>'
            f'<span class="badge {"good" if g.get("passed") else "bad"}">{"PASS" if g.get("passed") else "FAIL"}</span>'
            f'<div class="sub">{html.escape(str(g.get("detail", "")))}</div></div>'
            for k, g in audit_result.get("gates", {}).items()
        )
        audit_html = f'<section class="gates">{gates_cards}</section>'

    bench_html = ""
    if backtest_summary:
        m = backtest_summary["models"]
        ens, elo, mkt = m["ensemble_pure_football"], m["elo_baseline"], m["market_closing_lines"]
        boot_p = backtest_summary.get("bootstrap_vs_elo", {}).get("log_loss", {}).get("p_value_better", "N/A")
        seasons = backtest_summary.get("eval_seasons", [])
        season_span = f"{min(seasons)}–{max(seasons)}" if seasons else "N/A"
        pf = backtest_summary.get("portfolio_simulation", {})
        bench_html = f"""
        <section class="panel">
          <div class="panel-head">
            <h2>Walk-Forward Out-of-Sample Benchmark ({season_span} · {backtest_summary['n_games']} Games)</h2>
            <span class="badge good">Bootstrap vs Elo Log-Loss p={boot_p}</span>
          </div>
          <table>
            <thead>
              <tr><th>Model</th><th>Log-Loss ↓</th><th>Brier ↓</th><th>Win Acc ↑</th><th>ECE ↓</th><th>Spread MAE ↓</th><th>Margin CRPS ↓</th><th>Total MAE ↓</th><th>90% CI (Target 90%)</th></tr>
            </thead>
            <tbody>
              <tr class="highlight">
                <td><strong>3-Family Stacked Ensemble (Pure Football)</strong></td>
                <td>{ens['log_loss']:.4f}</td><td>{ens['brier']:.4f}</td><td>{ens['accuracy']*100:.1f}%</td>
                <td>{ens['ece']:.4f}</td><td>{ens['margin_mae']:.2f}</td><td>{ens.get('margin_crps', 0):.2f}</td>
                <td>{ens['total_mae']:.2f}</td><td>M:{ens['margin_90ci_coverage']*100:.1f}% / T:{ens['total_90ci_coverage']*100:.1f}%</td>
              </tr>
              <tr><td>Ridge Only</td><td>{m['ridge_only']['log_loss']:.4f}</td><td>{m['ridge_only']['brier']:.4f}</td><td>{m['ridge_only']['accuracy']*100:.1f}%</td><td>—</td><td>{m['ridge_only']['margin_mae']:.2f}</td><td>—</td><td>—</td><td>—</td></tr>
              <tr><td>Huber Robust Only</td><td>{m['huber_only']['log_loss']:.4f}</td><td>{m['huber_only']['brier']:.4f}</td><td>{m['huber_only']['accuracy']*100:.1f}%</td><td>—</td><td>{m['huber_only']['margin_mae']:.2f}</td><td>—</td><td>—</td><td>—</td></tr>
              <tr><td>LightGBM Only</td><td>{m['lgb_only']['log_loss']:.4f}</td><td>{m['lgb_only']['brier']:.4f}</td><td>{m['lgb_only']['accuracy']*100:.1f}%</td><td>—</td><td>{m['lgb_only']['margin_mae']:.2f}</td><td>—</td><td>—</td><td>—</td></tr>
              <tr><td>Dynamic Elo Baseline</td><td>{elo['log_loss']:.4f}</td><td>{elo['brier']:.4f}</td><td>{elo['accuracy']*100:.1f}%</td><td>{elo['ece']:.4f}</td><td>{elo['margin_mae']:.2f}</td><td>{elo.get('margin_crps', 0):.2f}</td><td>—</td><td>—</td></tr>
              <tr><td>Closing Market Lines (Benchmark)</td><td>{mkt['log_loss']:.4f}</td><td>{mkt['brier']:.4f}</td><td>{mkt['accuracy']*100:.1f}%</td><td>{mkt['ece']:.4f}</td><td>{mkt['margin_mae']:.2f}</td><td>{mkt.get('margin_crps', 0):.2f}</td><td>{mkt['total_mae']:.2f}</td><td>—</td></tr>
              {f"<tr class='highlight'><td><strong>Stage 2B: Market-Residual Hybrid ({backtest_summary['market_residual_model']['n_games']}g)</strong></td><td>{backtest_summary['market_residual_model']['hybrid_log_loss']:.4f}</td><td>—</td><td>—</td><td>—</td><td>{backtest_summary['market_residual_model']['hybrid_margin_mae']:.2f}</td><td>{backtest_summary['market_residual_model']['hybrid_margin_crps']:.2f}</td><td>{backtest_summary['market_residual_model']['hybrid_total_mae']:.2f}</td><td>—</td></tr>" if backtest_summary.get('market_residual_model', {}).get('evaluated') else ''}
            </tbody>
          </table>
          <div class="sub" style="margin-top:8px;">Historical 0.25x Kelly Paper-Portfolio: {pf.get('wins',0)}-{pf.get('losses',0)}-{pf.get('pushes',0)} ({pf.get('win_rate',0)*100:.1f}% ATS) · Yield: {pf.get('yield_roi_pct',0):.2f}% · Max Drawdown: {pf.get('max_drawdown_pct',0):.2f}%</div>
        </section>
        """

    risk_html = ""
    if risk_positions is not None and portfolio_summary is not None:
        rows_html = "".join(
            f"<tr><td>{html.escape(r['matchup'])}</td><td>{r['market']}</td><td><strong>{html.escape(r['selection'])}</strong></td>"
            f"<td>{r['odds']:+.0f}</td><td>{r['model_prob']*100:.1f}%</td><td>{r['push_prob']*100:.1f}%</td>"
            f"<td class='pos'>+{r['ev_pct']:.2f}%</td><td>{r['stake_pct']:.2f}%</td><td>${r['stake_usd']:.0f}</td></tr>"
            for r in risk_positions
        )
        risk_html = f"""
        <section class="panel">
          <div class="panel-head">
            <h2>Institutional Portfolio Sizing (0.25x Fractional Kelly · Min EV +{portfolio_summary['min_ev_pct']:.1f}%)</h2>
            <span class="badge neutral">{portfolio_summary['qualified_positions']} Positions · Slate Exposure: {portfolio_summary['total_exposure_pct']:.2f}% (${portfolio_summary['total_exposure_usd']:.0f})</span>
          </div>
          {'<table><thead><tr><th>Matchup</th><th>Market</th><th>Selection</th><th>Odds</th><th>Model Prob</th><th>Push %</th><th>EV %</th><th>Stake %</th><th>Stake ($)</th></tr></thead><tbody>' + rows_html + '</tbody></table>' if rows_html else '<div class="sub">No positions meet the minimum EV threshold.</div>'}
        </section>
        """

    cards_html = []
    for p in predictions:
        hp = p["pred_home_win_prob"] * 100.0
        ap = 100.0 - hp
        drivers_li = "".join(
            f"<li><span>{html.escape(str(d['feature']))}</span>"
            f"<span class=\"{'pos' if d['margin_impact'] >= 0 else 'neg'}\">{d['margin_impact']:+.2f} pts</span></li>"
            for d in p.get("top_drivers", [])[:4]
        )
        inj_a = ", ".join(f"{x['player']} ({x['pos']} {x['status']})" for x in p.get("away_notable_injuries", [])) or "None major"
        inj_h = ", ".join(f"{x['player']} ({x['pos']} {x['status']})" for x in p.get("home_notable_injuries", [])) or "None major"
        cards_html.append(
            f"""
            <article class="card">
              <div class="card-top">
                <span class="meta">Season {p['season']} · Week {p['week']} · {html.escape(str(p.get('gameday', ''))[:10])}</span>
                <span class="badge neutral">Cover {p.get('home_cover_prob', 0.5)*100:.1f}% · Push {p.get('spread_push_prob', 0.0)*100:.1f}%</span>
              </div>
              <div class="matchup">
                <div><strong>{p['away_team']}</strong> <span class="score">{p['pred_away_score']:.1f}</span><div class="qb">QB: {html.escape(str(p.get('away_qb_name') or p.get('away_qb_id') or 'TBD'))}</div></div>
                <div class="at">@</div>
                <div class="right"><span class="score">{p['pred_home_score']:.1f}</span> <strong>{p['home_team']}</strong><div class="qb">QB: {html.escape(str(p.get('home_qb_name') or p.get('home_qb_id') or 'TBD'))}</div></div>
              </div>
              <div class="bar-wrap">
                <div class="bar-away" style="width:{ap:.1f}%">{p['away_team']} {ap:.1f}%</div>
                <div class="bar-home" style="width:{hp:.1f}%">{p['home_team']} {hp:.1f}%</div>
              </div>
              <div class="metrics">
                <div><span>Model Spread</span><strong>{_fmt_spread(p['pred_margin'], p['home_team'])}</strong></div>
                <div><span>Market Spread</span><strong>{_fmt_spread(p.get('market_spread'), p['home_team'])}</strong></div>
                <div><span>Model Total</span><strong>{p['pred_total']:.1f}</strong></div>
                <div><span>Market Total</span><strong>{f"{p['market_total']:.1f}" if p.get('market_total') is not None and pd.notna(p.get('market_total')) else 'N/A'}</strong></div>
              </div>
              <div class="ci">90% Margin CI: [{p['margin_p05']:+.1f}, {p['margin_p95']:+.1f}] · 90% Total CI: [{p['total_p05']:.1f}, {p['total_p95']:.1f}]</div>
              <div class="ci">Injuries — {p['away_team']}: {html.escape(inj_a)} | {p['home_team']}: {html.escape(inj_h)}</div>
              <ul class="drivers">{drivers_li}</ul>
            </article>
            """
        )

    player_html = ""
    if player_projections:
        top_p = player_projections[:40]
        p_rows = []
        for x in top_p:
            pos = x["position"]
            if pos == "QB":
                stat_str = f"{x.get('proj_passing_yards', 0):.0f} pass yd ({x.get('proj_passing_yards_p10', 0):.0f}–{x.get('proj_passing_yards_p90', 0):.0f}) · {x.get('proj_passing_tds', 0):.1f} TD"
            elif pos == "RB":
                stat_str = f"{x.get('proj_rushing_yards', 0):.0f} rush yd ({x.get('proj_rushing_yards_p10', 0):.0f}–{x.get('proj_rushing_yards_p90', 0):.0f}) · {x.get('proj_receiving_yards', 0):.0f} rec yd"
            else:
                stat_str = f"{x.get('proj_receiving_yards', 0):.0f} rec yd ({x.get('proj_receiving_yards_p10', 0):.0f}–{x.get('proj_receiving_yards_p90', 0):.0f}) · {x.get('proj_receptions', 0):.1f} rec"
            p_rows.append(
                f"<tr><td><strong>{html.escape(x['player_name'])}</strong></td><td>{pos}</td>"
                f"<td>{x['team']} {'vs' if x['is_home'] else '@'} {x['opponent']}</td>"
                f"<td>{html.escape(x['injury_status'])}</td><td>{x['snap_pct_r4']:.0f}%</td>"
                f"<td>{html.escape(x['ngs_highlight'])}</td><td>{stat_str}</td>"
                f"<td><strong>{x.get('proj_fantasy_points_ppr', 0):.1f}</strong></td></tr>"
            )
        player_html = f"""
        <section class="panel">
          <div class="panel-head">
            <h2>Stage 3: Top Player &amp; Props Projections (NGS + QBR + Snap Share · P10–P90 Calibrated Ranges)</h2>
            <span class="badge neutral">Top 40 of {len(player_projections)} Active Skill Players</span>
          </div>
          <table>
            <thead><tr><th>Player</th><th>Pos</th><th>Matchup</th><th>Status</th><th>R4 Snap %</th><th>NGS / QBR</th><th>Projected Props (P10–P90)</th><th>PPR Pts</th></tr></thead>
            <tbody>{''.join(p_rows)}</tbody>
          </table>
        </section>
        """

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{ --bg:#080d1a; --panel:#10182b; --card:#162038; --border:#253559; --text:#e8eefc; --muted:#91a2c8; --accent:#38bdf8; --good:#22c55e; --bad:#ef4444; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--text); padding:22px; line-height:1.45; }}
  header, .gates, .panel, .grid {{ max-width:1320px; margin:0 auto 20px; }}
  h1 {{ margin:0; font-size:1.55rem; }}
  .sub {{ color:var(--muted); font-size:0.84rem; }}
  .gates {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(195px, 1fr)); gap:10px; }}
  .gate {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px 12px; font-size:0.78rem; }}
  .gate.ok {{ border-color:rgba(34,197,94,0.45); }}
  .gate.fail {{ border-color:rgba(239,68,68,0.55); }}
  .panel {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; overflow-x:auto; }}
  .panel-head {{ display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:10px; }}
  .panel h2 {{ margin:0; font-size:1.05rem; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.85rem; }}
  th, td {{ padding:7px 9px; text-align:left; border-bottom:1px solid var(--border); white-space:nowrap; }}
  th {{ color:var(--muted); font-weight:600; }}
  tr.highlight {{ background:rgba(56,189,248,0.08); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(370px, 1fr)); gap:14px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; }}
  .card-top {{ display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px; }}
  .meta {{ color:var(--muted); font-size:0.76rem; }}
  .badge {{ font-size:0.7rem; font-weight:700; padding:2px 8px; border-radius:999px; float:right; }}
  .badge.good {{ background:rgba(34,197,94,0.18); color:#86efac; }}
  .badge.bad {{ background:rgba(239,68,68,0.2); color:#fca5a5; }}
  .badge.neutral {{ background:rgba(148,163,184,0.15); color:var(--muted); }}
  .matchup {{ display:grid; grid-template-columns:1fr auto 1fr; align-items:center; gap:8px; margin-bottom:8px; font-size:1.08rem; }}
  .matchup .right {{ text-align:right; }}
  .matchup .at {{ color:var(--muted); font-size:0.88rem; }}
  .score {{ color:var(--accent); font-weight:700; margin:0 5px; }}
  .qb {{ color:var(--muted); font-size:0.74rem; }}
  .bar-wrap {{ display:flex; height:22px; border-radius:6px; overflow:hidden; font-size:0.72rem; font-weight:700; margin-bottom:10px; }}
  .bar-away {{ background:#334155; display:flex; align-items:center; padding-left:7px; }}
  .bar-home {{ background:#2563eb; display:flex; align-items:center; justify-content:flex-end; padding-right:7px; }}
  .metrics {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:6px; background:rgba(8,13,26,0.45); border-radius:8px; padding:7px; margin-bottom:8px; font-size:0.78rem; }}
  .metrics span {{ display:block; color:var(--muted); font-size:0.68rem; }}
  .ci {{ color:var(--muted); font-size:0.74rem; margin-bottom:6px; }}
  .drivers {{ list-style:none; margin:0; padding:6px 0 0; border-top:1px solid var(--border); font-size:0.76rem; }}
  .drivers li {{ display:flex; justify-content:space-between; padding:2px 0; color:var(--muted); }}
  .pos {{ color:#86efac; font-weight:600; }}
  .neg {{ color:#fca5a5; font-weight:600; }}
</style>
</head>
<body>
  <header>
    <h1>{html.escape(title)}</h1>
    <div class="sub">Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · 3-Family Stacked Ensemble + Snap-Weighted Injuries + Discrete Key-Number Pricing + 6-Gate Institutional Audit</div>
  </header>
  {audit_html}
  {bench_html}
  {risk_html}
  {player_html}
  <section class="grid">{''.join(cards_html)}</section>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    (REPORTS_DIR / "predictions.json").write_text(json.dumps(predictions, indent=2, default=str), encoding="utf-8")
    if risk_positions is not None and portfolio_summary is not None:
        (REPORTS_DIR / "risk_recommendations.json").write_text(
            json.dumps({"summary": portfolio_summary, "positions": risk_positions}, indent=2, default=str),
            encoding="utf-8",
        )
    return out_path
