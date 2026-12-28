"""Static institutional HTML report writer and CLV log updater."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from nfl_pred.config import DATA_DIR, REPORTS_DIR, ensure_dirs, full_team_name
from nfl_pred.ot_bookset import estimate_pregame_ot_prob, prob_over_regulation
from nfl_pred.risk import (
    calc_spread_cover_probs,
    calc_total_cover_probs,
    expected_value_and_kelly,
    format_sportsbook_spread,
)

IST_TZ = ZoneInfo("Asia/Kolkata")
ET_TZ = ZoneInfo("America/New_York")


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
    if abs(float(val)) < 0.05:
        return f"{home_team} PK"
    return f"{home_team} -{val:.1f}" if val > 0 else f"{home_team} +{abs(val):.1f}"


def _to_ist_kickoff(gameday: str | None, gametime: str | None) -> tuple[str, str, str]:
    """Convert US Eastern gameday+gametime to IST (date_iso, display_str, sort_key)."""
    if not gameday:
        return "TBD", "TBD IST", "9999-99-99 99:99"
    day_str = str(gameday)[:10]
    time_str = str(gametime)[:5] if gametime and str(gametime).strip() not in ("", "None", "nan") else "13:00"
    try:
        dt_et = datetime.strptime(f"{day_str} {time_str}", "%Y-%m-%d %H:%M").replace(tzinfo=ET_TZ)
        dt_ist = dt_et.astimezone(IST_TZ)
        return (
            dt_ist.strftime("%Y-%m-%d"),
            dt_ist.strftime("%a %d %b · %I:%M %p IST"),
            dt_ist.strftime("%Y-%m-%d %H:%M"),
        )
    except ValueError:
        return day_str, f"{day_str} IST", f"{day_str} 99:99"


def _fmt_matchup_full(matchup: str) -> str:
    if "@" in matchup:
        a, h = [x.strip() for x in matchup.split("@", 1)]
        return f"{full_team_name(a)} @ {full_team_name(h)}"
    return matchup


def _build_filtered_picks(predictions: list[dict]) -> list[dict]:
    """Apply disagreement ceiling (<= 2.5 pts, 2%-10% EV) for upcoming paper-trading picks."""
    picks: list[dict] = []
    for p in predictions:
        if p.get("actual_home_score") is not None and pd.notna(p.get("actual_home_score")):
            continue
        a_full = full_team_name(p.get("away_team"))
        h_full = full_team_name(p.get("home_team"))
        ms = p.get("market_spread")
        mt = p.get("market_total")
        pm = p["pred_margin"]
        pt = p["pred_total"]
        _, ist_disp, _ = _to_ist_kickoff(p.get("gameday"), p.get("gametime"))

        if ms is not None and pd.notna(ms):
            hc, sp, ac = calc_spread_cover_probs(pm, float(ms), sigma=13.5)
            ev_h, _ = expected_value_and_kelly(hc, sp, -110.0)
            ev_a, _ = expected_value_and_kelly(ac, sp, -110.0)
            dis = abs(pm - float(ms))
            if 0.02 <= ev_h <= 0.10 and dis <= 2.5 and ev_h >= ev_a:
                s, _ = format_sportsbook_spread(h_full, float(ms), True)
                picks.append({
                    "kickoff_ist": ist_disp, "matchup": f"{a_full} @ {h_full}",
                    "market": "SPREAD", "selection": s, "prob": hc, "ev": ev_h, "edge": dis,
                })
            elif 0.02 <= ev_a <= 0.10 and dis <= 2.5:
                s, _ = format_sportsbook_spread(a_full, float(ms), False)
                picks.append({
                    "kickoff_ist": ist_disp, "matchup": f"{a_full} @ {h_full}",
                    "market": "SPREAD", "selection": s, "prob": ac, "ev": ev_a, "edge": dis,
                })

        if mt is not None and pd.notna(mt):
            ov, tp, un = calc_total_cover_probs(pt, float(mt), sigma=10.5)
            ev_o, _ = expected_value_and_kelly(ov, tp, -110.0)
            ev_u, _ = expected_value_and_kelly(un, tp, -110.0)
            dis_t = abs(pt - float(mt))
            if 0.02 <= ev_o <= 0.10 and dis_t <= 2.5 and ev_o >= ev_u:
                picks.append({
                    "kickoff_ist": ist_disp, "matchup": f"{a_full} @ {h_full}",
                    "market": "TOTAL", "selection": f"OVER {float(mt):g}", "prob": ov, "ev": ev_o, "edge": dis_t,
                })
            elif 0.02 <= ev_u <= 0.10 and dis_t <= 2.5:
                picks.append({
                    "kickoff_ist": ist_disp, "matchup": f"{a_full} @ {h_full}",
                    "market": "TOTAL", "selection": f"UNDER {float(mt):g}", "prob": un, "ev": ev_u, "edge": dis_t,
                })
    picks.sort(key=lambda x: x["ev"], reverse=True)
    return picks


def render_html_report(
    predictions: list[dict],
    backtest_summary: dict | None,
    risk_positions: list[dict] | None = None,
    portfolio_summary: dict | None = None,
    audit_result: dict | None = None,
    player_summary: dict | None = None,
    player_projections: list[dict] | None = None,
    rl_sim_summary: dict | None = None,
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
            f"<tr><td>{html.escape(_fmt_matchup_full(r['matchup']))}</td><td>{r['market']}</td><td><strong>{html.escape(r['selection'])}</strong></td>"
            f"<td>{r['odds']:+.0f}</td><td>{r['model_prob']*100:.1f}%</td><td>{r['push_prob']*100:.1f}%</td>"
            f"<td class='pos'>+{r['ev_pct']:.2f}%</td><td>{r['stake_pct']:.2f}%</td><td>${r['stake_usd']:.0f}</td></tr>"
            for r in risk_positions
        )
        risk_html = f"""
        <section class="panel">
          <div class="panel-head">
            <h2>Shadow Paper-Portfolio Sizing (Active Uncompleted Week · 0.25x Kelly · Min EV +{portfolio_summary['min_ev_pct']:.1f}%)</h2>
            <span class="badge neutral">{portfolio_summary['qualified_positions']} Positions · Paper Exposure: {portfolio_summary['total_exposure_pct']:.2f}% (${portfolio_summary['total_exposure_usd']:.0f} of $10k Paper Bankroll · Capital Gate [BLOCKED])</span>
          </div>
          {'<table><thead><tr><th>Matchup</th><th>Market</th><th>Selection</th><th>Odds</th><th>Model Prob</th><th>Push %</th><th>EV %</th><th>Stake %</th><th>Paper Stake ($)</th></tr></thead><tbody>' + rows_html + '</tbody></table>' if rows_html else '<div class="sub">No positions meet the minimum EV threshold on the active open week.</div>'}
        </section>
        """

    filtered_picks = _build_filtered_picks(predictions)
    filtered_rows = "".join(
        f"<tr><td>{html.escape(fp['kickoff_ist'])}</td><td><strong>{html.escape(fp['matchup'])}</strong></td>"
        f"<td>{fp['market']}</td><td><strong>{html.escape(fp['selection'])}</strong></td>"
        f"<td>{fp['prob']*100:.1f}%</td><td>{fp['edge']:.2f} pts</td><td class='pos'>+{fp['ev']*100:.2f}%</td></tr>"
        for fp in filtered_picks
    )
    rl_html = ""
    if rl_sim_summary:
        ag = rl_sim_summary.get("agent_final_state", {})
        gate = rl_sim_summary.get("live_capital_gate", {})
        wts = ag.get("active_ensemble_weights", [0.33, 0.33, 0.34])
        if isinstance(wts, dict):
            w_str = f"{wts.get('ridge', 0):.2f} / {wts.get('huber', 0):.2f} / {wts.get('lgb', 0):.2f}"
        elif isinstance(wts, (list, tuple)) and len(wts) >= 3:
            w_str = f"{float(wts[0]):.2f} / {float(wts[1]):.2f} / {float(wts[2]):.2f}"
        else:
            w_str = "0.33 / 0.33 / 0.34"
        gate_status = gate.get("status", "BLOCKED")
        rl_html = f"""
        <section class="panel">
          <div class="panel-head">
            <h2>Self-Improving RL Agent &amp; Disagreement-Ceiling Paper Slate</h2>
            <span class="badge {'good' if gate_status == 'OPEN' else 'bad'}">Live Capital Gate: [{html.escape(gate_status)}] (₹0.00 Real Staked)</span>
          </div>
          <div class="rl-grid">
            <div><span>RL Risk Multiplier</span><strong>{ag.get('rl_multiplier', 1.0)}x</strong></div>
            <div><span>EV Threshold</span><strong>{ag.get('ev_threshold_pct', 2.0)}%</strong></div>
            <div><span>Posterior P(Edge)</span><strong>{ag.get('posterior_prob_edge', 0.5)*100:.1f}%</strong></div>
            <div><span>2026 Walk-Forward</span><strong>{html.escape(str(rl_sim_summary.get('graded_record', 'N/A')))} ({rl_sim_summary.get('overall_win_rate_pct', 0):.1f}%)</strong></div>
            <div><span>Simulated Yield</span><strong>{rl_sim_summary.get('yield_roi_pct', 0):+.2f}%</strong></div>
            <div><span>RL Weights (R / H / L)</span><strong>{w_str}</strong></div>
          </div>
          <div class="sub" style="margin:8px 0;">{html.escape(str(gate.get('reason', '')))}</div>
          <h3 style="margin:12px 0 6px; font-size:0.95rem;">Filtered Paper-Trading Picks (|Pred − Mkt| ≤ 2.5 pts · 2.0% ≤ EV ≤ 10.0%)</h3>
          {'<table><thead><tr><th>Kickoff (IST)</th><th>Matchup</th><th>Market</th><th>Selection</th><th>Cover %</th><th>Edge</th><th>Model EV</th></tr></thead><tbody>' + filtered_rows + '</tbody></table>' if filtered_rows else '<div class="sub">No games pass the disagreement ceiling filter on the current slate.</div>'}
        </section>
        """
    elif filtered_rows:
        rl_html = f"""
        <section class="panel">
          <div class="panel-head">
            <h2>Filtered Paper-Trading Picks (|Pred − Mkt| ≤ 2.5 pts · 2.0% ≤ EV ≤ 10.0%)</h2>
            <span class="badge bad">Live Capital Gate: [BLOCKED] (₹0.00)</span>
          </div>
          <table><thead><tr><th>Kickoff (IST)</th><th>Matchup</th><th>Market</th><th>Selection</th><th>Cover %</th><th>Edge</th><th>Model EV</th></tr></thead><tbody>{filtered_rows}</tbody></table>
        </section>
        """

    preds_with_ist = []
    for p in predictions:
        ist_date, ist_disp, ist_sort = _to_ist_kickoff(p.get("gameday"), p.get("gametime"))
        preds_with_ist.append((ist_sort, ist_date, ist_disp, p))
    preds_with_ist.sort(key=lambda x: x[0])

    unique_ist_dates: list[str] = []
    for _, d_iso, _, _ in preds_with_ist:
        if d_iso not in unique_ist_dates:
            unique_ist_dates.append(d_iso)

    date_buttons = "".join(
        f'<button class="filter-btn" data-date="{d}" onclick="filterByDate(\'{d}\', this)">{datetime.strptime(d, "%Y-%m-%d").strftime("%a %d %b") if d != "TBD" else "TBD"}</button>'
        for d in unique_ist_dates
    )

    unique_weeks = sorted({int(p["week"]) for _, _, _, p in preds_with_ist})
    week_buttons = "".join(
        f'<button class="filter-btn week-btn" data-week="{w}" onclick="filterByWeek({w}, this)">Week {w}</button>'
        for w in unique_weeks
    )

    cards_html = []
    for _, ist_date, ist_disp, p in preds_with_ist:
        hp = p["pred_home_win_prob"] * 100.0
        ap = 100.0 - hp
        a_full = full_team_name(p["away_team"])
        h_full = full_team_name(p["home_team"])
        drivers_li = "".join(
            f"<li><span>{html.escape(str(d['feature']))}</span>"
            f"<span class=\"{'pos' if d['margin_impact'] >= 0 else 'neg'}\">{d['margin_impact']:+.2f} pts</span></li>"
            for d in p.get("top_drivers", [])[:4]
        )
        inj_a = ", ".join(f"{x['player']} ({x['pos']} {x['status']})" for x in p.get("away_notable_injuries", [])) or "None major"
        inj_h = ", ".join(f"{x['player']} ({x['pos']} {x['status']})" for x in p.get("home_notable_injuries", [])) or "None major"
        act_a = p.get("actual_away_score")
        act_h = p.get("actual_home_score")
        is_final = act_a is not None and act_h is not None and pd.notna(act_a) and pd.notna(act_h)
        hc_val = p.get("home_cover_prob")
        sp_val = p.get("spread_push_prob")
        if is_final:
            top_badge = f'<span class="badge good" data-role="badge">FINAL {int(act_a)}–{int(act_h)}</span>'
            away_score_disp = f"{int(act_a)}"
            home_score_disp = f"{int(act_h)}"
            away_qb_prefix = f"Proj {p['pred_away_score']:.1f} · "
            home_qb_prefix = f"Proj {p['pred_home_score']:.1f} · "
        elif hc_val is not None and pd.notna(hc_val):
            sp_num = float(sp_val) if sp_val is not None and pd.notna(sp_val) else 0.0
            top_badge = f'<span class="badge neutral" data-role="badge">Cover {float(hc_val)*100:.1f}% · Push {sp_num*100:.1f}%</span>'
            away_score_disp = f"{p['pred_away_score']:.1f}"
            home_score_disp = f"{p['pred_home_score']:.1f}"
            away_qb_prefix = ""
            home_qb_prefix = ""
        else:
            top_badge = '<span class="badge neutral" data-role="badge">Odds Pending</span>'
            away_score_disp = f"{p['pred_away_score']:.1f}"
            home_score_disp = f"{p['pred_home_score']:.1f}"
            away_qb_prefix = ""
            home_qb_prefix = ""
        ms_attr = "" if p.get("market_spread") is None or pd.isna(p.get("market_spread")) else f"{float(p['market_spread']):.2f}"
        mt_attr = "" if p.get("market_total") is None or pd.isna(p.get("market_total")) else f"{float(p['market_total']):.2f}"
        p_ot_val = p.get("p_ot")
        if p_ot_val is None or pd.isna(p_ot_val):
            p_ot_val = estimate_pregame_ot_prob(float(p["pred_margin"]), float(p["pred_total"]))
        else:
            p_ot_val = float(p_ot_val)
        x_be_val = round(1.0 / max(0.001, p_ot_val), 2)
        ov_ot = p.get("over_prob")
        ov_reg = p.get("over_prob_reg")
        if ov_reg is None and mt_attr != "":
            ov_reg = prob_over_regulation(float(p["pred_total"]), float(mt_attr), p_ot=p_ot_val)
        ot_line_str = f"OT Risk: <strong>{p_ot_val*100:.2f}%</strong> (1xBet 'X' BE {x_be_val:.2f})"
        if ov_ot is not None and pd.notna(ov_ot) and ov_reg is not None and pd.notna(ov_reg):
            ot_line_str += f" · Total Over: {float(ov_ot)*100:.1f}% (Incl.OT) vs {float(ov_reg)*100:.1f}% (Reg-Only)"
        cards_html.append(
            f"""
            <article class="card" data-game-id="{html.escape(str(p['game_id']))}" data-season="{int(p['season'])}" data-week="{int(p['week'])}" data-home="{html.escape(str(p['home_team']))}" data-away="{html.escape(str(p['away_team']))}" data-home-full="{html.escape(h_full)}" data-away-full="{html.escape(a_full)}" data-pre-home="{p['pred_home_score']:.1f}" data-pre-away="{p['pred_away_score']:.1f}" data-away-qb="{html.escape(str(p.get('away_qb_name') or p.get('away_qb_id') or 'TBD'))}" data-home-qb="{html.escape(str(p.get('home_qb_name') or p.get('home_qb_id') or 'TBD'))}" data-pred-margin="{float(p['pred_margin']):.4f}" data-pred-total="{float(p['pred_total']):.4f}" data-p-ot="{p_ot_val:.4f}" data-market-spread="{ms_attr}" data-market-total="{mt_attr}" data-ist-date="{html.escape(ist_date)}" data-final="{1 if is_final else 0}">
              <div class="card-top">
                <span class="meta">Season {p['season']} · Week {p['week']} · <strong>{html.escape(ist_disp)}</strong></span>
                {top_badge}
              </div>
              <div class="live-strip" data-role="live-strip" style="display:none;"></div>
              <div class="matchup">
                <div><strong>{html.escape(a_full)}</strong> <span class="score" data-role="away-score">{away_score_disp}</span><div class="qb" data-role="away-sub">{away_qb_prefix}QB: {html.escape(str(p.get('away_qb_name') or p.get('away_qb_id') or 'TBD'))}</div></div>
                <div class="at">@</div>
                <div class="right"><span class="score" data-role="home-score">{home_score_disp}</span> <strong>{html.escape(h_full)}</strong><div class="qb" data-role="home-sub">{home_qb_prefix}QB: {html.escape(str(p.get('home_qb_name') or p.get('home_qb_id') or 'TBD'))}</div></div>
              </div>
              <div class="bar-wrap">
                <div class="bar-away" data-role="bar-away" style="width:{ap:.1f}%" title="{html.escape(a_full)} {ap:.1f}%">{html.escape(a_full)} {ap:.1f}%</div>
                <div class="bar-home" data-role="bar-home" style="width:{hp:.1f}%" title="{html.escape(h_full)} {hp:.1f}%">{html.escape(h_full)} {hp:.1f}%</div>
              </div>
              <div class="metrics">
                <div><span data-role="lbl-margin">Model Spread</span><strong data-role="val-margin">{_fmt_spread(p['pred_margin'], p['home_team'])}</strong></div>
                <div><span>Market Spread</span><strong data-role="val-mkt-spread">{_fmt_spread(p.get('market_spread'), p['home_team'])}</strong></div>
                <div><span data-role="lbl-total">Model Total</span><strong data-role="val-total">{p['pred_total']:.1f}</strong></div>
                <div><span>Market Total</span><strong data-role="val-mkt-total">{f"{p['market_total']:.1f}" if p.get('market_total') is not None and pd.notna(p.get('market_total')) else 'N/A'}</strong></div>
              </div>
              <div class="ci" data-role="ot-line">{ot_line_str}</div>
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
  .badge.live {{ background:rgba(239,68,68,0.25); color:#fecaca; border:1px solid rgba(239,68,68,0.65); animation:pulseLive 1.8s infinite; }}
  .badge.neutral {{ background:rgba(148,163,184,0.15); color:var(--muted); }}
  @keyframes pulseLive {{ 0%, 100% {{ opacity:1; }} 50% {{ opacity:0.68; }} }}
  .live-strip {{ background:rgba(56,189,248,0.1); border:1px solid rgba(56,189,248,0.35); border-radius:8px; padding:6px 10px; margin-bottom:8px; font-size:0.77rem; display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }}
  .live-banner {{ max-width:1320px; margin:0 auto 14px; background:var(--panel); border:1px solid rgba(56,189,248,0.35); border-radius:10px; padding:10px 14px; display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; font-size:0.82rem; }}
  .ot-grid {{ display:grid; grid-template-columns:1.25fr 1fr; gap:14px; }}
  @media (max-width: 960px) {{ .ot-grid {{ grid-template-columns:1fr; }} }}
  .ot-form {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; background:rgba(8,13,26,0.45); border-radius:8px; padding:10px; font-size:0.78rem; }}
  .ot-form label {{ display:block; color:var(--muted); }}
  .ot-form input, .ot-form select {{ width:100%; margin-top:3px; padding:5px 7px; border-radius:6px; border:1px solid var(--border); background:#0b1325; color:var(--text); font-size:0.8rem; }}
  .ot-out {{ margin-top:10px; background:rgba(8,13,26,0.55); border:1px solid var(--border); border-radius:8px; padding:10px; font-size:0.8rem; }}
  .matchup {{ display:grid; grid-template-columns:1fr auto 1fr; align-items:center; gap:8px; margin-bottom:8px; font-size:1.08rem; }}
  .matchup .right {{ text-align:right; }}
  .matchup .at {{ color:var(--muted); font-size:0.88rem; }}
  .score {{ color:var(--accent); font-weight:700; margin:0 5px; }}
  .qb {{ color:var(--muted); font-size:0.74rem; }}
  .bar-wrap {{ display:flex; height:24px; border-radius:6px; overflow:hidden; font-size:0.70rem; font-weight:700; margin-bottom:10px; }}
  .bar-away {{ background:#334155; display:flex; align-items:center; padding:0 7px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  .bar-home {{ background:#2563eb; display:flex; align-items:center; justify-content:flex-end; padding:0 7px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  .rl-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:8px; background:rgba(8,13,26,0.45); border-radius:8px; padding:10px; font-size:0.84rem; }}
  .rl-grid span {{ display:block; color:var(--muted); font-size:0.72rem; }}
  .filter-bar {{ max-width:1320px; margin:0 auto 14px; display:flex; gap:8px; flex-wrap:wrap; align-items:center; }}
  .filter-btn {{ background:var(--panel); border:1px solid var(--border); color:var(--muted); padding:6px 12px; border-radius:999px; font-size:0.8rem; font-weight:600; cursor:pointer; }}
  .filter-btn.active, .filter-btn:hover {{ background:#1d4ed8; border-color:#3b82f6; color:#fff; }}
  @media (max-width: 640px) {{ body {{ padding:12px; }} .grid {{ grid-template-columns:1fr; }} }}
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
    <div class="sub">Generated {datetime.now(IST_TZ).strftime('%a %d %b %Y, %I:%M %p IST')} ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}) · Auto-Retrained Daily · 3-Family Ensemble + Bayesian RL Agent</div>
  </header>
  {audit_html}
  {rl_html}
  {bench_html}
  {risk_html}
  {player_html}
  <section class="panel" id="ot-advisor-panel">
    <div class="panel-head">
      <h2>NFL Overtime Predictor, Live OT Radar &amp; 1xBet &quot;X&quot; / Bookset Hedge Advisor (5.66% NFL OT Base · +7.17 Avg OT Pts)</h2>
      <span class="badge neutral" id="ot-settlement-note">Settlement Guard: Full-Game / Props Include OT · 1X2 / Q4 / 1H = Regulation Only</span>
    </div>
    <div class="ot-grid">
      <div>
        <div class="sub" style="margin-bottom:6px;">Auto-ranked live &amp; upcoming OT probability with 1xBet &quot;X&quot; (Reg Draw = OT occurs) breakeven odds. Click <strong>Bookset</strong> to load any game:</div>
        <table>
          <thead><tr><th>Matchup</th><th>Clock</th><th>Score</th><th>Live P(OT)</th><th>1xBet &quot;X&quot; BE</th><th>Alert</th><th></th></tr></thead>
          <tbody id="ot-radar-tbody"><tr><td colspan="7" class="sub">Syncing live OT radar...</td></tr></tbody>
        </table>
      </div>
      <div>
        <div class="sub" style="margin-bottom:6px;" id="ot-selected-label"><strong>Bookset / &quot;X&quot; Insurance Calculator</strong> — Loading top OT game...</div>
        <div class="ot-form">
          <label>Live P(OT) %<input id="ot-in-pot" type="number" step="0.1" value="5.7" /></label>
          <label>Position Held
            <select id="ot-in-pos">
              <option value="under">Under Total (Incl. OT Threat)</option>
              <option value="spread">Point Spread (Incl. OT)</option>
              <option value="reg_home">1X2 Home (Reg Only)</option>
              <option value="reg_away">1X2 Away (Reg Only)</option>
              <option value="over">Over Total (Incl. OT)</option>
              <option value="home_ml">Home ML (2-Way Incl. OT)</option>
              <option value="away_ml">Away ML (2-Way Incl. OT)</option>
            </select>
          </label>
          <label>Your Stake<input id="ot-in-stake" type="number" step="10" value="100" /></label>
          <label>Entry Odds (Dec)<input id="ot-in-entry" type="number" step="0.01" value="1.91" /></label>
          <label>Live Opposite Hedge Odds (Dec)<input id="ot-in-hedge" type="number" step="0.01" value="0" /></label>
          <label>1xBet &quot;X&quot; Reg-Draw Odds (Dec)<input id="ot-in-xodds" type="number" step="0.1" value="15.0" /></label>
        </div>
        <button class="filter-btn" style="margin-top:8px;width:100%;" onclick="computeNflOtBooksetPlan()">Compute OT Bookset &amp; &quot;X&quot; Hedge Plan</button>
        <div class="ot-out" id="ot-plan-out">Select a matchup or click Compute OT Bookset &amp; &quot;X&quot; Hedge Plan.</div>
      </div>
    </div>
  </section>
  <section class="live-banner">
    <div>
      <strong>⚡ Real-Time Live In-Play Conditional Engine (Brownian Bridge):</strong>
      <span id="live-status-text" class="sub">Polling ESPN live scoreboard every 30s — updates scores, clock, possession EP, live Win %, Live Cover %, and projected final scores in-browser.</span>
    </div>
    <button class="filter-btn" onclick="refreshLiveInPlay(true)">↻ Refresh Live Now</button>
  </section>
  <section class="filter-bar">
    <span class="sub" style="margin-right:4px;"><strong>Filter:</strong></span>
    <button class="filter-btn active" onclick="filterByDate('ALL', this)">All Games ({len(cards_html)})</button>
    <button class="filter-btn" id="btn-live-only" onclick="filterLiveOnly(this)">🔴 Live In-Play (0)</button>
    {week_buttons}
    <button class="filter-btn" onclick="filterToday(this)">Today (IST)</button>
    <button class="filter-btn" onclick="filterTomorrow(this)">Tomorrow (IST)</button>
    {date_buttons}
  </section>
  <section class="grid" id="match-grid">{''.join(cards_html)}</section>
  <script>
    const ESPN_ALIASES = {{ WSH: 'WAS', JAC: 'JAX', LA: 'LAR', OAK: 'LV', SD: 'LAC', STL: 'LAR' }};
    function normTeam(t) {{
      const s = String(t || '').toUpperCase().trim();
      return ESPN_ALIASES[s] || s;
    }}
    function normCdf(z) {{
      // Abramowitz & Stegun normal CDF accurate to 1e-7
      const t = 1.0 / (1.0 + 0.2316419 * Math.abs(z));
      const d = 0.3989422804014327 * Math.exp(-0.5 * z * z);
      const p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
      return z >= 0 ? 1.0 - p : p;
    }}
    function remainingFrac(period, clockSec, state) {{
      if (state === 'pre') return 1.0;
      if (state === 'post') return 0.0;
      const p = Math.max(1, Number(period) || 1);
      const clk = Math.max(0, Math.min(900, Number(clockSec) || 0));
      if (p <= 4) return Math.max(0, Math.min(1, ((4 - p) * 900 + clk) / 3600.0));
      return Math.max(0.02, Math.min(0.12, (clk / 600.0) * 0.12));
    }}
    function estimatePossEP(possSide, yardsToGoal, down, dist) {{
      if (possSide !== 'home' && possSide !== 'away') return 0.0;
      let ep = 1.5;
      if (Number.isFinite(yardsToGoal)) {{
        const ytg = Math.max(1, Math.min(99, yardsToGoal));
        ep = 5.95 - 0.058 * ytg;
        if (down === 4) ep *= (Number.isFinite(dist) && dist <= 2 ? 0.45 : 0.15);
        else if (down === 3 && Number.isFinite(dist) && dist >= 8) ep *= 0.72;
        ep = Math.max(-0.5, Math.min(6.2, ep));
      }}
      return possSide === 'home' ? ep : -ep;
    }}
    function escHtml(s) {{
      return String(s || '').replace(/[&<>"']/g, ch => ({{ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }}[ch]));
    }}
    function fmtSpread(val, home) {{
      if (val === null || val === undefined || Number.isNaN(val)) return 'N/A';
      if (Math.abs(val) < 0.05) return `${{home}} PK`;
      return val > 0 ? `${{home}} -${{val.toFixed(1)}}` : `${{home}} +${{Math.abs(val).toFixed(1)}}`;
    }}
    function estimateNflPregameOtProb(preMargin, preTotal) {{
      const z = -2.6717 - 0.0677 * Math.abs(preMargin) + 0.0699 * Math.max(-15, Math.min(15, preTotal - 45.0));
      const p = 1.0 / (1.0 + Math.exp(-Math.max(-20, Math.min(20, z))));
      return Math.max(0.008, Math.min(0.18, p));
    }}
    function estimateNflLiveOtProb(preMargin, preTotal, hScore, aScore, fRem, period, possEP) {{
      const diff = hScore - aScore;
      if (Number(period) >= 5) return 1.0;
      const f = Math.max(0.0, Math.min(1.0, fRem));
      if (f <= 0.0) return Math.abs(diff) < 1e-6 ? 1.0 : 0.0;
      if (f >= 0.999 && hScore === 0 && aScore === 0) return estimateNflPregameOtProb(preMargin, preTotal);
      const pPre = estimateNflPregameOtProb(preMargin, preTotal);
      const remMean = diff + preMargin * f + possEP * (0.65 + 0.35 * (1.0 - f));
      const remSig = Math.max(1.0, 13.5 * Math.sqrt(f));
      const bandProb = normCdf((0.5 - remMean) / remSig) - normCdf((-0.5 - remMean) / remSig);
      let pDyn = Math.min(0.65, 1.44 * bandProb);
      const absD = Math.abs(diff);
      if (f <= 0.30 && (absD === 0 || absD === 3 || absD === 6 || absD === 7 || absD === 8)) {{
        const lateWt = (0.30 - f) / 0.30;
        if (absD === 0) pDyn = Math.max(pDyn, 0.16 + 0.28 * lateWt);
        else if (absD === 3) pDyn = Math.max(pDyn, 0.10 + 0.14 * lateWt);
        else if (absD === 7 || absD === 8) pDyn = Math.max(pDyn, 0.06 + 0.10 * lateWt);
      }}
      const wDyn = 1.0 - Math.pow(f, 0.75) * 0.45;
      return Math.max(0.001, Math.min(0.75, (1.0 - wDyn) * pPre + wDyn * pDyn));
    }}
    let CURRENT_OT_ROWS = [];
    function loadOtGame(gameId, userClicked) {{
      const row = CURRENT_OT_ROWS.find(r => r.gameId === gameId) || CURRENT_OT_ROWS[0];
      if (!row) return;
      const lbl = document.getElementById('ot-selected-label');
      if (userClicked) lbl.dataset.userLocked = '1';
      lbl.innerHTML = `<strong>Bookset Advisor: ${{escHtml(row.matchup)}}</strong> (${{escHtml(row.clock)}} · Live P(OT) ${{(row.pOt*100).toFixed(2)}}%)`;
      document.getElementById('ot-in-pot').value = (row.pOt * 100.0).toFixed(2);
      computeNflOtBooksetPlan();
    }}
    function computeNflOtBooksetPlan() {{
      const pot = Math.max(0.001, Math.min(0.999, (Number(document.getElementById('ot-in-pot').value) || 5.7) / 100.0));
      const pos = document.getElementById('ot-in-pos').value || 'under';
      const stk = Math.max(0, Number(document.getElementById('ot-in-stake').value) || 0);
      const ent = Math.max(1.01, Number(document.getElementById('ot-in-entry').value) || 1.91);
      const hedge = Number(document.getElementById('ot-in-hedge').value) || 0;
      const xOdds = Number(document.getElementById('ot-in-xodds').value) || 0;
      const xBe = (1.0 / pot).toFixed(2);
      const xEv = xOdds > 1.0 ? ((pot * xOdds - 1.0) * 100.0).toFixed(2) : null;
      const outEl = document.getElementById('ot-plan-out');
      if (stk > 0 && hedge > 1.01) {{
        const gross = stk * ent;
        const hStake = gross / hedge;
        const gPnl = gross - stk - hStake;
        if (gPnl > 0.01) {{
          outEl.innerHTML = `<span class="badge good">BOOKSET_LOCK</span> <strong>Lock Guaranteed +${{gPnl.toFixed(2)}}</strong><div class="sub" style="margin-top:4px;">Hedge opposite stake: <strong>${{hStake.toFixed(2)}}</strong> @ ${{hedge.toFixed(2)}} · 1xBet 'X' BE: ${{xBe}}${{xEv !== null ? ` · X EV: ${{Number(xEv)>=0?'+':''}}${{xEv}}%` : ''}}</div>`;
          return;
        }}
      }}
      const otVuln = (pos === 'under' || pos === 'reg_home' || pos === 'reg_away' || pos === 'spread');
      if (stk > 0 && otVuln && pot >= 0.095 && xOdds > 1.05) {{
        const xStake = stk / (xOdds - 1.0);
        const regNet = stk * (ent - 1.0) - xStake;
        outEl.innerHTML = `<span class="badge live">INSURE_X</span> <strong>Protect Against OT (+7.17 Avg OT Pts)</strong><div class="sub" style="margin-top:4px;">Stake <strong>${{xStake.toFixed(2)}}</strong> on 1xBet 'X' @ ${{xOdds.toFixed(2)}} → 0.00 net loss if OT hits; Reg win net: ${{regNet>=0?'+':''}}${{regNet.toFixed(2)}} · X BE: ${{xBe}}</div>`;
        return;
      }}
      outEl.innerHTML = `<span class="badge neutral">HOLD</span> <strong>P(OT) ${{(pot*100).toFixed(2)}}% · 1xBet 'X' BE ${{xBe}}</strong><div class="sub" style="margin-top:4px;">${{xEv !== null ? `X EV @ ${{xOdds.toFixed(2)}}: <strong class="${{Number(xEv)>=0?'pos':'neg'}}">${{Number(xEv)>=0?'+':''}}${{xEv}}%</strong> · ` : ''}}Trigger BOOKSET_LOCK if live hedge locks profit, or INSURE_X if P(OT) ≥ 9.5% on Unders / Reg-Only bets.</div>`;
    }}
    function setActive(btn) {{
      document.querySelectorAll('.filter-bar .filter-btn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
    }}
    function istDateString(offsetDays) {{
      const now = new Date(Date.now() + offsetDays * 86400000);
      return new Intl.DateTimeFormat('en-CA', {{ timeZone: 'Asia/Kolkata' }}).format(now);
    }}
    function filterByDate(dateStr, btn) {{
      setActive(btn);
      document.querySelectorAll('#match-grid .card').forEach(c => {{
        c.style.display = (dateStr === 'ALL' || c.dataset.istDate === dateStr) ? '' : 'none';
      }});
    }}
    function filterByWeek(weekNum, btn) {{
      setActive(btn);
      document.querySelectorAll('#match-grid .card').forEach(c => {{
        c.style.display = (Number(c.dataset.week) === Number(weekNum)) ? '' : 'none';
      }});
    }}
    function filterLiveOnly(btn) {{
      setActive(btn);
      document.querySelectorAll('#match-grid .card').forEach(c => {{
        c.style.display = c.dataset.live === '1' ? '' : 'none';
      }});
    }}
    function filterToday(btn) {{ filterByDate(istDateString(0), btn); }}
    function filterTomorrow(btn) {{ filterByDate(istDateString(1), btn); }}

    async function refreshLiveInPlay(manual) {{
      const statusEl = document.getElementById('live-status-text');
      const cards = Array.from(document.querySelectorAll('#match-grid .card'));
      const weeks = [...new Set(cards.map(c => c.dataset.week).filter(Boolean))];
      const byMatch = new Map();
      try {{
        const urls = ['https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard']
          .concat(weeks.map(w => `https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?seasontype=2&week=${{w}}`));
        const resps = await Promise.all(urls.map(u => fetch(u).then(r => r.ok ? r.json() : null).catch(() => null)));
        for (const data of resps) {{
          if (!data || !Array.isArray(data.events)) continue;
          const wk = data.week ? data.week.number : null;
          for (const ev of data.events) {{
            const comp = (ev.competitions || [])[0];
            if (!comp) continue;
            const comps = comp.competitors || [];
            const home = comps.find(x => x.homeAway === 'home');
            const away = comps.find(x => x.homeAway === 'away');
            if (!home || !away) continue;
            const hAbbr = normTeam(home.team && home.team.abbreviation);
            const aAbbr = normTeam(away.team && away.team.abbreviation);
            byMatch.set(`${{wk || ''}}|${{aAbbr}}|${{hAbbr}}`, {{ ev, comp, home, away }});
            byMatch.set(`${{aAbbr}}|${{hAbbr}}`, {{ ev, comp, home, away }});
          }}
        }}
      }} catch (err) {{
        if (statusEl) statusEl.textContent = 'Live feed unavailable (showing latest pre-computed model slate).';
        return;
      }}

      let liveCount = 0;
      let finalCount = 0;
      const otRows = [];
      for (const card of cards) {{
        const keyW = `${{card.dataset.week}}|${{card.dataset.away}}|${{card.dataset.home}}`;
        const keyN = `${{card.dataset.away}}|${{card.dataset.home}}`;
        const item = byMatch.get(keyW) || byMatch.get(keyN);
        const preMargin = Number(card.dataset.predMargin || 0);
        const preTotal = Number(card.dataset.predTotal || 44);
        const prePOt = Number(card.dataset.pOt || estimateNflPregameOtProb(preMargin, preTotal));
        if (!item) {{
          if (card.dataset.final !== '1') {{
            otRows.push({{
              gameId: card.dataset.gameId, matchup: `${{card.dataset.away}} @ ${{card.dataset.home}}`,
              clock: `W${{card.dataset.week}} Pre`, score: '—', pOt: prePOt, isLive: false, fRem: 1.0,
            }});
          }}
          continue;
        }}

        const st = (item.ev.status && item.ev.status.type && item.ev.status.type.state) || 'pre';
        const detail = (item.ev.status && item.ev.status.type && item.ev.status.type.shortDetail) || '';
        const period = item.ev.status ? item.ev.status.period : 1;
        const clockSec = item.ev.status ? item.ev.status.clock : 900;
        const hScore = Number(item.home.score || 0);
        const aScore = Number(item.away.score || 0);
        const sigma = 13.5;

        // Pick up freshly posted ESPN odds if card lacked market lines
        let mktSpread = card.dataset.marketSpread !== '' ? Number(card.dataset.marketSpread) : null;
        let mktTotal = card.dataset.marketTotal !== '' ? Number(card.dataset.marketTotal) : null;
        const odds0 = (item.comp.odds || [])[0];
        if (odds0) {{
          if (mktSpread === null && odds0.spread !== undefined && odds0.spread !== null && !Number.isNaN(Number(odds0.spread))) {{
            mktSpread = -Number(odds0.spread);
            card.querySelector('[data-role="val-mkt-spread"]').textContent = fmtSpread(mktSpread, card.dataset.home);
          }}
          if (mktTotal === null && odds0.overUnder !== undefined && odds0.overUnder !== null && !Number.isNaN(Number(odds0.overUnder))) {{
            mktTotal = Number(odds0.overUnder);
            card.querySelector('[data-role="val-mkt-total"]').textContent = mktTotal.toFixed(1);
          }}
        }}

        const badge = card.querySelector('[data-role="badge"]');
        const strip = card.querySelector('[data-role="live-strip"]');
        const barA = card.querySelector('[data-role="bar-away"]');
        const barH = card.querySelector('[data-role="bar-home"]');

        if (st === 'in') {{
          liveCount += 1;
          card.dataset.live = '1';
          const f = remainingFrac(period, clockSec, 'in');
          const sit = item.comp.situation || {{}};
          let possSide = null;
          if (sit.possession) {{
            if (String(sit.possession) === String(item.home.id)) possSide = 'home';
            else if (String(sit.possession) === String(item.away.id)) possSide = 'away';
          }}
          const ytg = (sit.yardLine !== undefined && sit.yardLine !== null && !Number.isNaN(Number(sit.yardLine))) ? (100.0 - Number(sit.yardLine)) : NaN;
          const possEP = estimatePossEP(possSide, ytg, sit.down, sit.distance);
          const epEff = possEP * (0.65 + 0.35 * (1.0 - f));
          const liveMargin = (hScore - aScore) + preMargin * f + epEff;
          const liveSigma = Math.max(0.75, sigma * Math.sqrt(f));
          const liveTotal = Math.max(hScore + aScore, (hScore + aScore) + preTotal * f);
          const hw = Math.max(0.001, Math.min(0.999, normCdf(liveMargin / liveSigma))) * 100.0;
          const aw = 100.0 - hw;
          let projH = 0.5 * (liveTotal + liveMargin);
          let projA = 0.5 * (liveTotal - liveMargin);
          if (projH < hScore) {{ projH = hScore; projA = projH - liveMargin; }}
          if (projA < aScore) {{ projA = aScore; projH = projA + liveMargin; }}
          projH = Math.max(hScore, projH);
          projA = Math.max(aScore, projA);

          let badgeTxt = `🔴 LIVE · ${{detail}}`;
          if (mktSpread !== null) {{
            const hCov = Math.max(0.001, Math.min(0.999, normCdf((liveMargin - mktSpread) / liveSigma))) * 100.0;
            badgeTxt += ` · Live Cover ${{hCov.toFixed(1)}}%`;
          }}
          badge.className = 'badge live';
          badge.textContent = badgeTxt;

          const possTeam = possSide === 'home' ? card.dataset.home : (possSide === 'away' ? card.dataset.away : '');
          const downTxt = sit.downDistanceText || sit.shortDownDistanceText || (sit.lastPlay && sit.lastPlay.text ? sit.lastPlay.text.slice(0, 62) : '');
          strip.style.display = 'flex';
          strip.innerHTML = `<span><strong>LIVE SCORE: ${{escHtml(card.dataset.away)}} ${{aScore}} – ${{escHtml(card.dataset.home)}} ${{hScore}}</strong></span><span>${{possTeam ? 'Ball: ' + escHtml(possTeam) + ' · ' : ''}}${{escHtml(downTxt)}}</span>`;

          card.querySelector('[data-role="away-score"]').textContent = `${{aScore}}`;
          card.querySelector('[data-role="home-score"]').textContent = `${{hScore}}`;
          card.querySelector('[data-role="away-sub"]').textContent = `Live Proj ${{projA.toFixed(1)}} (Pre ${{card.dataset.preAway || ''}}) · QB: ${{card.dataset.awayQb || 'TBD'}}`;
          card.querySelector('[data-role="home-sub"]').textContent = `Live Proj ${{projH.toFixed(1)}} (Pre ${{card.dataset.preHome || ''}}) · QB: ${{card.dataset.homeQb || 'TBD'}}`;
          card.querySelector('[data-role="lbl-margin"]').textContent = 'Live Proj Spread';
          card.querySelector('[data-role="val-margin"]').textContent = fmtSpread(liveMargin, card.dataset.home);
          card.querySelector('[data-role="lbl-total"]').textContent = 'Live Proj Total';
          card.querySelector('[data-role="val-total"]').textContent = `${{(projH + projA).toFixed(1)}} (Now ${{hScore + aScore}})`;

          barA.style.display = aw <= 0.1 ? 'none' : 'flex';
          barH.style.display = hw <= 0.1 ? 'none' : 'flex';
          barA.style.width = `${{aw.toFixed(1)}}%`;
          barA.textContent = `${{card.dataset.awayFull}} ${{aw.toFixed(1)}}%`;
          barH.style.width = `${{hw.toFixed(1)}}%`;
          barH.textContent = `${{card.dataset.homeFull}} ${{hw.toFixed(1)}}%`;

          const livePOt = estimateNflLiveOtProb(preMargin, preTotal, hScore, aScore, f, period, possEP);
          const otEl = card.querySelector('[data-role="ot-line"]');
          if (otEl) otEl.innerHTML = `Live OT Risk: <strong>${{(livePOt*100).toFixed(2)}}%</strong> (1xBet 'X' BE ${{(1.0/Math.max(0.001,livePOt)).toFixed(2)}})`;
          otRows.push({{
            gameId: card.dataset.gameId, matchup: `${{card.dataset.away}} @ ${{card.dataset.home}}`,
            clock: `LIVE ${{detail}}`, score: `${{aScore}}–${{hScore}}`, pOt: livePOt, isLive: true, fRem: f,
          }});
        }} else if (st === 'post') {{
          finalCount += 1;
          card.dataset.live = '0';
          card.dataset.final = '1';
          const diff = hScore - aScore;
          const hw = diff > 0 ? 100.0 : (diff < 0 ? 0.0 : 50.0);
          const aw = 100.0 - hw;
          let atsTag = '';
          if (mktSpread !== null) {{
            atsTag = diff > mktSpread ? ` · ${{card.dataset.home}} Covered` : (diff < mktSpread ? ` · ${{card.dataset.away}} Covered` : ' · Push');
          }}
          badge.className = 'badge good';
          badge.textContent = `${{detail || 'FINAL'}} ${{aScore}}–${{hScore}}${{atsTag}}`;
          strip.style.display = 'none';
          const preA = card.dataset.preAway || '';
          const preH = card.dataset.preHome || '';
          card.querySelector('[data-role="away-score"]').textContent = `${{aScore}}`;
          card.querySelector('[data-role="home-score"]').textContent = `${{hScore}}`;
          card.querySelector('[data-role="away-sub"]').textContent = `Proj ${{preA}} · QB: ${{card.dataset.awayQb || 'TBD'}}`;
          card.querySelector('[data-role="home-sub"]').textContent = `Proj ${{preH}} · QB: ${{card.dataset.homeQb || 'TBD'}}`;
          barA.style.display = aw <= 0.1 ? 'none' : 'flex';
          barH.style.display = hw <= 0.1 ? 'none' : 'flex';
          barA.style.width = `${{aw.toFixed(1)}}%`;
          barA.textContent = `${{card.dataset.awayFull}} ${{aw.toFixed(0)}}%`;
          barH.style.width = `${{hw.toFixed(1)}}%`;
          barH.textContent = `${{card.dataset.homeFull}} ${{hw.toFixed(0)}}%`;
        }} else {{
          otRows.push({{
            gameId: card.dataset.gameId, matchup: `${{card.dataset.away}} @ ${{card.dataset.home}}`,
            clock: `W${{card.dataset.week}} Pre`, score: '—', pOt: prePOt, isLive: false, fRem: 1.0,
          }});
        }}
      }}

      otRows.sort((a, b) => (Number(b.isLive) - Number(a.isLive)) || (b.pOt - a.pOt));
      CURRENT_OT_ROWS = otRows;
      const otTbody = document.getElementById('ot-radar-tbody');
      if (otTbody) {{
        otTbody.innerHTML = otRows.slice(0, 8).map(r => {{
          const be = (1.0 / Math.max(0.001, r.pOt)).toFixed(2);
          const isAlert = r.isLive && r.fRem <= 0.35 && r.pOt >= 0.12;
          const badgeCls = isAlert ? 'live' : (r.pOt >= 0.065 ? 'bad' : 'neutral');
          const alertTxt = isAlert ? 'BOOKSET ALERT' : (r.pOt >= 0.065 ? 'WATCH OT' : 'NORMAL');
          return `<tr><td><strong>${{escHtml(r.matchup)}}</strong></td><td>${{escHtml(r.clock)}}</td><td>${{escHtml(r.score)}}</td><td><strong>${{(r.pOt*100).toFixed(2)}}%</strong></td><td>${{be}}</td><td><span class="badge ${{badgeCls}}">${{alertTxt}}</span></td><td><button class="filter-btn" style="padding:3px 9px;font-size:0.72rem;" onclick="loadOtGame('${{escHtml(r.gameId)}}', true)">Bookset</button></td></tr>`;
        }}).join('') || '<tr><td colspan="7" class="sub">All games on slate completed.</td></tr>';
      }}
      if (otRows.length && !document.getElementById('ot-selected-label').dataset.userLocked) {{
        loadOtGame(otRows[0].gameId);
      }}

      const liveBtn = document.getElementById('btn-live-only');
      if (liveBtn) liveBtn.textContent = `🔴 Live In-Play (${{liveCount}})`;
      const istNow = new Intl.DateTimeFormat('en-IN', {{
        timeZone: 'Asia/Kolkata', hour: '2-digit', minute: '2-digit', second: '2-digit'
      }}).format(new Date());
      if (statusEl) {{
        statusEl.textContent = `Active: ${{liveCount}} Live · ${{finalCount}} Final (synced via ESPN @ ${{istNow}} IST · auto-updates every 30s)`;
      }}
    }}

    refreshLiveInPlay(false);
    setInterval(() => refreshLiveInPlay(false), 30000);
  </script>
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
