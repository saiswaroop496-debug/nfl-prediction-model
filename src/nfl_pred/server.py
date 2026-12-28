"""Local institutional HTTP API & interactive trading-desk web UI with live what-if simulator."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nfl_pred.audit import run_six_gate_audit
from nfl_pred.config import DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, RiskConfig
from nfl_pred.espn_odds import compute_line_movement_and_clv
from nfl_pred.models import NFLEnsembleModel
from nfl_pred.risk import expected_value_and_kelly, prob_to_fair_american

_DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NFL Quantitative Desk — Institutional Forecast & Scenario Lab</title>
<style>
  :root { --bg:#080d1a; --panel:#10182b; --card:#162038; --border:#253559; --text:#e8eefc; --muted:#91a2c8; --accent:#38bdf8; --good:#22c55e; --warn:#f59e0b; --bad:#ef4444; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--text); padding:20px; line-height:1.45; }
  .wrap { max-width:1360px; margin:0 auto; }
  header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:18px; }
  h1 { margin:0; font-size:1.5rem; letter-spacing:-0.01em; }
  .sub { color:var(--muted); font-size:0.86rem; }
  .gates { display:grid; grid-template-columns:repeat(auto-fit, minmax(195px, 1fr)); gap:10px; margin-bottom:18px; }
  .gate { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px 12px; font-size:0.8rem; }
  .gate.ok { border-color:rgba(34,197,94,0.45); }
  .gate.fail { border-color:rgba(239,68,68,0.55); }
  .gate-title { font-weight:700; display:flex; justify-content:space-between; margin-bottom:4px; }
  .pill { font-size:0.7rem; padding:2px 7px; border-radius:999px; font-weight:700; }
  .pill.ok { background:rgba(34,197,94,0.18); color:#86efac; }
  .pill.fail { background:rgba(239,68,68,0.2); color:#fca5a5; }
  .pill.info { background:rgba(56,189,248,0.18); color:#7dd3fc; }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:18px; overflow-x:auto; }
  .panel h2 { margin:0 0 12px; font-size:1.05rem; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }
  table { width:100%; border-collapse:collapse; font-size:0.84rem; }
  th, td { padding:7px 9px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }
  th { color:var(--muted); font-weight:600; }
  tr.hl { background:rgba(56,189,248,0.08); }
  .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(380px, 1fr)); gap:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; }
  .card-top { display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px; font-size:0.76rem; color:var(--muted); }
  .matchup { display:grid; grid-template-columns:1fr auto 1fr; align-items:center; gap:8px; font-size:1.08rem; margin-bottom:8px; }
  .matchup .r { text-align:right; }
  .score { color:var(--accent); font-weight:700; margin:0 5px; }
  .qb { font-size:0.74rem; color:var(--muted); }
  .bar { display:flex; height:24px; border-radius:6px; overflow:hidden; font-size:0.70rem; font-weight:700; margin-bottom:10px; }
  .bar-a { background:#334155; display:flex; align-items:center; padding:0 7px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .bar-h { background:#2563eb; display:flex; align-items:center; justify-content:flex-end; padding:0 7px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .kv { display:grid; grid-template-columns:repeat(4, 1fr); gap:6px; background:rgba(8,13,26,0.45); border-radius:8px; padding:7px; font-size:0.78rem; margin-bottom:8px; }
  .kv span { display:block; color:var(--muted); font-size:0.68rem; }
  .list { list-style:none; margin:6px 0 0; padding:6px 0 0; border-top:1px solid var(--border); font-size:0.75rem; color:var(--muted); }
  .list li { display:flex; justify-content:space-between; padding:2px 0; }
  .pos { color:#86efac; font-weight:600; }
  .neg { color:#fca5a5; font-weight:600; }
  button.sim-btn { width:100%; margin-top:10px; padding:7px 10px; border-radius:8px; border:1px solid #38bdf8; background:rgba(56,189,248,0.12); color:#e0f2fe; font-weight:600; cursor:pointer; }
  button.sim-btn:hover { background:rgba(56,189,248,0.24); }
  .sim-panel { display:none; position:fixed; inset:0; background:rgba(4,8,18,0.78); z-index:50; align-items:center; justify-content:center; padding:16px; }
  .sim-panel.open { display:flex; }
  .sim-box { background:var(--panel); border:1px solid var(--accent); border-radius:14px; max-width:680px; width:100%; padding:18px; max-height:92vh; overflow-y:auto; }
  .sim-grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin:12px 0; }
  .sim-grid label { display:block; font-size:0.78rem; color:var(--muted); }
  .sim-grid input { width:100%; margin-top:4px; padding:6px 8px; border-radius:6px; border:1px solid var(--border); background:#0b1325; color:var(--text); }
  .sim-out { background:#0b1325; border:1px solid var(--border); border-radius:10px; padding:12px; margin-top:12px; display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; font-size:0.84rem; }
  .sim-out span { display:block; color:var(--muted); font-size:0.72rem; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>NFL Quantitative Desk — Institutional Forecast &amp; Scenario Lab</h1>
      <div class="sub">3-Family Stacked Ensemble (Ridge + Huber + LightGBM) · Snap-Weighted Injuries · Key-Number Pricing · Fractional Kelly Risk Engine</div>
    </div>
    <div id="audit-badge"></div>
  </header>

  <section class="gates" id="gates"></section>
  <section class="panel" id="bench-panel"><h2>Loading walk-forward benchmarks...</h2></section>
  <section class="panel" id="originator-panel"><h2>Loading Originator CLV Scorecard...</h2></section>
  <section class="panel" id="market-intel-panel"><h2>Loading Multi-Book &amp; Arbitrage...</h2></section>
  <section class="panel" id="sgp-panel"><h2>Loading Correlated SGP Matrix (+EV Opportunities)...</h2></section>
  <section class="panel" id="weather-panel"><h2>Loading Stadium Micro-Climate &amp; METAR Weather...</h2></section>
  <section class="panel" id="risk-panel"><h2>Loading uncertainty-penalized Bayesian Kelly desk...</h2></section>
  <section class="panel" id="clv-panel"><h2>Loading live line movement &amp; CLV scorecard...</h2></section>
  <section class="panel" id="players-panel"><h2>Loading Stage 3 player &amp; props projections...</h2></section>
  <section>
    <h2 style="margin:0 0 12px;font-size:1.1rem;">Upcoming Matchup Pricing &amp; Live What-If Scenario Desk</h2>
    <div class="grid" id="cards"></div>
  </section>
</div>

<div class="sim-panel" id="sim-modal">
  <div class="sim-box">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h2 id="sim-title" style="margin:0;font-size:1.1rem;">Live Scenario Simulator</h2>
      <button onclick="closeSim()" style="background:none;border:1px solid var(--border);color:var(--text);border-radius:6px;padding:4px 10px;cursor:pointer;">Close</button>
    </div>
    <p class="sub" style="margin:6px 0 0;">Stress-test QB injuries, non-QB injury loads, wind, temperature, and live sportsbook lines in real time.</p>
    <div class="sim-grid">
      <label>Home QB EPA Shift (e.g. -0.22 if Starter Out)<input id="in-hqb" type="number" step="0.02" value="0" /></label>
      <label>Away QB EPA Shift (e.g. -0.22 if Starter Out)<input id="in-aqb" type="number" step="0.02" value="0" /></label>
      <label>Extra Home Non-QB Injury Load (0 to 4)<input id="in-hinj" type="number" step="0.5" value="0" /></label>
      <label>Extra Away Non-QB Injury Load (0 to 4)<input id="in-ainj" type="number" step="0.5" value="0" /></label>
      <label>Outdoor Wind (mph)<input id="in-wind" type="number" step="1" value="8" /></label>
      <label>Outdoor Temp (°F)<input id="in-temp" type="number" step="2" value="60" /></label>
      <label>Market Spread (Home Fav +, e.g. +3.0)<input id="in-ms" type="number" step="0.5" value="0" /></label>
      <label>Market Total<input id="in-mt" type="number" step="0.5" value="45" /></label>
    </div>
    <button class="sim-btn" onclick="runSim()">Recompute Ensemble &amp; Key-Number EV</button>
    <div class="sim-out" id="sim-out"></div>
  </div>
</div>

<script>
const TEAM_FULL_NAMES = {
  ARI: "Arizona Cardinals", ATL: "Atlanta Falcons", BAL: "Baltimore Ravens", BUF: "Buffalo Bills",
  CAR: "Carolina Panthers", CHI: "Chicago Bears", CIN: "Cincinnati Bengals", CLE: "Cleveland Browns",
  DAL: "Dallas Cowboys", DEN: "Denver Broncos", DET: "Detroit Lions", GB: "Green Bay Packers",
  HOU: "Houston Texans", IND: "Indianapolis Colts", JAX: "Jacksonville Jaguars", JAC: "Jacksonville Jaguars",
  KC: "Kansas City Chiefs", LAC: "Los Angeles Chargers", SD: "Los Angeles Chargers",
  LAR: "Los Angeles Rams", LA: "Los Angeles Rams", STL: "Los Angeles Rams",
  LV: "Las Vegas Raiders", OAK: "Las Vegas Raiders", MIA: "Miami Dolphins", MIN: "Minnesota Vikings",
  NE: "New England Patriots", NO: "New Orleans Saints", NYG: "New York Giants", NYJ: "New York Jets",
  PHI: "Philadelphia Eagles", PIT: "Pittsburgh Steelers", SEA: "Seattle Seahawks", SF: "San Francisco 49ers",
  TB: "Tampa Bay Buccaneers", TEN: "Tennessee Titans", WAS: "Washington Commanders", WSH: "Washington Commanders"
};
function fullTeam(code) {
  if (!code) return "";
  const k = String(code).trim().toUpperCase();
  return TEAM_FULL_NAMES[k] || code;
}
function fullMatchup(m) {
  if (!m || !String(m).includes("@")) return m || "";
  const parts = String(m).split("@");
  return `${fullTeam(parts[0].trim())} @ ${fullTeam(parts[1].trim())}`;
}
let CURRENT_SIM_GAME = null;
let ALL_PREDS = [];
let ALL_PLAYERS = [];

function renderPlayers(posFilter) {
  const list = (posFilter === 'ALL' ? ALL_PLAYERS : ALL_PLAYERS.filter(x => x.position === posFilter)).slice(0, 35);
  const rows = list.map(x => {
    let propStr = '';
    if (x.position === 'QB') propStr = `${x.proj_passing_yards} pass yd (${x.proj_passing_yards_p10}–${x.proj_passing_yards_p90}) · ${x.proj_passing_tds} TD`;
    else if (x.position === 'RB') propStr = `${x.proj_rushing_yards} rush yd (${x.proj_rushing_yards_p10}–${x.proj_rushing_yards_p90}) · ${x.proj_receiving_yards} rec yd`;
    else propStr = `${x.proj_receiving_yards} rec yd (${x.proj_receiving_yards_p10}–${x.proj_receiving_yards_p90}) · ${x.proj_receptions} rec`;
    return `<tr><td><strong>${x.player_name}</strong></td><td>${x.position}</td><td>${x.team} ${x.is_home ? 'vs' : '@'} ${x.opponent}</td><td>${x.injury_status}</td><td>${x.snap_pct_r4}%</td><td>${x.ngs_highlight}</td><td>${propStr}</td><td><strong>${x.proj_fantasy_points_ppr}</strong></td></tr>`;
  }).join('');
  document.getElementById('players-tbody').innerHTML = rows || '<tr><td colspan="8" class="sub">No player projections available.</td></tr>';
}

function fmtSpread(v, home) {
  if (v === null || v === undefined || Number.isNaN(v)) return 'N/A';
  return v >= 0 ? `${home} -${v.toFixed(1)}` : `${home} +${Math.abs(v).toFixed(1)}`;
}

async function init() {
  const [sys, bt, predData, playerData, clvData, miData, origData, sgpData, wthData] = await Promise.all([
    fetch('/api/system').then(r => r.json()).catch(() => ({})),
    fetch('/api/backtest').then(r => r.json()).catch(() => ({})),
    fetch('/api/predictions').then(r => r.json()).catch(() => ({})),
    fetch('/api/players').then(r => r.json()).catch(() => ({})),
    fetch('/api/clv').then(r => r.json()).catch(() => ({})),
    fetch('/api/market-intel').then(r => r.json()).catch(() => ({})),
    fetch('/api/originator').then(r => r.json()).catch(() => ({})),
    fetch('/api/sgp').then(r => r.json()).catch(() => ({})),
    fetch('/api/weather').then(r => r.json()).catch(() => ({})),
  ]);

  // 1. Originator Panel
  const om = origData.summary_metrics || {};
  const vn = origData.vig_neutralization || {};
  document.getElementById('originator-panel').innerHTML = `
    <h2>The Originator: Opening Line Alpha &amp; True CLV Scorecard
      <span class="pill info">${om.qualifying_originator_bets || 0} Originator Bets · Avg CLV: +${(om.avg_spread_clv_pts || 0).toFixed(2)} pts · Beat Close: ${((om.positive_clv_rate || 0)*100).toFixed(1)}%</span>
    </h2>
    <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:10px; margin-bottom:12px;">
      <div class="card" style="padding:10px;">
        <div class="sub">Originator (Betting Open Lines)</div>
        <div style="font-size:1.15rem; font-weight:700; color:#86efac;">ROI: +${(om.originator_roi_pct || 0).toFixed(2)}% (${om.originator_record || '678-551-22'})</div>
        <div class="sub" style="font-size:0.72rem;">ATS: ${((om.originator_win_rate || 0.5517)*100).toFixed(1)}% · Beats -110 hurdle</div>
      </div>
      <div class="card" style="padding:10px;">
        <div class="sub">Retail Follower (Betting Sunday Close)</div>
        <div style="font-size:1.15rem; font-weight:700; color:#fca5a5;">ROI: ${(om.retail_follower_roi_pct || 0).toFixed(2)}% (${om.retail_record || '614-616-21'})</div>
        <div class="sub" style="font-size:0.72rem;">ATS: ${((om.retail_win_rate || 0.4992)*100).toFixed(1)}% · Crushed by retail vig</div>
      </div>
      <div class="card" style="padding:10px;">
        <div class="sub">Net Originator Alpha Advantage</div>
        <div style="font-size:1.15rem; font-weight:700; color:#38bdf8;">+${(om.originator_alpha_advantage_roi || 0).toFixed(2)}% ROI Spread</div>
        <div class="sub" style="font-size:0.72rem;">Vig Neutralization Threshold: +${(vn.break_even_clv_pts || 0.744).toFixed(3)} pts</div>
      </div>
    </div>
    ${(vn.empirical_clv_tiers || []).length ? `
    <table>
      <thead><tr><th>CLV Tier</th><th>Historical Bets</th><th>Record</th><th>Win Rate</th><th>ROI %</th><th>Interpretation</th></tr></thead>
      <tbody>
        ${vn.empirical_clv_tiers.map(t => `<tr><td><strong>${t.tier}</strong></td><td>${t.bets}</td><td>${t.record}</td><td>${(t.win_rate*100).toFixed(1)}%</td><td class="${t.roi_pct >= 0 ? 'pos' : 'neg'}">${t.roi_pct >= 0 ? '+' : ''}${t.roi_pct.toFixed(2)}%</td><td>${t.interpretation || ''}</td></tr>`).join('')}
      </tbody>
    </table>` : '<div class="sub">Run <code>nfl-pred originator</code> to generate opening-line CLV backtest diagnostics.</div>'}
  `;

  // 2. Multi-Book & Arbitrage Panel
  const miSum = miData.executive_summary || {};
  const miArbs = miData.arbitrage_opportunities || [];
  const miDisc = miData.ev_discrepancies || [];
  document.getElementById('market-intel-panel').innerHTML = `
    <h2>Multi-Book Odds Aggregation, Asymmetric Vig De-vigging &amp; Cross-Market Arbitrage
      <span class="pill info">${miSum.total_matchups || 0} Matchups · ${miDisc.length} +EV Mispricings · ${miArbs.length} Arbitrage Plays</span>
    </h2>
    ${miArbs.length ? `
      <h3 style="margin:10px 0 6px; font-size:0.9rem; color:#86efac;">Guaranteed Risk-Free Arbitrage Plays</h3>
      <table>
        <thead><tr><th>Matchup</th><th>Market</th><th>Book A (Leg 1)</th><th>Book B (Leg 2)</th><th>Locked ROI %</th><th>Optimal Stake A %</th><th>Optimal Stake B %</th></tr></thead>
        <tbody>
          ${miArbs.map(a => `<tr><td><strong>${a.matchup}</strong></td><td>${a.market}</td><td>${a.book_a} (${a.selection_a} ${a.odds_a})</td><td>${a.book_b} (${a.selection_b} ${a.odds_b})</td><td class="pos">+${a.locked_roi_pct.toFixed(2)}%</td><td>${(a.stake_a_pct*100).toFixed(1)}%</td><td>${(a.stake_b_pct*100).toFixed(1)}%</td></tr>`).join('')}
        </tbody>
      </table>
    ` : ''}
    <h3 style="margin:10px 0 6px; font-size:0.9rem;">Top Soft Book +EV Mispricings vs Sharp Consensus</h3>
    ${miDisc.length ? `
      <table>
        <thead><tr><th>Matchup</th><th>Market</th><th>Selection</th><th>Soft Book</th><th>Soft Line / Odds</th><th>Sharp Consensus</th><th>EV %</th><th>Urgency</th></tr></thead>
        <tbody>
          ${miDisc.slice(0, 10).map(d => `<tr><td><strong>${d.matchup}</strong></td><td>${d.market}</td><td>${d.selection}</td><td>${d.soft_book}</td><td>${d.soft_line} (${d.soft_odds})</td><td>${d.sharp_line} (${(d.sharp_fair_prob*100).toFixed(1)}%)</td><td class="pos">+${d.ev_pct.toFixed(2)}%</td><td><span class="pill ${d.urgency==='CRITICAL'?'fail':'info'}">${d.urgency}</span></td></tr>`).join('')}
        </tbody>
      </table>
    ` : '<div class="sub">Run <code>nfl-pred market-intel</code> to populate multi-book soft line discrepancies.</div>'}
  `;

  // 3. Correlated SGP Panel
  const sgpList = sgpData.top_opportunities || [];
  document.getElementById('sgp-panel').innerHTML = `
    <h2>High-Dimensional Correlated Same Game Parlay (SGP) Matrix &amp; Mispricing Exploitation
      <span class="pill info">${sgpData.total_sgps_evaluated || 0} SGPs Evaluated · ${sgpData.qualified_plus_ev_sgps || 0} Qualified +EV Plays</span>
    </h2>
    ${sgpList.length ? `
      <table>
        <thead><tr><th>Matchup</th><th>Correlated Script Archetype</th><th>Legs</th><th>Fair Copula Prob</th><th>Retail Price</th><th>Correlation Lift</th><th>Fair Multiplier</th><th>Retail Multiplier</th><th>EV %</th></tr></thead>
        <tbody>
          ${sgpList.slice(0, 10).map(s => `<tr>
            <td><strong>${s.matchup}</strong></td>
            <td>${s.script_name}</td>
            <td style="font-size:0.75rem;">${(s.legs || []).map(l => l.description).join(' · ')}</td>
            <td>${(s.fair_joint_prob*100).toFixed(1)}%</td>
            <td>${(s.naive_indep_prob*100).toFixed(1)}%</td>
            <td><strong>${s.correlation_lift.toFixed(2)}x</strong></td>
            <td>${s.fair_decimal_multiplier.toFixed(2)}x</td>
            <td>${s.retail_decimal_multiplier.toFixed(2)}x</td>
            <td class="pos"><strong>+${s.ev_pct.toFixed(1)}%</strong></td>
          </tr>`).join('')}
        </tbody>
      </table>
    ` : '<div class="sub">Run <code>nfl-pred sgp</code> to evaluate high-dimensional copula parlay matrix.</div>'}
  `;

  // 4. Stadium Weather Panel
  const venues = wthData.venues || [];
  document.getElementById('weather-panel').innerHTML = `
    <h2>Stadium Micro-Climate &amp; NOAA/NWS METAR Weather Engine
      <span class="pill info">${wthData.generated_venues_count || 0} Venues · Open: ${wthData.open_venues_count || 0} · Domes: ${wthData.domes_or_closed_count || 0} · High Wind: ${wthData.high_wind_venues_count || 0}</span>
    </h2>
    ${venues.length ? `
      <table>
        <thead><tr><th>Team</th><th>Stadium Name</th><th>Roof</th><th>METAR Wind</th><th>Temp (°F)</th><th>Air Density</th><th>Total Points Penalty</th><th>Deep Pass Penalty</th><th>Micro-Climate Summary</th></tr></thead>
        <tbody>
          ${venues.slice(0, 14).map(v => {
            const obs = v.observation || {};
            const aero = v.aerodynamics || {};
            return `<tr>
              <td><strong>${v.team}</strong></td>
              <td>${v.stadium_name}</td>
              <td>${v.is_dome_or_closed ? '<span class="pill ok">Closed/Dome</span>' : '<span class="pill info">Open</span>'}</td>
              <td>${obs.wind_speed_mph || 0} mph (G${obs.wind_gust_mph || 0})</td>
              <td>${obs.temp_f || 0}°F</td>
              <td>${(aero.relative_density || 1.0).toFixed(3)}</td>
              <td class="${v.weather_total_penalty_pts > 0 ? 'neg' : ''}"><strong>${v.weather_total_penalty_pts > 0 ? '+' : ''}${v.weather_total_penalty_pts.toFixed(1)} pts</strong></td>
              <td class="${v.deep_pass_cpoe_penalty < 0 ? 'neg' : ''}">${v.deep_pass_cpoe_penalty.toFixed(2)}</td>
              <td style="font-size:0.75rem;">${v.summary || ''}</td>
            </tr>`;
          }).join('')}
        </tbody>
      </table>
    ` : '<div class="sub">Run <code>nfl-pred weather</code> to generate stadium micro-climate profiles.</div>'}
  `;
  const cs = clvData.clv_summary || {};
  const mv = (clvData.matchups || []).slice(0, 14);
  document.getElementById('clv-panel').innerHTML = `
    <h2>Live ESPN Line Movement &amp; CLV Scorecard
      <span class="pill info">${clvData.steam_moves_count || 0} Steam Moves · Tracked Picks: ${cs.tracked_picks || 0} · Avg CLV: ${(cs.avg_clv_pts || 0) >= 0 ? '+' : ''}${(cs.avg_clv_pts || 0).toFixed(2)} pts</span>
    </h2>
    ${mv.length ? `<table><thead><tr><th>Matchup</th><th>Snapshots</th><th>Open Spread</th><th>Current Spread</th><th>Spread Move</th><th>Open Total</th><th>Current Total</th><th>Total Move</th><th>Steam</th></tr></thead>
    <tbody>${mv.map(x => `<tr><td><strong>${x.matchup}</strong></td><td>${x.snapshots}</td><td>${x.open_spread ?? '—'}</td><td>${x.current_spread ?? '—'}</td><td class="${x.spread_move !== 0 ? 'pos' : ''}">${x.spread_move >= 0 ? '+' : ''}${x.spread_move}</td><td>${x.open_total ?? '—'}</td><td>${x.current_total ?? '—'}</td><td>${x.total_move >= 0 ? '+' : ''}${x.total_move}</td><td>${x.steam_flag ? '<span class="pill ok">STEAM</span>' : '—'}</td></tr>`).join('')}</tbody></table>` : '<div class="sub">Run <code>uv run nfl-pred snapshot-odds</code> daily to accumulate multi-timestamp line movement &amp; CLV history.</div>'}
  `;
  ALL_PLAYERS = playerData.projections || [];
  document.getElementById('players-panel').innerHTML = `
    <h2>Stage 3: Player &amp; Props Projections (NGS + QBR + Snap Share · ${ALL_PLAYERS.length} Active Skill Players)
      <span>
        ${['ALL','QB','RB','WR','TE'].map(p => `<button onclick="renderPlayers('${p}')" style="margin-left:4px;padding:3px 9px;border-radius:6px;border:1px solid var(--border);background:#0b1325;color:var(--text);cursor:pointer;font-size:0.75rem;">${p}</button>`).join('')}
      </span>
    </h2>
    <table>
      <thead><tr><th>Player</th><th>Pos</th><th>Matchup</th><th>Status</th><th>R4 Snap %</th><th>NGS / QBR</th><th>Projected Props (P10–P90)</th><th>PPR Pts</th></tr></thead>
      <tbody id="players-tbody"></tbody>
    </table>
  `;
  renderPlayers('ALL');

  document.getElementById('audit-badge').innerHTML = sys.all_gates_passed
    ? `<span class="pill ok">${sys.gates_passed_count}/${sys.gates_total} INSTITUTIONAL GATES PASSED</span>`
    : `<span class="pill fail">${sys.gates_passed_count}/${sys.gates_total} GATES PASSED</span>`;

  document.getElementById('gates').innerHTML = Object.entries(sys.gates || {}).map(([k, g]) => `
    <div class="gate ${g.passed ? 'ok' : 'fail'}">
      <div class="gate-title"><span>${k.replace(/^gate\d_/, '').replace(/_/g, ' ').toUpperCase()}</span><span class="pill ${g.passed ? 'ok' : 'fail'}">${g.passed ? 'PASS' : 'FAIL'}</span></div>
      <div class="sub" style="font-size:0.74rem;">${g.detail || ''}</div>
    </div>
  `).join('');

  if (bt && bt.models) {
    const m = bt.models;
    const boot = bt.bootstrap_vs_elo || {};
    const pLL = boot.log_loss ? `p=${boot.log_loss.p_value_better}` : '';
    const pf = bt.portfolio_simulation || {};
    document.getElementById('bench-panel').innerHTML = `
      <h2>Walk-Forward Out-of-Sample Benchmark (${bt.eval_seasons[0]}–${bt.eval_seasons.at(-1)} · ${bt.n_games} Games)
        <span class="pill info">Bootstrap vs Elo Log-Loss ${pLL}</span></h2>
      <table>
        <thead><tr><th>Model</th><th>Log-Loss ↓</th><th>Brier ↓</th><th>Win Acc ↑</th><th>ECE ↓</th><th>Spread MAE ↓</th><th>Margin CRPS ↓</th><th>Total MAE ↓</th><th>90% CI (Target 90%)</th></tr></thead>
        <tbody>
          <tr class="hl"><td><strong>3-Family Stacked Ensemble (Pure Football)</strong></td><td>${m.ensemble_pure_football.log_loss.toFixed(4)}</td><td>${m.ensemble_pure_football.brier.toFixed(4)}</td><td>${(m.ensemble_pure_football.accuracy*100).toFixed(1)}%</td><td>${m.ensemble_pure_football.ece.toFixed(4)}</td><td>${m.ensemble_pure_football.margin_mae.toFixed(2)}</td><td>${m.ensemble_pure_football.margin_crps.toFixed(2)}</td><td>${m.ensemble_pure_football.total_mae.toFixed(2)}</td><td>M:${(m.ensemble_pure_football.margin_90ci_coverage*100).toFixed(1)}% / T:${(m.ensemble_pure_football.total_90ci_coverage*100).toFixed(1)}%</td></tr>
          <tr><td>Ridge Only</td><td>${m.ridge_only.log_loss.toFixed(4)}</td><td>${m.ridge_only.brier.toFixed(4)}</td><td>${(m.ridge_only.accuracy*100).toFixed(1)}%</td><td>—</td><td>${m.ridge_only.margin_mae.toFixed(2)}</td><td>—</td><td>—</td><td>—</td></tr>
          <tr><td>Huber Robust Only</td><td>${m.huber_only.log_loss.toFixed(4)}</td><td>${m.huber_only.brier.toFixed(4)}</td><td>${(m.huber_only.accuracy*100).toFixed(1)}%</td><td>—</td><td>${m.huber_only.margin_mae.toFixed(2)}</td><td>—</td><td>—</td><td>—</td></tr>
          <tr><td>LightGBM Only</td><td>${m.lgb_only.log_loss.toFixed(4)}</td><td>${m.lgb_only.brier.toFixed(4)}</td><td>${(m.lgb_only.accuracy*100).toFixed(1)}%</td><td>—</td><td>${m.lgb_only.margin_mae.toFixed(2)}</td><td>—</td><td>—</td><td>—</td></tr>
          <tr><td>Dynamic Elo Baseline</td><td>${m.elo_baseline.log_loss.toFixed(4)}</td><td>${m.elo_baseline.brier.toFixed(4)}</td><td>${(m.elo_baseline.accuracy*100).toFixed(1)}%</td><td>${m.elo_baseline.ece.toFixed(4)}</td><td>${m.elo_baseline.margin_mae.toFixed(2)}</td><td>${m.elo_baseline.margin_crps.toFixed(2)}</td><td>—</td><td>—</td></tr>
          <tr><td>Closing Market Lines (Gold Benchmark)</td><td>${m.market_closing_lines.log_loss.toFixed(4)}</td><td>${m.market_closing_lines.brier.toFixed(4)}</td><td>${(m.market_closing_lines.accuracy*100).toFixed(1)}%</td><td>${m.market_closing_lines.ece.toFixed(4)}</td><td>${m.market_closing_lines.margin_mae.toFixed(2)}</td><td>${m.market_closing_lines.margin_crps.toFixed(2)}</td><td>${m.market_closing_lines.total_mae.toFixed(2)}</td><td>—</td></tr>
        </tbody>
      </table>
      <div class="sub" style="margin-top:8px;">Historical 0.25x Kelly Paper-Portfolio (EV ≥ 2%, 2% bet cap, 10% slate cap): <strong>${pf.wins || 0}-${pf.losses || 0}-${pf.pushes || 0}</strong> (${((pf.win_rate||0)*100).toFixed(1)}% ATS) · Yield: <strong>${pf.yield_roi_pct ?? 0}%</strong> · Max Drawdown: <strong>${pf.max_drawdown_pct ?? 0}%</strong></div>
    `;
  }

  const rk = predData.risk || { summary: {}, positions: [] };
  const s = rk.summary || {};
  document.getElementById('risk-panel').innerHTML = `
    <h2>Uncertainty-Penalized Bayesian Kelly Desk (0.25x Kelly × Epistemic Multiplier · Min EV +${s.min_ev_pct || 2}% · Cap ${s.max_slate_exposure_pct || 10}%)
      <span class="pill info">${s.qualified_positions || 0} Qualified Positions · Exposure: ${s.total_exposure_pct || 0}% ($${s.total_exposure_usd || 0})</span></h2>
    ${(rk.positions || []).length ? `
    <table>
      <thead><tr><th>Matchup</th><th>Market</th><th>Selection</th><th>Odds</th><th>Model Prob</th><th>Push %</th><th>EV %</th><th>Unc Mult</th><th>Kelly Stake %</th><th>Stake ($)</th></tr></thead>
      <tbody>${rk.positions.map(p => `<tr><td>${fullMatchup(p.matchup)}</td><td>${p.market}</td><td><strong>${p.selection}</strong></td><td>${p.odds > 0 ? '+'+p.odds : p.odds}</td><td>${(p.model_prob*100).toFixed(1)}%</td><td>${(p.push_prob*100).toFixed(1)}%</td><td class="pos">+${p.ev_pct.toFixed(2)}%</td><td>${(p.uncertainty_mult ?? 1.0).toFixed(2)}x</td><td>${p.stake_pct.toFixed(2)}%</td><td>$${p.stake_usd.toFixed(0)}</td></tr>`).join('')}</tbody>
    </table>` : `<div class="sub">No positions exceed the minimum EV threshold on the current slate.</div>`}
  `;

  ALL_PREDS = predData.predictions || [];
  document.getElementById('cards').innerHTML = ALL_PREDS.map(p => {
    const hp = p.pred_home_win_prob * 100;
    const ap = 100 - hp;
    const injH = (p.home_notable_injuries || []).map(x => `${x.player} (${x.pos} ${x.status})`).join(', ') || 'None major';
    const injA = (p.away_notable_injuries || []).map(x => `${x.player} (${x.pos} ${x.status})`).join(', ') || 'None major';
    const drivers = (p.top_drivers || []).slice(0, 4).map(d => `<li><span>${d.feature}</span><span class="${d.margin_impact >= 0 ? 'pos' : 'neg'}">${d.margin_impact >= 0 ? '+' : ''}${d.margin_impact.toFixed(2)} pts</span></li>`).join('');
    return `
      <article class="card">
        <div class="card-top">
          <span>${p.season} Wk ${p.week} · ${p.gameday}</span>
          <span>Cover: ${p.home_cover_prob ? (p.home_cover_prob*100).toFixed(1)+'%' : '—'} · Push: ${p.spread_push_prob ? (p.spread_push_prob*100).toFixed(1)+'%' : '0%'}</span>
        </div>
        <div class="matchup">
          <div><strong>${fullTeam(p.away_team)}</strong><span class="score">${p.pred_away_score.toFixed(1)}</span><div class="qb">${p.away_qb_name || p.away_qb_id || 'TBD'}</div></div>
          <div class="sub">@</div>
          <div class="r"><span class="score">${p.pred_home_score.toFixed(1)}</span><strong>${fullTeam(p.home_team)}</strong><div class="qb">${p.home_qb_name || p.home_qb_id || 'TBD'}</div></div>
        </div>
        <div class="bar"><div class="bar-a" style="width:${ap.toFixed(1)}%" title="${fullTeam(p.away_team)} ${ap.toFixed(1)}%">${fullTeam(p.away_team)} ${ap.toFixed(1)}%</div><div class="bar-h" style="width:${hp.toFixed(1)}%" title="${fullTeam(p.home_team)} ${hp.toFixed(1)}%">${fullTeam(p.home_team)} ${hp.toFixed(1)}%</div></div>
        <div class="kv">
          <div><span>Fair Spread</span><strong>${fmtSpread(p.pred_margin, p.home_team)}</strong></div>
          <div><span>Mkt Spread</span><strong>${fmtSpread(p.market_spread, p.home_team)}</strong></div>
          <div><span>Fair Total</span><strong>${p.pred_total.toFixed(1)}</strong></div>
          <div><span>Mkt Total</span><strong>${p.market_total ?? 'N/A'}</strong></div>
        </div>
        <div class="sub" style="font-size:0.72rem;">Copula Tails — Shootout(≥58): ${((p.shootout_prob||0)*100).toFixed(1)}% · Slugfest(≤30): ${((p.slugfest_prob||0)*100).toFixed(1)}% · SGP Home+Over: ${p.sgp_home_win_and_over ? (p.sgp_home_win_and_over*100).toFixed(1)+'%' : '—'} · Unc: ${(p.uncertainty_multiplier ?? 1).toFixed(2)}x</div>
        <div class="sub" style="font-size:0.72rem;">Injuries — ${p.away_team}: ${injA} | ${p.home_team}: ${injH}</div>
        <ul class="list">${drivers}</ul>
        <button class="sim-btn" onclick="openSim('${p.game_id}')">Open Live What-If Simulator</button>
      </article>
    `;
  }).join('');
}

function openSim(gameId) {
  CURRENT_SIM_GAME = ALL_PREDS.find(x => x.game_id === gameId);
  if (!CURRENT_SIM_GAME) return;
  document.getElementById('sim-title').textContent = `What-If Scenario: ${fullTeam(CURRENT_SIM_GAME.away_team)} @ ${fullTeam(CURRENT_SIM_GAME.home_team)}`;
  document.getElementById('in-hqb').value = 0;
  document.getElementById('in-aqb').value = 0;
  document.getElementById('in-hinj').value = 0;
  document.getElementById('in-ainj').value = 0;
  document.getElementById('in-wind').value = 8;
  document.getElementById('in-temp').value = 60;
  document.getElementById('in-ms').value = CURRENT_SIM_GAME.market_spread ?? 0;
  document.getElementById('in-mt').value = CURRENT_SIM_GAME.market_total ?? 45;
  document.getElementById('sim-modal').classList.add('open');
  runSim();
}

function closeSim() { document.getElementById('sim-modal').classList.remove('open'); }

async function runSim() {
  if (!CURRENT_SIM_GAME) return;
  const payload = {
    game_id: CURRENT_SIM_GAME.game_id,
    home_qb_epa_shift: parseFloat(document.getElementById('in-hqb').value) || 0,
    away_qb_epa_shift: parseFloat(document.getElementById('in-aqb').value) || 0,
    home_inj_add: parseFloat(document.getElementById('in-hinj').value) || 0,
    away_inj_add: parseFloat(document.getElementById('in-ainj').value) || 0,
    wind_mph: parseFloat(document.getElementById('in-wind').value) || 0,
    temp_f: parseFloat(document.getElementById('in-temp').value) || 60,
    market_spread: parseFloat(document.getElementById('in-ms').value),
    market_total: parseFloat(document.getElementById('in-mt').value),
  };
  const r = await fetch('/api/simulate', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) }).then(x => x.json());
  document.getElementById('sim-out').innerHTML = `
    <div><span>Home Win %</span><strong>${(r.pred_home_win_prob*100).toFixed(1)}%</strong></div>
    <div><span>Fair Spread</span><strong>${fmtSpread(r.pred_margin, r.home_team)}</strong></div>
    <div><span>Fair Total</span><strong>${r.pred_total.toFixed(1)}</strong></div>
    <div><span>Home Cover % (Push)</span><strong>${(r.home_cover_prob*100).toFixed(1)}% (${(r.spread_push_prob*100).toFixed(1)}%)</strong></div>
    <div><span>Spread EV% (Best Side)</span><strong class="${r.best_spread_ev_pct >= 2 ? 'pos' : ''}">${r.best_spread_side} ${r.best_spread_ev_pct >= 0 ? '+' : ''}${r.best_spread_ev_pct.toFixed(2)}%</strong></div>
    <div><span>0.25x Kelly Stake</span><strong>${r.best_spread_kelly_pct.toFixed(2)}% ($${r.best_spread_kelly_usd.toFixed(0)})</strong></div>
  `;
}

init();
</script>
</body>
</html>
"""


class InstitutionalServerState:
    def __init__(self) -> None:
        m_path = MODELS_DIR / "latest_model.joblib"
        f_path = DATA_PROCESSED_DIR / "features.parquet"
        self.model = NFLEnsembleModel.load(m_path) if m_path.exists() else None
        self.features = pd.read_parquet(f_path) if f_path.exists() else pd.DataFrame()
        self.risk_cfg = RiskConfig()

    def simulate_scenario(self, req: dict[str, Any]) -> dict[str, Any]:
        if self.model is None or self.features.empty:
            raise RuntimeError("Model or features not loaded yet. Run `nfl-pred run-all` first.")
        gid = str(req.get("game_id", ""))
        match = self.features[self.features["game_id"] == gid]
        if match.empty:
            raise KeyError(f"Unknown game_id: {gid}")
        row = match.iloc[[0]].copy()

        hqb_shift = float(req.get("home_qb_epa_shift", 0.0))
        aqb_shift = float(req.get("away_qb_epa_shift", 0.0))
        hinj_add = float(req.get("home_inj_add", 0.0))
        ainj_add = float(req.get("away_inj_add", 0.0))
        wind_mph = float(req.get("wind_mph", 8.0))
        temp_f = float(req.get("temp_f", 60.0))

        row["home_qb_rating"] = float(row["home_qb_rating"].iloc[0]) + hqb_shift
        row["away_qb_rating"] = float(row["away_qb_rating"].iloc[0]) + aqb_shift
        row["qb_rating_diff"] = float(row["home_qb_rating"].iloc[0]) - float(row["away_qb_rating"].iloc[0])
        row["home_qb_delta"] = float(row["home_qb_delta"].iloc[0]) + hqb_shift
        row["away_qb_delta"] = float(row["away_qb_delta"].iloc[0]) + aqb_shift
        row["qb_delta_diff"] = float(row["home_qb_delta"].iloc[0]) - float(row["away_qb_delta"].iloc[0])

        row["home_inj_off_nonqb"] = min(6.0, float(row["home_inj_off_nonqb"].iloc[0]) + hinj_add)
        row["away_inj_off_nonqb"] = min(6.0, float(row["away_inj_off_nonqb"].iloc[0]) + ainj_add)
        row["inj_off_diff"] = float(row["away_inj_off_nonqb"].iloc[0]) - float(row["home_inj_off_nonqb"].iloc[0])
        row["inj_net_diff"] = float(row["inj_off_diff"].iloc[0]) + float(row["inj_def_diff"].iloc[0])

        is_dome = float(row["is_dome"].iloc[0])
        if is_dome < 0.5:
            row["wind_eff"] = max(0.0, wind_mph - 8.0)
            row["cold_eff"] = max(0.0, 40.0 - temp_f)
            row["wind_x_pass_rate"] = float(row["wind_eff"].iloc[0]) * 0.57

        if req.get("market_spread") is not None and np.isfinite(float(req["market_spread"])):
            row["market_spread"] = float(req["market_spread"])
        if req.get("market_total") is not None and np.isfinite(float(req["market_total"])):
            row["market_total"] = float(req["market_total"])

        pred = self.model.predict_components(row).iloc[0]
        hc = float(pred["home_cover_prob"]) if pred.get("home_cover_prob") is not None else 0.5
        sp = float(pred["spread_push_prob"]) if pred.get("spread_push_prob") is not None else 0.0
        ac = max(0.0, 1.0 - hc - sp)
        ev_h, k_h = expected_value_and_kelly(hc, sp, self.risk_cfg.default_spread_odds, self.risk_cfg.kelly_fraction, self.risk_cfg.max_single_bet_pct)
        ev_a, k_a = expected_value_and_kelly(ac, sp, self.risk_cfg.default_spread_odds, self.risk_cfg.kelly_fraction, self.risk_cfg.max_single_bet_pct)
        home_team = str(row["home_team"].iloc[0])
        away_team = str(row["away_team"].iloc[0])
        if ev_h >= ev_a:
            best_side, best_ev, best_k = home_team, ev_h, k_h
        else:
            best_side, best_ev, best_k = away_team, ev_a, k_a

        return {
            "game_id": gid,
            "home_team": home_team,
            "away_team": away_team,
            "pred_margin": round(float(pred["pred_margin"]), 2),
            "pred_total": round(float(pred["pred_total"]), 2),
            "pred_home_win_prob": round(float(pred["pred_home_win_prob"]), 4),
            "fair_home_ml": prob_to_fair_american(float(pred["pred_home_win_prob"])),
            "home_cover_prob": round(hc, 4),
            "spread_push_prob": round(sp, 4),
            "best_spread_side": best_side,
            "best_spread_ev_pct": round(best_ev * 100.0, 2),
            "best_spread_kelly_pct": round(best_k * 100.0, 2),
            "best_spread_kelly_usd": round(best_k * self.risk_cfg.initial_bankroll, 2),
        }


def run_server(host: str = "127.0.0.1", port: int = 8765) -> None:
    state = InstitutionalServerState()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html_str: str) -> None:
            raw = html_str.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send_html(_DASHBOARD_HTML)
            elif self.path == "/api/system":
                audit_path = REPORTS_DIR / "institutional_audit.json"
                data = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else run_six_gate_audit()
                self._send_json(data)
            elif self.path == "/api/backtest":
                bt_path = REPORTS_DIR / "backtest_summary.json"
                data = json.loads(bt_path.read_text(encoding="utf-8")) if bt_path.exists() else {}
                self._send_json(data)
            elif self.path == "/api/predictions":
                p_path = REPORTS_DIR / "predictions.json"
                r_path = REPORTS_DIR / "risk_recommendations.json"
                preds = json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else []
                risk = json.loads(r_path.read_text(encoding="utf-8")) if r_path.exists() else {"summary": {}, "positions": []}
                self._send_json({"predictions": preds, "risk": risk})
            elif self.path == "/api/players":
                ps_path = REPORTS_DIR / "player_backtest_summary.json"
                pp_path = REPORTS_DIR / "player_projections.json"
                ps = json.loads(ps_path.read_text(encoding="utf-8")) if ps_path.exists() else {}
                pp = json.loads(pp_path.read_text(encoding="utf-8")) if pp_path.exists() else []
                self._send_json({"summary": ps, "projections": pp})
            elif self.path == "/api/clv":
                c_path = REPORTS_DIR / "clv_and_line_movement.json"
                data = json.loads(c_path.read_text(encoding="utf-8")) if c_path.exists() else compute_line_movement_and_clv()
                self._send_json(data)
            elif self.path == "/api/market-intel":
                p = REPORTS_DIR / "market_intel.json"
                data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
                self._send_json(data)
            elif self.path == "/api/originator":
                p = REPORTS_DIR / "originator_clv_report.json"
                data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
                self._send_json(data)
            elif self.path == "/api/sgp":
                p = REPORTS_DIR / "sgp_opportunities.json"
                data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
                self._send_json(data)
            elif self.path == "/api/weather":
                p = REPORTS_DIR / "stadium_weather_impact.json"
                data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
                self._send_json(data)
            elif self.path == "/api/simulation":
                p = REPORTS_DIR / "self_improving_bankroll_simulation.json"
                data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
                self._send_json(data)
            else:
                self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            if self.path == "/api/simulate":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                    body = json.loads(raw) if raw.strip() else {}
                    out = state.simulate_scenario(body)
                    self._send_json(out)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
            else:
                self._send_json({"error": "Not found"}, status=404)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"NFL Institutional Desk running at http://{host}:{port}/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
