# NFL Quantitative Desk — Institutional Prediction Platform (`nfl-pred`)

An end-to-end institutional-grade NFL quantitative forecasting, pricing, risk-sizing, and governance system built in Python.

## Institutional Architecture

1. **Leakage-Proof Data & Snap-Weighted Injury Engine** ([data_loader.py](src/nfl_pred/data_loader.py), [injuries.py](src/nfl_pred/injuries.py))
   - Syncs 2016–2026 nflverse schedules, play-by-play aggregates (including **garbage-time filtered leverage EPA** and **early-down neutral-script EPA**), weekly **injury reports**, and **player snap counts** with SHA-256 manifests.
   - Values non-QB offensive & defensive injuries strictly point-in-time using each player's rolling *prior* snap share × positional WAR weight × status absence probability (`Out=1.0`, `Doubtful=0.78`, `Questionable=0.28`).
2. **Point-in-Time Feature Engine** ([features.py](src/nfl_pred/features.py))
   - Opponent-adjusted recency-weighted Ridge ratings (overall, leverage, early-down, pass, rush, scoring).
   - Empirical Bayes starting QB rating + `qb_delta` (starting QB vs team's recent baseline QB) with CLI `--qb-override` support.
   - Rest/bye/short-week, dome vs outdoor wind/cold, stadium travel distance, timezone shift, and high-altitude flags.
3. **3-Family Stacked Ensemble + Discrete Key-Number Pricing** ([models.py](src/nfl_pred/models.py))
   - Combines **RidgeCV + Huber Robust Regressor + Regularized LightGBM** via time-series out-of-fold simplex stacking.
   - Models **exact NFL discrete key-number cover/push probabilities** (`3`, `7`, `6`, `10`, `14`) using empirical OOF integer margin residuals + deterministic 50,000-path correlated score simulations.
4. **Institutional Pricing, EV% & Fractional Kelly Risk Engine** ([risk.py](src/nfl_pred/risk.py))
   - Computes Expected Value (`EV%`) accounting for exact key-number pushes.
   - Applies **0.25× Fractional Kelly**, 2% single-bet cap, 10% slate-wide exposure cap (floored so rounding never breaches limits), and a same-game Moneyline/Spread correlation guard.
   - Evaluates out-of-sample skill with **CRPS**, **Paired Bootstrap 95% CIs & p-values vs Elo**, and historical portfolio drawdown/Sharpe.
5. **Immutable Runs, Hash-Chained Ledger & 6-Gate Institutional Audit** ([audit.py](src/nfl_pred/audit.py))
   - Freezes every forecast slate under `runs/<run_id>/` (refuses overwrites) and appends tamper-evident SHA-256 hash-chained records to `data/audit_ledger.jsonl`.
   - 6-gate audit verifies raw data digests, hash-chain integrity, Elo benchmark superiority, ECE & 90% CI calibration, run integrity, and an automated adversarial stress suite.
6. **Interactive Local Trading-Desk Web UI & What-If Simulator** ([server.py](src/nfl_pred/server.py))
   - Live browser dashboard at `http://127.0.0.1:8765` with real-time QB injury, non-QB injury, weather, and market-line stress testing.

## Commands

```powershell
# Full end-to-end sync, walk-forward backtest, 2026 forecast, immutable freeze & 6-gate audit
uv run nfl-pred run-all --force

# Run the 6-gate institutional integrity, calibration & adversarial stress audit
uv run nfl-pred audit

# Launch the interactive institutional trading-desk UI + live what-if simulator
uv run nfl-pred serve --port 8765

# Run automated zero-leakage, key-number, Kelly-cap & stress tests
uv run pytest -v

# Optional: sync live weekly injuries/depth charts/odds from SportsData.io (set SPORTSDATA_API_KEY in .env)
uv run nfl-pred sportsdata-sync --season 2026REG --week 11
```
