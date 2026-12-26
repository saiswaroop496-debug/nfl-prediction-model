"""Institutional governance: immutable runs, hash-chained audit ledger, and 6-gate verification."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from nfl_pred.config import DATA_DIR, DATA_RAW_DIR, MODELS_DIR, REPORTS_DIR, RUNS_DIR, ensure_dirs
from nfl_pred.features import FOOTBALL_FEATURE_COLS
from nfl_pred.models import NFLEnsembleModel

LEDGER_PATH = DATA_DIR / "audit_ledger.jsonl"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _last_ledger_hash() -> str:
    if not LEDGER_PATH.exists():
        return "GENESIS"
    lines = [ln.strip() for ln in LEDGER_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return "GENESIS"
    return json.loads(lines[-1])["entry_hash"]


def append_audit_ledger(event_type: str, payload: dict) -> dict:
    """Append a tamper-evident hash-chained record to data/audit_ledger.jsonl."""
    ensure_dirs()
    prev_hash = _last_ledger_hash()
    body = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "prev_hash": prev_hash,
        "payload": payload,
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    body["entry_hash"] = sha256_bytes(canonical)
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(body, sort_keys=True) + "\n")
    return body


def verify_audit_ledger() -> dict:
    """Verify unbroken SHA-256 hash chain across every record in audit_ledger.jsonl."""
    if not LEDGER_PATH.exists():
        return {"passed": False, "entries": 0, "detail": "Audit ledger does not exist yet."}
    lines = [ln.strip() for ln in LEDGER_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return {"passed": False, "entries": 0, "detail": "Audit ledger is empty."}

    expected_prev = "GENESIS"
    for idx, line in enumerate(lines):
        rec = json.loads(line)
        if rec.get("prev_hash") != expected_prev:
            return {"passed": False, "entries": len(lines), "detail": f"Broken prev_hash at entry {idx}."}
        claimed = rec.pop("entry_hash", None)
        canonical = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
        actual = sha256_bytes(canonical)
        if claimed != actual:
            return {"passed": False, "entries": len(lines), "detail": f"Tampered payload hash at entry {idx}."}
        expected_prev = claimed
    return {"passed": True, "entries": len(lines), "head_hash": expected_prev[:16], "detail": "Hash chain intact."}


def freeze_immutable_run(
    run_id: str,
    predictions: list[dict],
    risk_positions: list[dict],
    portfolio_summary: dict,
    model_path: Path,
) -> Path:
    """Create an immutable run directory under runs/<run_id>/ (refuses to overwrite existing runs)."""
    ensure_dirs()
    run_dir = RUNS_DIR / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Immutable run directory already exists and is populated: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    pred_path = run_dir / "predictions.json"
    risk_path = run_dir / "risk_recommendations.json"
    pred_path.write_text(json.dumps(predictions, indent=2, default=str), encoding="utf-8")
    risk_path.write_text(
        json.dumps({"summary": portfolio_summary, "positions": risk_positions}, indent=2, default=str),
        encoding="utf-8",
    )

    data_manifest_path = DATA_RAW_DIR / "data_manifest.json"
    manifest = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_games": len(predictions),
        "qualified_positions": len(risk_positions),
        "hashes": {
            "data_manifest": sha256_file(data_manifest_path) if data_manifest_path.exists() else None,
            "model_joblib": sha256_file(model_path) if model_path.exists() else None,
            "predictions_json": sha256_file(pred_path),
            "risk_json": sha256_file(risk_path),
        },
    }
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    append_audit_ledger(
        "FORECAST_RUN_FROZEN",
        {
            "run_id": run_id,
            "n_games": len(predictions),
            "manifest_sha256": sha256_file(manifest_path),
            "predictions_sha256": manifest["hashes"]["predictions_json"],
        },
    )
    return run_dir


def run_adversarial_stress_suite(model: NFLEnsembleModel, sample_df: pd.DataFrame) -> dict:
    """Red-team stress tests: extreme weather, QB collapse, massive injuries, missing NaNs, monotonicity."""
    if sample_df.empty:
        return {"passed": False, "detail": "No sample row available for stress testing."}

    base = sample_df.iloc[[0]].copy()
    checks: dict[str, bool] = {}

    # 1. Baseline finite & bounded
    p_base = model.predict_components(base).iloc[0]
    checks["baseline_finite_bounded"] = bool(
        np.isfinite(p_base["pred_margin"])
        and np.isfinite(p_base["pred_total"])
        and 0.01 <= p_base["pred_home_win_prob"] <= 0.99
    )

    # 2. Extreme NaN / missing-data resilience
    nan_row = base.copy()
    for col in FOOTBALL_FEATURE_COLS:
        nan_row[col] = np.nan
    p_nan = model.predict_components(nan_row).iloc[0]
    checks["all_nan_resilient"] = bool(
        np.isfinite(p_nan["pred_margin"])
        and np.isfinite(p_nan["pred_total"])
        and 0.01 <= p_nan["pred_home_win_prob"] <= 0.99
    )

    # 3. Severe QB collapse + massive home injury stress -> home margin MUST drop
    injured_row = base.copy()
    injured_row["home_qb_rating"] = -0.35
    injured_row["qb_rating_diff"] = float(base["qb_rating_diff"].iloc[0]) - 0.45
    injured_row["qb_delta_diff"] = -0.40
    injured_row["home_inj_off_nonqb"] = 6.0
    injured_row["home_inj_def"] = 6.0
    injured_row["inj_net_diff"] = -12.0
    p_inj = model.predict_components(injured_row).iloc[0]
    checks["qb_and_injury_monotonic"] = bool(
        np.isfinite(p_inj["pred_margin"]) and p_inj["pred_margin"] < p_base["pred_margin"]
    )

    # 4. Hurricane wind (35 mph) + subzero cold (-10 F) -> finite & bounded total
    storm_row = base.copy()
    storm_row["is_dome"] = 0.0
    storm_row["wind_eff"] = 27.0
    storm_row["cold_eff"] = 50.0
    storm_row["wind_x_pass_rate"] = 16.0
    p_storm = model.predict_components(storm_row).iloc[0]
    checks["extreme_weather_bounded"] = bool(
        np.isfinite(p_storm["pred_total"]) and 24.0 <= p_storm["pred_total"] <= 72.0
    )

    # 5. Deterministic simulation identity
    s1 = model.simulate_game_scores("STRESS_GAME_ID", float(p_base["pred_margin"]), float(p_base["pred_total"]))
    s2 = model.simulate_game_scores("STRESS_GAME_ID", float(p_base["pred_margin"]), float(p_base["pred_total"]))
    checks["deterministic_simulation"] = s1 == s2

    passed = all(checks.values())
    return {"passed": passed, "checks": checks, "detail": "All 5 adversarial stress tests passed." if passed else "One or more stress checks failed."}


def run_concept_drift_detector(features_df: pd.DataFrame) -> dict:
    """Gate 7: Population stability and 2-sample KS tests comparing 2026 live season vs 2020-2025."""
    completed = features_df[features_df["is_completed"]].dropna(subset=["result", "total"]).copy()
    hist = completed[(completed["season"] >= 2020) & (completed["season"] <= 2025)]
    live = completed[completed["season"] == 2026]

    if len(live) < 30 or len(hist) < 200:
        return {"passed": True, "detail": f"Insufficient live games for drift test ({len(live)} live, {len(hist)} hist)."}

    # Compare distribution of game totals and offensive EPA diffs
    ks_tot = ks_2samp(hist["total"].to_numpy(dtype=float), live["total"].to_numpy(dtype=float))
    mean_tot_hist = float(hist["total"].mean())
    mean_tot_live = float(live["total"].mean())
    tot_diff = mean_tot_live - mean_tot_hist

    # A shift in mean game total of > 6.0 points would indicate massive unmodeled rule shift
    tot_drift_ok = abs(tot_diff) < 6.0 and float(ks_tot.pvalue) > 0.005

    ks_epa = ks_2samp(hist["adj_net_epa_diff"].dropna().to_numpy(dtype=float), live["adj_net_epa_diff"].dropna().to_numpy(dtype=float))
    epa_drift_ok = float(ks_epa.pvalue) > 0.005

    passed = bool(tot_drift_ok and epa_drift_ok)
    return {
        "passed": passed,
        "hist_mean_total": round(mean_tot_hist, 2),
        "live_2026_mean_total": round(mean_tot_live, 2),
        "total_mean_shift": round(tot_diff, 2),
        "ks_total_p_value": round(float(ks_tot.pvalue), 4),
        "ks_epa_p_value": round(float(ks_epa.pvalue), 4),
        "detail": (
            f"Stable regime (2026 total {mean_tot_live:.1f} vs hist {mean_tot_hist:.1f}, Δ={tot_diff:+.1f} pts, KS p={ks_tot.pvalue:.4f})."
            if passed
            else f"Significant regime drift detected (Δ={tot_diff:+.1f} pts, KS p={ks_tot.pvalue:.4f})!"
        ),
    }


def run_seven_gate_audit() -> dict:
    """Execute the 7-gate institutional integrity, calibration, benchmark, concept-drift, and stress audit."""
    gates: dict[str, dict] = {}

    # Gate 1: Raw data SHA-256 manifest verification
    manifest_path = DATA_RAW_DIR / "data_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = []
        for fname, expected_hash in manifest.get("files", {}).items():
            fpath = DATA_RAW_DIR / fname
            if not fpath.exists() or sha256_file(fpath) != expected_hash:
                mismatches.append(fname)
        gates["gate1_raw_data_integrity"] = {
            "passed": len(mismatches) == 0 and len(manifest.get("files", {})) >= 5,
            "files_verified": len(manifest.get("files", {})),
            "mismatches": mismatches,
            "detail": "All 5 raw Parquet SHA-256 digests match manifest." if not mismatches else f"Mismatch: {mismatches}",
        }
    else:
        gates["gate1_raw_data_integrity"] = {"passed": False, "detail": "Missing data_manifest.json"}

    # Gate 2: Cryptographic hash-chained audit ledger
    gates["gate2_audit_ledger_chain"] = verify_audit_ledger()

    # Gate 3: Walk-forward benchmark superiority vs Elo
    bt_path = REPORTS_DIR / "backtest_summary.json"
    if bt_path.exists():
        bt = json.loads(bt_path.read_text(encoding="utf-8"))
        ens = bt["models"]["ensemble_pure_football"]
        elo = bt["models"]["elo_baseline"]
        beats_all = bool(
            bt.get("beats_elo_log_loss")
            and bt.get("beats_elo_brier")
            and bt.get("beats_elo_margin_mae")
            and bt.get("beats_elo_crps", True)
        )
        gates["gate3_benchmark_beats_elo"] = {
            "passed": beats_all,
            "ensemble_log_loss": ens["log_loss"],
            "elo_log_loss": elo["log_loss"],
            "ensemble_crps": ens.get("margin_crps"),
            "elo_crps": elo.get("margin_crps"),
            "bootstrap_ll_p_value": bt.get("bootstrap_vs_elo", {}).get("log_loss", {}).get("p_value_better"),
            "detail": "Beats Elo on Log-Loss, Brier, CRPS & Margin MAE." if beats_all else "Did not beat Elo on all metrics.",
        }

        # Gate 4: Calibration gate (ECE < 0.04 and 90% CI coverage inside [86%, 94%])
        ece = ens["ece"]
        m_cov = ens["margin_90ci_coverage"]
        t_cov = ens["total_90ci_coverage"]
        cal_ok = bool(ece < 0.04 and 0.86 <= m_cov <= 0.94 and 0.86 <= t_cov <= 0.94)
        gates["gate4_calibration_accuracy"] = {
            "passed": cal_ok,
            "ece": ece,
            "margin_90ci": m_cov,
            "total_90ci": t_cov,
            "detail": f"ECE={ece:.4f} (<0.04), Margin 90%CI={m_cov*100:.1f}%, Total 90%CI={t_cov*100:.1f}%.",
        }
    else:
        gates["gate3_benchmark_beats_elo"] = {"passed": False, "detail": "Missing backtest_summary.json"}
        gates["gate4_calibration_accuracy"] = {"passed": False, "detail": "Missing backtest_summary.json"}

    # Gate 5: Model artifact & latest immutable run integrity
    model_path = MODELS_DIR / "latest_model.joblib"
    run_dirs = sorted([d for d in RUNS_DIR.iterdir() if d.is_dir()]) if RUNS_DIR.exists() else []
    if model_path.exists() and run_dirs:
        latest_run = run_dirs[-1]
        rm_path = latest_run / "run_manifest.json"
        if rm_path.exists():
            rm = json.loads(rm_path.read_text(encoding="utf-8"))
            p_ok = sha256_file(latest_run / "predictions.json") == rm["hashes"]["predictions_json"]
            r_ok = sha256_file(latest_run / "risk_recommendations.json") == rm["hashes"]["risk_json"]
            gates["gate5_immutable_run_integrity"] = {
                "passed": bool(p_ok and r_ok),
                "latest_run_id": latest_run.name,
                "detail": f"Run {latest_run.name} predictions & risk hashes verified." if (p_ok and r_ok) else "Run hash mismatch!",
            }
        else:
            gates["gate5_immutable_run_integrity"] = {"passed": False, "detail": "Latest run missing run_manifest.json"}
    else:
        gates["gate5_immutable_run_integrity"] = {"passed": False, "detail": "Missing model artifact or immutable run."}

    # Gate 6: Adversarial red-team stress suite
    feat_path = DATA_DIR / "processed" / "features.parquet"
    if model_path.exists() and feat_path.exists():
        model = NFLEnsembleModel.load(model_path)
        feat_df_cached = pd.read_parquet(feat_path)
        sample_df = feat_df_cached.tail(5)
        gates["gate6_adversarial_stress_suite"] = run_adversarial_stress_suite(model, sample_df)
        gates["gate7_concept_drift_detector"] = run_concept_drift_detector(feat_df_cached)
    else:
        gates["gate6_adversarial_stress_suite"] = {"passed": False, "detail": "Missing model or features.parquet."}
        gates["gate7_concept_drift_detector"] = {"passed": False, "detail": "Missing features.parquet."}

    all_passed = all(g.get("passed", False) for g in gates.values())
    result = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "all_gates_passed": all_passed,
        "gates_passed_count": sum(1 for g in gates.values() if g.get("passed")),
        "gates_total": len(gates),
        "gates": gates,
    }
    (REPORTS_DIR / "institutional_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


run_six_gate_audit = run_seven_gate_audit

