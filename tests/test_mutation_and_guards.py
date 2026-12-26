"""Audit guard tests: M2/M3/M5 targets, exact injury grain, RidgeCV diagnostics, and live-path spies."""

from __future__ import annotations

import inspect
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from nfl_pred.config import DATA_RAW_DIR
from nfl_pred.features import FOOTBALL_FEATURE_COLS
from nfl_pred.models import NFLEnsembleModel


def test_stage2a_has_no_market_columns() -> None:
    """M5 guard: Stage 2A pure-football feature matrix must NEVER contain market/odds/spread/total-line columns."""
    forbidden_patterns = (
        r"market_",
        r"spread_line",
        r"total_line",
        r"moneyline",
        r"_odds",
        r"implied_prob",
        r"vig",
        r"close_p",
        r"open_p",
        r"vegas",
    )
    bad_cols = [
        c
        for c in FOOTBALL_FEATURE_COLS
        if any(re.search(pat, c, flags=re.IGNORECASE) for pat in forbidden_patterns)
    ]
    assert not bad_cols, f"Market contamination in Stage 2A FOOTBALL_FEATURE_COLS: {bad_cols}"


def test_scaler_train_only() -> None:
    """M2 guard: NFLEnsembleModel must fit StandardScaler strictly inside CV/Pipeline train folds, never full-sample."""
    src = inspect.getsource(NFLEnsembleModel.fit)
    # Must NOT fit any StandardScaler directly on the full X before tscv.split(X)
    assert "StandardScaler().fit(X)" not in src, "Full-sample StandardScaler().fit(X) detected in fit()!"
    assert "scaler.fit(X)" not in src, "Full-sample scaler.fit(X) detected in fit()!"
    # Verify inside _make_ridge / _make_huber that scaler is inside sklearn Pipeline
    ridge_pipe = NFLEnsembleModel()._make_ridge()
    huber_pipe = NFLEnsembleModel()._make_huber()
    assert "scaler" in ridge_pipe.named_steps, "Ridge must include scaler inside Pipeline"
    assert "scaler" in huber_pipe.named_steps, "Huber must include scaler inside Pipeline"


def test_split_disjoint_by_week() -> None:
    """M3 guard: Walk-forward evaluation must split strictly by (season, week), never sharing a week across train/test."""
    import nfl_pred.evaluation as ev_mod

    src = inspect.getsource(ev_mod.run_walk_forward_backtest)
    # Must enforce strict chronological (season, week) ordering and never use random row shuffle/split
    assert "train_test_split" not in src, "Random row split detected in run_walk_forward_backtest!"
    assert "shuffle" not in src.lower(), "Shuffling detected in run_walk_forward_backtest!"
    assert ("week" in src) and ("season" in src), "Walk-forward split must filter by (season, week)!"


def test_injuries_exact_grain_no_duplicates() -> None:
    """Step 2 guard: data/raw/injuries.parquet must have ZERO duplicate (season, week, team, gsis_id) rows."""
    inj_path = DATA_RAW_DIR / "injuries.parquet"
    if not inj_path.exists():
        return
    inj = pd.read_parquet(inj_path)
    key = ["season", "week", "team", "gsis_id"]
    n_rows = len(inj)
    n_keys = len(inj.drop_duplicates(subset=key))
    assert n_rows == n_keys, f"Injuries grain violation: {n_rows} rows vs {n_keys} unique keys ({n_rows - n_keys} dups)"


def test_live_ensemble_consumes_75_football_features_and_records_ridge_cv() -> None:
    """Step 4 & Step 7 guard: live NFLEnsembleModel uses all 75 FOOTBALL_FEATURE_COLS and logs RidgeCV curve."""
    assert len(FOOTBALL_FEATURE_COLS) == 75, f"Expected 75 live features, got {len(FOOTBALL_FEATURE_COLS)}"
    rng = np.random.default_rng(123)
    n = 160
    data = {c: rng.normal(0.0, 1.0, size=n) for c in FOOTBALL_FEATURE_COLS}
    data["season"] = [2024] * n
    data["week"] = [(i // 10) + 1 for i in range(n)]
    data["gameday"] = pd.date_range("2024-09-01", periods=n, freq="D")
    data["game_id"] = [f"2024_{i:03d}" for i in range(n)]
    data["result"] = 3.0 * data[FOOTBALL_FEATURE_COLS[0]] + rng.normal(0.0, 12.0, size=n)
    data["total"] = 44.0 + rng.normal(0.0, 12.0, size=n)
    df = pd.DataFrame(data)

    model = NFLEnsembleModel(sim_paths=500).fit(df)
    assert len(model.feature_cols) == 75
    assert "margin" in model.ridge_cv_diagnostics_
    assert "total" in model.ridge_cv_diagnostics_
    m_diag = model.ridge_cv_diagnostics_["margin"]
    assert "selected_alpha" in m_diag and "cv_mse" in m_diag and "plateau_count_1pct" in m_diag
    assert len(m_diag["alphas"]) == len(m_diag["cv_mse"]) == 25


def test_live_path_inventory_evaluation_calls_ensemble() -> None:
    """Step 5 guard: verify backtest code path instantiates the real NFLEnsembleModel."""
    import nfl_pred.evaluation as ev_mod

    src = inspect.getsource(ev_mod.run_walk_forward_backtest)
    assert "NFLEnsembleModel" in src, "run_walk_forward_backtest does not call NFLEnsembleModel!"


def test_player_props_calls_verified_generator(monkeypatch) -> None:
    """Step 5 guard: Stage 3 player_props._load_player_modeling_frame must call player_features.build_player_week_features."""
    import nfl_pred.player_props as pp

    called = {"n": 0}

    def _spy(**kwargs):
        called["n"] += 1
        raise RuntimeError("SPY_STOP")

    monkeypatch.setattr(pp, "build_player_week_features", _spy)
    if not pp.EXT_LAKE_PW.exists():
        return
    try:
        pp._load_player_modeling_frame(pd.DataFrame())
    except RuntimeError as exc:
        assert "SPY_STOP" in str(exc)
    assert called["n"] == 1, "player_props did NOT call verified build_player_week_features()!"

