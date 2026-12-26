"""Tests for bottom-up player-to-team composition, zero market/future leakage, and evaluation gate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_pred.bottom_up import (
    BOTTOM_UP_FEATURE_COLS,
    build_bottom_up_game_features,
    compose_team_week_projections,
    evaluate_bottom_up_oof,
    project_player_week_volumes,
)
from nfl_pred.config import DATA_RAW_DIR, ModelConfig
from nfl_pred.data_loader import load_cached_data
from nfl_pred.evaluation import run_walk_forward_backtest, week_block_bootstrap_diff
from nfl_pred.features import FOOTBALL_FEATURE_COLS, build_feature_table
from nfl_pred.player_features import build_player_week_features, load_raw_lake_tables


def test_week_block_bootstrap_diff_behavior() -> None:
    """week_block_bootstrap_diff must detect significant improvement and preserve block counts."""
    rng = np.random.default_rng(7)
    n_weeks = 40
    games_per_week = 14
    blocks = np.repeat([f"2024-W{w:02d}" for w in range(1, n_weeks + 1)], games_per_week)
    baseline_loss = rng.uniform(8.0, 12.0, size=n_weeks * games_per_week)
    model_loss = baseline_loss - 0.65 + rng.normal(0.0, 0.25, size=n_weeks * games_per_week)

    res = week_block_bootstrap_diff(model_loss, baseline_loss, blocks, n_boot=1000, seed=42)
    assert res["n_games"] == n_weeks * games_per_week
    assert res["n_weeks"] == n_weeks
    assert res["mean_diff"] < -0.5
    assert res["ci95_low"] < res["ci95_high"] < 0.0
    assert res["p_value_better"] < 0.01


def test_bottom_up_availability_sensitivity() -> None:
    """Marking a starting QB Out (inj_status_num=1.0) must reduce team expected passing & margin."""
    base_players = pd.DataFrame(
        [
            {
                "player_id": "QB1",
                "season": 2024,
                "week": 5,
                "team": "KC",
                "position": "QB",
                "games_played": 4.0,
                "ps_games": 16.0,
                "inj_status_num": 0.0,
                "practice_trajectory": 0.0,
                "snap_share_slope": 0.0,
                "r4_passing_yards": 285.0,
                "std_passing_yards": 275.0,
                "ps_passing_yards": 270.0,
                "r4_passing_epa": 8.5,
                "std_passing_epa": 7.5,
                "ps_passing_epa": 7.0,
                "r4_offense_pct": 1.0,
                "std_offense_pct": 1.0,
                "ps_offense_pct": 1.0,
            },
            {
                "player_id": "QB2",
                "season": 2024,
                "week": 5,
                "team": "LV",
                "position": "QB",
                "games_played": 4.0,
                "ps_games": 16.0,
                "inj_status_num": 0.0,
                "practice_trajectory": 0.0,
                "snap_share_slope": 0.0,
                "r4_passing_yards": 210.0,
                "std_passing_yards": 205.0,
                "ps_passing_yards": 200.0,
                "r4_passing_epa": 1.0,
                "std_passing_epa": 1.0,
                "ps_passing_epa": 1.0,
                "r4_offense_pct": 1.0,
                "std_offense_pct": 1.0,
                "ps_offense_pct": 1.0,
            },
        ]
    )
    sched = pd.DataFrame(
        [{"game_id": "2024_05_LV_KC", "season": 2024, "week": 5, "home_team": "KC", "away_team": "LV", "is_neutral": 0}]
    )

    healthy = build_bottom_up_game_features(sched, player_feat_df=base_players)
    injured_players = base_players.copy()
    injured_players.loc[injured_players["player_id"] == "QB1", "inj_status_num"] = 1.0
    injured = build_bottom_up_game_features(sched, player_feat_df=injured_players)

    assert healthy.loc[0, "home_bu_exp_pass_yards"] > injured.loc[0, "home_bu_exp_pass_yards"]
    assert healthy.loc[0, "bu_implied_margin"] > injured.loc[0, "bu_implied_margin"]


def test_bottom_up_zero_market_and_future_leakage() -> None:
    """Bottom-up features must be bit-identical when market lines and future outcomes are corrupted."""
    lake = load_raw_lake_tables()
    sched = pd.read_parquet(DATA_RAW_DIR / "schedules.parquet")
    sched_2024 = sched[sched["season"].isin([2023, 2024])].copy()

    pf_clean = build_player_week_features(
        player_week=lake["player_week"],
        snap_counts=lake["snap_counts"],
        injuries=lake["injuries"],
        ngs_receiving=lake["ngs_receiving"],
        qbr_week=lake["qbr_week"],
        schedules=sched_2024,
        min_season=2024,
    )
    bu_clean = build_bottom_up_game_features(sched_2024, player_feat_df=pf_clean, min_season=2024)
    w5_clean = bu_clean[bu_clean["week"] == 5].sort_values("game_id").reset_index(drop=True)

    # Corrupt market odds and future (>= week 6) player stats + game outcomes
    sched_corrupt = sched_2024.copy()
    for col in ("spread_line", "total_line", "home_moneyline", "away_moneyline"):
        if col in sched_corrupt.columns:
            sched_corrupt[col] = np.nan
    fut_mask_s = (sched_corrupt["season"] == 2024) & (sched_corrupt["week"] >= 6)
    sched_corrupt.loc[fut_mask_s, "home_score"] = 99.0
    sched_corrupt.loc[fut_mask_s, "away_score"] = 0.0

    pw_corrupt = lake["player_week"].copy()
    fut_mask_p = (pw_corrupt["season"] == 2024) & (pw_corrupt["week"] >= 6)
    pw_corrupt.loc[fut_mask_p, "passing_yards"] = 9999.0
    pw_corrupt.loc[fut_mask_p, "rushing_yards"] = 9999.0

    pf_corrupt = build_player_week_features(
        player_week=pw_corrupt,
        snap_counts=lake["snap_counts"],
        injuries=lake["injuries"],
        ngs_receiving=lake["ngs_receiving"],
        qbr_week=lake["qbr_week"],
        schedules=sched_corrupt,
        min_season=2024,
    )
    bu_corrupt = build_bottom_up_game_features(sched_corrupt, player_feat_df=pf_corrupt, min_season=2024)
    w5_corrupt = bu_corrupt[bu_corrupt["week"] == 5].sort_values("game_id").reset_index(drop=True)

    for col in BOTTOM_UP_FEATURE_COLS:
        np.testing.assert_allclose(
            w5_clean[col].to_numpy(dtype=float),
            w5_corrupt[col].to_numpy(dtype=float),
            rtol=0.0,
            atol=0.0,
            err_msg=f"Leakage detected in {col}",
        )


def test_evaluation_market_bootstrap_and_bottom_up_oof_2022_2026() -> None:
    """Run 2022-2026 OOF paired Margin MAE & CRPS week-block bootstrap test and verify evaluation gate."""
    sched, team_game, qb_game, injuries, snap_counts = load_cached_data()
    features_df = build_feature_table(sched, team_game, qb_game, injuries, snap_counts)

    # 1. Verify evaluation.py backtest summary includes week-block bootstrap vs market_closing_lines
    _, bt_summary = run_walk_forward_backtest(
        features_df,
        cfg=ModelConfig(eval_start_season=2024, sim_paths=1000),
        retrain_every_n_weeks=6,
    )
    assert "bootstrap_vs_market" in bt_summary
    bvm = bt_summary["bootstrap_vs_market"]
    for metric in ("margin_mae", "margin_crps"):
        assert metric in bvm
        for key in ("n_games", "n_weeks", "mean_diff", "ci95_low", "ci95_high", "p_value_better"):
            assert key in bvm[metric]
            assert np.isfinite(bvm[metric][key])

    # 2. Build point-in-time bottom-up features for 2016-2026 and run OOF 2022-2026 test
    bu_game_df = build_bottom_up_game_features(sched, min_season=2016)
    oof_res = evaluate_bottom_up_oof(
        features_df=features_df,
        bu_game_df=bu_game_df,
        eval_start_season=2022,
        eval_end_season=2026,
        retrain_every_n_weeks=6,
        sim_paths=1000,
    )

    assert oof_res["eval_seasons"] == [2022, 2023, 2024, 2025, 2026]
    assert oof_res["n_games"] > 1000
    assert np.isfinite(oof_res["baseline_margin_mae"])
    assert np.isfinite(oof_res["bottom_up_margin_mae"])
    assert np.isfinite(oof_res["baseline_margin_crps"])
    assert np.isfinite(oof_res["bottom_up_margin_crps"])

    print("\n=== EVALUATION GATE: BOOTSTRAP VS MARKET ===")
    print("margin_mae:", bvm["margin_mae"])
    print("margin_crps:", bvm["margin_crps"])
    print("\n=== BOTTOM-UP OOF PAIRED TEST (2022-2026) ===")
    print(oof_res)
