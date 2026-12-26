"""Dynamic NFL Elo baseline and market odds de-vigging utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nfl_pred.config import ALL_TEAMS


def american_to_implied_prob(odds: float | np.ndarray) -> float | np.ndarray:
    """Convert American moneyline odds to raw implied probability (includes vig)."""
    arr = np.asarray(odds, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    neg = np.isfinite(arr) & (arr < 0)
    pos = np.isfinite(arr) & (arr > 0)
    out[neg] = (-arr[neg]) / (-arr[neg] + 100.0)
    out[pos] = 100.0 / (arr[pos] + 100.0)
    return float(out) if np.ndim(odds) == 0 else out


def devig_moneyline(home_ml: pd.Series, away_ml: pd.Series) -> pd.Series:
    """Multiplicative de-vigging of home/away American moneylines."""
    h_num = pd.to_numeric(home_ml, errors="coerce").to_numpy(dtype=float)
    a_num = pd.to_numeric(away_ml, errors="coerce").to_numpy(dtype=float)
    p_home = american_to_implied_prob(h_num)
    p_away = american_to_implied_prob(a_num)
    total = p_home + p_away
    valid = np.isfinite(total) & (total > 0)
    out = np.full_like(p_home, np.nan, dtype=float)
    out[valid] = p_home[valid] / total[valid]
    return pd.Series(out, index=home_ml.index, name="market_home_prob")


@dataclass
class EloConfig:
    initial_rating: float = 1500.0
    k_factor: float = 20.0
    hfa_points: float = 48.0  # ~1.92 points of home-field advantage (25 Elo pts = 1 pt)
    season_reversion: float = 1.0 / 3.0
    elo_per_point: float = 25.0


def compute_elo_history(schedules: pd.DataFrame, cfg: EloConfig | None = None) -> pd.DataFrame:
    """Compute strictly pregame Elo ratings, win probabilities, and spreads for all games.

    Every row's Elo values reflect ONLY games completed strictly prior to that game.
    """
    cfg = cfg or EloConfig()
    df = schedules.sort_values(["season", "week", "gameday", "game_id"]).copy()

    ratings: dict[str, float] = {t: cfg.initial_rating for t in ALL_TEAMS}
    last_season: int | None = None

    records: list[dict] = []
    for row in df.itertuples(index=False):
        season = int(row.season)
        if last_season is not None and season > last_season:
            # Regress all teams 1/3 toward the mean between seasons
            for t in list(ratings.keys()):
                ratings[t] = ratings[t] * (1.0 - cfg.season_reversion) + cfg.initial_rating * cfg.season_reversion
        last_season = season

        home = row.home_team
        away = row.away_team
        r_home = ratings.get(home, cfg.initial_rating)
        r_away = ratings.get(away, cfg.initial_rating)

        is_neutral = int(getattr(row, "is_neutral", 0) or 0)
        hfa = 0.0 if is_neutral else cfg.hfa_points
        elo_diff = (r_home + hfa) - r_away
        home_prob = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))
        elo_spread = elo_diff / cfg.elo_per_point

        records.append(
            {
                "game_id": row.game_id,
                "elo_home_pre": r_home,
                "elo_away_pre": r_away,
                "elo_diff": elo_diff,
                "elo_home_prob": home_prob,
                "elo_spread": elo_spread,
            }
        )

        # Update ratings strictly AFTER recording pregame predictions
        if bool(row.is_completed) and pd.notna(row.home_score) and pd.notna(row.away_score):
            margin = float(row.home_score) - float(row.away_score)
            actual = 1.0 if margin > 0 else (0.5 if margin == 0 else 0.0)
            winner_elo_diff = elo_diff if margin >= 0 else -elo_diff
            mov_mult = math.log(abs(margin) + 1.0) * (2.2 / (winner_elo_diff * 0.001 + 2.2))
            shift = cfg.k_factor * mov_mult * (actual - home_prob)
            ratings[home] = r_home + shift
            ratings[away] = r_away - shift

    return pd.DataFrame(records)
