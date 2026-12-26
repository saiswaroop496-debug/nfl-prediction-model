"""Configuration, paths, stadium metadata, team normalization, and institutional constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
RUNS_DIR = ROOT_DIR / "runs"

DEFAULT_START_SEASON = 2016
DEFAULT_END_SEASON = 2026

TEAM_ALIASES: dict[str, str] = {
    "OAK": "LV",
    "SD": "LAC",
    "STL": "LAR",
    "LA": "LAR",
    "SL": "LAR",
    "JAC": "JAX",
    "WSH": "WAS",
    "ARZ": "ARI",
    "BLT": "BAL",
    "CLV": "CLE",
    "HST": "HOU",
}

ALL_TEAMS: tuple[str, ...] = (
    "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE",
    "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
    "LAC", "LAR", "LV", "MIA", "MIN", "NE", "NO", "NYG",
    "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS",
)

TEAM_FULL_NAMES: dict[str, str] = {
    "ARI": "Arizona Cardinals",
    "ATL": "Atlanta Falcons",
    "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills",
    "CAR": "Carolina Panthers",
    "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals",
    "CLE": "Cleveland Browns",
    "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos",
    "DET": "Detroit Lions",
    "GB": "Green Bay Packers",
    "HOU": "Houston Texans",
    "IND": "Indianapolis Colts",
    "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs",
    "LAC": "Los Angeles Chargers",
    "LAR": "Los Angeles Rams",
    "LV": "Las Vegas Raiders",
    "MIA": "Miami Dolphins",
    "MIN": "Minnesota Vikings",
    "NE": "New England Patriots",
    "NO": "New Orleans Saints",
    "NYG": "New York Giants",
    "NYJ": "New York Jets",
    "PHI": "Philadelphia Eagles",
    "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks",
    "SF": "San Francisco 49ers",
    "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans",
    "WAS": "Washington Commanders",
}


def full_team_name(code: str | None) -> str:
    if code is None:
        return ""
    norm = normalize_team(code)
    if norm and norm in TEAM_FULL_NAMES:
        return TEAM_FULL_NAMES[norm]
    return str(code)

DOME_ROOFS: frozenset[str] = frozenset({"dome", "closed", "retractable"})

# Home stadium coordinates (lat, lon, utc_offset_std, elevation_ft) for travel & altitude modeling
STADIUM_META: dict[str, tuple[float, float, int, int]] = {
    "ARI": (33.5276, -112.2626, -7, 1070),
    "ATL": (33.7554, -84.4006, -5, 1050),
    "BAL": (39.2780, -76.6227, -5, 30),
    "BUF": (42.7738, -78.7870, -5, 725),
    "CAR": (35.2258, -80.8528, -5, 730),
    "CHI": (41.8623, -87.6167, -6, 590),
    "CIN": (39.0954, -84.5160, -5, 490),
    "CLE": (41.5061, -81.6995, -5, 580),
    "DAL": (32.7473, -97.0945, -6, 610),
    "DEN": (39.7439, -105.0201, -7, 5280),
    "DET": (42.3400, -83.0456, -5, 600),
    "GB": (44.5013, -88.0622, -6, 640),
    "HOU": (29.6847, -95.4107, -6, 50),
    "IND": (39.7601, -86.1639, -5, 715),
    "JAX": (30.3239, -81.6373, -5, 20),
    "KC": (39.0489, -94.4839, -6, 820),
    "LAC": (33.9535, -118.3392, -8, 120),
    "LAR": (33.9535, -118.3392, -8, 120),
    "LV": (36.0909, -115.1833, -8, 2170),
    "MIA": (25.9580, -80.2389, -5, 10),
    "MIN": (44.9736, -93.2575, -6, 840),
    "NE": (42.0909, -71.2643, -5, 260),
    "NO": (29.9511, -90.0812, -6, 10),
    "NYG": (40.8128, -74.0742, -5, 10),
    "NYJ": (40.8128, -74.0742, -5, 10),
    "PHI": (39.9008, -75.1675, -5, 20),
    "PIT": (40.4468, -80.0158, -5, 730),
    "SEA": (47.5952, -122.3316, -8, 20),
    "SF": (37.4032, -121.9698, -8, 30),
    "TB": (27.9759, -82.5033, -5, 40),
    "TEN": (36.1665, -86.7713, -6, 400),
    "WAS": (38.9076, -76.8645, -5, 200),
}


def normalize_team(code: str | None) -> str | None:
    if code is None:
        return None
    cleaned = str(code).strip().upper()
    if not cleaned or cleaned == "NAN":
        return None
    return TEAM_ALIASES.get(cleaned, cleaned)


def ensure_dirs() -> None:
    for path in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, RUNS_DIR):
        path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ModelConfig:
    short_half_life: float = 4.5
    long_half_life: float = 14.0
    season_carryover: float = 0.65
    ridge_alpha: float = 12.0
    ridge_half_life_days: float = 160.0
    qb_prior_dropbacks: float = 180.0
    qb_replacement_epa: float = -0.06
    sim_paths: int = 50_000
    eval_start_season: int = 2020


@dataclass(frozen=True)
class RiskConfig:
    initial_bankroll: float = 10_000.0
    kelly_fraction: float = 0.25
    max_single_bet_pct: float = 0.02
    max_slate_exposure_pct: float = 0.10
    min_ev_pct: float = 0.02  # Require >= +2.0% expected value after vig
    default_spread_odds: float = -110.0
