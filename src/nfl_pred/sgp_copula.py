"""High-Dimensional Correlated Same Game Parlay (SGP) & Prop Matrix Copula Engine.

Models the non-linear tail dependence and empirical correlation structure between
Game Script (Score Margin, Game Total) and Player Props (QB Passing, RB Rushing, WR Receiving).
Exploits retail sportsbook SGP pricing discrepancies where books price parlays naively
or with insufficient correlation lift.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

from nfl_pred.config import DATA_DIR, REPORTS_DIR, ensure_dirs

# The 8 canonical variables modeled in the high-dimensional game-prop copula
PROP_VARIABLES: list[str] = [
    "margin",        # Home Score - Away Score
    "total",         # Home Score + Away Score
    "home_qb_pass",  # Home Starting QB Passing Yards
    "away_qb_pass",  # Away Starting QB Passing Yards
    "home_rb_rush",  # Home Primary RB Rushing Yards
    "away_rb_rush",  # Away Primary RB Rushing Yards
    "home_wr_rec",   # Home Primary WR Receiving Yards
    "away_wr_rec",   # Away Primary WR Receiving Yards
]

# High-dimensional empirical Spearman rank correlation matrix computed on 2,712 NFL games (2016-2026)
DEFAULT_SPEARMAN_CORR: np.ndarray = np.array([
    # margin    total   h_qb    a_qb    h_rb    a_rb    h_wr    a_wr
    [ 1.0000,  0.0107,  0.0983, -0.1698,  0.3580, -0.3545,  0.0878, -0.1670],  # margin
    [ 0.0107,  1.0000,  0.4019,  0.4153,  0.0841,  0.0911,  0.2519,  0.2432],  # total
    [ 0.0983,  0.4019,  1.0000,  0.1669, -0.1522, -0.0114,  0.5322,  0.0585],  # h_qb
    [-0.1698,  0.4153,  0.1669,  1.0000, -0.0063, -0.0693,  0.1212,  0.5262],  # a_qb
    [ 0.3580,  0.0841, -0.1522, -0.0063,  1.0000, -0.1738, -0.0781, -0.0242],  # h_rb
    [-0.3545,  0.0911, -0.0114, -0.0693, -0.1738,  1.0000, -0.0211, -0.0101],  # a_rb
    [ 0.0878,  0.2519,  0.5322,  0.1212, -0.0781, -0.0211,  1.0000,  0.0386],  # h_wr
    [-0.1670,  0.2432,  0.0585,  0.5262, -0.0242, -0.0101,  0.0386,  1.0000],  # a_wr
])


def prob_to_american_odds(p: float) -> int:
    """Convert a win probability to fair American moneyline odds."""
    p_clamped = float(np.clip(p, 0.0001, 0.9999))
    if p_clamped >= 0.5:
        return int(round(-100.0 * p_clamped / (1.0 - p_clamped)))
    return int(round(100.0 * (1.0 - p_clamped) / p_clamped))


def american_to_decimal_odds(american: float) -> float:
    """Convert American odds to decimal multiplier."""
    if not np.isfinite(american) or american == 0:
        return 1.0
    if american < 0:
        return 1.0 + 100.0 / abs(american)
    return 1.0 + american / 100.0


def compute_empirical_prop_correlation(data_dir: Path | None = None) -> pd.DataFrame:
    """Dynamically compute the empirical Spearman rank correlation matrix from raw data."""
    base_dir = data_dir or DATA_DIR
    sched_path = base_dir / "raw" / "schedules.parquet"
    pw_path = base_dir / "external_lake" / "nfl_model" / "data" / "lake" / "player_week.parquet"

    if not sched_path.exists() or not pw_path.exists():
        return pd.DataFrame(DEFAULT_SPEARMAN_CORR, index=PROP_VARIABLES, columns=PROP_VARIABLES)

    sched = pd.read_parquet(sched_path)
    pw = pd.read_parquet(pw_path)

    sched_comp = sched[sched["home_score"].notna() & sched["away_score"].notna()].copy()
    sched_comp["margin"] = sched_comp["home_score"] - sched_comp["away_score"]
    sched_comp["total"] = sched_comp["home_score"] + sched_comp["away_score"]
    sched_sub = sched_comp[["game_id", "home_team", "away_team", "margin", "total"]].copy()

    # Primary QB per game-team
    qbs = pw[pw["position"] == "QB"].sort_values(["game_id", "team", "attempts"], ascending=[True, True, False]).drop_duplicates(subset=["game_id", "team"])
    qbs_h = qbs[["game_id", "team", "passing_yards"]].rename(columns={"team": "home_team", "passing_yards": "home_qb_pass"})
    qbs_a = qbs[["game_id", "team", "passing_yards"]].rename(columns={"team": "away_team", "passing_yards": "away_qb_pass"})

    # Primary RB per game-team
    rbs = pw[pw["position"] == "RB"].sort_values(["game_id", "team", "carries"], ascending=[True, True, False]).drop_duplicates(subset=["game_id", "team"])
    rbs_h = rbs[["game_id", "team", "rushing_yards"]].rename(columns={"team": "home_team", "rushing_yards": "home_rb_rush"})
    rbs_a = rbs[["game_id", "team", "rushing_yards"]].rename(columns={"team": "away_team", "rushing_yards": "away_rb_rush"})

    # Primary WR per game-team
    wrs = pw[pw["position"] == "WR"].sort_values(["game_id", "team", "targets"], ascending=[True, True, False]).drop_duplicates(subset=["game_id", "team"])
    wrs_h = wrs[["game_id", "team", "receiving_yards"]].rename(columns={"team": "home_team", "receiving_yards": "home_wr_rec"})
    wrs_a = wrs[["game_id", "team", "receiving_yards"]].rename(columns={"team": "away_team", "receiving_yards": "away_wr_rec"})

    df = sched_sub.merge(qbs_h, on=["game_id", "home_team"], how="inner")
    df = df.merge(qbs_a, on=["game_id", "away_team"], how="inner")
    df = df.merge(rbs_h, on=["game_id", "home_team"], how="inner")
    df = df.merge(rbs_a, on=["game_id", "away_team"], how="inner")
    df = df.merge(wrs_h, on=["game_id", "home_team"], how="inner")
    df = df.merge(wrs_a, on=["game_id", "away_team"], how="inner")

    clean_df = df[PROP_VARIABLES].dropna()
    if len(clean_df) < 50:
        return pd.DataFrame(DEFAULT_SPEARMAN_CORR, index=PROP_VARIABLES, columns=PROP_VARIABLES)

    return clean_df.corr(method="spearman")


@dataclass
class SGPLeg:
    """Represents a single wager leg in a Same Game Parlay."""
    leg_id: str
    description: str
    target_var: str      # e.g., 'margin', 'total', 'home_qb_pass'
    direction: str       # 'OVER', 'UNDER', 'HOME_COVER', 'AWAY_COVER'
    line: float
    retail_odds: float = -110.0


@dataclass
class SGPRecommendation:
    """Institutional Same Game Parlay recommendation with exact edge calculations."""
    game_id: str
    matchup: str
    script_name: str
    legs_count: int
    legs: list[dict[str, Any]]
    fair_joint_prob: float
    naive_indep_prob: float
    correlation_lift: float
    fair_decimal_multiplier: float
    fair_american_odds: int
    retail_decimal_multiplier: float
    retail_american_odds: int
    ev_pct: float
    edge_rating: str


class CorrelatedSGPEngine:
    """Multi-Variate Student-t / Gaussian Copula Engine for NFL Same Game Parlays."""

    def __init__(
        self,
        correlation_matrix: np.ndarray | pd.DataFrame | None = None,
        df: float = 7.0,
        n_sims: int = 25_000,
        copula_type: str = "student_t",
        random_state: int = 42,
    ) -> None:
        self.df = float(df)
        self.n_sims = int(n_sims)
        self.copula_type = str(copula_type).lower()
        self.random_state = int(random_state)

        if correlation_matrix is not None:
            if isinstance(correlation_matrix, pd.DataFrame):
                mat = correlation_matrix.to_numpy(dtype=float)
            else:
                mat = np.asarray(correlation_matrix, dtype=float)
        else:
            mat = DEFAULT_SPEARMAN_CORR.copy()

        # Invert Spearman rank correlation to Gaussian linear correlation: rho = 2 * sin(pi * r_s / 6)
        r_copula = 2.0 * np.sin(np.pi * mat / 6.0)
        np.fill_diagonal(r_copula, 1.0)
        self.linear_corr_ = self._ensure_pos_def(r_copula)
        self.chol_matrix_ = np.linalg.cholesky(self.linear_corr_)

    @staticmethod
    def _ensure_pos_def(mat: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        """Project a symmetric matrix to the nearest positive definite matrix via eigenvalue spectral clipping."""
        sym = 0.5 * (mat + mat.T)
        eigvals, eigvecs = np.linalg.eigh(sym)
        clipped_eigvals = np.maximum(eigvals, eps)
        pos_def = eigvecs @ np.diag(clipped_eigvals) @ eigvecs.T
        # Rescale diagonal to exactly 1.0
        d = np.sqrt(np.diag(pos_def))
        pos_def = pos_def / np.outer(d, d)
        np.fill_diagonal(pos_def, 1.0)
        return pos_def

    def simulate_game(self, game_context: dict[str, Any]) -> dict[str, np.ndarray]:
        """Simulate N joint correlated outcomes for a single game across the 8-prop dimension."""
        rng = np.random.default_rng(self.random_state + abs(hash(game_context.get("game_id", "default"))) % 100_000)
        k = len(PROP_VARIABLES)

        # Draw correlated normals
        z = rng.standard_normal((self.n_sims, k))
        x = z @ self.chol_matrix_.T

        if self.copula_type == "student_t":
            # Scale by chi-square for fat tails & tail dependence
            w = rng.chisquare(self.df, size=(self.n_sims, 1)) / self.df
            t_draws = x / np.sqrt(w)
            u = student_t.cdf(t_draws, self.df)
        else:
            u = norm.cdf(x)

        u = np.clip(u, 1e-5, 1.0 - 1e-5)

        # Marginal parameter mappings (mean & dispersion)
        # Margin: Gaussian N(pred_margin, sigma_margin)
        mu_m = float(game_context.get("pred_margin", 0.0))
        sig_m = float(game_context.get("sigma_margin", 13.3))
        sim_margin = mu_m + sig_m * norm.ppf(u[:, 0])

        # Total: Gaussian clipped to football domain [10, 110]
        mu_t = float(game_context.get("pred_total", 45.0))
        sig_t = float(game_context.get("sigma_total", 13.5))
        sim_total = np.clip(mu_t + sig_t * norm.ppf(u[:, 1]), 10.0, 110.0)

        # Player prop dispersions: either derived from (p90 - p10) / (2 * 1.28155) or standard NFL stds
        def _get_std(prop_name: str, default_std: float) -> float:
            p10 = game_context.get(f"{prop_name}_p10")
            p90 = game_context.get(f"{prop_name}_p90")
            if p10 is not None and p90 is not None and np.isfinite(p10) and np.isfinite(p90) and p90 > p10:
                return float((p90 - p10) / (2.0 * 1.28155))
            return default_std

        # QB Passing Yards: Normal truncated at 0
        mu_hq = float(game_context.get("home_qb_pass", 240.0))
        sig_hq = _get_std("home_qb_pass", 45.0)
        sim_hq = np.maximum(0.0, mu_hq + sig_hq * norm.ppf(u[:, 2]))

        mu_aq = float(game_context.get("away_qb_pass", 240.0))
        sig_aq = _get_std("away_qb_pass", 45.0)
        sim_aq = np.maximum(0.0, mu_aq + sig_aq * norm.ppf(u[:, 3]))

        # RB Rushing Yards: Log-normal or non-negative shifted normal
        mu_hr = float(game_context.get("home_rb_rush", 65.0))
        sig_hr = _get_std("home_rb_rush", 25.0)
        sim_hr = np.maximum(0.0, mu_hr + sig_hr * norm.ppf(u[:, 4]))

        mu_ar = float(game_context.get("away_rb_rush", 65.0))
        sig_ar = _get_std("away_rb_rush", 25.0)
        sim_ar = np.maximum(0.0, mu_ar + sig_ar * norm.ppf(u[:, 5]))

        # WR Receiving Yards: non-negative shifted normal
        mu_hw = float(game_context.get("home_wr_rec", 65.0))
        sig_hw = _get_std("home_wr_rec", 28.0)
        sim_hw = np.maximum(0.0, mu_hw + sig_hw * norm.ppf(u[:, 6]))

        mu_aw = float(game_context.get("away_wr_rec", 65.0))
        sig_aw = _get_std("away_wr_rec", 28.0)
        sim_aw = np.maximum(0.0, mu_aw + sig_aw * norm.ppf(u[:, 7]))

        return {
            "margin": sim_margin,
            "total": sim_total,
            "home_qb_pass": sim_hq,
            "away_qb_pass": sim_aq,
            "home_rb_rush": sim_hr,
            "away_rb_rush": sim_ar,
            "home_wr_rec": sim_hw,
            "away_wr_rec": sim_aw,
        }

    def evaluate_sgp(
        self,
        legs: list[SGPLeg],
        sim_draws: dict[str, np.ndarray],
        retail_vig: float = 0.18,
    ) -> dict[str, Any]:
        """Evaluate joint probability, retail price, and expected value for an arbitrary SGP configuration."""
        if not legs:
            raise ValueError("SGP requires at least 1 leg.")

        leg_covers = []
        indep_probs = []
        leg_details = []

        for leg in legs:
            sim_series = sim_draws.get(leg.target_var)
            if sim_series is None:
                raise KeyError(f"Variable {leg.target_var} not found in simulation draws.")

            direction = leg.direction.upper()
            if direction in ("OVER", "HOME_COVER"):
                covered = sim_series > leg.line
            elif direction in ("UNDER", "AWAY_COVER"):
                covered = sim_series < leg.line
            else:
                raise ValueError(f"Unknown direction '{leg.direction}'. Must be OVER/UNDER/HOME_COVER/AWAY_COVER.")

            leg_covers.append(covered)
            p_leg = float(np.mean(covered))
            indep_probs.append(p_leg)

            leg_details.append({
                "leg_id": leg.leg_id,
                "description": leg.description,
                "target_var": leg.target_var,
                "direction": leg.direction,
                "line": leg.line,
                "marginal_prob": round(p_leg, 4),
                "marginal_fair_odds": prob_to_american_odds(p_leg),
            })

        # True joint coverage across all legs
        joint_mask = np.logical_and.reduce(leg_covers)
        fair_joint_prob = float(np.mean(joint_mask))
        naive_indep_prob = float(np.prod(indep_probs))

        # Correlation lift
        lift = fair_joint_prob / max(1e-6, naive_indep_prob)
        fair_dec = 1.0 / max(1e-6, fair_joint_prob)
        fair_american = prob_to_american_odds(fair_joint_prob)

        # Retail sportsbooks price SGPs by compounding individual leg prices and adding a heavy parlay margin (~15-22%)
        # Dampened independence payout: Product of fair prices with retail vig subtraction
        retail_dec = float(np.prod([american_to_decimal_odds(leg.retail_odds) for leg in legs]) * (1.0 - retail_vig))
        # Ensure retail multiplier does not fall below 1.0
        retail_dec = max(1.05, retail_dec)
        retail_american = int(round((retail_dec - 1.0) * 100.0)) if retail_dec >= 2.0 else int(round(-100.0 / (retail_dec - 1.0)))

        # Expected Value: EV% = (P_fair * Dec_retail - 1) * 100
        ev_pct = (fair_joint_prob * retail_dec - 1.0) * 100.0

        if ev_pct >= 5.0:
            rating = "STRONG +EV SYNDICATE EXPLOIT"
        elif ev_pct >= 2.0:
            rating = "MODERATE +EV"
        elif ev_pct >= 0.0:
            rating = "NEUTRAL EDGE"
        else:
            rating = "-EV RETAIL TRAP"

        return {
            "legs_count": len(legs),
            "fair_joint_prob": round(fair_joint_prob, 4),
            "naive_indep_prob": round(naive_indep_prob, 4),
            "correlation_lift": round(lift, 3),
            "fair_decimal_multiplier": round(fair_dec, 2),
            "fair_american_odds": fair_american,
            "retail_decimal_multiplier": round(retail_dec, 2),
            "retail_american_odds": retail_american,
            "ev_pct": round(ev_pct, 2),
            "edge_rating": rating,
            "legs": leg_details,
        }

    def generate_institutional_scripts(
        self,
        game_context: dict[str, Any],
        sim_draws: dict[str, np.ndarray],
    ) -> list[SGPRecommendation]:
        """Generate and evaluate institutional 2-leg, 3-leg, and 4-leg game script archetypes."""
        recommendations: list[SGPRecommendation] = []
        gid = str(game_context.get("game_id", "GAME"))
        home = str(game_context.get("home_team", "HOME"))
        away = str(game_context.get("away_team", "AWAY"))
        mkt_spread = float(game_context.get("market_spread", 0.0))
        mkt_total = float(game_context.get("market_total", 45.0))

        h_qb_name = str(game_context.get("home_qb_name", f"{home} QB"))
        a_qb_name = str(game_context.get("away_qb_name", f"{away} QB"))
        h_rb_name = str(game_context.get("home_rb_name", f"{home} RB1"))
        h_wr_name = str(game_context.get("home_wr_name", f"{home} WR1"))

        # Baseline benchmark lines (e.g. median projections rounded to 0.5)
        hq_line = round(float(game_context.get("home_qb_pass", 240.0))) - 0.5
        aq_line = round(float(game_context.get("away_qb_pass", 240.0))) - 0.5
        hr_line = round(float(game_context.get("home_rb_rush", 65.0))) - 0.5
        hw_line = round(float(game_context.get("home_wr_rec", 65.0))) - 0.5

        # -------------------------------------------------------------
        # SCRIPT A: HOME BLOWOUT
        # (Home Cover + Over Total + Home RB Over Rush + Away QB Over Pass)
        # Game Script Theory: Home builds an early lead (Over), runs the ball with RB1 to close out (+0.358 corr),
        # while Away is forced into negative pass script (+0.415 total corr, -0.170 margin corr).
        # -------------------------------------------------------------
        leg_h_cover = SGPLeg("HOME_COVER", f"{home} {mkt_spread:+.1f}", "margin", "HOME_COVER", mkt_spread)
        leg_over = SGPLeg("OVER_TOTAL", f"OVER {mkt_total:.1f}", "total", "OVER", mkt_total)
        leg_hr_over = SGPLeg("HOME_RB_OVER", f"{h_rb_name} Over {hr_line:.1f} Rush Yds", "home_rb_rush", "OVER", hr_line)
        leg_aq_over = SGPLeg("AWAY_QB_OVER", f"{a_qb_name} Over {aq_line:.1f} Pass Yds", "away_qb_pass", "OVER", aq_line)

        # 4-Leg Home Blowout
        res_a4 = self.evaluate_sgp([leg_h_cover, leg_over, leg_hr_over, leg_aq_over], sim_draws)
        recommendations.append(SGPRecommendation(
            game_id=gid, matchup=f"{away} @ {home}", script_name="Script A: Home Blowout (4-Leg)",
            **res_a4
        ))

        # 3-Leg Home Blowout (Home Cover + Home RB Over + Away QB Over)
        res_a3 = self.evaluate_sgp([leg_h_cover, leg_hr_over, leg_aq_over], sim_draws)
        recommendations.append(SGPRecommendation(
            game_id=gid, matchup=f"{away} @ {home}", script_name="Script A: Game Script Rush/Pass (3-Leg)",
            **res_a3
        ))

        # 2-Leg Home Lead Correlated Pair (Home Cover + Home RB Over)
        res_a2 = self.evaluate_sgp([leg_h_cover, leg_hr_over], sim_draws)
        recommendations.append(SGPRecommendation(
            game_id=gid, matchup=f"{away} @ {home}", script_name="Script A: Ground Control Pair (2-Leg)",
            **res_a2
        ))

        # -------------------------------------------------------------
        # SCRIPT B: DEFENSIVE SLUGFEST
        # (Under Total + Away Cover + Home QB Under Pass + Away QB Under Pass)
        # Game Script Theory: Low-scoring weather/defensive trench warfare (Under) suppresses QB volume,
        # keeping the underdog within striking distance (Away Cover).
        # -------------------------------------------------------------
        leg_under = SGPLeg("UNDER_TOTAL", f"UNDER {mkt_total:.1f}", "total", "UNDER", mkt_total)
        leg_a_cover = SGPLeg("AWAY_COVER", f"{away} {-mkt_spread:+.1f}", "margin", "AWAY_COVER", mkt_spread)
        leg_hq_under = SGPLeg("HOME_QB_UNDER", f"{h_qb_name} Under {hq_line:.1f} Pass Yds", "home_qb_pass", "UNDER", hq_line)
        leg_aq_under = SGPLeg("AWAY_QB_UNDER", f"{a_qb_name} Under {aq_line:.1f} Pass Yds", "away_qb_pass", "UNDER", aq_line)

        # 4-Leg Slugfest
        res_b4 = self.evaluate_sgp([leg_under, leg_a_cover, leg_hq_under, leg_aq_under], sim_draws)
        recommendations.append(SGPRecommendation(
            game_id=gid, matchup=f"{away} @ {home}", script_name="Script B: Defensive Slugfest (4-Leg)",
            **res_b4
        ))

        # 3-Leg Slugfest (Under + Both QBs Under)
        res_b3 = self.evaluate_sgp([leg_under, leg_hq_under, leg_aq_under], sim_draws)
        recommendations.append(SGPRecommendation(
            game_id=gid, matchup=f"{away} @ {home}", script_name="Script B: Passing Freeze Trio (3-Leg)",
            **res_b3
        ))

        # -------------------------------------------------------------
        # SCRIPT C: HIGH-FLYING SHOOTOUT
        # (Over Total + Both QBs Over Pass + Home Primary WR Over Rec)
        # Game Script Theory: Relentless pace pushes total Over (+0.402/+0.415 corr with QBs),
        # which heavily fuels primary WR1 yardage (+0.532 corr).
        # -------------------------------------------------------------
        leg_hq_over = SGPLeg("HOME_QB_OVER", f"{h_qb_name} Over {hq_line:.1f} Pass Yds", "home_qb_pass", "OVER", hq_line)
        leg_hw_over = SGPLeg("HOME_WR_OVER", f"{h_wr_name} Over {hw_line:.1f} Rec Yds", "home_wr_rec", "OVER", hw_line)

        # 4-Leg Shootout
        res_c4 = self.evaluate_sgp([leg_over, leg_hq_over, leg_aq_over, leg_hw_over], sim_draws)
        recommendations.append(SGPRecommendation(
            game_id=gid, matchup=f"{away} @ {home}", script_name="Script C: High-Flying Shootout (4-Leg)",
            **res_c4
        ))

        # 2-Leg Stack (Home QB Over Pass + Home WR1 Over Rec)
        res_c2 = self.evaluate_sgp([leg_hq_over, leg_hw_over], sim_draws)
        recommendations.append(SGPRecommendation(
            game_id=gid, matchup=f"{away} @ {home}", script_name="Script C: QB-WR Primary Stack (2-Leg)",
            **res_c2
        ))

        return recommendations


def _sf(val, default: float) -> float:
    if val is None or pd.isna(val):
        return float(default)
    return float(val)


def scan_sgp_opportunities(
    min_ev_pct: float = 2.0,
    output_path: Path | None = None,
    n_sims: int = 25_000,
) -> dict[str, Any]:
    """Scan all upcoming games from Stage 2/3 reports, compute correlated SGPs, and export top +EV plays."""
    ensure_dirs()
    preds_file = REPORTS_DIR / "predictions.json"
    props_file = REPORTS_DIR / "player_projections.json"

    if not preds_file.exists():
        return {"scanned_games": 0, "qualified_sgps": 0, "opportunities": [], "detail": "Missing predictions.json"}

    predictions = json.loads(preds_file.read_text(encoding="utf-8"))
    projections = json.loads(props_file.read_text(encoding="utf-8")) if props_file.exists() else []

    engine = CorrelatedSGPEngine(n_sims=n_sims, df=7.0)
    all_recommendations: list[SGPRecommendation] = []

    for game in predictions:
        if game.get("market_spread") is None or game.get("market_total") is None:
            continue
        gid = game["game_id"]
        home = game["home_team"]
        away = game["away_team"]

        # Find top offensive skill players for this game
        game_props = [p for p in projections if p.get("game_id") == gid]

        # Top QB per team
        h_qbs = sorted([p for p in game_props if p.get("team") == home and p.get("position") == "QB"], key=lambda x: x.get("proj_passing_yards", 0.0), reverse=True)
        a_qbs = sorted([p for p in game_props if p.get("team") == away and p.get("position") == "QB"], key=lambda x: x.get("proj_passing_yards", 0.0), reverse=True)

        # Top RB per team
        h_rbs = sorted([p for p in game_props if p.get("team") == home and p.get("position") == "RB"], key=lambda x: x.get("proj_rushing_yards", 0.0), reverse=True)
        a_rbs = sorted([p for p in game_props if p.get("team") == away and p.get("position") == "RB"], key=lambda x: x.get("proj_rushing_yards", 0.0), reverse=True)

        # Top WR per team
        h_wrs = sorted([p for p in game_props if p.get("team") == home and p.get("position") == "WR"], key=lambda x: x.get("proj_receiving_yards", 0.0), reverse=True)
        a_wrs = sorted([p for p in game_props if p.get("team") == away and p.get("position") == "WR"], key=lambda x: x.get("proj_receiving_yards", 0.0), reverse=True)

        hq = h_qbs[0] if h_qbs else {}
        aq = a_qbs[0] if a_qbs else {}
        hr = h_rbs[0] if h_rbs else {}
        ar = a_rbs[0] if a_rbs else {}
        hw = h_wrs[0] if h_wrs else {}
        aw = a_wrs[0] if a_wrs else {}

        game_ctx = {
            "game_id": gid,
            "home_team": home,
            "away_team": away,
            "pred_margin": _sf(game.get("pred_margin"), 0.0),
            "sigma_margin": _sf(game.get("pred_sigma_margin"), 13.3),
            "pred_total": _sf(game.get("pred_total"), 45.0),
            "sigma_total": _sf(game.get("pred_sigma_total"), 13.5),
            "market_spread": _sf(game.get("market_spread"), 0.0),
            "market_total": _sf(game.get("market_total"), 45.0),
            "home_qb_name": hq.get("player_name", f"{home} QB"),
            "home_qb_pass": _sf(hq.get("proj_passing_yards"), 240.0),
            "home_qb_pass_p10": hq.get("proj_passing_yards_p10"),
            "home_qb_pass_p90": hq.get("proj_passing_yards_p90"),
            "away_qb_name": aq.get("player_name", f"{away} QB"),
            "away_qb_pass": _sf(aq.get("proj_passing_yards"), 240.0),
            "away_qb_pass_p10": aq.get("proj_passing_yards_p10"),
            "away_qb_pass_p90": aq.get("proj_passing_yards_p90"),
            "home_rb_name": hr.get("player_name", f"{home} RB1"),
            "home_rb_rush": _sf(hr.get("proj_rushing_yards"), 65.0),
            "home_rb_rush_p10": hr.get("proj_rushing_yards_p10"),
            "home_rb_rush_p90": hr.get("proj_rushing_yards_p90"),
            "away_rb_name": ar.get("player_name", f"{away} RB1"),
            "away_rb_rush": _sf(ar.get("proj_rushing_yards"), 65.0),
            "away_rb_rush_p10": ar.get("proj_rushing_yards_p10"),
            "away_rb_rush_p90": ar.get("proj_rushing_yards_p90"),
            "home_wr_name": hw.get("player_name", f"{home} WR1"),
            "home_wr_rec": _sf(hw.get("proj_receiving_yards"), 65.0),
            "home_wr_rec_p10": hw.get("proj_receiving_yards_p10"),
            "home_wr_rec_p90": hw.get("proj_receiving_yards_p90"),
            "away_wr_name": aw.get("player_name", f"{away} WR1"),
            "away_wr_rec": _sf(aw.get("proj_receiving_yards"), 65.0),
            "away_wr_rec_p10": aw.get("proj_receiving_yards_p10"),
            "away_wr_rec_p90": aw.get("proj_receiving_yards_p90"),
        }

        sim_draws = engine.simulate_game(game_ctx)
        scripts = engine.generate_institutional_scripts(game_ctx, sim_draws)
        all_recommendations.extend(scripts)

    # Filter to +EV opportunities and sort by EV%
    qualified = [r for r in all_recommendations if r.ev_pct >= min_ev_pct]
    qualified.sort(key=lambda x: x.ev_pct, reverse=True)

    result_dict = {
        "engine": "High-Dimensional Student-t Copula (df=7.0)",
        "simulation_paths_per_game": n_sims,
        "scanned_games": len(predictions),
        "total_sgps_evaluated": len(all_recommendations),
        "qualified_plus_ev_sgps": len(qualified),
        "min_ev_pct_filter": min_ev_pct,
        "top_opportunities": [asdict(r) for r in qualified],
    }

    out_file = output_path or (REPORTS_DIR / "sgp_opportunities.json")
    out_file.write_text(json.dumps(result_dict, indent=2), encoding="utf-8")
    return result_dict
