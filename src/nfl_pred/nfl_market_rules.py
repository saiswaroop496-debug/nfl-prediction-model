"""1xBet & sportsbook NFL settlement-convention registry. Fail-closed on unknown markets."""

from __future__ import annotations

INCLUDES_OT = "includes_ot"
REG_ONLY = "regulation_only"
UNKNOWN = "unknown"

RULES: dict[str, str] = {
    # NFL full-game lines & player props include overtime on standard/1xBet rules
    "h2h": INCLUDES_OT,
    "winner_2way": INCLUDES_OT,
    "moneyline": INCLUDES_OT,
    "spread": INCLUDES_OT,
    "handicap": INCLUDES_OT,
    "total": INCLUDES_OT,
    "player_passing_yards": INCLUDES_OT,
    "player_passing_tds": INCLUDES_OT,
    "player_rushing_yards": INCLUDES_OT,
    "player_receiving_yards": INCLUDES_OT,
    "player_receptions": INCLUDES_OT,
    "player_fantasy_points_ppr": INCLUDES_OT,
    # 1xBet / European 3-way Regular Time ("X" = OT occurs) & quarter/half markets exclude OT
    "1x2_regular_time": REG_ONLY,
    "winner_regular_time": REG_ONLY,
    "draw_regular_time": REG_ONLY,
    "total_regular_time": REG_ONLY,
    "handicap_regular_time": REG_ONLY,
    "spread_regular_time": REG_ONLY,
    "q4_total": REG_ONLY,
    "q4_handicap": REG_ONLY,
    "1h_total": REG_ONLY,
    "1h_handicap": REG_ONLY,
}


def resolve_rule(market_key: str) -> str:
    """Resolve settlement convention for an NFL market key."""
    return RULES.get(str(market_key or "").strip().lower(), UNKNOWN)


def assert_rule_known(market_key: str) -> str:
    """Fail-closed guard: raise PermissionError on unverified NFL settlement rules."""
    r = resolve_rule(market_key)
    if r == UNKNOWN:
        raise PermissionError(
            f"UNKNOWN_NFL_SETTLEMENT_RULE: '{market_key}'. "
            "Verify the sportsbook/1xBet header (incl. OT vs Regulation Time), add it to RULES, then retry."
        )
    return r


def model_prob_for_market(
    market_key: str,
    *,
    p_reg: float | None,
    p_with_ot: float | None,
) -> float:
    """Select the probability strictly matching the market settlement period.

    Caller must supply BOTH probabilities so regulation-only markets never silently
    fall back to OT-inclusive forecasts.
    """
    r = assert_rule_known(market_key)
    if p_reg is None or p_with_ot is None:
        raise ValueError("Both regulation-only (p_reg) and with-OT (p_with_ot) probabilities are required.")
    return float(p_reg) if r == REG_ONLY else float(p_with_ot)


def draw_prob_regular_time(p_ot: float) -> float:
    """1xBet 3-way Regular Time 'X' wins whenever the game reaches overtime (tied at 60:00)."""
    return max(0.0, min(1.0, float(p_ot)))
