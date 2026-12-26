"""Unit tests for Hyper-Local Stadium Micro-Climate & Free NWS METAR Weather Engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nfl_pred.config import ALL_TEAMS, REPORTS_DIR
from nfl_pred.weather_metar import (
    STADIUM_PROFILES,
    MetarObservation,
    compute_air_density,
    compute_density_altitude,
    compute_predictive_adjustments,
    compute_wind_components,
    decide_retractable_roof,
    evaluate_stadium_weather,
    export_stadium_weather_impact,
    fetch_nws_metar,
    get_fallback_observation,
    scan_all_stadiums_weather,
)


def test_stadium_profiles_completeness():
    """Verify all 32 NFL teams have valid stadium profiles and METAR station codes."""
    assert len(STADIUM_PROFILES) == 32
    for team in ALL_TEAMS:
        assert team in STADIUM_PROFILES
        profile = STADIUM_PROFILES[team]
        assert profile.team == team
        assert profile.metar_station.startswith("K")
        assert len(profile.metar_station) == 4
        assert profile.roof_type in ("open", "dome", "retractable")
        assert profile.elevation_ft >= 0.0
        assert 20.0 <= profile.latitude <= 50.0
        assert -130.0 <= profile.longitude <= -65.0


def test_aerodynamic_density_physics():
    """Verify air density calculations match physics standards (thinner air in Denver)."""
    # Sea-level standard: 59°F (15°C) at 29.92 inHg
    sea_dens, sea_rel = compute_air_density(temp_f=59.0, elevation_ft=0.0, pressure_inhg=29.92)
    assert 1.20 <= sea_dens <= 1.25
    assert pytest.approx(1.0, abs=0.02) == sea_rel

    # Denver Mile High: 5,280 ft
    den_dens, den_rel = compute_air_density(temp_f=59.0, elevation_ft=5280.0, pressure_inhg=29.92)
    assert den_dens < sea_dens
    # Denver air is ~15-18% thinner
    assert 0.80 <= den_rel <= 0.86

    # Density altitude
    da_sea = compute_density_altitude(elevation_ft=0.0, temp_f=59.0)
    da_den = compute_density_altitude(elevation_ft=5280.0, temp_f=85.0)  # Hot day in Denver
    assert da_den > 7000.0


def test_wind_tunnel_components():
    """Verify gust weighting and directional decomposition."""
    eff, cross, head = compute_wind_components(
        sustained_mph=15.0,
        gust_mph=25.0,
        wind_dir_deg=90.0,  # East wind
        stadium_azimuth_deg=0.0,  # North-South stadium
    )
    # Gust-weighted effective wind
    assert eff > 15.0
    # East wind on North-South stadium is 100% crosswind
    assert pytest.approx(eff, abs=0.1) == cross
    assert pytest.approx(0.0, abs=0.1) == head


def test_retractable_roof_decisions():
    """Verify retractable roofs close during rain or extreme temperatures."""
    profile_dal = STADIUM_PROFILES["DAL"]

    # Ideal conditions: 70°F, 6 mph, no rain -> Open
    status, closed = decide_retractable_roof(profile_dal, temp_f=70.0, wind_speed_mph=6.0, precip_type="none")
    assert status == "open"
    assert closed is False

    # Rain -> Closed
    status_rain, closed_rain = decide_retractable_roof(profile_dal, temp_f=70.0, wind_speed_mph=6.0, precip_type="rain")
    assert status_rain == "closed"
    assert closed_rain is True

    # Extreme heat (95°F) -> Closed
    status_hot, closed_hot = decide_retractable_roof(profile_dal, temp_f=95.0, wind_speed_mph=6.0, precip_type="none")
    assert status_hot == "closed"
    assert closed_hot is True


def test_dome_neutralization():
    """Fixed domes must always have 0.0 weather penalty, 0.0 CPOE penalty, and 1.0 turnover mult."""
    for dome_team in ("DET", "MIN", "NO", "LV", "LAR", "LAC"):
        adj = evaluate_stadium_weather(dome_team)
        assert adj.is_dome_or_closed is True
        assert adj.weather_total_penalty_pts == 0.0
        assert adj.deep_pass_cpoe_penalty == 0.0
        assert adj.field_goal_range_penalty == 0.0
        assert adj.turnover_risk_multiplier == 1.0


def test_extreme_weather_impacts():
    """Simulate Highmark Stadium (BUF) in blizzard conditions: 20°F, 24 mph wind, 35 mph gusts, snow."""
    profile_buf = STADIUM_PROFILES["BUF"]
    blizzard_obs = MetarObservation(
        station_id="KBUF",
        timestamp="TEST_BLIZZARD",
        temp_f=20.0,
        temp_c=-6.7,
        dewpoint_f=18.0,
        humidity_pct=90.0,
        wind_speed_mph=24.0,
        wind_gust_mph=35.0,
        wind_direction_deg=260.0,
        pressure_inhg=29.70,
        precipitation_type="snow",
        is_live_nws=False,
    )

    adj = compute_predictive_adjustments(profile_buf, blizzard_obs)
    assert adj.is_dome_or_closed is False
    # Major total penalty (wind + cold + snow)
    assert adj.weather_total_penalty_pts >= 5.0
    # Significant deep pass completion drop
    assert adj.deep_pass_cpoe_penalty <= -0.08
    # Kicking distance impairment
    assert adj.field_goal_range_penalty < -0.15
    # High turnover risk
    assert adj.turnover_risk_multiplier >= 1.30
    assert adj.game_script_tilt == "rush_heavy"


def test_export_stadium_weather_impact(tmp_path: Path):
    """Verify exporting weather report produces valid JSON matching schema."""
    out_file = tmp_path / "stadium_weather_impact.json"
    report = export_stadium_weather_impact(output_path=out_file)

    assert out_file.exists()
    assert report["generated_venues_count"] == 32
    assert report["open_venues_count"] > 0
    assert report["domes_or_closed_count"] > 0
    assert "maximum_total_penalty_venue" in report

    with open(out_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data["venues"]) == 32
    assert data["venues"][0]["team"] in ALL_TEAMS
