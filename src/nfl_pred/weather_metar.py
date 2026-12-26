"""Hyper-Local Stadium Micro-Climate & Free NWS METAR Weather Engine.

Provides NOAA/NWS METAR reporting station mapping for all 30 NFL venues (32 teams),
aerodynamic air density modeling, wind-tunnel & gust physics, and predictive football
impact adjustments (game totals, deep pass CPOE, field goal range, turnover risk).
"""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from nfl_pred.config import ALL_TEAMS, REPORTS_DIR, normalize_team

# Sea-level standard air density in kg/m^3 (ISA: 15°C / 59°F at 1013.25 hPa)
STANDARD_AIR_DENSITY_KG_M3 = 1.2250
# Specific gas constant for dry air in J/(kg·K)
R_SPECIFIC_DRY_AIR = 287.058


@dataclass(frozen=True)
class StadiumWeatherProfile:
    team: str
    stadium_name: str
    city: str
    state: str
    roof_type: str  # "open", "dome", "retractable"
    metar_station: str  # Primary NOAA/NWS METAR station code
    elevation_ft: float
    latitude: float
    longitude: float
    orientation_deg: float  # Long-axis field azimuth (degrees clockwise from North)
    wind_tunnel_risk: str  # "high", "moderate", "low"
    micro_climate_notes: str


@dataclass
class MetarObservation:
    station_id: str
    timestamp: str
    temp_f: float
    temp_c: float
    dewpoint_f: float | None
    humidity_pct: float | None
    wind_speed_mph: float
    wind_gust_mph: float
    wind_direction_deg: float | None
    pressure_inhg: float
    precipitation_type: str  # "none", "rain", "heavy_rain", "snow", "sleet"
    is_live_nws: bool


@dataclass
class AerodynamicProfile:
    air_density_kg_m3: float
    relative_density: float  # Relative to sea-level ISA (1.225 kg/m^3)
    density_altitude_ft: float
    effective_wind_mph: float  # Gust-weighted effective velocity
    crosswind_mph: float
    headwind_mph: float


@dataclass
class PredictiveWeatherAdjustment:
    team: str
    stadium_name: str
    roof_status: str  # "dome", "closed", "open"
    is_dome_or_closed: bool
    weather_total_penalty_pts: float
    deep_pass_cpoe_penalty: float
    field_goal_range_penalty: float
    turnover_risk_multiplier: float
    game_script_tilt: str  # "neutral", "rush_heavy", "deep_pass_suppressed", "high_scoring"
    aerodynamics: AerodynamicProfile
    observation: MetarObservation
    summary: str


# Exhaustive stadium-to-METAR mapping for all 30 NFL venues (32 teams)
STADIUM_PROFILES: dict[str, StadiumWeatherProfile] = {
    "ARI": StadiumWeatherProfile(
        team="ARI",
        stadium_name="State Farm Stadium",
        city="Glendale",
        state="AZ",
        roof_type="retractable",
        metar_station="KLUF",  # Luke Air Force Base (Glendale)
        elevation_ft=1070.0,
        latitude=33.5276,
        longitude=-112.2626,
        orientation_deg=345.0,
        wind_tunnel_risk="low",
        micro_climate_notes="Retractable roof typically closed if temp > 84°F or < 55°F or rain.",
    ),
    "ATL": StadiumWeatherProfile(
        team="ATL",
        stadium_name="Mercedes-Benz Stadium",
        city="Atlanta",
        state="GA",
        roof_type="retractable",
        metar_station="KATL",  # Hartsfield-Jackson Atlanta Intl
        elevation_ft=1050.0,
        latitude=33.7554,
        longitude=-84.4006,
        orientation_deg=0.0,
        wind_tunnel_risk="low",
        micro_climate_notes="Retractable petal roof; closed during rain, excessive heat, or cold.",
    ),
    "BAL": StadiumWeatherProfile(
        team="BAL",
        stadium_name="M&T Bank Stadium",
        city="Baltimore",
        state="MD",
        roof_type="open",
        metar_station="KBWI",  # Baltimore/Washington Intl
        elevation_ft=30.0,
        latitude=39.2780,
        longitude=-76.6227,
        orientation_deg=340.0,
        wind_tunnel_risk="moderate",
        micro_climate_notes="Chesapeake Bay proximity can channel gusty fall/winter winds.",
    ),
    "BUF": StadiumWeatherProfile(
        team="BUF",
        stadium_name="Highmark Stadium",
        city="Orchard Park",
        state="NY",
        roof_type="open",
        metar_station="KBUF",  # Buffalo Niagara Intl
        elevation_ft=725.0,
        latitude=42.7738,
        longitude=-78.7870,
        orientation_deg=55.0,
        wind_tunnel_risk="high",
        micro_climate_notes="Extreme lake-effect snow squalls, brutal sustained winds off Lake Erie.",
    ),
    "CAR": StadiumWeatherProfile(
        team="CAR",
        stadium_name="Bank of America Stadium",
        city="Charlotte",
        state="NC",
        roof_type="open",
        metar_station="KCLT",  # Charlotte Douglas Intl
        elevation_ft=730.0,
        latitude=35.2258,
        longitude=-80.8528,
        orientation_deg=335.0,
        wind_tunnel_risk="low",
        micro_climate_notes="Piedmont region; moderate weather with occasional late-season cold rain.",
    ),
    "CHI": StadiumWeatherProfile(
        team="CHI",
        stadium_name="Soldier Field",
        city="Chicago",
        state="IL",
        roof_type="open",
        metar_station="KMDW",  # Chicago Midway Airport
        elevation_ft=590.0,
        latitude=41.8623,
        longitude=-87.6167,
        orientation_deg=350.0,
        wind_tunnel_risk="high",
        micro_climate_notes="Lake Michigan shoreline creates notorious swirling crosswinds and bitter wind chills.",
    ),
    "CIN": StadiumWeatherProfile(
        team="CIN",
        stadium_name="Paycor Stadium",
        city="Cincinnati",
        state="OH",
        roof_type="open",
        metar_station="KLUK",  # Cincinnati Municipal Airport Lunken Field
        elevation_ft=490.0,
        latitude=39.0954,
        longitude=-84.5160,
        orientation_deg=355.0,
        wind_tunnel_risk="moderate",
        micro_climate_notes="Ohio River basin funnels winter river breezes and damp cold.",
    ),
    "CLE": StadiumWeatherProfile(
        team="CLE",
        stadium_name="Huntington Bank Field",
        city="Cleveland",
        state="OH",
        roof_type="open",
        metar_station="KBKL",  # Burke Lakefront Airport (direct shoreline)
        elevation_ft=580.0,
        latitude=41.5061,
        longitude=-81.6995,
        orientation_deg=330.0,
        wind_tunnel_risk="high",
        micro_climate_notes="Built directly on Lake Erie; severe cross-lake wind gusts and lake-effect precipitation.",
    ),
    "DAL": StadiumWeatherProfile(
        team="DAL",
        stadium_name="AT&T Stadium",
        city="Arlington",
        state="TX",
        roof_type="retractable",
        metar_station="KGKY",  # Arlington Municipal Airport
        elevation_ft=610.0,
        latitude=32.7473,
        longitude=-97.0945,
        orientation_deg=65.0,
        wind_tunnel_risk="low",
        micro_climate_notes="Retractable roof & end-zone doors; closed in high wind or heat/rain.",
    ),
    "DEN": StadiumWeatherProfile(
        team="DEN",
        stadium_name="Empower Field at Mile High",
        city="Denver",
        state="CO",
        roof_type="open",
        metar_station="KBKF",  # Buckley Space Force Base / Denver
        elevation_ft=5280.0,
        latitude=39.7439,
        longitude=-105.0201,
        orientation_deg=350.0,
        wind_tunnel_risk="moderate",
        micro_climate_notes="Thin mile-high air (~17% lower density); boosts FG range +4 yards and kickoff distance.",
    ),
    "DET": StadiumWeatherProfile(
        team="DET",
        stadium_name="Ford Field",
        city="Detroit",
        state="MI",
        roof_type="dome",
        metar_station="KDET",  # Coleman A. Young Municipal Airport
        elevation_ft=600.0,
        latitude=42.3400,
        longitude=-83.0456,
        orientation_deg=45.0,
        wind_tunnel_risk="low",
        micro_climate_notes="Fixed indoor dome. Completely weather-neutral.",
    ),
    "GB": StadiumWeatherProfile(
        team="GB",
        stadium_name="Lambeau Field",
        city="Green Bay",
        state="WI",
        roof_type="open",
        metar_station="KGRB",  # Green Bay Austin Straubel Intl
        elevation_ft=640.0,
        latitude=44.5013,
        longitude=-88.0622,
        orientation_deg=355.0,
        wind_tunnel_risk="high",
        micro_climate_notes="The Frozen Tundra; sub-zero winter temperatures, stiff winds off Green Bay, hardened footballs.",
    ),
    "HOU": StadiumWeatherProfile(
        team="HOU",
        stadium_name="NRG Stadium",
        city="Houston",
        state="TX",
        roof_type="retractable",
        metar_station="KHOU",  # William P. Hobby Airport
        elevation_ft=50.0,
        latitude=29.6847,
        longitude=-95.4107,
        orientation_deg=350.0,
        wind_tunnel_risk="low",
        micro_climate_notes="Retractable fabric roof; kept closed for 90%+ of games due to heat, humidity or rain.",
    ),
    "IND": StadiumWeatherProfile(
        team="IND",
        stadium_name="Lucas Oil Stadium",
        city="Indianapolis",
        state="IN",
        roof_type="retractable",
        metar_station="KIND",  # Indianapolis Intl Airport
        elevation_ft=715.0,
        latitude=39.7601,
        longitude=-86.1639,
        orientation_deg=345.0,
        wind_tunnel_risk="low",
        micro_climate_notes="Retractable roof & massive window wall; open when 60-80°F and dry.",
    ),
    "JAX": StadiumWeatherProfile(
        team="JAX",
        stadium_name="EverBank Stadium",
        city="Jacksonville",
        state="FL",
        roof_type="open",
        metar_station="KCRG",  # Jacksonville Executive at Craig
        elevation_ft=20.0,
        latitude=30.3239,
        longitude=-81.6373,
        orientation_deg=340.0,
        wind_tunnel_risk="moderate",
        micro_climate_notes="Sub-tropical heat and humidity early season; coastal Atlantic gusts.",
    ),
    "KC": StadiumWeatherProfile(
        team="KC",
        stadium_name="GEHA Field at Arrowhead Stadium",
        city="Kansas City",
        state="MO",
        roof_type="open",
        metar_station="KMKC",  # Charles B. Wheeler Downtown Airport
        elevation_ft=820.0,
        latitude=39.0489,
        longitude=-94.4839,
        orientation_deg=345.0,
        wind_tunnel_risk="high",
        micro_climate_notes="Open bowl design catches gusty Midwestern prairie crosswinds; brutal December/January cold.",
    ),
    "LAC": StadiumWeatherProfile(
        team="LAC",
        stadium_name="SoFi Stadium",
        city="Inglewood",
        state="CA",
        roof_type="dome",  # Fixed ETFE canopy with open ends; essentially indoor windless conditions
        metar_station="KLAX",  # Los Angeles Intl Airport
        elevation_ft=120.0,
        latitude=33.9535,
        longitude=-118.3392,
        orientation_deg=340.0,
        wind_tunnel_risk="low",
        micro_climate_notes="Canopy shield completely protects playing field from wind, rain, and solar glare.",
    ),
    "LAR": StadiumWeatherProfile(
        team="LAR",
        stadium_name="SoFi Stadium",
        city="Inglewood",
        state="CA",
        roof_type="dome",
        metar_station="KLAX",
        elevation_ft=120.0,
        latitude=33.9535,
        longitude=-118.3392,
        orientation_deg=340.0,
        wind_tunnel_risk="low",
        micro_climate_notes="Shared with LAC; protected microclimate under transparent canopy.",
    ),
    "LV": StadiumWeatherProfile(
        team="LV",
        stadium_name="Allegiant Stadium",
        city="Las Vegas",
        state="NV",
        roof_type="dome",
        metar_station="KLAS",  # Harry Reid Intl Airport
        elevation_ft=2170.0,
        latitude=36.0909,
        longitude=-115.1833,
        orientation_deg=355.0,
        wind_tunnel_risk="low",
        micro_climate_notes="Fully climate-controlled dome with translucent roof and roll-in natural grass tray.",
    ),
    "MIA": StadiumWeatherProfile(
        team="MIA",
        stadium_name="Hard Rock Stadium",
        city="Miami Gardens",
        state="FL",
        roof_type="open",  # Open field with spectator canopy
        metar_station="KOPF",  # Miami-Opa Locka Executive Airport
        elevation_ft=10.0,
        latitude=25.9580,
        longitude=-80.2389,
        orientation_deg=345.0,
        wind_tunnel_risk="moderate",
        micro_climate_notes="Oppressive early-season heat/humidity; field is open to sudden tropical downpours.",
    ),
    "MIN": StadiumWeatherProfile(
        team="MIN",
        stadium_name="U.S. Bank Stadium",
        city="Minneapolis",
        state="MN",
        roof_type="dome",
        metar_station="KMSP",  # Minneapolis-St. Paul Intl Airport
        elevation_ft=840.0,
        latitude=44.9736,
        longitude=-93.2575,
        orientation_deg=315.0,
        wind_tunnel_risk="low",
        micro_climate_notes="Fixed ETFE clear roof dome; completely immune to Minnesota winter subzero blizzards.",
    ),
    "NE": StadiumWeatherProfile(
        team="NE",
        stadium_name="Gillette Stadium",
        city="Foxborough",
        state="MA",
        roof_type="open",
        metar_station="KOWD",  # Norwood Memorial Airport
        elevation_ft=260.0,
        latitude=42.0909,
        longitude=-71.2643,
        orientation_deg=340.0,
        wind_tunnel_risk="high",
        micro_climate_notes="Nor'easter coastal winds, cold sleet, and swirling gusts in lighthouse/open end.",
    ),
    "NO": StadiumWeatherProfile(
        team="NO",
        stadium_name="Caesars Superdome",
        city="New Orleans",
        state="LA",
        roof_type="dome",
        metar_station="KMSY",  # Louis Armstrong New Orleans Intl
        elevation_ft=10.0,
        latitude=29.9511,
        longitude=-90.0812,
        orientation_deg=350.0,
        wind_tunnel_risk="low",
        micro_climate_notes="Historic closed dome. Perfect 72°F neutral passing environment.",
    ),
    "NYG": StadiumWeatherProfile(
        team="NYG",
        stadium_name="MetLife Stadium",
        city="East Rutherford",
        state="NJ",
        roof_type="open",
        metar_station="KTEB",  # Teterboro Airport (1.5 mi away in Meadowlands)
        elevation_ft=10.0,
        latitude=40.8128,
        longitude=-74.0742,
        orientation_deg=340.0,
        wind_tunnel_risk="high",
        micro_climate_notes="Meadowlands marshland creates swirling multi-directional winds and chilly damp conditions.",
    ),
    "NYJ": StadiumWeatherProfile(
        team="NYJ",
        stadium_name="MetLife Stadium",
        city="East Rutherford",
        state="NJ",
        roof_type="open",
        metar_station="KTEB",
        elevation_ft=10.0,
        latitude=40.8128,
        longitude=-74.0742,
        orientation_deg=340.0,
        wind_tunnel_risk="high",
        micro_climate_notes="Shared with NYG; same Meadowlands wind tunnel behavior.",
    ),
    "PHI": StadiumWeatherProfile(
        team="PHI",
        stadium_name="Lincoln Financial Field",
        city="Philadelphia",
        state="PA",
        roof_type="open",
        metar_station="KPHL",  # Philadelphia Intl Airport (adjacent to stadium complex)
        elevation_ft=20.0,
        latitude=39.9008,
        longitude=-75.1675,
        orientation_deg=355.0,
        wind_tunnel_risk="high",
        micro_climate_notes="Delaware River winds funnel through open corner plazas.",
    ),
    "PIT": StadiumWeatherProfile(
        team="PIT",
        stadium_name="Acrisure Stadium",
        city="Pittsburgh",
        state="PA",
        roof_type="open",
        metar_station="KAGC",  # Allegheny County Airport
        elevation_ft=730.0,
        latitude=40.4468,
        longitude=-80.0158,
        orientation_deg=340.0,
        wind_tunnel_risk="high",
        micro_climate_notes="Convergence of Allegheny, Monongahela, and Ohio Rivers produces unpredictable gusts at open south end.",
    ),
    "SEA": StadiumWeatherProfile(
        team="SEA",
        stadium_name="Lumen Field",
        city="Seattle",
        state="WA",
        roof_type="open",
        metar_station="KBFI",  # Boeing Field / King County Intl
        elevation_ft=20.0,
        latitude=47.5952,
        longitude=-122.3316,
        orientation_deg=350.0,
        wind_tunnel_risk="moderate",
        micro_climate_notes="Puget Sound moisture, frequent winter drizzle, and gusty north winds through open north end.",
    ),
    "SF": StadiumWeatherProfile(
        team="SF",
        stadium_name="Levi's Stadium",
        city="Santa Clara",
        state="CA",
        roof_type="open",
        metar_station="KSJC",  # San Jose Mineta Intl Airport
        elevation_ft=30.0,
        latitude=37.4032,
        longitude=-121.9698,
        orientation_deg=335.0,
        wind_tunnel_risk="moderate",
        micro_climate_notes="San Francisco Bay sea breeze arrives late afternoon; high sun glare on visitor sideline.",
    ),
    "TB": StadiumWeatherProfile(
        team="TB",
        stadium_name="Raymond James Stadium",
        city="Tampa",
        state="FL",
        roof_type="open",
        metar_station="KTPA",  # Tampa Intl Airport
        elevation_ft=40.0,
        latitude=27.9759,
        longitude=-82.5033,
        orientation_deg=345.0,
        wind_tunnel_risk="moderate",
        micro_climate_notes="Intense heat and humidity in Sept/Oct; sudden afternoon gulf thunderstorm downpours.",
    ),
    "TEN": StadiumWeatherProfile(
        team="TEN",
        stadium_name="Nissan Stadium",
        city="Nashville",
        state="TN",
        roof_type="open",
        metar_station="KBNA",  # Nashville Intl Airport
        elevation_ft=400.0,
        latitude=36.1665,
        longitude=-86.7713,
        orientation_deg=350.0,
        wind_tunnel_risk="moderate",
        micro_climate_notes="Cumberland River basin wind currents; damp cold winter games.",
    ),
    "WAS": StadiumWeatherProfile(
        team="WAS",
        stadium_name="Northwest Stadium",
        city="Landover",
        state="MD",
        roof_type="open",
        metar_station="KADW",  # Andrews Air Force Base
        elevation_ft=200.0,
        latitude=38.9076,
        longitude=-76.8645,
        orientation_deg=345.0,
        wind_tunnel_risk="moderate",
        micro_climate_notes="Open bowl in suburban Maryland; susceptible to cold rain and damp December winds.",
    ),
}


# =====================================================================
# 2. Aerodynamic & Micro-Climate Physics
# =====================================================================

def compute_air_density(
    temp_f: float,
    elevation_ft: float,
    pressure_inhg: float = 29.92,
) -> tuple[float, float]:
    """Calculate local dry air density (kg/m^3) and ratio to standard sea-level ISA (1.225 kg/m^3).

    Uses the ideal gas law with barometric pressure altitude correction:
    rho = P / (R_spec * T_kelvin)
    """
    temp_k = (temp_f - 32.0) * (5.0 / 9.0) + 273.15
    # Convert inHg to Pascals (1 inHg = 3386.389 Pa)
    # Adjust barometric station pressure for stadium elevation if standard altimeter is reported
    pressure_pa = pressure_inhg * 3386.389 * math.pow(1.0 - 2.25577e-5 * (elevation_ft * 0.3048), 5.25588)
    air_density = pressure_pa / (R_SPECIFIC_DRY_AIR * max(temp_k, 230.0))
    relative_density = air_density / STANDARD_AIR_DENSITY_KG_M3
    return float(round(air_density, 4)), float(round(relative_density, 4))


def compute_density_altitude(
    elevation_ft: float,
    temp_f: float,
    pressure_inhg: float = 29.92,
) -> float:
    """Calculate density altitude in feet (the altitude at which air density is equivalent under standard atmosphere)."""
    temp_c = (temp_f - 32.0) * (5.0 / 9.0)
    isa_temp_c = 15.0 - (0.0019812 * elevation_ft)
    pressure_altitude = elevation_ft + (29.92 - pressure_inhg) * 1000.0
    density_alt = pressure_altitude + (118.8 * (temp_c - isa_temp_c))
    return float(round(density_alt, 1))


def compute_wind_components(
    sustained_mph: float,
    gust_mph: float,
    wind_dir_deg: float | None,
    stadium_azimuth_deg: float,
) -> tuple[float, float, float]:
    """Compute effective gust-weighted wind speed and perpendicular crosswind/headwind components."""
    # Peak gusts impart intermittent turbulence that disrupts ball flight trajectories
    effective_wind = sustained_mph + 0.40 * max(0.0, gust_mph - sustained_mph)

    if wind_dir_deg is None:
        # Default to 50% crosswind expectation if direction is calm or variable
        crosswind = effective_wind * 0.707
        headwind = effective_wind * 0.707
    else:
        diff_rad = math.radians((wind_dir_deg - stadium_azimuth_deg) % 360.0)
        crosswind = abs(effective_wind * math.sin(diff_rad))
        headwind = abs(effective_wind * math.cos(diff_rad))

    return float(round(effective_wind, 2)), float(round(crosswind, 2)), float(round(headwind, 2))


def decide_retractable_roof(
    profile: StadiumWeatherProfile,
    temp_f: float,
    wind_speed_mph: float,
    precip_type: str,
) -> tuple[str, bool]:
    """Determine whether a retractable roof will be open or closed at game time.

    Returns:
        (roof_status, is_dome_or_closed)
    """
    if profile.roof_type == "dome":
        return "dome", True
    if profile.roof_type == "open":
        return "open", False

    # Retractable stadium rules (NFL team guidelines):
    # DALLAS: Closed if rain, wind > 15 mph, or temp < 55°F or > 85°F
    # HOUSTON: Closed almost always (>90% closed due to humidity/heat or rain)
    # ATLANTA / IND / ARI: Open only in the sweet spot (60°F - 80°F, dry, calm wind)
    has_precip = precip_type not in ("none", "")
    is_extreme_temp = temp_f < 56.0 or temp_f > 82.0
    is_windy = wind_speed_mph >= 15.0

    if profile.team == "HOU":
        # NRG Stadium rarely opens
        should_close = has_precip or temp_f > 78.0 or temp_f < 65.0 or is_windy
    else:
        should_close = has_precip or is_extreme_temp or is_windy

    return ("closed", True) if should_close else ("open", False)


# =====================================================================
# 3. Predictive Football Impact Adjustments
# =====================================================================

def compute_predictive_adjustments(
    profile: StadiumWeatherProfile,
    obs: MetarObservation,
) -> PredictiveWeatherAdjustment:
    """Calculate point penalty on game total, deep pass CPOE drag, and kicking range impairment."""
    roof_status, is_closed = decide_retractable_roof(
        profile, obs.temp_f, obs.wind_speed_mph, obs.precipitation_type
    )

    eff_wind, crosswind, headwind = compute_wind_components(
        obs.wind_speed_mph, obs.wind_gust_mph, obs.wind_direction_deg, profile.orientation_deg
    )
    air_dens, rel_dens = compute_air_density(obs.temp_f, profile.elevation_ft, obs.pressure_inhg)
    dens_alt = compute_density_altitude(profile.elevation_ft, obs.temp_f, obs.pressure_inhg)

    aero = AerodynamicProfile(
        air_density_kg_m3=air_dens,
        relative_density=rel_dens,
        density_altitude_ft=dens_alt,
        effective_wind_mph=eff_wind,
        crosswind_mph=crosswind,
        headwind_mph=headwind,
    )

    if is_closed:
        # Domes or closed retractable roofs have zero weather penalty
        return PredictiveWeatherAdjustment(
            team=profile.team,
            stadium_name=profile.stadium_name,
            roof_status=roof_status,
            is_dome_or_closed=True,
            weather_total_penalty_pts=0.0,
            deep_pass_cpoe_penalty=0.0,
            field_goal_range_penalty=0.0,
            turnover_risk_multiplier=1.0,
            game_script_tilt="neutral",
            aerodynamics=aero,
            observation=obs,
            summary=f"Controlled environment ({roof_status}). Weather impact neutralized at 0.0 pts.",
        )

    # 1. Weather Penalty on Game Total Points
    # Modern NFL empirical total penalty:
    # - Wind: ~0.35 pts per mph above 10 mph up to 15 mph; ~0.55 pts per mph > 15 mph (capped at 6.0 pts)
    # - Cold: ~0.08 pts per degree below 40°F; ~0.15 pts per degree below 25°F (frozen rock ball)
    # - Precipitation: rain adds 1.25 pts penalty; snow/sleet adds 2.75 pts penalty
    # - Altitude: thin air in Denver (>5,000 ft) reduces drag and adds ~0.8 pts to total when calm
    wind_penalty = 0.0
    if eff_wind > 10.0:
        if eff_wind <= 15.0:
            wind_penalty = (eff_wind - 10.0) * 0.35
        else:
            wind_penalty = (5.0 * 0.35) + (eff_wind - 15.0) * 0.55
    wind_penalty = min(6.0, wind_penalty)

    cold_penalty = 0.0
    if obs.temp_f < 40.0:
        if obs.temp_f >= 25.0:
            cold_penalty = (40.0 - obs.temp_f) * 0.08
        else:
            cold_penalty = (15.0 * 0.08) + (25.0 - obs.temp_f) * 0.16
    cold_penalty = min(4.5, cold_penalty)

    precip_penalty = 0.0
    if obs.precipitation_type in ("rain", "heavy_rain"):
        precip_penalty = 1.30 if obs.precipitation_type == "rain" else 2.50
    elif obs.precipitation_type in ("snow", "sleet"):
        precip_penalty = 2.80

    altitude_bonus = 0.0
    if profile.elevation_ft >= 4500.0 and eff_wind < 14.0 and obs.temp_f > 30.0:
        # Mile-high thin air promotes longer field goals and higher offensive efficiency
        altitude_bonus = 0.85

    net_total_penalty = max(0.0, wind_penalty + cold_penalty + precip_penalty - altitude_bonus)
    net_total_penalty = round(min(8.5, net_total_penalty), 2)

    # 2. Deep Pass CPOE Penalty (>20 Air Yards)
    # Crosswinds and sustained winds > 14 mph severely destabilize the spiral
    deep_pass_cpoe_pen = 0.0
    if eff_wind >= 13.0:
        deep_pass_cpoe_pen -= (eff_wind - 12.0) * 0.0075
    if obs.precipitation_type != "none":
        deep_pass_cpoe_pen -= 0.025
    if obs.temp_f < 32.0:
        deep_pass_cpoe_pen -= (32.0 - obs.temp_f) * 0.001
    deep_pass_cpoe_pen = round(max(-0.16, deep_pass_cpoe_pen), 4)

    # 3. Field Goal Range Penalty (beyond 45 yards)
    # Heavy air (high density), extreme cold, and crosswinds shave effective distance and accuracy
    fg_dist_lost_yards = 0.0
    if eff_wind >= 12.0:
        fg_dist_lost_yards += (eff_wind - 12.0) * 0.35
    if obs.temp_f < 45.0:
        fg_dist_lost_yards += (45.0 - obs.temp_f) * 0.12
    # Denver elevation benefit:
    if profile.elevation_ft >= 2000.0:
        fg_dist_lost_yards -= (profile.elevation_ft / 1000.0) * 0.80

    fg_penalty = -0.035 * max(0.0, fg_dist_lost_yards)
    fg_penalty = round(max(-0.45, min(0.10, fg_penalty)), 3)

    # 4. Turnover Multiplier (fumbles & tipped balls)
    turnover_mult = 1.00
    if obs.precipitation_type != "none":
        turnover_mult += 0.20
    if obs.temp_f < 28.0:
        turnover_mult += 0.12
    if eff_wind >= 16.0:
        turnover_mult += 0.10
    turnover_mult = round(min(1.50, turnover_mult), 2)

    # Game Script Tilt determination
    if net_total_penalty >= 3.0 or eff_wind >= 18.0:
        script = "rush_heavy"
    elif deep_pass_cpoe_pen <= -0.05:
        script = "deep_pass_suppressed"
    elif altitude_bonus > 0.5:
        script = "high_scoring"
    else:
        script = "neutral"

    summary_parts = []
    if wind_penalty > 0.5:
        summary_parts.append(f"Wind {eff_wind:.1f}mph (-{wind_penalty:.1f}pts)")
    if cold_penalty > 0.5:
        summary_parts.append(f"Cold {obs.temp_f:.0f}°F (-{cold_penalty:.1f}pts)")
    if precip_penalty > 0.0:
        summary_parts.append(f"Precip {obs.precipitation_type} (-{precip_penalty:.1f}pts)")
    if altitude_bonus > 0.0:
        summary_parts.append(f"Elevation {profile.elevation_ft:.0f}ft (+{altitude_bonus:.1f}pts)")

    summary_desc = ", ".join(summary_parts) if summary_parts else "Mild / negligible impact"
    summary = f"Open air ({roof_status}): Total penalty -{net_total_penalty:.1f} pts [{summary_desc}]."

    return PredictiveWeatherAdjustment(
        team=profile.team,
        stadium_name=profile.stadium_name,
        roof_status=roof_status,
        is_dome_or_closed=False,
        weather_total_penalty_pts=net_total_penalty,
        deep_pass_cpoe_penalty=deep_pass_cpoe_pen,
        field_goal_range_penalty=fg_penalty,
        turnover_risk_multiplier=turnover_mult,
        game_script_tilt=script,
        aerodynamics=aero,
        observation=obs,
        summary=summary,
    )


# =====================================================================
# 4. Open-Source Fetcher & Robust Fallback Engine
# =====================================================================

def fetch_nws_metar(station: str, timeout_sec: float = 3.5) -> MetarObservation | None:
    """Fetch latest real-time METAR observation from the free National Weather Service API.

    API: https://api.weather.gov/stations/{station}/observations/latest
    """
    url = f"https://api.weather.gov/stations/{station.upper()}/observations/latest"
    headers = {
        "User-Agent": "(NFLPredictionModel/2.0, contact@nflpred.local)",
        "Accept": "application/geo+json, application/json",
    }
    req = urllib.request.Request(url, headers=headers)

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
            props = data.get("properties", {})
            if not props:
                return None

            temp_c_raw = props.get("temperature", {}).get("value")
            temp_c = float(temp_c_raw) if temp_c_raw is not None else 12.0
            temp_f = temp_c * (9.0 / 5.0) + 32.0

            dew_c_raw = props.get("dewpoint", {}).get("value")
            dew_f = (float(dew_c_raw) * (9.0 / 5.0) + 32.0) if dew_c_raw is not None else None

            rh_raw = props.get("relativeHumidity", {}).get("value")
            humidity = float(rh_raw) if rh_raw is not None else None

            # Wind speed is returned in km/h; convert to mph (1 km/h = 0.621371 mph)
            wind_kmh_raw = props.get("windSpeed", {}).get("value")
            wind_mph = float(wind_kmh_raw) * 0.621371 if wind_kmh_raw is not None else 6.0

            gust_kmh_raw = props.get("windGust", {}).get("value")
            gust_mph = float(gust_kmh_raw) * 0.621371 if gust_kmh_raw is not None else wind_mph

            wind_dir_raw = props.get("windDirection", {}).get("value")
            wind_dir = float(wind_dir_raw) if wind_dir_raw is not None else None

            # Barometric pressure is in Pa; convert to inHg (1 Pa = 0.0002953 inHg)
            press_pa_raw = props.get("barometricPressure", {}).get("value")
            press_inhg = float(press_pa_raw) * 0.0002953 if press_pa_raw is not None else 29.92

            text_desc = (props.get("textDescription") or "").lower()
            precip = "none"
            if "snow" in text_desc or "flurries" in text_desc:
                precip = "snow"
            elif "heavy rain" in text_desc or "thunderstorm" in text_desc:
                precip = "heavy_rain"
            elif "rain" in text_desc or "drizzle" in text_desc or "showers" in text_desc:
                precip = "rain"
            elif "sleet" in text_desc or "freezing" in text_desc:
                precip = "sleet"

            return MetarObservation(
                station_id=station.upper(),
                timestamp=str(props.get("timestamp", "")),
                temp_f=round(temp_f, 1),
                temp_c=round(temp_c, 1),
                dewpoint_f=round(dew_f, 1) if dew_f else None,
                humidity_pct=round(humidity, 1) if humidity else None,
                wind_speed_mph=round(wind_mph, 1),
                wind_gust_mph=round(gust_mph, 1),
                wind_direction_deg=round(wind_dir, 1) if wind_dir else None,
                pressure_inhg=round(press_inhg, 2),
                precipitation_type=precip,
                is_live_nws=True,
            )
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError):
        return None


def get_fallback_observation(
    profile: StadiumWeatherProfile,
    month: int = 11,
) -> MetarObservation:
    """Generate realistic climate expectation when offline or NWS API is unavailable."""
    # Empirical typical mid-November weather by stadium latitude/climate
    if profile.team in ("BUF", "GB", "CHI", "CLE"):
        base_temp = 36.0
        base_wind = 14.5
        gust = 22.0
    elif profile.team in ("NE", "NYG", "NYJ", "PHI", "PIT", "DEN"):
        base_temp = 44.0
        base_wind = 10.0
        gust = 15.0
    elif profile.team in ("BAL", "WAS", "CIN", "KC", "TEN", "CAR"):
        base_temp = 52.0
        base_wind = 8.0
        gust = 12.0
    elif profile.team in ("MIA", "TB", "JAX"):
        base_temp = 75.0
        base_wind = 9.0
        gust = 13.0
    elif profile.team in ("SF", "SEA"):
        base_temp = 54.0
        base_wind = 7.0
        gust = 11.0
    else:
        base_temp = 68.0
        base_wind = 5.0
        gust = 7.0

    return MetarObservation(
        station_id=profile.metar_station,
        timestamp="HISTORICAL_CLIMATE_FALLBACK",
        temp_f=base_temp,
        temp_c=round((base_temp - 32.0) * (5.0 / 9.0), 1),
        dewpoint_f=round(base_temp - 10.0, 1),
        humidity_pct=60.0,
        wind_speed_mph=base_wind,
        wind_gust_mph=gust,
        wind_direction_deg=profile.orientation_deg + 45.0,  # Realistic cross-angle
        pressure_inhg=29.95,
        precipitation_type="none",
        is_live_nws=False,
    )


# =====================================================================
# 5. Public Evaluation & Slate Interface
# =====================================================================

def evaluate_stadium_weather(
    team: str,
    obs: MetarObservation | None = None,
    use_live_api: bool = False,
    month: int = 11,
) -> PredictiveWeatherAdjustment:
    """Evaluate stadium microclimate adjustments for a given NFL team."""
    team_norm = normalize_team(team) or team.upper()
    profile = STADIUM_PROFILES.get(team_norm)
    if profile is None:
        raise KeyError(f"Unknown NFL team: {team}. Valid teams: {ALL_TEAMS}")

    observation = obs
    if observation is None:
        if use_live_api:
            observation = fetch_nws_metar(profile.metar_station)
        if observation is None:
            observation = get_fallback_observation(profile, month=month)

    return compute_predictive_adjustments(profile, observation)


def scan_all_stadiums_weather(
    use_live_api: bool = False,
    month: int = 11,
) -> list[PredictiveWeatherAdjustment]:
    """Scan all 32 NFL teams' venues and return predictive weather adjustments."""
    adjustments: list[PredictiveWeatherAdjustment] = []
    for team in sorted(ALL_TEAMS):
        adj = evaluate_stadium_weather(team, use_live_api=use_live_api, month=month)
        adjustments.append(adj)
    return adjustments


def export_stadium_weather_impact(
    output_path: Path | str | None = None,
    use_live_api: bool = False,
    month: int = 11,
) -> dict[str, Any]:
    """Evaluate weather impacts across all NFL stadiums and export to reports/stadium_weather_impact.json."""
    adjustments = scan_all_stadiums_weather(use_live_api=use_live_api, month=month)

    out_file = Path(output_path) if output_path else REPORTS_DIR / "stadium_weather_impact.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    records = [asdict(a) for a in adjustments]
    high_wind_venues = [
        r for r in records if not r["is_dome_or_closed"] and r["aerodynamics"]["effective_wind_mph"] >= 13.0
    ]
    max_penalty_venue = max(records, key=lambda x: x["weather_total_penalty_pts"])

    report_payload = {
        "title": "NFL Stadium Micro-Climate & METAR Weather Impact Report",
        "generated_venues_count": len(records),
        "open_venues_count": sum(1 for r in records if not r["is_dome_or_closed"]),
        "domes_or_closed_count": sum(1 for r in records if r["is_dome_or_closed"]),
        "high_wind_venues_count": len(high_wind_venues),
        "maximum_total_penalty_venue": {
            "team": max_penalty_venue["team"],
            "stadium": max_penalty_venue["stadium_name"],
            "total_penalty_pts": max_penalty_venue["weather_total_penalty_pts"],
            "summary": max_penalty_venue["summary"],
        },
        "venues": records,
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    return report_payload
