from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from gridcast_uk.data.weather import aggregate_gb_weather


# Load reusable feature-building functions without
# executing the script's main entry point.
ROOT = Path(__file__).resolve().parents[1]

builder = runpy.run_path(
    str(ROOT / "scripts/data/build_features.py")
)

build_weather_features = builder["build_weather_features"]
merge_features = builder["merge_features"]

LOCATIONS = builder["LOCATIONS"]
WEATHER_MAPPING = builder["WEATHER_MAPPING"]

RADIATION = "shortwave_radiation_previous_day1"


@pytest.fixture
def sample_weather():
    """Construct deterministic hourly forecast observations."""

    timestamps = pd.date_range(
        "2025-03-27 06:00",
        periods=2,
        freq="h",
        tz="UTC",
    )

    records = []

    for location in LOCATIONS:
        for i, timestamp in enumerate(timestamps):
            records.append({
                "time": timestamp,
                "location": location,
                "temperature_2m_previous_day1": 8.0,
                RADIATION: [5.0, 32.0][i],
                "cloud_cover_previous_day1": 98.0,
                "wind_speed_10m_previous_day1": 5.0,
            })

    return pd.DataFrame(records)


def test_hourly_mean_radiation_mapping(sample_weather):
    """Verify that the feature builder uses averaged radiation."""

    assert WEATHER_MAPPING[RADIATION] == "shortwave_radiation"

    result = build_weather_features(sample_weather)

    # Eight locations and four variables must produce
    # exactly 32 regional weather predictors.
    assert result.shape == (2, 32)

    for location in LOCATIONS:
        column = f"{location}_shortwave_radiation"

        assert result[column].tolist() == [5.0, 32.0]


def test_aggregated_hourly_mean_radiation(sample_weather):
    """Verify aggregation uses the replacement radiation variable."""

    result = aggregate_gb_weather(sample_weather)

    result = result.sort_values("time")

    np.testing.assert_allclose(
        result["forecast_shortwave_radiation"],
        [5.0, 32.0],
    )


def test_weather_alignment_without_interpolation(sample_weather):
    """Verify preceding-hour alignment for half-hourly targets."""

    weather_features = build_weather_features(
        sample_weather
    )

    # Construct the additional temperature predictors
    # required by the extended production schema.
    weather_features = builder["add_temperature_features"](
        weather_features
    )

    # Supply spatial weather predictors required by
    # the complete production feature schema.
    weather_features = builder["add_spatial_weather_features"](
    weather_features
    )
    
    # Construct regional means and spatial dispersion.
    weather_features = builder["add_spatial_weather_features"](
    weather_features
    )

    target_times = pd.date_range(
        "2025-03-27 06:00",
        periods=4,
        freq="30min",
        tz="Europe/London",
    )

    # Construct synthetic demand features containing
    # all required columns for the merge operation.
    demand = pd.DataFrame({
        "settlement_start": target_times,
        "forecast_origin": (
            target_times.tz_convert("UTC")
            - pd.Timedelta(hours=24)
        ),
        builder["TARGET"]: 25000.0,
    })

    for column in builder["CALENDAR_FEATURES"]:
        demand[column] = 0

    for column in builder["DEMAND_LAGS"]:
        demand[column] = 25000.0
    
    # Supply synthetic historical demand predictors
    # required by the extended production feature schema.
    # Their numerical correctness is tested separately
    # in test_historical_demand_features.py.
    for column in builder["HISTORICAL_DEMAND_FEATURES"]:
        demand[column] = 0.0

    result = merge_features(
        demand,
        weather_features,
    )

    # Both half-hourly targets within an hour must
    # receive the same archived hourly forecast.
    assert result[
        "manchester_shortwave_radiation"
    ].tolist() == [5.0, 5.0, 32.0, 32.0]

    assert len(result) == len(demand)

    # Confirm nominal weather forecast timing.
    weather_origin = (
        result["weather_valid_time"]
        - pd.Timedelta(hours=24)
    )

    assert (
        weather_origin <= result["forecast_origin"]
    ).all()


def test_weather_preserves_zero_and_missing_radiation(
    sample_weather,
):
    """Ensure missing radiation is not treated as zero."""

    weather = sample_weather.copy()

    mask = weather["location"] == "manchester"

    # Zero radiation is physically meaningful,
    # while NaN represents an unavailable forecast.
    weather.loc[mask, RADIATION] = [0.0, np.nan]

    result = build_weather_features(weather)

    radiation = result[
        "manchester_shortwave_radiation"
    ]

    assert radiation.iloc[0] == 0.0
    assert pd.isna(radiation.iloc[1])

    # Other locations must remain unaffected.
    assert result[
        "london_shortwave_radiation"
    ].tolist() == [5.0, 32.0]
