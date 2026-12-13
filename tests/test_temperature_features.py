"""Validate regional temperature feature transformations."""

import numpy as np
import pandas as pd

from gridcast_uk.features.feature_config import (
    LOCATIONS,
)

from gridcast_uk.features.weather_features import (
    add_temperature_features,
)


TEMPERATURE_COLUMNS = [
    f"{location}_temperature_c"
    for location in LOCATIONS
]

NEW_FEATURES = [
    "temperature_mean_c",
    "temperature_heating_deviation_c",
    "temperature_cooling_deviation_c",
]


def test_temperature_feature_values():
    """Verify regional means and piecewise transformations."""

    # Cover cold, neutral and warm conditions,
    # including both threshold boundaries.
    temperatures = np.array([
        -5.0,
        10.0,
        15.0,
        18.0,
        21.0,
        25.0,
        30.0,
    ])

    # Introduce regional differences while preserving
    # the specified mean temperature at each timestamp.
    offsets = np.linspace(-3.5, 3.5, len(LOCATIONS))

    weather = pd.DataFrame({
        column: temperatures + offset
        for column, offset in zip(
            TEMPERATURE_COLUMNS,
            offsets,
        )
    })

    original = weather.copy(deep=True)

    result = add_temperature_features(weather)

    # Verify the equally weighted regional mean.
    np.testing.assert_allclose(
        result["temperature_mean_c"],
        temperatures,
    )

    # Independently specify expected heating deviations.
    np.testing.assert_allclose(
        result["temperature_heating_deviation_c"],
        [20, 5, 0, 0, 0, 0, 0],
    )

    # Independently specify expected cooling deviations.
    np.testing.assert_allclose(
        result["temperature_cooling_deviation_c"],
        [0, 0, 0, 0, 0, 4, 9],
    )

    # Verify existing columns and input data are unchanged.
    pd.testing.assert_frame_equal(
        result[original.columns],
        original,
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        weather,
        original,
        check_exact=True,
    )


def test_temperature_missing_value_propagation():
    """Require temperature forecasts from all locations."""

    weather = pd.DataFrame({
        column: [10.0, 18.0, 25.0]
        for column in TEMPERATURE_COLUMNS
    })

    # Remove one regional forecast at the second timestamp.
    weather.loc[1, TEMPERATURE_COLUMNS[0]] = np.nan

    result = add_temperature_features(weather)

    # A missing regional observation must propagate
    # to every derived temperature predictor.
    assert result.loc[1, NEW_FEATURES].isna().all()

    # Complete observations must remain valid.
    assert result.loc[
        [0, 2], NEW_FEATURES
    ].notna().all().all()


def test_temperature_temporal_independence():
    """Future weather must not influence earlier features."""

    timestamps = pd.date_range(
        "2025-01-01",
        periods=10,
        freq="h",
        tz="UTC",
    )

    weather = pd.DataFrame(
        {
            column: np.linspace(5, 25, 10)
            for column in TEMPERATURE_COLUMNS
        },
        index=timestamps,
    )

    original = add_temperature_features(weather)

    modified_weather = weather.copy()

    # Artificially change all future regional temperatures.
    modified_weather.loc[
        timestamps[5]:,
        TEMPERATURE_COLUMNS,
    ] += 20.0

    modified = add_temperature_features(
        modified_weather
    )

    # Earlier features must remain exactly unchanged.
    pd.testing.assert_frame_equal(
        original[NEW_FEATURES].iloc[:5],
        modified[NEW_FEATURES].iloc[:5],
        check_exact=True,
    )

    # Confirm that the perturbation actually affects
    # the subsequent temperature features.
    assert not original[NEW_FEATURES].iloc[5:].equals(
        modified[NEW_FEATURES].iloc[5:]
    )