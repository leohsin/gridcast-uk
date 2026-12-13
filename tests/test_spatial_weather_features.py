"""Validate regional weather aggregation and spatial dispersion."""

import numpy as np
import pandas as pd

from gridcast_uk.features.feature_config import (
    LOCATIONS,
)

from gridcast_uk.features.weather_features import (
    add_temperature_features,
    add_spatial_weather_features,
)


SPATIAL_FEATURES = [
    "temperature_spatial_std_c",
    "shortwave_radiation_mean_wm2",
    "shortwave_radiation_spatial_std_wm2",
    "cloud_cover_mean_pct",
    "cloud_cover_spatial_std_pct",
    "wind_speed_mean_kmh",
    "wind_speed_spatial_std_kmh",
]


def build_sample_weather():
    """Generate deterministic regional weather forecasts."""

    timestamps = pd.date_range(
        "2025-01-01",
        periods=3,
        freq="h",
        tz="UTC",
    )

    data = {}

    for i, location in enumerate(LOCATIONS):

        # First timestamp: uniform regional conditions.
        # Second timestamp: moderate regional variation.
        # Third timestamp: greater regional variation.
        data[f"{location}_temperature_c"] = [
            10.0,
            10.0 + i,
            10.0 + 2 * i,
        ]

        data[f"{location}_shortwave_radiation"] = [
            0.0,
            100.0 + 10 * i,
            100.0 + 20 * i,
        ]

        data[f"{location}_cloud_cover_pct"] = [
            50.0,
            20.0 + 5 * i,
            20.0 + 10 * i,
        ]

        data[f"{location}_wind_speed"] = [
            10.0,
            5.0 + i,
            5.0 + 2 * i,
        ]

    return pd.DataFrame(data, index=timestamps)


def test_spatial_feature_values():
    """Verify means and population standard deviations."""

    weather = add_temperature_features(
        build_sample_weather()
    )

    original = weather.copy(deep=True)

    result = add_spatial_weather_features(weather)

    # Independently specified regional means.
    expected_means = {
        "temperature_mean_c": [10, 13.5, 17],
        "shortwave_radiation_mean_wm2": [0, 135, 170],
        "cloud_cover_mean_pct": [50, 37.5, 55],
        "wind_speed_mean_kmh": [10, 8.5, 12],
    }

    for column, expected in expected_means.items():

        np.testing.assert_allclose(
            result[column],
            expected,
        )

    # Population standard deviation of the integers
    # 0 through 7 is sqrt(5.25).
    base_std = np.sqrt(5.25)

    expected_stds = {
        "temperature_spatial_std_c": [
            0, base_std, 2 * base_std
        ],
        "shortwave_radiation_spatial_std_wm2": [
            0, 10 * base_std, 20 * base_std
        ],
        "cloud_cover_spatial_std_pct": [
            0, 5 * base_std, 10 * base_std
        ],
        "wind_speed_spatial_std_kmh": [
            0, base_std, 2 * base_std
        ],
    }

    for column, expected in expected_stds.items():

        np.testing.assert_allclose(
            result[column],
            expected,
        )

    # Verify that all seven new features are present.
    new_columns = set(result.columns) - set(original.columns)

    assert new_columns == set(SPATIAL_FEATURES)

    # Ensure existing columns remain unchanged.
    pd.testing.assert_frame_equal(
        result[original.columns],
        original,
        check_exact=True,
    )

    # Ensure the original input was not modified.
    pd.testing.assert_frame_equal(
        weather,
        original,
        check_exact=True,
    )


def test_spatial_missing_value_propagation():
    """Missing forecasts affect only the relevant variable."""

    configurations = {
        "temperature_c": [
            "temperature_spatial_std_c",
        ],
        "shortwave_radiation": [
            "shortwave_radiation_mean_wm2",
            "shortwave_radiation_spatial_std_wm2",
        ],
        "cloud_cover_pct": [
            "cloud_cover_mean_pct",
            "cloud_cover_spatial_std_pct",
        ],
        "wind_speed": [
            "wind_speed_mean_kmh",
            "wind_speed_spatial_std_kmh",
        ],
    }

    for variable, affected_features in configurations.items():

        weather = build_sample_weather()

        timestamp = weather.index[1]

        # Remove one regional observation for one
        # weather variable at the second timestamp.
        weather.loc[
            timestamp,
            f"{LOCATIONS[0]}_{variable}",
        ] = np.nan

        weather = add_temperature_features(weather)

        result = add_spatial_weather_features(weather)

        # Require missing values for the affected
        # regional mean and/or standard deviation.
        assert result.loc[
            timestamp,
            affected_features,
        ].isna().all()

        # Unrelated spatial features remain available.
        unaffected_features = [
            column for column in SPATIAL_FEATURES
            if column not in affected_features
        ]

        assert result.loc[
            timestamp,
            unaffected_features,
        ].notna().all()

        # Require all spatial features to remain available
        # at every unaffected timestamp.
        assert result.loc[
            weather.index[[0, 2]],
            SPATIAL_FEATURES,
        ].notna().all().all()


def test_spatial_temporal_independence():
    """Future forecasts must not alter earlier features."""

    weather = build_sample_weather()

    original = add_spatial_weather_features(
        add_temperature_features(weather)
    )

    modified_weather = weather.copy()

    # Modify regional forecasts at the final timestamp.
    modified_weather.loc[
        weather.index[-1],
        f"{LOCATIONS[0]}_temperature_c",
    ] += 5.0

    modified_weather.loc[
        weather.index[-1],
        f"{LOCATIONS[0]}_shortwave_radiation",
    ] += 100.0

    modified_weather.loc[
        weather.index[-1],
        f"{LOCATIONS[0]}_cloud_cover_pct",
    ] += 10.0

    modified_weather.loc[
        weather.index[-1],
        f"{LOCATIONS[0]}_wind_speed",
    ] += 5.0

    modified = add_spatial_weather_features(
        add_temperature_features(modified_weather)
    )

    # Earlier spatial features must remain identical.
    pd.testing.assert_frame_equal(
        original[SPATIAL_FEATURES].iloc[:2],
        modified[SPATIAL_FEATURES].iloc[:2],
        check_exact=True,
    )

    # Confirm that the modified forecasts actually
    # affect the final timestamp's spatial features.
    assert not original[SPATIAL_FEATURES].iloc[-1].equals(
        modified[SPATIAL_FEATURES].iloc[-1]
    )