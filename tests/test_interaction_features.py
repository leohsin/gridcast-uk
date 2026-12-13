"""Validate calendar and weather interaction features."""

import numpy as np
import pandas as pd

from gridcast_uk.features.interaction_features import (
    add_interaction_features,
)


INTERACTION_FEATURES = [
    "weekend_x_hour_sin",
    "weekend_x_hour_cos",
    "heating_x_hour_sin",
    "heating_x_hour_cos",
    "cooling_x_hour_sin",
    "cooling_x_hour_cos",
    "radiation_x_hour_sin",
    "radiation_x_hour_cos",
]


def build_sample_features():
    """Generate deterministic inputs for interaction tests."""

    return pd.DataFrame({
        "hour_sin": [0.0, 1.0, 0.0, -1.0],
        "hour_cos": [1.0, 0.0, -1.0, 0.0],
        "is_weekend": [0, 1, 1, 0],
        "temperature_heating_deviation_c": [
            5.0, 0.0, 2.0, 1.0
        ],
        "temperature_cooling_deviation_c": [
            0.0, 4.0, 0.0, 0.0
        ],
        "shortwave_radiation_mean_wm2": [
            0.0, 100.0, 200.0, 0.0
        ],
        "national_demand_mw": [
            25000.0, 28000.0, 26000.0, 24000.0
        ],
    })


def test_interaction_feature_values():
    """Verify all eight interaction calculations."""

    features = build_sample_features()
    original = features.copy(deep=True)

    result = add_interaction_features(features)

    # Independently specify the expected products.
    expected_values = {
        "weekend_x_hour_sin": [0, 1, 0, 0],
        "weekend_x_hour_cos": [0, 0, -1, 0],
        "heating_x_hour_sin": [0, 0, 0, -1],
        "heating_x_hour_cos": [5, 0, -2, 0],
        "cooling_x_hour_sin": [0, 4, 0, 0],
        "cooling_x_hour_cos": [0, 0, 0, 0],
        "radiation_x_hour_sin": [0, 100, 0, 0],
        "radiation_x_hour_cos": [0, 0, -200, 0],
    }

    for column, expected in expected_values.items():

        np.testing.assert_allclose(
            result[column],
            expected,
        )

    # Verify the complete interaction feature schema.
    new_columns = [
        column for column in result.columns
        if column not in original.columns
    ]

    assert new_columns == INTERACTION_FEATURES

    # Existing features and the original input
    # must remain unchanged.
    pd.testing.assert_frame_equal(
        result[original.columns],
        original,
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        features,
        original,
        check_exact=True,
    )


def test_interaction_missing_value_propagation():
    """Missing predictors must propagate without imputation."""

    configurations = {
        "temperature_heating_deviation_c": "heating",
        "temperature_cooling_deviation_c": "cooling",
        "shortwave_radiation_mean_wm2": "radiation",
    }

    for column, prefix in configurations.items():

        features = build_sample_features()

        # Remove one weather predictor.
        features.loc[1, column] = np.nan

        result = add_interaction_features(features)

        affected_features = [
            f"{prefix}_x_hour_sin",
            f"{prefix}_x_hour_cos",
        ]

        # Missing values must propagate even when
        # the corresponding hour encoding is zero.
        assert result.loc[
            1, affected_features
        ].isna().all()

        unaffected_features = [
            feature for feature in INTERACTION_FEATURES
            if feature not in affected_features
        ]

        # Unrelated interactions remain available.
        assert result.loc[
            1, unaffected_features
        ].notna().all()

        # All other rows must remain complete.
        assert result.loc[
            [0, 2, 3],
            INTERACTION_FEATURES,
        ].notna().all().all()


def test_interaction_temporal_independence():
    """Later observations must not alter earlier features."""

    features = build_sample_features()

    original = add_interaction_features(features)

    modified_features = features.copy()

    # Modify a weather predictor in the final row.
    modified_features.loc[
        3, "temperature_heating_deviation_c"
    ] += 20.0

    modified = add_interaction_features(
        modified_features
    )

    # Earlier observations must remain identical.
    pd.testing.assert_frame_equal(
        original[INTERACTION_FEATURES].iloc[:3],
        modified[INTERACTION_FEATURES].iloc[:3],
        check_exact=True,
    )

    # Confirm that the perturbation affects
    # the intended final observation.
    assert (
        original.loc[3, "heating_x_hour_sin"]
        != modified.loc[3, "heating_x_hour_sin"]
    )


def test_interaction_target_independence():
    """Observed electricity demand must not affect interactions."""

    features = build_sample_features()

    original = add_interaction_features(features)

    # Remove the target entirely to verify that
    # interaction construction does not require it.
    target_free_features = features.drop(
        columns="national_demand_mw"
    )

    modified = add_interaction_features(
        target_free_features
    )

    pd.testing.assert_frame_equal(
        original[INTERACTION_FEATURES],
        modified[INTERACTION_FEATURES],
        check_exact=True,
    )