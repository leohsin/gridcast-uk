"""Validate historical demand transformations and temporal integrity."""

import numpy as np
import pandas as pd
import pytest

from gridcast_uk.features.demand_features import (
    build_demand_features,
    add_historical_demand_features,
)


@pytest.fixture
def synthetic_demand():
    """Generate deterministic half-hourly demand.

    Include the March 2025 daylight saving transition
    to verify exact elapsed-time alignment.
    """

    timestamps = pd.date_range(
        start="2025-03-01",
        periods=45 * 48,
        freq="30min",
        tz="UTC",
    )

    steps = np.arange(len(timestamps))

    # Combine a trend with daily and weekly seasonality.
    values = (
        25000
        + 0.5 * steps
        + 3000 * np.sin(2 * np.pi * steps / 48)
        + 1500 * np.cos(2 * np.pi * steps / 336)
    )

    return pd.DataFrame({
        "settlement_start": timestamps,
        "national_demand_mw": values,
    })


def build_extended_features(demand):
    """Construct baseline and additional demand features."""

    return add_historical_demand_features(
        build_demand_features(demand)
    )


@pytest.mark.parametrize(
    "scenario,anchor_hours,weekly_lags,change_lags",
    [
        ("conservative", 336, [14, 21, 28], [14, 28]),
        ("recent", 24.5, [7, 14, 21, 28], [7, 14]),
    ],
)
def test_historical_feature_values(
    synthetic_demand,
    scenario,
    anchor_hours,
    weekly_lags,
    change_lags,
):
    """Compare features with independent calculations."""

    features = build_extended_features(
        synthetic_demand
    )

    # Evaluate a timestamp at the UK DST transition.
    target = pd.Timestamp(
        "2025-03-30 01:00",
        tz="UTC",
    )

    row = features.loc[
        features["settlement_start"] == target
    ].iloc[0]

    lookup = synthetic_demand.set_index(
        "settlement_start"
    )["national_demand_mw"]

    anchor = target - pd.Timedelta(
        hours=anchor_hours
    )

    # Independently retrieve the exact source intervals.
    for window_name, window_size in [
        ("24h", 48),
        ("7d", 336),
    ]:
        source_times = pd.date_range(
            end=anchor,
            periods=window_size,
            freq="30min",
        )

        expected = lookup.loc[source_times]

        np.testing.assert_allclose(
            row[
                f"demand_{scenario}_mean_{window_name}_mw"
            ],
            expected.mean(),
            rtol=1e-10,
            atol=1e-8,
        )

        np.testing.assert_allclose(
            row[
                f"demand_{scenario}_std_{window_name}_mw"
            ],
            expected.std(ddof=0),
            rtol=1e-10,
            atol=1e-8,
        )

    # Independently verify the weekly historical average.
    weekly_values = [
        lookup.loc[
            target - pd.Timedelta(days=days)
        ]
        for days in weekly_lags
    ]

    np.testing.assert_allclose(
        row[f"demand_{scenario}_weekly_mean_mw"],
        np.mean(weekly_values),
    )

    # Independently verify historical demand changes.
    first_lag, second_lag = change_lags

    expected_change = (
        lookup.loc[
            target - pd.Timedelta(days=first_lag)
        ]
        - lookup.loc[
            target - pd.Timedelta(days=second_lag)
        ]
    )

    np.testing.assert_allclose(
        row[
            f"demand_{scenario}_change_"
            f"{second_lag - first_lag}d_mw"
        ],
        expected_change,
    )


@pytest.mark.parametrize(
    "scenario,anchor_hours",
    [
        ("conservative", 336),
        ("recent", 24.5),
    ],
)
def test_future_demand_perturbation(
    synthetic_demand,
    scenario,
    anchor_hours,
):
    """Unavailable demand must not influence features."""

    target = pd.Timestamp(
        "2025-03-30 01:00",
        tz="UTC",
    )

    # Identify when the latest permitted source
    # settlement interval ends.
    cutoff = (
        target
        - pd.Timedelta(hours=anchor_hours)
        + pd.Timedelta(minutes=30)
    )

    original = build_extended_features(
        synthetic_demand
    )

    modified_demand = synthetic_demand.copy()

    # Artificially alter every settlement interval
    # beginning at or after the information cutoff.
    unavailable = (
        modified_demand["settlement_start"] >= cutoff
    )

    assert unavailable.any()

    modified_demand.loc[
        unavailable,
        "national_demand_mw",
    ] += 100000

    modified = build_extended_features(
        modified_demand
    )

    scenario_columns = [
        column
        for column in original.columns
        if column.startswith(f"demand_{scenario}_")
    ]

    assert len(scenario_columns) == 6

    original_row = original.loc[
        original["settlement_start"] == target,
        scenario_columns,
    ]

    modified_row = modified.loc[
        modified["settlement_start"] == target,
        scenario_columns,
    ]

    assert original_row.notna().all().all()

    # Require exact equality despite substantial
    # changes to unavailable demand observations.
    pd.testing.assert_frame_equal(
        original_row,
        modified_row,
        check_exact=True,
    )


def test_historical_feature_warmup(synthetic_demand):
    """Require complete historical windows before scoring."""

    features = build_extended_features(
        synthetic_demand
    )

    expected_missing = {
        "demand_conservative_mean_24h_mw": 719,
        "demand_conservative_std_24h_mw": 719,
        "demand_conservative_mean_7d_mw": 1007,
        "demand_conservative_std_7d_mw": 1007,
        "demand_recent_mean_24h_mw": 96,
        "demand_recent_std_24h_mw": 96,
        "demand_recent_mean_7d_mw": 384,
        "demand_recent_std_7d_mw": 384,
        "demand_conservative_weekly_mean_mw": 1344,
        "demand_recent_weekly_mean_mw": 1344,
        "demand_conservative_change_14d_mw": 1344,
        "demand_recent_change_7d_mw": 672,
    }

    for column, missing_count in expected_missing.items():

        # Require missing values throughout warm-up.
        assert features[column].iloc[
            :missing_count
        ].isna().all()

        # Require complete coverage after warm-up.
        assert features[column].iloc[
            missing_count:
        ].notna().all()