"""Validate naive forecasting benchmark models."""

import pandas as pd
import pytest

from gridcast_uk.models.baselines import (
    predict_baseline,
)


@pytest.mark.parametrize(
    "scenario,baseline,source",
    [
        (
            "conservative",
            "seasonal_naive_14d",
            "demand_lag_14d_mw",
        ),
        (
            "conservative",
            "seasonal_naive_21d",
            "demand_lag_21d_mw",
        ),
        (
            "conservative",
            "seasonal_naive_28d",
            "demand_lag_28d_mw",
        ),
        (
            "conservative",
            "weekly_average_3",
            "demand_conservative_weekly_mean_mw",
        ),
        (
            "recent_demand",
            "persistence_24_5h",
            "demand_lag_24_5h_mw",
        ),
        (
            "recent_demand",
            "seasonal_naive_2d",
            "demand_lag_2d_mw",
        ),
        (
            "recent_demand",
            "seasonal_naive_7d",
            "demand_lag_7d_mw",
        ),
        (
            "recent_demand",
            "weekly_average_4",
            "demand_recent_weekly_mean_mw",
        ),
    ],
)
def test_baseline_predictions(
    scenario,
    baseline,
    source,
):
    """Verify baseline values and observation alignment."""

    timestamps = pd.date_range(
        "2025-01-01",
        periods=3,
        freq="30min",
        tz="UTC",
    )

    # Supply only the required historical predictor.
    # The observed demand target is deliberately absent.
    features = pd.DataFrame(
        {
            source: [24000.0, 25000.0, 26000.0],
        },
        index=timestamps,
    )

    original = features.copy(deep=True)

    predictions = predict_baseline(
        features,
        scenario,
        baseline,
    )

    expected = pd.Series(
        [24000.0, 25000.0, 26000.0],
        index=timestamps,
        name="prediction_mw",
    )

    pd.testing.assert_series_equal(
        predictions,
        expected,
        check_exact=True,
    )

    # Verify that forecasting does not modify the input.
    pd.testing.assert_frame_equal(
        features,
        original,
        check_exact=True,
    )


def test_reject_unknown_scenario():
    """Reject unsupported information assumptions."""

    with pytest.raises(
        ValueError,
        match="Unknown information scenario",
    ):
        predict_baseline(
            pd.DataFrame(),
            "unknown",
            "seasonal_naive_14d",
        )


def test_reject_recent_baseline_in_conservative_scenario():
    """Prevent access to recent demand in conservative models."""

    with pytest.raises(
        ValueError,
        match="Unknown baseline",
    ):
        predict_baseline(
            pd.DataFrame({
                "demand_lag_7d_mw": [25000.0],
            }),
            "conservative",
            "seasonal_naive_7d",
        )


def test_reject_missing_baseline_predictor():
    """Reject incomplete baseline input schemas."""

    with pytest.raises(
        ValueError,
        match="Missing baseline predictor",
    ):
        predict_baseline(
            pd.DataFrame({
                "unrelated_feature": [25000.0],
            }),
            "conservative",
            "seasonal_naive_14d",
        )