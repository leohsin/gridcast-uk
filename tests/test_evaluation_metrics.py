"""Validate forecasting metrics and prediction integrity."""

import numpy as np
import pandas as pd
import pytest

from gridcast_uk.evaluation.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    weighted_absolute_percentage_error,
    mean_bias_error,
    evaluate_predictions,
)


def test_metric_values():
    """Verify metrics against independently calculated values."""

    actual = np.array([
        25000, 28000, 30000, 27000, 24000
    ])

    predicted = np.array([
        26000, 26000, 33000, 26000, 24000
    ])

    # Signed errors:
    # +1000, -2000, +3000, -1000, 0
    expected_mae = 1400.0
    expected_rmse = np.sqrt(3000000)
    expected_wape = 7000 / 134000 * 100
    expected_bias = 200.0

    assert mean_absolute_error(
        actual, predicted
    ) == pytest.approx(expected_mae)

    assert root_mean_squared_error(
        actual, predicted
    ) == pytest.approx(expected_rmse)

    assert weighted_absolute_percentage_error(
        actual, predicted
    ) == pytest.approx(expected_wape)

    assert mean_bias_error(
        actual, predicted
    ) == pytest.approx(expected_bias)

    # Verify the unified evaluation interface.
    results = evaluate_predictions(
        actual, predicted
    )

    assert results == pytest.approx({
        "n_observations": 5,
        "mae_mw": expected_mae,
        "rmse_mw": expected_rmse,
        "wape_pct": expected_wape,
        "bias_mw": expected_bias,
    })


def test_perfect_predictions():
    """Perfect predictions must produce zero error."""

    actual = pd.Series([
        20000.0, 25000.0, 30000.0
    ])

    results = evaluate_predictions(
        actual, actual.copy()
    )

    assert results == {
        "n_observations": 3,
        "mae_mw": 0.0,
        "rmse_mw": 0.0,
        "wape_pct": 0.0,
        "bias_mw": 0.0,
    }


def test_wape_zero_denominator():
    """Reject undefined WAPE without affecting valid MAE."""

    actual = [0.0, 0.0]
    predicted = [1.0, 2.0]

    assert mean_absolute_error(
        actual, predicted
    ) == pytest.approx(1.5)

    with pytest.raises(
        ValueError,
        match="WAPE is undefined",
    ):
        weighted_absolute_percentage_error(
            actual, predicted
        )

    with pytest.raises(
        ValueError,
        match="WAPE is undefined",
    ):
        evaluate_predictions(
            actual, predicted
        )


def test_reject_misaligned_indices():
    """Reject Series with inconsistent observation indices."""

    actual = pd.Series(
        [25000.0, 28000.0],
        index=[0, 1],
    )

    predicted = pd.Series(
        [28000.0, 25000.0],
        index=[1, 0],
    )

    with pytest.raises(
        ValueError,
        match="indices do not match",
    ):
        evaluate_predictions(
            actual, predicted
        )


@pytest.mark.parametrize(
    "actual,predicted,error_message",
    [
        (
            [],
            [],
            "No observations",
        ),
        (
            [25000, 28000],
            [25000],
            "shapes do not match",
        ),
        (
            [[25000], [28000]],
            [[25000], [28000]],
            "one-dimensional",
        ),
        (
            [25000, np.nan],
            [25000, 28000],
            "non-finite",
        ),
        (
            [25000, 28000],
            [25000, np.nan],
            "non-finite",
        ),
        (
            [25000, 28000],
            [25000, np.inf],
            "non-finite",
        ),
    ],
)
def test_reject_invalid_predictions(
    actual,
    predicted,
    error_message,
):
    """Reject invalid evaluation inputs."""

    with pytest.raises(
        ValueError,
        match=error_message,
    ):
        evaluate_predictions(
            actual, predicted
        )