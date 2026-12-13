"""Evaluation metrics for electricity demand forecasting."""

import numpy as np
import pandas as pd


def _validate_predictions(y_true, y_pred):
    """Validate actual and predicted demand observations.

    Require one-dimensional, equally sized, non-empty
    and finite inputs.

    When both inputs are pandas Series, require identical
    indices. Otherwise, compare observations positionally.

    Do not silently exclude invalid predictions.
    """

    if isinstance(y_true, pd.Series) and isinstance(
        y_pred, pd.Series
    ):
        if not y_true.index.equals(y_pred.index):
            raise ValueError(
                "Actual and predicted indices do not match."
            )

    # Convert inputs to numerical arrays.
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError(
            "Evaluation inputs must be one-dimensional."
        )

    if actual.shape != predicted.shape:
        raise ValueError(
            "Actual and predicted shapes do not match."
        )

    if actual.size == 0:
        raise ValueError(
            "No observations available for evaluation."
        )

    if not (
        np.isfinite(actual).all()
        and np.isfinite(predicted).all()
    ):
        raise ValueError(
            "Evaluation inputs contain non-finite values."
        )

    return actual, predicted


def mean_absolute_error(y_true, y_pred) -> float:
    """Calculate mean absolute error in MW."""

    actual, predicted = _validate_predictions(
        y_true, y_pred
    )

    return float(
        np.mean(np.abs(predicted - actual))
    )


def root_mean_squared_error(y_true, y_pred) -> float:
    """Calculate root mean squared error in MW."""

    actual, predicted = _validate_predictions(
        y_true, y_pred
    )

    return float(
        np.sqrt(np.mean((predicted - actual) ** 2))
    )


def weighted_absolute_percentage_error(
    y_true, y_pred
) -> float:
    """Calculate WAPE as a percentage."""

    actual, predicted = _validate_predictions(
        y_true, y_pred
    )

    denominator = np.abs(actual).sum()

    if denominator == 0:
        raise ValueError(
            "WAPE is undefined when total absolute "
            "actual demand equals zero."
        )

    return float(
        np.abs(predicted - actual).sum()
        / denominator
        * 100
    )


def mean_bias_error(y_true, y_pred) -> float:
    """Calculate mean signed forecast error in MW.

    Positive values indicate overprediction.
    Negative values indicate underprediction.
    """

    actual, predicted = _validate_predictions(
        y_true, y_pred
    )

    return float(
        np.mean(predicted - actual)
    )


def evaluate_predictions(y_true, y_pred) -> dict:
    """Calculate the complete forecasting metric suite."""

    actual, predicted = _validate_predictions(
        y_true, y_pred
    )

    errors = predicted - actual
    absolute_errors = np.abs(errors)

    denominator = np.abs(actual).sum()

    if denominator == 0:
        raise ValueError(
            "WAPE is undefined when total absolute "
            "actual demand equals zero."
        )

    return {
        "n_observations": int(actual.size),
        "mae_mw": float(absolute_errors.mean()),
        "rmse_mw": float(
            np.sqrt(np.mean(errors ** 2))
        ),
        "wape_pct": float(
            absolute_errors.sum()
            / denominator
            * 100
        ),
        "bias_mw": float(errors.mean()),
    }