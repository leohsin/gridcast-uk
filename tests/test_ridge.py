"""Validate Ridge regression and preprocessing behaviour."""

import numpy as np
import pandas as pd
import pytest

from gridcast_uk.models.ridge import build_ridge_model


def test_ridge_pipeline_configuration():
    """Verify the preprocessing and regression configuration."""

    model = build_ridge_model(alpha=10.0)

    assert list(model.named_steps) == [
        "scaler",
        "ridge",
    ]

    assert model.named_steps["ridge"].alpha == 10.0


def test_ridge_learns_linear_relationship():
    """Verify that Ridge learns a simple linear relationship."""

    X = pd.DataFrame({
        "feature": np.arange(100, dtype=float),
    })

    y = 20000 + 50 * X["feature"]

    model = build_ridge_model(alpha=0.000001)

    model.fit(X, y)

    predictions = model.predict(X)

    np.testing.assert_allclose(
        predictions,
        y.to_numpy(),
        rtol=0,
        atol=0.001,
    )


def test_scaler_uses_training_statistics():
    """Validation predictions must not change fitted parameters."""

    X_train = pd.DataFrame({
        "temperature": [5.0, 10.0, 15.0],
        "demand_lag": [20000.0, 25000.0, 30000.0],
    })

    y_train = pd.Series([
        22000.0, 26000.0, 29000.0
    ])

    # Deliberately different validation distribution.
    X_validation = pd.DataFrame({
        "temperature": [25.0, 30.0],
        "demand_lag": [40000.0, 45000.0],
    })

    model = build_ridge_model(alpha=1.0)

    model.fit(X_train, y_train)

    scaler = model.named_steps["scaler"]
    ridge = model.named_steps["ridge"]

    original_mean = scaler.mean_.copy()
    original_scale = scaler.scale_.copy()
    original_coef = ridge.coef_.copy()
    original_intercept = ridge.intercept_

    np.testing.assert_allclose(
        scaler.mean_,
        X_train.mean().to_numpy(),
    )

    np.testing.assert_allclose(
        scaler.var_,
        X_train.var(ddof=0).to_numpy(),
    )

    predictions = model.predict(X_validation)

    assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()

    # Predicting validation observations must not refit
    # the preprocessing or regression parameters.
    np.testing.assert_array_equal(
        scaler.mean_,
        original_mean,
    )

    np.testing.assert_array_equal(
        scaler.scale_,
        original_scale,
    )

    np.testing.assert_array_equal(
        ridge.coef_,
        original_coef,
    )

    assert ridge.intercept_ == original_intercept


def test_stronger_regularisation_shrinks_coefficients():
    """Larger alpha should reduce coefficient magnitude."""

    X = pd.DataFrame({
        "feature": np.arange(100, dtype=float),
    })

    y = 20000 + 50 * X["feature"]

    weak = build_ridge_model(alpha=0.1)
    strong = build_ridge_model(alpha=100.0)

    weak.fit(X, y)
    strong.fit(X, y)

    assert np.linalg.norm(
        strong.named_steps["ridge"].coef_
    ) < np.linalg.norm(
        weak.named_steps["ridge"].coef_
    )