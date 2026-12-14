"""Validate histogram gradient boosting behaviour."""

import numpy as np
import pandas as pd

from gridcast_uk.models.gradient_boosting import (
    build_gradient_boosting_model,
)


def test_gradient_boosting_configuration():
    """Verify model parameters and temporal safeguards."""

    model = build_gradient_boosting_model(
        learning_rate=0.05,
        max_iter=100,
        max_leaf_nodes=15,
    )

    params = model.get_params()

    assert params["learning_rate"] == 0.05
    assert params["max_iter"] == 100
    assert params["max_leaf_nodes"] == 15
    assert params["early_stopping"] is False
    assert params["random_state"] == 42


def test_gradient_boosting_learns_nonlinear_relationship():
    """Verify that the model captures nonlinear structure."""

    X_train = pd.DataFrame({
        "temperature": np.linspace(-5, 30, 500),
    })

    # Synthetic nonlinear temperature-demand relationship.
    y_train = (
        20000
        + 40 * (X_train["temperature"] - 18) ** 2
    )

    X_validation = pd.DataFrame({
        "temperature": np.linspace(-4.9, 29.9, 200),
    })

    y_validation = (
        20000
        + 40 * (X_validation["temperature"] - 18) ** 2
    )

    model = build_gradient_boosting_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    assert predictions.shape == (200,)
    assert np.isfinite(predictions).all()

    model_mae = np.mean(
        np.abs(predictions - y_validation)
    )

    # Compare against a constant forecast calculated
    # exclusively from the training observations.
    constant_mae = np.mean(
        np.abs(y_train.mean() - y_validation)
    )

    assert model_mae < constant_mae * 0.5


def test_gradient_boosting_reproducibility():
    """Identical inputs and parameters produce equal forecasts."""

    rng = np.random.default_rng(42)

    X = pd.DataFrame({
        "temperature": rng.uniform(0, 25, 200),
        "historical_demand": rng.uniform(
            15000, 35000, 200
        ),
    })

    y = (
        X["historical_demand"]
        + 100 * X["temperature"]
    )

    first = build_gradient_boosting_model(
        max_iter=20
    )

    second = build_gradient_boosting_model(
        max_iter=20
    )

    first.fit(X, y)
    second.fit(X, y)

    np.testing.assert_allclose(
        first.predict(X),
        second.predict(X),
        rtol=1e-10,
        atol=1e-8,
    )