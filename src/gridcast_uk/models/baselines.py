"""Naive forecasting benchmarks for day-ahead demand."""

import pandas as pd


# Map baseline models to validated historical demand
# predictors under each information availability scenario.
BASELINE_COLUMNS = {
    "conservative": {
        "seasonal_naive_14d":
            "demand_lag_14d_mw",

        "seasonal_naive_21d":
            "demand_lag_21d_mw",

        "seasonal_naive_28d":
            "demand_lag_28d_mw",

        "weekly_average_3":
            "demand_conservative_weekly_mean_mw",
    },

    "recent_demand": {
        "persistence_24_5h":
            "demand_lag_24_5h_mw",

        "seasonal_naive_2d":
            "demand_lag_2d_mw",

        "seasonal_naive_7d":
            "demand_lag_7d_mw",

        "weekly_average_4":
            "demand_recent_weekly_mean_mw",
    },
}


def predict_baseline(
    df: pd.DataFrame,
    scenario: str,
    baseline: str,
) -> pd.Series:
    """Generate predictions using historical demand.

    Reuse validated demand features without fitting
    parameters or reconstructing historical lags.

    Preserve the input observation index.
    """

    if scenario not in BASELINE_COLUMNS:
        raise ValueError(
            f"Unknown information scenario: {scenario}"
        )

    if baseline not in BASELINE_COLUMNS[scenario]:
        raise ValueError(
            f"Unknown baseline for {scenario}: {baseline}"
        )

    column = BASELINE_COLUMNS[scenario][baseline]

    if column not in df.columns:
        raise ValueError(
            f"Missing baseline predictor: {column}"
        )

    return df[column].copy().rename("prediction_mw")