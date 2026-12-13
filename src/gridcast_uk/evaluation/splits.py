"""Chronological evaluation protocol for day-ahead forecasting."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gridcast_uk.features.feature_config import (
    TARGET,
    TIMEZONE,
    WEATHER_START,
    FEATURE_GROUPS,
    FORECAST_HORIZON_HOURS,
)


# Fixed research dataset boundaries.
VALIDATION_START = pd.Timestamp(
    "2025-01-01",
    tz=TIMEZONE,
)

EVALUATION_START = pd.Timestamp(
    "2026-01-01",
    tz=TIMEZONE,
)

EVALUATION_END = pd.Timestamp(
    "2026-11-23",
    tz=TIMEZONE,
)


# Assumed publication delay for model-fitting labels.
# This is a conservative research assumption rather
# than a verified historical publication delay.
LABEL_PUBLICATION_BUFFER = pd.Timedelta(days=13)

SETTLEMENT_DURATION = pd.Timedelta(minutes=30)


@dataclass
class EvaluationSplits:
    """Store the four permitted modelling samples."""

    train_fit: pd.DataFrame
    validation_selection: pd.DataFrame
    final_fit: pd.DataFrame
    evaluation: pd.DataFrame

    validation_origin: pd.Timestamp
    evaluation_origin: pd.Timestamp


def select_available_labels(
    df: pd.DataFrame,
    forecast_origin: pd.Timestamp,
) -> pd.DataFrame:
    """Retain labels nominally available by a forecast origin."""

    label_available_time = (
        df["settlement_start"]
        + SETTLEMENT_DURATION
        + LABEL_PUBLICATION_BUFFER
    )

    return df.loc[
        label_available_time <= forecast_origin
    ].copy()


def build_evaluation_splits(
    features: pd.DataFrame,
) -> EvaluationSplits:
    """Construct fixed chronological modelling samples.

    Use identical target timestamps across all
    experimental feature configurations.

    Enforce nominal label availability at both
    model-fitting and model-selection boundaries.
    """

    # Identify every registered candidate predictor.
    predictors = sorted({
        column
        for columns in FEATURE_GROUPS.values()
        for column in columns
    })

    required_columns = [
        "settlement_start",
        "forecast_origin",
        TARGET,
    ] + predictors

    missing_columns = (
        set(required_columns) - set(features.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Restrict the dataset to the fixed research period.
    timestamp = features["settlement_start"]

    eligible = features.loc[
        (timestamp >= WEATHER_START)
        & (timestamp < EVALUATION_END)
    ].copy()

    eligible = eligible.reset_index(drop=True)

    # Require unique, chronological and continuous
    # half-hourly timestamps throughout the period.
    utc = pd.DatetimeIndex(
        eligible["settlement_start"]
    ).tz_convert("UTC")

    expected = pd.date_range(
        start=WEATHER_START.tz_convert("UTC"),
        end=EVALUATION_END.tz_convert("UTC"),
        freq="30min",
        inclusive="left",
    )

    if not utc.equals(expected):
        raise ValueError(
            "Incomplete or invalid modelling timestamps."
        )

    # Verify the common forecasting horizon.
    expected_origins = (
        utc - pd.Timedelta(
            hours=FORECAST_HORIZON_HOURS
        )
    )

    actual_origins = pd.DatetimeIndex(
        eligible["forecast_origin"]
    ).tz_convert("UTC")

    if not actual_origins.equals(expected_origins):
        raise ValueError("Invalid forecast origins.")

    # Require complete, finite observations across
    # every experimental feature configuration.
    model_columns = predictors + [TARGET]

    if eligible[model_columns].isna().any().any():
        raise ValueError(
            "Missing values in common modelling sample."
        )

    if not np.isfinite(
        eligible[model_columns].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite values in modelling sample."
        )

    timestamp = eligible["settlement_start"]

    # Construct raw chronological partitions.
    train = eligible.loc[
        timestamp < VALIDATION_START
    ].copy()

    validation = eligible.loc[
        (timestamp >= VALIDATION_START)
        & (timestamp < EVALUATION_START)
    ].copy()

    evaluation = eligible.loc[
        timestamp >= EVALUATION_START
    ].copy()

    # Determine the earliest forecast origin
    # in each prediction period.
    validation_origin = validation[
        "forecast_origin"
    ].min()

    evaluation_origin = evaluation[
        "forecast_origin"
    ].min()

    # Select permitted initial training labels.
    train_fit = select_available_labels(
        train,
        validation_origin,
    )

    # Restrict model selection to validation labels
    # available before final evaluation begins.
    validation_selection = select_available_labels(
        validation,
        evaluation_origin,
    )

    # Refit using all available development labels.
    development = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    final_fit = select_available_labels(
        development,
        evaluation_origin,
    )

    return EvaluationSplits(
        train_fit=train_fit.reset_index(drop=True),
        validation_selection=(
            validation_selection.reset_index(drop=True)
        ),
        final_fit=final_fit.reset_index(drop=True),
        evaluation=evaluation.reset_index(drop=True),
        validation_origin=validation_origin,
        evaluation_origin=evaluation_origin,
    )