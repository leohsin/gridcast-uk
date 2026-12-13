"""Construct and validate the canonical forecasting dataset."""

from pathlib import Path

import numpy as np
import pandas as pd

from gridcast_uk.features.demand_features import (
    build_demand_features,
    add_historical_demand_features,
)

from gridcast_uk.features.weather_features import (
    build_weather_features,
    add_temperature_features,
    add_spatial_weather_features,
)

from gridcast_uk.features.interaction_features import (
    add_interaction_features,
)

from gridcast_uk.features.feature_config import (
    TARGET,
    TIMEZONE,
    FORECAST_HORIZON_HOURS,
    WEATHER_START,
    LOCATIONS,
    WEATHER_MAPPING,
    CALENDAR_FEATURES,
    DEMAND_LAGS,
    CONSERVATIVE_LAGS,
    RECENT_LAGS,
    WEATHER_FEATURES,
    FEATURE_GROUPS,
    HISTORICAL_DEMAND_FEATURES,
    TEMPERATURE_FEATURES,
    SPATIAL_WEATHER_FEATURES,
    INTERACTION_FEATURES,
)

# Resolve canonical dataset paths relative to
# the repository root.
ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"

def merge_features(demand_features, weather_features):
    df = demand_features.copy()

    # Match each target to its preceding hourly forecast.
    df["weather_valid_time"] = (
        df["settlement_start"]
        .dt.tz_convert("UTC")
        .dt.floor("h")
    )

    # Check nominal archived forecast timing.
    weather_origin = (
        df["weather_valid_time"]
        - pd.Timedelta(hours=24)
    )

    if (
        weather_origin > df["forecast_origin"]
    ).any():
        raise ValueError("Weather timing violation.")

    df = df.merge(
        weather_features,
        left_on="weather_valid_time",
        right_index=True,
        how="left",
        validate="many_to_one",
    )

    # Construct calendar-weather interactions only
    # after aligning weather and demand timestamps.
    df = add_interaction_features(df)

    metadata = [
        "settlement_start",
        "forecast_origin",
        "weather_valid_time",
        TARGET,
    ]

    feature_columns = (
        CALENDAR_FEATURES
        + list(DEMAND_LAGS)
        + WEATHER_FEATURES
        + HISTORICAL_DEMAND_FEATURES
        + TEMPERATURE_FEATURES
        + SPATIAL_WEATHER_FEATURES
        + INTERACTION_FEATURES
    )

    # Explicit allowlist: retain only approved inputs
    # and metadata. Do not use every numerical column.
    df = df[metadata + feature_columns]

    return df


def validate_features(df, demand):
    if len(df) != len(demand):
        raise ValueError("Feature construction lost rows.")

    if df["settlement_start"].duplicated().any():
        raise ValueError("Duplicate feature timestamps.")

    if not df["settlement_start"].is_monotonic_increasing:
        raise ValueError("Feature timestamps are unsorted.")

    if df[TARGET].isna().any():
        raise ValueError("Missing target values.")

    if TARGET in FEATURE_GROUPS["recent_demand_weather"]:
        raise ValueError("Target included as model input.")

    feature_columns = (
        CALENDAR_FEATURES
        + list(DEMAND_LAGS)
        + WEATHER_FEATURES
        + HISTORICAL_DEMAND_FEATURES
        + TEMPERATURE_FEATURES
        + SPATIAL_WEATHER_FEATURES
        + INTERACTION_FEATURES
    )

    if np.isinf(df[feature_columns]).any().any():
        raise ValueError("Infinite feature values.")

    for name, features in FEATURE_GROUPS.items():
        if len(features) != len(set(features)):
            raise ValueError(
                f"Duplicate features in group: {name}"
            )

        if not set(features).issubset(df.columns):
            raise ValueError(
                f"Missing features in group: {name}"
            )

    print("\n=== FEATURE VALIDATION ===")
    print("Row count preserved: YES")
    print("Duplicate timestamps: 0")
    print("Infinite features: 0")
    print("Nominal timestamp checks: PASS")

    print("\n=== MODEL FEATURE GROUPS ===")

    for name, features in FEATURE_GROUPS.items():
        print(f"{name}: {len(features)} features")

    print("\n=== DEMAND LAG MISSING VALUES ===")
    print(df[list(DEMAND_LAGS)].isna().sum())

    # Report common complete-case coverage without
    # dropping observations from the canonical dataset.
    eligible = df.loc[
        df["settlement_start"] >= WEATHER_START
    ].copy()

    eligible["weather_complete"] = (
        eligible[WEATHER_FEATURES]
        .notna()
        .all(axis=1)
    )

    print("\n=== WEATHER COVERAGE BY YEAR ===")

    summary = eligible.groupby(
        eligible["settlement_start"].dt.year
    )["weather_complete"].agg(["count", "sum"])

    summary.columns = [
        "total_rows",
        "complete_weather_rows",
    ]

    summary["incomplete_rows"] = (
        summary["total_rows"]
        - summary["complete_weather_rows"]
    )

    summary["coverage_pct"] = (
        summary["complete_weather_rows"]
        / summary["total_rows"] * 100
    )

    print(summary.round(3).to_string())


def main():
    output = PROCESSED_DIR / "features.parquet"

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}"
        )

    demand = pd.read_parquet(
        PROCESSED_DIR / "demand.parquet"
    )

    weather = pd.read_parquet(
        PROCESSED_DIR / "weather.parquet"
    )

    # Construct the original demand predictors.
    demand_features = build_demand_features(demand)

    # Extend the demand dataset with validated historical
    # statistics under both information assumptions.
    demand_features = add_historical_demand_features(
    demand_features
    )

    # Construct regional weather predictors.
    weather_features = build_weather_features(weather)

    # Add nonlinear temperature representations using
    # forecasts available at the same valid timestamp.
    weather_features = add_temperature_features(
        weather_features
    )

    # Construct regional means and spatial dispersion.
    weather_features = add_spatial_weather_features(
        weather_features
    )

    # Merge the demand and weather predictors.
    features = merge_features(
        demand_features,
        weather_features,
    )

    validate_features(features, demand)

    features.to_parquet(
        output,
        index=False,
    )

    print("\nFEATURE ENGINEERING COMPLETE")
    print(f"Rows: {len(features):,}")
    print(f"Columns: {len(features.columns)}")
    print("Start:", features["settlement_start"].min())
    print("End:", features["settlement_start"].max())
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()