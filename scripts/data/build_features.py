from pathlib import Path

import numpy as np
import pandas as pd

from gridcast_uk.features.demand_features import (
    add_calendar_features,
    add_holiday_features,
)


ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data/processed"

TARGET = "national_demand_mw"
TIMEZONE = "Europe/London"
FORECAST_HORIZON_HOURS = 24

WEATHER_START = pd.Timestamp(
    "2024-03-07", tz=TIMEZONE
)

LOCATIONS = [
    "birmingham",
    "cardiff",
    "edinburgh",
    "glasgow",
    "leeds",
    "london",
    "manchester",
    "newcastle",
]

# Map archived forecast variables to consistent
# modelling feature names.
WEATHER_MAPPING = {
    "temperature_2m_previous_day1":
        "temperature_c",

    "shortwave_radiation_previous_day1":
        "shortwave_radiation",

    "cloud_cover_previous_day1":
        "cloud_cover_pct",

    "wind_speed_10m_previous_day1":
        "wind_speed",
}

CALENDAR_FEATURES = [
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_england_wales_holiday",
    "is_scotland_holiday",
]

# Exact elapsed-time lags relative to the target.
DEMAND_LAGS = {
    "demand_lag_24_5h_mw": 24.5,
    "demand_lag_2d_mw": 48,
    "demand_lag_7d_mw": 168,
    "demand_lag_14d_mw": 336,
    "demand_lag_21d_mw": 504,
    "demand_lag_28d_mw": 672,
}

CONSERVATIVE_LAGS = [
    "demand_lag_14d_mw",
    "demand_lag_21d_mw",
    "demand_lag_28d_mw",
]

RECENT_LAGS = [
    "demand_lag_24_5h_mw",
    "demand_lag_2d_mw",
    "demand_lag_7d_mw",
]

WEATHER_FEATURES = [
    f"{location}_{variable}"
    for location in LOCATIONS
    for variable in WEATHER_MAPPING.values()
]

FEATURE_GROUPS = {
    "conservative":
        CALENDAR_FEATURES + CONSERVATIVE_LAGS,

    "recent_demand":
        CALENDAR_FEATURES
        + CONSERVATIVE_LAGS
        + RECENT_LAGS,

    "conservative_weather":
        CALENDAR_FEATURES
        + CONSERVATIVE_LAGS
        + WEATHER_FEATURES,

    "recent_demand_weather":
        CALENDAR_FEATURES
        + CONSERVATIVE_LAGS
        + RECENT_LAGS
        + WEATHER_FEATURES,
}


def build_demand_features(demand):
    # Explicitly select the target and timestamp.
    # Exclude contemporaneous generation, interconnector
    # flows and other potentially unavailable variables.
    df = demand[
        ["settlement_start", TARGET]
    ].copy()

    df["settlement_start"] = (
        pd.to_datetime(
            df["settlement_start"], utc=True
        ).dt.tz_convert(TIMEZONE)
    )

    df = df.sort_values(
        "settlement_start"
    ).reset_index(drop=True)

    utc = pd.DatetimeIndex(
        df["settlement_start"]
    ).tz_convert("UTC")

    if utc.has_duplicates or utc.hasnans:
        raise ValueError("Invalid demand timestamps.")

    expected = pd.date_range(
        utc.min(),
        utc.max(),
        freq="30min",
    )

    if not utc.equals(expected):
        raise ValueError("Demand coverage is incomplete.")

    # Calendar information is based on GB local time.
    df = add_calendar_features(df)
    df = add_holiday_features(df)

    df["forecast_origin"] = (
        utc - pd.Timedelta(
            hours=FORECAST_HORIZON_HOURS
        )
    )

    # Lookup historical demand by exact UTC timestamp.
    demand_lookup = pd.Series(
        df[TARGET].to_numpy(),
        index=utc,
    )

    for name, hours in DEMAND_LAGS.items():
        source_time = utc - pd.Timedelta(hours=hours)

        # A demand settlement period must have ended
        # no later than the nominal forecast origin.
        source_end = source_time + pd.Timedelta(minutes=30)

        if (
            source_end
            > pd.DatetimeIndex(df["forecast_origin"])
        ).any():
            raise ValueError(
                f"Demand timing violation: {name}"
            )

        df[name] = demand_lookup.reindex(
            source_time
        ).to_numpy()

        expected_missing = int(hours * 2)
        actual_missing = df[name].isna().sum()

        if actual_missing != expected_missing:
            raise ValueError(
                f"Unexpected missing values in {name}: "
                f"{actual_missing}"
            )

    return df


def build_weather_features(weather):
    weather = weather.copy()

    weather["time"] = pd.to_datetime(
        weather["time"],
        utc=True,
    )

    if weather.duplicated(
        ["time", "location"]
    ).any():
        raise ValueError("Duplicate weather records.")

    if set(weather["location"]) != set(LOCATIONS):
        raise ValueError("Unexpected weather locations.")

    # Convert location-hour observations to wide format.
    wide = weather.pivot(
        index="time",
        columns="location",
        values=list(WEATHER_MAPPING),
    )

    wide.columns = [
        f"{location}_{WEATHER_MAPPING[variable]}"
        for variable, location in wide.columns
    ]

    return wide[WEATHER_FEATURES].sort_index()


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

    demand_features = build_demand_features(demand)
    weather_features = build_weather_features(weather)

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