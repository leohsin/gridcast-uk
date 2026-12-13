import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast_uk.data.neso import (
    parse_settlement_dates,
    process_demand_data,
    save_dataframe,
    validate_raw_demand_data,
)


ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data/raw"
PROCESSED_DIR = ROOT / "data/processed"

TIMEZONE = "Europe/London"
TARGET = "national_demand_mw"


def prepare_demand(start_year, end_date):
    if end_date.year < start_year:
        raise ValueError("Invalid date range.")

    frames = []

    for year in range(start_year, end_date.year + 1):
        path = RAW_DIR / f"historic_demand_{year}.parquet"

        print(f"\nProcessing NESO demand: {year}")

        df = pd.read_parquet(path)

        dates = parse_settlement_dates(
            df["SETTLEMENT_DATE"]
        )

        df = df.loc[
            dates.dt.date <= end_date
        ].copy()

        indicator = "FORECAST_ACTUAL_INDICATOR"

        if indicator in df.columns:
            if not df[indicator].isin(["A", "F"]).all():
                raise ValueError(
                    f"Invalid demand indicators in {year}."
                )

            forecast_count = df[indicator].eq("F").sum()

            df = df.loc[
                df[indicator].eq("A")
            ].copy()

            print(
                f"Forecast records excluded: "
                f"{forecast_count:,}"
            )
        else:
            print(
                "Actual/forecast indicator unavailable "
                "in historical source."
            )

        validate_raw_demand_data(df)

        df["SOURCE_YEAR"] = year

        processed = process_demand_data(df)

        if not processed["settlement_start"].dt.year.eq(year).all():
            raise ValueError(
                f"Unexpected settlement year in {path.name}."
            )

        frames.append(processed)

        print(f"Accepted rows: {len(processed):,}")

    demand = (
        pd.concat(frames, ignore_index=True, sort=False)
        .sort_values("settlement_start")
        .reset_index(drop=True)
    )

    validate_demand(demand, start_year, end_date)

    return demand


def validate_demand(df, start_year, end_date):
    timestamps = pd.DatetimeIndex(
        df["settlement_start"]
    )

    if timestamps.hasnans:
        raise ValueError("Missing settlement timestamps.")

    if timestamps.has_duplicates:
        raise ValueError("Duplicate settlement timestamps.")

    if not timestamps.is_monotonic_increasing:
        raise ValueError("Unsorted settlement timestamps.")

    expected = pd.date_range(
        start=pd.Timestamp(
            date(start_year, 1, 1),
            tz=TIMEZONE,
        ),
        end=pd.Timestamp(
            end_date + timedelta(days=1),
            tz=TIMEZONE,
        ),
        freq="30min",
        inclusive="left",
    )

    missing = expected.difference(timestamps)
    unexpected = timestamps.difference(expected)

    if len(missing) or len(unexpected):
        raise ValueError(
            f"Timestamp coverage mismatch: "
            f"{len(missing)} missing, "
            f"{len(unexpected)} unexpected."
        )

    if not np.isfinite(df[TARGET]).all():
        raise ValueError("Non-finite demand values.")

    if not df[TARGET].gt(0).all():
        raise ValueError("Non-positive demand values.")

    print("\n=== DEMAND VALIDATION ===")
    print("Duplicate timestamps: 0")
    print("Missing settlement periods: 0")
    print("Unexpected settlement periods: 0")
    print("Invalid demand values: 0")

    print("\n=== ROWS BY YEAR ===")
    print(df.groupby("source_year").size())

    print("\n=== DEMAND SUMMARY (MW) ===")
    print(df[TARGET].describe().round(2))

WEATHER_LOCATIONS = {
    "london",
    "birmingham",
    "manchester",
    "leeds",
    "newcastle",
    "cardiff",
    "glasgow",
    "edinburgh",
}

WEATHER_COLUMNS = [
    "temperature_2m_previous_day1",
    "shortwave_radiation_previous_day1",
    "cloud_cover_previous_day1",
    "wind_speed_10m_previous_day1",
]

# Use archived hourly averaged radiation forecasts.
RADIATION = "shortwave_radiation_previous_day1"
CLOUD = "cloud_cover_previous_day1"
WIND = "wind_speed_10m_previous_day1"

MAX_RADIATION = 1500.0


def prepare_weather(end_date):
    paths = [
        RAW_DIR / "weather_forecasts_2024_2025_by_location.parquet",
        RAW_DIR / "weather_forecasts_2026_by_location.parquet",
    ]

    frames = []

    for path in paths:
        print(f"\nLoading weather: {path.name}")

        df = pd.read_parquet(path)

        required = ["time", "location"] + WEATHER_COLUMNS

        missing_columns = set(required) - set(df.columns)

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        frames.append(df[required].copy())

        print(f"Loaded rows: {len(df):,}")

    weather = pd.concat(
        frames,
        ignore_index=True,
    )

    weather["time"] = pd.to_datetime(
        weather["time"],
        utc=True,
    )

    # Keep one extra hour for subsequent
    # half-hourly feature construction.
    end_timestamp = pd.Timestamp(
        end_date + timedelta(days=1),
        tz="UTC",
    )

    weather = weather.loc[
        weather["time"] <= end_timestamp
    ].copy()

    weather = weather.sort_values(
        ["location", "time"]
    ).reset_index(drop=True)

    validate_weather_coverage(
        weather,
        end_timestamp,
    )

    # Standardise numerical types.
    for column in WEATHER_COLUMNS:
        weather[column] = pd.to_numeric(
            weather[column],
            errors="raise",
        ).astype("float64")

    print("\n=== ORIGINAL MISSING VALUES ===")
    print(weather[WEATHER_COLUMNS].isna().sum())

    # Flag physically implausible radiation.
    invalid_radiation = (
        weather[RADIATION].lt(0)
        | weather[RADIATION].gt(MAX_RADIATION)
        | np.isinf(weather[RADIATION])
    )

    weather["radiation_invalid"] = invalid_radiation

    print("\n=== RADIATION QUALITY CONTROL ===")
    print(
        f"Invalid radiation observations: "
        f"{invalid_radiation.sum():,}"
    )

    if invalid_radiation.any():
        anomalies = weather.loc[invalid_radiation]

        print("\nAnomalies by year:")
        print(
            anomalies.groupby(
                anomalies["time"].dt.year
            ).size()
        )

        print("\nAnomalies by location:")
        print(anomalies.groupby("location").size())

    weather.loc[invalid_radiation, RADIATION] = np.nan

    validate_weather_values(weather)

    return weather


def validate_weather_coverage(weather, end_timestamp):
    if weather["time"].isna().any():
        raise ValueError("Missing weather timestamps.")

    if weather.duplicated(["location", "time"]).any():
        raise ValueError("Duplicate weather observations.")

    if set(weather["location"]) != WEATHER_LOCATIONS:
        raise ValueError("Missing or unexpected locations.")

    expected = pd.date_range(
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=end_timestamp,
        freq="h",
    )

    for location, group in weather.groupby("location"):
        actual = pd.DatetimeIndex(group["time"])

        missing = expected.difference(actual)
        unexpected = actual.difference(expected)

        if len(missing) or len(unexpected):
            raise ValueError(
                f"{location}: "
                f"{len(missing)} missing timestamps, "
                f"{len(unexpected)} unexpected timestamps."
            )

    print("\n=== WEATHER COVERAGE VALIDATION ===")
    print("Locations: 8")
    print("Duplicate observations: 0")
    print("Missing hourly timestamps: 0")


def validate_weather_values(weather):
    if np.isinf(weather[WEATHER_COLUMNS]).any().any():
        raise ValueError("Infinite weather values.")

    if (
        weather[RADIATION].lt(0)
        | weather[RADIATION].gt(MAX_RADIATION)
    ).any():
        raise ValueError("Invalid solar radiation.")

    if (
        weather[CLOUD].lt(0)
        | weather[CLOUD].gt(100)
    ).any():
        raise ValueError("Invalid cloud cover.")

    if weather[WIND].lt(0).any():
        raise ValueError("Invalid wind speed.")

    print("\n=== CLEANED WEATHER SUMMARY ===")
    print(
        weather[WEATHER_COLUMNS]
        .describe()
        .round(2)
        .to_string()
    )

    print("\n=== REMAINING MISSING VALUES ===")
    print(weather[WEATHER_COLUMNS].isna().sum())

    # Identify timestamps where all four variables
    # are available across all eight locations.
    complete_rows = (
        weather[WEATHER_COLUMNS]
        .notna()
        .all(axis=1)
    )

    complete_hours = (
        complete_rows.groupby(weather["time"])
        .all()
    )

    available = complete_hours[complete_hours]

    print("\n=== FORECAST AVAILABILITY ===")
    print("Complete hourly timestamps:", len(available))
    print(
        "Incomplete hourly timestamps:",
        (~complete_hours).sum(),
    )

    if not available.empty:
        print("First complete hour:", available.index.min())
        print("Last complete hour:", available.index.max())

    print("\nWeather value validation passed.")

def main():
    parser = argparse.ArgumentParser(
        description="Prepare and validate GridCast UK data."
    )

    parser.add_argument(
        "--source",
        choices=["demand", "weather"],
        default="demand",
    )

    parser.add_argument(
        "--start-year",
        type=int,
        default=2021,
    )

    parser.add_argument(
        "--end-date",
        type=date.fromisoformat,
        required=True,
    )

    args = parser.parse_args()

    output_path = (
        PROCESSED_DIR / f"{args.source}.parquet"
    )

    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}"
        )

    if args.source == "demand":
        df = prepare_demand(
            start_year=args.start_year,
            end_date=args.end_date,
        )

        time_column = "settlement_start"

    else:
        df = prepare_weather(
            end_date=args.end_date,
        )

        time_column = "time"

    save_dataframe(df, output_path)

    print(
        f"\n{args.source.upper()} PREPARATION COMPLETE"
    )
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print("Start:", df[time_column].min())
    print("End:", df[time_column].max())
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()