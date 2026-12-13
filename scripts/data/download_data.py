import argparse
import re
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from gridcast_uk.data.neso import (
    HISTORIC_DEMAND_RESOURCE_IDS,
    fetch_all_demand_data,
    save_dataframe,
    validate_raw_demand_data,
)
from gridcast_uk.data.weather import (
    aggregate_gb_weather,
    fetch_gb_weather_forecasts,
)


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data/raw"


def check_output_paths(paths):
    for path in paths:
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )


def download_demand(years, output_dir):
    years = sorted(set(years))

    for year in years:
        if year not in HISTORIC_DEMAND_RESOURCE_IDS:
            raise ValueError(
                f"NESO resource not configured for {year}"
            )

    paths = [
        output_dir / f"historic_demand_{year}.parquet"
        for year in years
    ]

    check_output_paths(paths)

    for year, path in zip(years, paths):
        print(f"\nDownloading NESO demand: {year}")

        df = fetch_all_demand_data(
            year=year,
            page_size=1000,
        )

        validate_raw_demand_data(df)
        save_dataframe(df, path)

        print(f"Saved {len(df):,} rows to {path}")


def download_weather(
    start_date,
    end_date,
    label,
    output_dir,
    aggregate=False,
    include_next_hour=False,
):
    if start_date > end_date:
        raise ValueError("Start date must precede end date.")

    if not re.fullmatch(r"\d{4}(?:_\d{4})?", label):
        raise ValueError(
            "Label must be YYYY or YYYY_YYYY."
        )

    regional_path = (
        output_dir
        / f"weather_forecasts_{label}_by_location.parquet"
    )

    aggregate_path = (
        output_dir
        / f"weather_forecasts_{label}.parquet"
    )

    paths = [regional_path]

    if aggregate:
        paths.append(aggregate_path)

    check_output_paths(paths)

    # Extra forecast hour for half-hourly interpolation.
    end_timestamp = (
    pd.Timestamp(end_date, tz="UTC")
    + pd.Timedelta(hours=24 if include_next_hour else 23)
    )

    weather_end = end_timestamp.date()

    df = fetch_gb_weather_forecasts(
        start_date=start_date,
        end_date=weather_end,
    )

    df["time"] = pd.to_datetime(df["time"], utc=True)

    df = df.loc[
        df["time"] <= end_timestamp
    ].copy()

    if df.empty:
        raise ValueError("Weather dataset is empty.")

    if df.duplicated(["location", "time"]).any():
        raise ValueError("Duplicate weather observations.")

    df = df.sort_values(
        ["location", "time"]
    ).reset_index(drop=True)

    save_dataframe(df, regional_path)

    print(f"Saved {len(df):,} rows to {regional_path}")

    if aggregate:
        aggregated = aggregate_gb_weather(df)
        save_dataframe(aggregated, aggregate_path)

        print(
            f"Saved {len(aggregated):,} rows "
            f"to {aggregate_path}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="GridCast UK data collection."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RAW_DIR,
    )

    subparsers = parser.add_subparsers(
        dest="source",
        required=True,
    )

    demand = subparsers.add_parser(
        "demand",
        help="Download NESO electricity demand.",
    )

    demand.add_argument(
        "--years",
        type=int,
        nargs="+",
        required=True,
    )

    weather = subparsers.add_parser(
        "weather",
        help="Download regional weather forecasts.",
    )

    weather.add_argument(
        "--start-date",
        type=date.fromisoformat,
        required=True,
    )

    weather.add_argument(
        "--end-date",
        type=date.fromisoformat,
        required=True,
    )

    weather.add_argument(
        "--label",
        required=True,
    )

    weather.add_argument(
        "--aggregate",
        action="store_true",
    )
    
    weather.add_argument(
    "--include-next-hour",
    action="store_true",
    help="Include midnight UTC after the requested end date.",
    )

    args = parser.parse_args()

    if args.source == "demand":
        download_demand(
            years=args.years,
            output_dir=args.output_dir,
        )

    elif args.source == "weather":
        download_weather(
            start_date=args.start_date,
            end_date=args.end_date,
            label=args.label,
            output_dir=args.output_dir,
            aggregate=args.aggregate,
            include_next_hour=args.include_next_hour,
        )


if __name__ == "__main__":
    main()