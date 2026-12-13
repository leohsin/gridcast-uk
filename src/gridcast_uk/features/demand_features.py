"""Calendar and historical demand features for day-ahead forecasting."""

import numpy as np
import pandas as pd

from holidays import country_holidays

from gridcast_uk.features.feature_config import (
    TARGET,
    TIMEZONE,
    FORECAST_HORIZON_HOURS,
    DEMAND_LAGS,
)

def add_calendar_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    df = df.copy()

    timestamp = df["settlement_start"]

    df["hour"] = (
        timestamp.dt.hour
        + timestamp.dt.minute / 60
    )

    df["day_of_week"] = timestamp.dt.dayofweek

    df["month"] = timestamp.dt.month

    df["is_weekend"] = (
        timestamp.dt.dayofweek >= 5
    ).astype(int)

    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    df["day_of_week_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["day_of_week_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["month_sin"] = np.sin(
    2 * np.pi * (df["month"] - 1) / 12
    )

    df["month_cos"] = np.cos(
    2 * np.pi * (df["month"] - 1) / 12
    )
    
    return df

def add_holiday_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Add regional official bank holiday indicators.

    Retain observed substitute holidays while excluding
    original weekend holiday dates. This definition has
    been validated against GOV.UK for 2021–2026.
    """
    df = df.copy()

    # Use GB local calendar dates rather than UTC dates.
    local_time = (
        df["settlement_start"]
        .dt.tz_convert("Europe/London")
    )

    years = sorted(
        local_time.dt.year.unique().tolist()
    )

    # Include observed substitute holidays and
    # exceptional government-designated bank holidays.
    england_holidays = country_holidays(
        "GB",
        subdiv="ENG",
        years=years,
        observed=True,
    )

    wales_holidays = country_holidays(
        "GB",
        subdiv="WLS",
        years=years,
        observed=True,
    )

    scotland_holidays = country_holidays(
        "GB",
        subdiv="SCT",
        years=years,
        observed=True,
    )

    # The library retains some original weekend holiday
    # dates alongside their official substitute dates.
    # Exclude these weekend dates to match GOV.UK's
    # official bank holiday calendar for 2021–2026.
    england_wales_dates = {
        date
        for date in set(england_holidays) | set(wales_holidays)
        if date.weekday() < 5
    }

    scotland_dates = {
        date
        for date in scotland_holidays
        if date.weekday() < 5
    }

    dates = local_time.dt.date

    # Preserve regional distinctions because holidays
    # do not necessarily apply throughout Great Britain.
    df["is_england_wales_holiday"] = (
        dates.isin(england_wales_dates).astype(int)
    )

    df["is_scotland_holiday"] = (
        dates.isin(scotland_dates).astype(int)
    )

    # Identify dates recognised as bank holidays
    # in at least one GB regional calendar.
    df["is_gb_holiday"] = (
        (df["is_england_wales_holiday"] == 1)
        | (df["is_scotland_holiday"] == 1)
    ).astype(int)

    return df

def build_demand_features(
    demand: pd.DataFrame,
) -> pd.DataFrame:
    """Construct calendar and historical demand features.

    Align historical demand using exact elapsed-time
    differences in UTC.

    Require every source settlement interval to end
    no later than the nominal forecast origin.

    Actual historical publication latency remains
    unverified.
    """

    # Select only the target and timestamp.
    # Exclude contemporaneous generation, interconnector
    # flows and other potentially unavailable variables.
    df = demand[
        ["settlement_start", TARGET]
    ].copy()

    # Use GB local time for calendar features.
    df["settlement_start"] = (
        pd.to_datetime(
            df["settlement_start"],
            utc=True,
        ).dt.tz_convert(TIMEZONE)
    )

    df = df.sort_values(
        "settlement_start"
    ).reset_index(drop=True)

    # Use UTC for elapsed-time calculations to avoid
    # daylight saving time alignment problems.
    utc = pd.DatetimeIndex(
        df["settlement_start"]
    ).tz_convert("UTC")

    if utc.has_duplicates or utc.hasnans:
        raise ValueError("Invalid demand timestamps.")

    # Require a continuous half-hourly demand series.
    expected = pd.date_range(
        utc.min(),
        utc.max(),
        freq="30min",
    )

    if not utc.equals(expected):
        raise ValueError("Demand coverage is incomplete.")

    # Construct calendar and regional holiday features.
    df = add_calendar_features(df)
    df = add_holiday_features(df)

    # Define the nominal 24-hour forecast origin.
    df["forecast_origin"] = (
        utc - pd.Timedelta(
            hours=FORECAST_HORIZON_HOURS
        )
    )

    # Create a timestamp-indexed historical demand series.
    demand_lookup = pd.Series(
        df[TARGET].to_numpy(),
        index=utc,
    )

    for name, hours in DEMAND_LAGS.items():

        source_time = utc - pd.Timedelta(hours=hours)

        # Historical demand represents a half-hour
        # settlement interval, not an instantaneous value.
        source_end = source_time + pd.Timedelta(minutes=30)

        # Prevent access to settlement intervals that
        # have not ended by the forecast origin.
        if (
            source_end
            > pd.DatetimeIndex(df["forecast_origin"])
        ).any():
            raise ValueError(
                f"Demand timing violation: {name}"
            )

        # Retrieve demand at the exact historical timestamp.
        df[name] = demand_lookup.reindex(
            source_time
        ).to_numpy()

        # Missing lag values should occur only at the
        # beginning of the available historical series.
        expected_missing = int(hours * 2)
        actual_missing = df[name].isna().sum()

        if actual_missing != expected_missing:
            raise ValueError(
                f"Unexpected missing values in {name}: "
                f"{actual_missing}"
            )

    return df

def add_historical_demand_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Construct additional historical demand predictors.

    Derive rolling statistics and historical comparisons
    from existing, temporally aligned demand lag columns.

    Require complete rolling windows and preserve missing
    values during the initial historical warm-up period.
    """

    df = df.copy()

    # Separate historical information assumptions.
    anchor_columns = {
        "conservative": "demand_lag_14d_mw",
        "recent": "demand_lag_24_5h_mw",
    }

    # Convert window lengths to half-hourly observations.
    windows = {
        "24h": 48,
        "7d": 336,
    }

    for scenario, anchor in anchor_columns.items():

        for window_name, window_size in windows.items():

            # The lagged series already enforces the
            # relevant historical information cutoff.
            rolling = df[anchor].rolling(
                window=window_size,
                min_periods=window_size,
            )

            df[
                f"demand_{scenario}_mean_{window_name}_mw"
            ] = rolling.mean()

            # Population standard deviation measures
            # variability within the historical window.
            df[
                f"demand_{scenario}_std_{window_name}_mw"
            ] = rolling.std(ddof=0)

    # Average corresponding historical weekly demand.
    conservative_weekly_lags = [
        "demand_lag_14d_mw",
        "demand_lag_21d_mw",
        "demand_lag_28d_mw",
    ]

    recent_weekly_lags = [
        "demand_lag_7d_mw",
        "demand_lag_14d_mw",
        "demand_lag_21d_mw",
        "demand_lag_28d_mw",
    ]

    # Do not calculate partial averages when any
    # required historical observation is missing.
    df["demand_conservative_weekly_mean_mw"] = (
        df[conservative_weekly_lags]
        .mean(axis=1, skipna=False)
    )

    df["demand_recent_weekly_mean_mw"] = (
        df[recent_weekly_lags]
        .mean(axis=1, skipna=False)
    )

    # Capture changes between historical periods.
    df["demand_conservative_change_14d_mw"] = (
        df["demand_lag_14d_mw"]
        - df["demand_lag_28d_mw"]
    )

    df["demand_recent_change_7d_mw"] = (
        df["demand_lag_7d_mw"]
        - df["demand_lag_14d_mw"]
    )

    return df