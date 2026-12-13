import numpy as np
import pandas as pd

from holidays import country_holidays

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

def add_demand_lag(
    df: pd.DataFrame,
    lag_days: int,
    column_name: str,
) -> pd.DataFrame:
    source = df[
        [
            "settlement_date",
            "settlement_period",
            "national_demand_mw",
        ]
    ].copy()

    source["settlement_date"] = (
        source["settlement_date"]
        + pd.Timedelta(days=lag_days)
    )

    source = source.rename(
        columns={
            "national_demand_mw": column_name
        }
    )

    result = df.merge(
        source,
        on=[
            "settlement_date",
            "settlement_period",
        ],
        how="left",
        validate="one_to_one",
    )

    return result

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
    df: pd.DataFrame,
) -> pd.DataFrame:
    df = df.copy()

    df = add_calendar_features(df)

    df = add_holiday_features(df)

    df = add_demand_lag(
        df=df,
        lag_days=1,
        column_name="demand_lag_1d_mw",
    )

    df = add_demand_lag(
        df=df,
        lag_days=2,
        column_name="demand_lag_2d_mw",
    )

    df = add_demand_lag(
        df=df,
        lag_days=7,
        column_name="demand_lag_7d_mw",
    )

    df["demand_change_1d_mw"] = (
        df["demand_lag_1d_mw"]
        - df["demand_lag_2d_mw"]
    )

    return df