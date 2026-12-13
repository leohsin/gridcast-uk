"""Shared configuration for day-ahead demand forecasting.

Define forecast timing, approved model predictors,
regional weather variables and feature groups.
"""

import pandas as pd


# Forecasting configuration.
TARGET = "national_demand_mw"
TIMEZONE = "Europe/London"
FORECAST_HORIZON_HOURS = 24

WEATHER_START = pd.Timestamp(
    "2024-03-07",
    tz=TIMEZONE,
)


# Locations used to represent regional weather.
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


# Calendar predictors known at the forecast origin.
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


# Exact elapsed-time demand lags, expressed in hours
# relative to the target settlement timestamp.
DEMAND_LAGS = {
    "demand_lag_24_5h_mw": 24.5,
    "demand_lag_2d_mw": 48,
    "demand_lag_7d_mw": 168,
    "demand_lag_14d_mw": 336,
    "demand_lag_21d_mw": 504,
    "demand_lag_28d_mw": 672,
}


# Older historical demand predictors with a larger
# allowance for potential publication delays.
# Actual historical publication latency is unverified.
CONSERVATIVE_LAGS = [
    "demand_lag_14d_mw",
    "demand_lag_21d_mw",
    "demand_lag_28d_mw",
]


# More recent observations that require stronger
# assumptions about timely demand availability.
RECENT_LAGS = [
    "demand_lag_24_5h_mw",
    "demand_lag_2d_mw",
    "demand_lag_7d_mw",
]


# Construct the 32 individual regional predictors.
WEATHER_FEATURES = [
    f"{location}_{variable}"
    for location in LOCATIONS
    for variable in WEATHER_MAPPING.values()
]


# Explicit feature groups enable controlled model
# comparisons under different information assumptions.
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