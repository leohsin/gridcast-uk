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

# Additional historical demand predictors using
# the conservative information cutoff.
CONSERVATIVE_HISTORICAL_FEATURES = [
    "demand_conservative_mean_24h_mw",
    "demand_conservative_std_24h_mw",
    "demand_conservative_mean_7d_mw",
    "demand_conservative_std_7d_mw",
    "demand_conservative_weekly_mean_mw",
    "demand_conservative_change_14d_mw",
]


# Additional historical demand predictors requiring
# stronger assumptions about timely data availability.
RECENT_HISTORICAL_FEATURES = [
    "demand_recent_mean_24h_mw",
    "demand_recent_std_24h_mw",
    "demand_recent_mean_7d_mw",
    "demand_recent_std_7d_mw",
    "demand_recent_weekly_mean_mw",
    "demand_recent_change_7d_mw",
]


HISTORICAL_DEMAND_FEATURES = (
    CONSERVATIVE_HISTORICAL_FEATURES
    + RECENT_HISTORICAL_FEATURES
)

# Extend the original feature groups without replacing
# them, enabling controlled ablation experiments.
FEATURE_GROUPS.update({
    "conservative_extended":
        FEATURE_GROUPS["conservative"]
        + CONSERVATIVE_HISTORICAL_FEATURES,

    "recent_demand_extended":
        FEATURE_GROUPS["recent_demand"]
        + HISTORICAL_DEMAND_FEATURES,

    "conservative_weather_extended":
        FEATURE_GROUPS["conservative_weather"]
        + CONSERVATIVE_HISTORICAL_FEATURES,

    "recent_demand_weather_extended":
        FEATURE_GROUPS["recent_demand_weather"]
        + HISTORICAL_DEMAND_FEATURES,
})

# Nonlinear temperature predictors motivated by
# the development-period weather EDA.
TEMPERATURE_FEATURES = [
    "temperature_mean_c",
    "temperature_heating_deviation_c",
    "temperature_cooling_deviation_c",
]


# Extend the weather-enabled configurations while
# preserving the existing experimental baselines.
FEATURE_GROUPS.update({
    "conservative_weather_nonlinear":
        FEATURE_GROUPS["conservative_weather_extended"]
        + TEMPERATURE_FEATURES,

    "recent_demand_weather_nonlinear":
        FEATURE_GROUPS["recent_demand_weather_extended"]
        + TEMPERATURE_FEATURES,
})

# Additional regional aggregation and spatial
# dispersion predictors.
SPATIAL_WEATHER_FEATURES = [
    "temperature_spatial_std_c",
    "shortwave_radiation_mean_wm2",
    "shortwave_radiation_spatial_std_wm2",
    "cloud_cover_mean_pct",
    "cloud_cover_spatial_std_pct",
    "wind_speed_mean_kmh",
    "wind_speed_spatial_std_kmh",
]


# Compact representation of regional weather conditions.
WEATHER_MEAN_FEATURES = [
    "temperature_mean_c",
    "shortwave_radiation_mean_wm2",
    "cloud_cover_mean_pct",
    "wind_speed_mean_kmh",
]


# Geographical variability across the eight locations.
WEATHER_DISPERSION_FEATURES = [
    "temperature_spatial_std_c",
    "shortwave_radiation_spatial_std_wm2",
    "cloud_cover_spatial_std_pct",
    "wind_speed_spatial_std_kmh",
]


# Nonlinear transformations excluding mean temperature,
# which is already included in WEATHER_MEAN_FEATURES.
TEMPERATURE_DEVIATION_FEATURES = [
    "temperature_heating_deviation_c",
    "temperature_cooling_deviation_c",
]


# Alternative weather representations for controlled
# experiments under identical demand information.
WEATHER_REPRESENTATIONS = {
    "mean":
        WEATHER_MEAN_FEATURES,

    "mean_dispersion":
        WEATHER_MEAN_FEATURES
        + WEATHER_DISPERSION_FEATURES,

    "mean_nonlinear":
        WEATHER_MEAN_FEATURES
        + TEMPERATURE_DEVIATION_FEATURES,

    "mean_dispersion_nonlinear":
        WEATHER_MEAN_FEATURES
        + WEATHER_DISPERSION_FEATURES
        + TEMPERATURE_DEVIATION_FEATURES,
}


# Construct alternative weather configurations under
# both historical demand availability assumptions.
for representation, columns in WEATHER_REPRESENTATIONS.items():

    FEATURE_GROUPS[
        f"conservative_weather_{representation}"
    ] = (
        FEATURE_GROUPS["conservative_extended"]
        + columns
    )

    FEATURE_GROUPS[
        f"recent_demand_weather_{representation}"
    ] = (
        FEATURE_GROUPS["recent_demand_extended"]
        + columns
    )

# Calendar-only interactions do not require
# weather forecast availability.
CALENDAR_INTERACTION_FEATURES = [
    "weekend_x_hour_sin",
    "weekend_x_hour_cos",
]


# Interactions between weather conditions and
# the cyclical representation of local time.
WEATHER_INTERACTION_FEATURES = [
    "heating_x_hour_sin",
    "heating_x_hour_cos",
    "cooling_x_hour_sin",
    "cooling_x_hour_cos",
    "radiation_x_hour_sin",
    "radiation_x_hour_cos",
]


INTERACTION_FEATURES = (
    CALENDAR_INTERACTION_FEATURES
    + WEATHER_INTERACTION_FEATURES
)


# Preserve existing experimental configurations
# for controlled comparisons.
FEATURE_GROUPS.update({
    "conservative_calendar_interactions":
        FEATURE_GROUPS["conservative_extended"]
        + CALENDAR_INTERACTION_FEATURES,

    "recent_demand_calendar_interactions":
        FEATURE_GROUPS["recent_demand_extended"]
        + CALENDAR_INTERACTION_FEATURES,

    "conservative_weather_interactions":
        FEATURE_GROUPS[
            "conservative_weather_mean_dispersion_nonlinear"
        ]
        + INTERACTION_FEATURES,

    "recent_demand_weather_interactions":
        FEATURE_GROUPS[
            "recent_demand_weather_mean_dispersion_nonlinear"
        ]
        + INTERACTION_FEATURES,
})