"""Regional weather features for day-ahead forecasting."""

import pandas as pd

from gridcast_uk.features.feature_config import (
    LOCATIONS,
    WEATHER_MAPPING,
    WEATHER_FEATURES,
)


def build_weather_features(
    weather: pd.DataFrame,
) -> pd.DataFrame:
    """Transform regional hourly forecasts into model predictors.

    Convert the long-format weather dataset into a wide
    dataset containing one row per UTC forecast timestamp.

    Preserve missing forecast values without imputation.
    """

    weather = weather.copy()

    # Use UTC timestamps for consistent temporal alignment.
    weather["time"] = pd.to_datetime(
        weather["time"],
        utc=True,
    )

    # Each location must have at most one forecast
    # record for each valid timestamp.
    if weather.duplicated(
        ["time", "location"]
    ).any():
        raise ValueError("Duplicate weather records.")

    # Ensure that the dataset contains exactly the
    # eight approved regional locations.
    if set(weather["location"]) != set(LOCATIONS):
        raise ValueError("Unexpected weather locations.")

    # Transform location-hour observations from
    # long format into wide format.
    wide = weather.pivot(
        index="time",
        columns="location",
        values=list(WEATHER_MAPPING),
    )

    # Assign consistent and interpretable feature names.
    wide.columns = [
        f"{location}_{WEATHER_MAPPING[variable]}"
        for variable, location in wide.columns
    ]

    # Preserve the approved feature ordering and
    # chronological timestamp ordering.
    return wide[WEATHER_FEATURES].sort_index()

def add_temperature_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Construct nonlinear regional temperature predictors.

    Use equally weighted regional mean temperature
    and piecewise linear heating and cooling deviations.

    Thresholds are motivated by development-period EDA.

    Preserve missing values when any required regional
    temperature forecast is unavailable.
    """

    df = df.copy()

    # Identify the eight regional temperature predictors.
    temperature_columns = [
        f"{location}_temperature_c"
        for location in LOCATIONS
    ]

    # Initial thresholds motivated by exploratory analysis.
    heating_threshold = 15.0
    cooling_threshold = 21.0

    # Require forecasts from all eight locations.
    # Avoid changing the geographical representation
    # when regional observations are missing.
    df["temperature_mean_c"] = (
        df[temperature_columns]
        .mean(axis=1, skipna=False)
    )

    # Measure temperature deviation below the
    # proposed heating threshold.
    df["temperature_heating_deviation_c"] = (
        heating_threshold - df["temperature_mean_c"]
    ).clip(lower=0)

    # Measure temperature deviation above the
    # proposed cooling threshold.
    df["temperature_cooling_deviation_c"] = (
        df["temperature_mean_c"] - cooling_threshold
    ).clip(lower=0)

    return df