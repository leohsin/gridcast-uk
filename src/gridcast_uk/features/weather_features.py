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

def add_spatial_weather_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Construct regional weather aggregation features.

    Calculate equally weighted regional means and
    population standard deviations across the eight
    selected locations at each forecast timestamp.

    Require complete regional observations and
    preserve missing values without imputation.

    Mean temperature is constructed separately
    by add_temperature_features().
    """

    df = df.copy()

    # Map regional weather column suffixes to
    # their aggregated feature names.
    variable_configs = {
        "temperature_c": {
            "mean": None,
            "std": "temperature_spatial_std_c",
        },
        "shortwave_radiation": {
            "mean": "shortwave_radiation_mean_wm2",
            "std": "shortwave_radiation_spatial_std_wm2",
        },
        "cloud_cover_pct": {
            "mean": "cloud_cover_mean_pct",
            "std": "cloud_cover_spatial_std_pct",
        },
        "wind_speed": {
            "mean": "wind_speed_mean_kmh",
            "std": "wind_speed_spatial_std_kmh",
        },
    }

    for variable, config in variable_configs.items():

        # Select the eight regional forecasts
        # belonging to the same weather variable.
        columns = [
            f"{location}_{variable}"
            for location in LOCATIONS
        ]

        regional = df[columns]

        # Calculate the equally weighted regional mean.
        # Temperature mean is already implemented.
        if config["mean"] is not None:
            df[config["mean"]] = regional.mean(
                axis=1,
                skipna=False,
            )

        # Measure geographical dispersion at each
        # forecast timestamp, not temporal variability.
        df[config["std"]] = regional.std(
            axis=1,
            ddof=0,
            skipna=False,
        )

    return df