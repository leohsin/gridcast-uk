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