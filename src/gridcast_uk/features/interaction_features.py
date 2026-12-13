"""Calendar and weather interaction features."""

import pandas as pd


def add_interaction_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Construct calendar and weather interactions.

    Allow calendar and weather effects to vary
    smoothly across the daily demand cycle.

    Operate on temporally aligned demand and weather
    features without using the observed target.

    Preserve missing values without imputation.
    """

    df = df.copy()

    # Map existing predictors to interpretable
    # interaction feature prefixes.
    interaction_variables = {
        "weekend": "is_weekend",
        "heating": "temperature_heating_deviation_c",
        "cooling": "temperature_cooling_deviation_c",
        "radiation": "shortwave_radiation_mean_wm2",
    }

    for prefix, column in interaction_variables.items():

        # Interact each predictor with both components
        # of the cyclical hour representation.
        for hour_feature in ["hour_sin", "hour_cos"]:

            feature_name = f"{prefix}_x_{hour_feature}"

            df[feature_name] = (
                df[column] * df[hour_feature]
            )

    return df