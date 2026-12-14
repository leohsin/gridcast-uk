"""Measure frozen model reliance on related information families."""

import numpy as np
import pandas as pd

from evaluate_final import (
    PREDICTIONS_PATH,
    RESULTS_DIR,
    load_frozen_manifest,
)

from tune_models import (
    FEATURE_PATH,
    build_model,
)

from gridcast_uk.features.feature_config import (
    TARGET,
    LOCATIONS,
    CALENDAR_FEATURES,
    CONSERVATIVE_LAGS,
    RECENT_LAGS,
    CONSERVATIVE_HISTORICAL_FEATURES,
    RECENT_HISTORICAL_FEATURES,
    INTERACTION_FEATURES,
)

from gridcast_uk.evaluation.splits import (
    build_evaluation_splits,
)

from gridcast_uk.evaluation.metrics import (
    mean_absolute_error,
)


N_REPEATS = 10
RANDOM_SEED = 42


# Define deterministic interactions using their
# original source predictors.
INTERACTION_SOURCES = {
    "weekend_x_hour_sin": (
        "is_weekend",
        "hour_sin",
    ),
    "weekend_x_hour_cos": (
        "is_weekend",
        "hour_cos",
    ),
    "heating_x_hour_sin": (
        "temperature_heating_deviation_c",
        "hour_sin",
    ),
    "heating_x_hour_cos": (
        "temperature_heating_deviation_c",
        "hour_cos",
    ),
    "cooling_x_hour_sin": (
        "temperature_cooling_deviation_c",
        "hour_sin",
    ),
    "cooling_x_hour_cos": (
        "temperature_cooling_deviation_c",
        "hour_cos",
    ),
    "radiation_x_hour_sin": (
        "shortwave_radiation_mean_wm2",
        "hour_sin",
    ),
    "radiation_x_hour_cos": (
        "shortwave_radiation_mean_wm2",
        "hour_cos",
    ),
}


CONSERVATIVE_HISTORY = (
    CONSERVATIVE_LAGS
    + CONSERVATIVE_HISTORICAL_FEATURES
)

RECENT_HISTORY = (
    RECENT_LAGS
    + RECENT_HISTORICAL_FEATURES
)


# Include regional, aggregated and transformed
# representations of each weather variable.
WEATHER_FAMILIES = {
    "temperature": [
        f"{location}_temperature_c"
        for location in LOCATIONS
    ] + [
        "temperature_mean_c",
        "temperature_spatial_std_c",
        "temperature_heating_deviation_c",
        "temperature_cooling_deviation_c",
    ],

    "solar_radiation": [
        f"{location}_shortwave_radiation"
        for location in LOCATIONS
    ] + [
        "shortwave_radiation_mean_wm2",
        "shortwave_radiation_spatial_std_wm2",
    ],

    "cloud_cover": [
        f"{location}_cloud_cover_pct"
        for location in LOCATIONS
    ] + [
        "cloud_cover_mean_pct",
        "cloud_cover_spatial_std_pct",
    ],

    "wind_speed": [
        f"{location}_wind_speed"
        for location in LOCATIONS
    ] + [
        "wind_speed_mean_kmh",
        "wind_speed_spatial_std_kmh",
    ],
}


ALL_WEATHER = [
    feature
    for family in WEATHER_FAMILIES.values()
    for feature in family
]


def build_importance_groups(columns):
    """Construct groups containing available predictors only."""

    groups = {
        "calendar": (
            "family",
            CALENDAR_FEATURES,
        ),
        "historical_demand": (
            "family",
            CONSERVATIVE_HISTORY + RECENT_HISTORY,
        ),
        "weather": (
            "family",
            ALL_WEATHER,
        ),
    }

    for name, features in WEATHER_FAMILIES.items():

        groups[name] = (
            "subfamily",
            features,
        )

    # Only subdivide historical demand when recent
    # demand information is present.
    if set(columns).intersection(RECENT_HISTORY):

        groups["conservative_history"] = (
            "subfamily",
            CONSERVATIVE_HISTORY,
        )

        groups["recent_history"] = (
            "subfamily",
            RECENT_HISTORY,
        )

    result = {}

    for name, (level, features) in groups.items():

        selected = [
            column
            for column in columns
            if column in features
        ]

        if selected:
            result[name] = (level, selected)

    # Every non-interaction predictor must belong
    # to exactly one broad information family.
    assigned = [
        column
        for level, features in result.values()
        if level == "family"
        for column in features
    ]

    assert len(assigned) == len(set(assigned))

    expected = (
        set(columns) - set(INTERACTION_FEATURES)
    )

    assert set(assigned) == expected

    return result


def verify_interactions(X):
    """Confirm that our interaction definitions are correct."""

    assert set(INTERACTION_SOURCES) == set(
        INTERACTION_FEATURES
    )

    for interaction, (left, right) in (
        INTERACTION_SOURCES.items()
    ):

        if interaction not in X.columns:
            continue

        assert left in X.columns
        assert right in X.columns

        np.testing.assert_allclose(
            X[interaction].to_numpy(),
            (X[left] * X[right]).to_numpy(),
            rtol=1e-10,
            atol=1e-8,
        )


def affected_interactions(X, selected_columns):
    """Identify interactions depending on selected predictors."""

    selected = set(selected_columns)

    return [
        interaction
        for interaction, sources
        in INTERACTION_SOURCES.items()
        if interaction in X.columns
        and selected.intersection(sources)
    ]


def permute_group(X, columns, permutation):
    """Jointly shuffle predictors and rebuild affected interactions."""

    perturbed = X.copy()

    # Convert to NumPy to prevent pandas from aligning
    # shuffled rows back to their original indices.
    perturbed[columns] = (
        X[columns].iloc[permutation].to_numpy()
    )

    for interaction in affected_interactions(X, columns):

        left, right = INTERACTION_SOURCES[interaction]

        perturbed[interaction] = (
            perturbed[left] * perturbed[right]
        )

    assert perturbed.columns.equals(X.columns)
    assert perturbed.index.equals(X.index)

    return perturbed


def main():

    manifest = load_frozen_manifest()

    features = pd.read_parquet(FEATURE_PATH)

    saved_predictions = pd.read_parquet(
        PREDICTIONS_PATH
    )

    splits = build_evaluation_splits(features)

    train = splits.final_fit
    evaluation = splits.evaluation

    assert len(train) == 31248
    assert len(evaluation) == 15648

    pd.testing.assert_series_equal(
        evaluation["settlement_start"].reset_index(
            drop=True
        ),
        saved_predictions["settlement_start"].reset_index(
            drop=True
        ),
    )

    np.testing.assert_array_equal(
        evaluation[TARGET].to_numpy(),
        saved_predictions[TARGET].to_numpy(),
    )

    y_train = train[TARGET]

    y_evaluation = evaluation[TARGET].to_numpy()

    # Reuse identical permutations across models
    # and information families.
    rng = np.random.default_rng(RANDOM_SEED)

    permutations = [
        rng.permutation(len(evaluation))
        for _ in range(N_REPEATS)
    ]

    records = []
    memberships = []

    for config in manifest["models"]:

        model_id = config["model_id"]
        columns = config["feature_columns"]

        print(f"\n=== {model_id.upper()} ===", flush=True)

        X_train = train[columns]
        X_evaluation = evaluation[columns]

        # Reconstruct the original frozen model.
        model = build_model(
            config["model"],
            config["parameters"],
        )

        model.fit(X_train, y_train)

        original_predictions = model.predict(
            X_evaluation
        )

        np.testing.assert_allclose(
            original_predictions,
            saved_predictions[model_id].to_numpy(),
            rtol=1e-10,
            atol=1e-8,
        )

        original_mae = mean_absolute_error(
            y_evaluation,
            original_predictions,
        )

        verify_interactions(X_evaluation)

        groups = build_importance_groups(columns)

        expected_groups = (
            7 if config["scenario"] == "conservative"
            else 9
        )

        assert len(groups) == expected_groups

        print("Original predictions reproduced: PASS")
        print("Interaction definitions verified: PASS")
        print("Original MAE:", round(original_mae, 3))
        print("Importance groups:", len(groups))

        for name, (level, selected) in groups.items():

            interactions = affected_interactions(
                X_evaluation,
                selected,
            )

            for feature in selected:

                memberships.append({
                    "model_id": model_id,
                    "group": name,
                    "level": level,
                    "feature": feature,
                    "action": "permute",
                })

            for feature in interactions:

                memberships.append({
                    "model_id": model_id,
                    "group": name,
                    "level": level,
                    "feature": feature,
                    "action": "recalculate",
                })

            group_importances = []

            for repeat, permutation in enumerate(
                permutations,
                start=1,
            ):

                X_permuted = permute_group(
                    X_evaluation,
                    selected,
                    permutation,
                )

                prediction = model.predict(
                    X_permuted
                )

                permuted_mae = mean_absolute_error(
                    y_evaluation,
                    prediction,
                )

                importance = (
                    permuted_mae - original_mae
                )

                group_importances.append(importance)

                records.append({
                    "model_id": model_id,
                    "scenario": config["scenario"],
                    "model": config["model"],
                    "role": config["role"],
                    "group": name,
                    "level": level,
                    "repeat": repeat,
                    "n_observations": len(evaluation),
                    "n_permuted_features": len(selected),
                    "n_recalculated_interactions":
                        len(interactions),
                    "original_mae_mw": original_mae,
                    "permuted_mae_mw": permuted_mae,
                    "importance_mw": importance,
                    "importance_pct": (
                        100 * importance / original_mae
                    ),
                })

            print(
                f"{name:<24} | "
                f"Features: {len(selected):>2} | "
                f"Interactions: {len(interactions):>2} | "
                f"MAE increase: "
                f"{np.mean(group_importances):>9.2f} MW",
                flush=True,
            )

    repeats = pd.DataFrame(records)

    membership = pd.DataFrame(memberships)

    assert len(repeats) == 320

    assert not repeats.duplicated([
        "model_id",
        "group",
        "repeat",
    ]).any()

    assert not membership.duplicated([
        "model_id",
        "group",
        "feature",
    ]).any()

    assert np.isfinite(
        repeats[[
            "original_mae_mw",
            "permuted_mae_mw",
            "importance_mw",
            "importance_pct",
        ]].to_numpy()
    ).all()

    summary = repeats.groupby(
        [
            "model_id",
            "scenario",
            "model",
            "role",
            "group",
            "level",
        ],
        sort=False,
    ).agg(
        n_repeats=("repeat", "size"),
        n_permuted_features=(
            "n_permuted_features", "first"
        ),
        n_recalculated_interactions=(
            "n_recalculated_interactions", "first"
        ),
        original_mae_mw=(
            "original_mae_mw", "first"
        ),
        mean_permuted_mae_mw=(
            "permuted_mae_mw", "mean"
        ),
        mean_importance_mw=(
            "importance_mw", "mean"
        ),
        std_importance_mw=(
            "importance_mw", "std"
        ),
        min_importance_mw=(
            "importance_mw", "min"
        ),
        max_importance_mw=(
            "importance_mw", "max"
        ),
        mean_importance_pct=(
            "importance_pct", "mean"
        ),
    ).reset_index()

    assert len(summary) == 32
    assert (summary["n_repeats"] == N_REPEATS).all()

    summary = summary.sort_values(
        [
            "model_id",
            "level",
            "mean_importance_mw",
            "group",
        ],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)

    summary["rank_within_level"] = (
        summary.groupby(["model_id", "level"])
        .cumcount() + 1
    )

    repeats.to_csv(
        RESULTS_DIR / "grouped_importance_repeats.csv",
        index=False,
    )

    summary.to_csv(
        RESULTS_DIR / "grouped_importance.csv",
        index=False,
    )

    membership.to_csv(
        RESULTS_DIR / "grouped_importance_membership.csv",
        index=False,
    )

    display_columns = [
        "group",
        "n_permuted_features",
        "n_recalculated_interactions",
        "mean_importance_mw",
        "std_importance_mw",
        "mean_importance_pct",
    ]

    for level in ["family", "subfamily"]:

        print(f"\n=== {level.upper()} IMPORTANCE ===")

        subset = summary.loc[
            summary["level"] == level
        ]

        for model_id, group in subset.groupby(
            "model_id"
        ):

            print(f"\n{model_id}")

            print(
                group[display_columns]
                .round(3)
                .to_string(index=False)
            )

    print("\n=== GROUPED IMPORTANCE VERIFICATION ===")
    print("Frozen models reconstructed: 4")
    print("Original predictions reproduced: PASS")
    print("Feature family coverage: PASS")
    print("Interaction definitions verified: PASS")
    print("Permutation result rows:", len(repeats))
    print("Summary result rows:", len(summary))
    print("Repetitions per group:", N_REPEATS)
    print("Hyperparameters changed: NO")
    print("Additional optimisation: NO")


if __name__ == "__main__":
    main()