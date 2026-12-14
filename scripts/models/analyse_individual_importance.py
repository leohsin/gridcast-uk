"""Measure individual predictor sensitivity in frozen models."""

from time import perf_counter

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

from analyse_grouped_importance import (
    RANDOM_SEED,
    verify_interactions,
)

from gridcast_uk.features.feature_config import TARGET

from gridcast_uk.evaluation.splits import (
    build_evaluation_splits,
)

from gridcast_uk.evaluation.metrics import (
    mean_absolute_error,
)


N_REPEATS = 5
TOP_FEATURES = 15


def main():

    start_time = perf_counter()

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

    # Confirm alignment with the original evaluation.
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

    # Use the same seeded permutations across
    # all individual features and fitted models.
    rng = np.random.default_rng(RANDOM_SEED)

    permutations = [
        rng.permutation(len(evaluation))
        for _ in range(N_REPEATS)
    ]

    total_features = sum(
        config["n_features"]
        for config in manifest["models"]
    )

    assert total_features == 193

    records = []

    for config in manifest["models"]:

        model_id = config["model_id"]
        columns = config["feature_columns"]

        print(
            f"\n=== {model_id.upper()} ===",
            flush=True,
        )

        X_train = train[columns]
        X_evaluation = evaluation[columns]

        # Reconstruct the exact frozen model.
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

        print("Original predictions reproduced: PASS")
        print("Predictors:", len(columns))
        print("Original MAE:", round(original_mae, 3))

        # Preserve a reference to verify that our
        # perturbations never modify the original data.
        original_features = X_evaluation.copy(deep=True)

        for feature_number, feature in enumerate(
            columns,
            start=1,
        ):

            importances = []

            for repeat, permutation in enumerate(
                permutations,
                start=1,
            ):

                X_permuted = X_evaluation.copy()

                # Shuffle exactly one stored column.
                # Positional assignment avoids pandas
                # restoring the original index alignment.
                X_permuted[feature] = (
                    X_evaluation[feature]
                    .array.take(permutation)
                )

                assert X_permuted.index.equals(
                    X_evaluation.index
                )

                assert X_permuted.columns.equals(
                    X_evaluation.columns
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

                importances.append(importance)

                records.append({
                    "model_id": model_id,
                    "scenario": config["scenario"],
                    "model": config["model"],
                    "role": config["role"],
                    "feature": feature,
                    "repeat": repeat,
                    "n_observations": len(evaluation),
                    "original_mae_mw": original_mae,
                    "permuted_mae_mw": permuted_mae,
                    "importance_mw": importance,
                    "importance_pct": (
                        100 * importance / original_mae
                    ),
                })

            print(
                f"[{feature_number}/{len(columns)}] "
                f"{feature:<45} | "
                f"MAE increase: "
                f"{np.mean(importances):>9.2f} MW",
                flush=True,
            )

        # Confirm that all perturbations were isolated
        # from the original evaluation feature matrix.
        pd.testing.assert_frame_equal(
            X_evaluation,
            original_features,
            check_exact=True,
        )

        # Verify that the unmodified model still
        # generates its original predictions.
        np.testing.assert_allclose(
            model.predict(X_evaluation),
            original_predictions,
            rtol=1e-10,
            atol=1e-8,
        )

    repeats = pd.DataFrame(records)

    assert len(repeats) == 965

    assert not repeats.duplicated([
        "model_id",
        "feature",
        "repeat",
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
            "feature",
        ],
        sort=False,
    ).agg(
        n_repeats=("repeat", "size"),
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

    assert len(summary) == 193

    assert (
        summary["n_repeats"] == N_REPEATS
    ).all()

    # Rank features by their signed importance.
    # Negative importance values are retained.
    summary = summary.sort_values(
        [
            "model_id",
            "mean_importance_mw",
            "feature",
        ],
        ascending=[True, False, True],
    ).reset_index(drop=True)

    summary["rank"] = (
        summary.groupby("model_id")
        .cumcount() + 1
    )

    for config in manifest["models"]:

        selected = summary.loc[
            summary["model_id"] == config["model_id"]
        ]

        assert set(selected["feature"]) == set(
            config["feature_columns"]
        )

        assert len(selected) == config["n_features"]

    repeats.to_csv(
        RESULTS_DIR / "individual_importance_repeats.csv",
        index=False,
    )

    summary.to_csv(
        RESULTS_DIR / "individual_importance.csv",
        index=False,
    )

    display_columns = [
        "rank",
        "feature",
        "mean_importance_mw",
        "std_importance_mw",
        "mean_importance_pct",
    ]

    print("\n=== TOP INDIVIDUAL FEATURE IMPORTANCE ===")

    for model_id, group in summary.groupby(
        "model_id"
    ):

        print(f"\n{model_id}")

        print(
            group[display_columns]
            .head(TOP_FEATURES)
            .round(3)
            .to_string(index=False)
        )

    print("\n=== NEGATIVE IMPORTANCE FEATURES ===")

    negative = summary.loc[
        summary["mean_importance_mw"] < 0
    ]

    if negative.empty:

        print("None")

    else:

        print(
            negative[[
                "model_id",
                "feature",
                "mean_importance_mw",
                "std_importance_mw",
            ]]
            .round(3)
            .to_string(index=False)
        )

    print("\n=== INDIVIDUAL IMPORTANCE VERIFICATION ===")
    print("Frozen models reconstructed: 4")
    print("Original predictions reproduced: PASS")
    print("Original feature matrices unchanged: PASS")
    print("Feature coverage: PASS")
    print("Summary result rows:", len(summary))
    print("Permutation result rows:", len(repeats))
    print("Repetitions per feature:", N_REPEATS)
    print("Hyperparameters changed: NO")
    print("Additional optimisation: NO")

    print(
        "Runtime (seconds):",
        round(perf_counter() - start_time, 2),
    )


if __name__ == "__main__":
    main()