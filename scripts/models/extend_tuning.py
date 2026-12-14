"""Conduct the final bounded boosting hyperparameter search."""

import numpy as np
import pandas as pd

from tune_models import (
    FEATURE_PATH,
    RESULTS_DIR,
    REFERENCE_BASELINES,
    build_model,
)

from gridcast_uk.features.feature_config import (
    TARGET,
    FEATURE_GROUPS,
)

from gridcast_uk.evaluation.splits import (
    build_evaluation_splits,
)

from gridcast_uk.evaluation.metrics import (
    evaluate_predictions,
    mean_absolute_error,
)

from gridcast_uk.models.baselines import predict_baseline


def extension_grid(scenario, selected_leaves):
    """Investigate the identified search boundaries."""

    settings = [
        (0.1, 800, selected_leaves),
        (0.1, 1600, selected_leaves),
        (0.05, 800, selected_leaves),
        (0.05, 1600, selected_leaves),
        (0.2, 200, selected_leaves),
        (0.2, 400, selected_leaves),
    ]

    # Conservative candidates consistently favoured
    # the smallest previously tested tree size.
    if scenario == "conservative":

        settings.extend([
            (0.1, 400, 7),
            (0.1, 800, 7),
            (0.1, 1600, 7),
        ])

    return [
        {
            "learning_rate": rate,
            "max_iter": iterations,
            "max_leaf_nodes": leaves,
        }
        for rate, iterations, leaves in settings
    ]


def main():

    initial = pd.read_csv(
        RESULTS_DIR / "hyperparameter_search.csv"
    )

    initial_best = pd.read_csv(
        RESULTS_DIR
        / "hyperparameter_best_per_candidate.csv"
    )

    assert len(initial) == 162
    assert len(initial_best) == 13

    candidates = initial_best.loc[
        initial_best["model"] == "hist_gradient_boosting"
    ].copy()

    assert len(candidates) == 7

    features = pd.read_parquet(FEATURE_PATH)

    splits = build_evaluation_splits(features)

    train = splits.train_fit
    validation = splits.validation_selection

    y_train = train[TARGET]
    y_validation = validation[TARGET]

    # Recalculate reference benchmark errors using
    # the same validation observations as before.
    reference_maes = {}

    for scenario, baseline in REFERENCE_BASELINES.items():

        predictions = predict_baseline(
            validation,
            scenario,
            baseline,
        )

        reference_maes[scenario] = mean_absolute_error(
            y_validation,
            predictions,
        )

    records = []

    total = sum(
        len(extension_grid(
            row.scenario,
            int(row.max_leaf_nodes),
        ))
        for row in candidates.itertuples(index=False)
    )

    assert total == 51

    completed = 0

    for candidate in candidates.itertuples(index=False):

        model_name = candidate.model
        scenario = candidate.scenario
        feature_group = candidate.feature_group

        columns = FEATURE_GROUPS[feature_group]

        assert len(columns) == candidate.n_features

        X_train = train[columns]
        X_validation = validation[columns]

        reference_mae = reference_maes[scenario]

        assert np.isclose(
            reference_mae,
            candidate.baseline_mae_mw,
            rtol=1e-10,
            atol=1e-8,
        )

        grid = extension_grid(
            scenario,
            int(candidate.max_leaf_nodes),
        )

        for parameters in grid:

            completed += 1

            model = build_model(
                model_name,
                parameters,
            )

            # Preserve the original chronological
            # fitting and validation protocol.
            model.fit(X_train, y_train)

            assert model.n_iter_ == parameters["max_iter"]

            train_predictions = pd.Series(
                model.predict(X_train),
                index=X_train.index,
            )

            validation_predictions = pd.Series(
                model.predict(X_validation),
                index=X_validation.index,
            )

            train_mae = mean_absolute_error(
                y_train,
                train_predictions,
            )

            metrics = evaluate_predictions(
                y_validation,
                validation_predictions,
            )

            validation_mae = metrics["mae_mw"]

            records.append({
                "model": model_name,
                "scenario": scenario,
                "feature_group": feature_group,
                "n_features": len(columns),
                "alpha": np.nan,
                **parameters,
                "is_default": False,
                "n_training": len(train),
                "train_mae_mw": train_mae,
                "generalisation_gap_mw": (
                    validation_mae - train_mae
                ),
                "reference_baseline":
                    REFERENCE_BASELINES[scenario],
                "baseline_mae_mw": reference_mae,
                "mae_improvement_pct": (
                    1 - validation_mae / reference_mae
                ) * 100,
                "initial_mae_mw": candidate.initial_mae_mw,
                "tuning_improvement_pct": (
                    1
                    - validation_mae
                    / candidate.initial_mae_mw
                ) * 100,
                **metrics,
            })

            print(
                f"[{completed}/{total}] "
                f"{feature_group} | "
                f"{parameters} | "
                f"Train MAE: {train_mae:.2f} | "
                f"Validation MAE: {validation_mae:.2f}",
                flush=True,
            )

    extension = pd.DataFrame(records)

    assert len(extension) == 51

    # Match the original experiment result schema.
    assert set(extension.columns) == set(initial.columns)

    extension = extension[initial.columns]

    combined = pd.concat(
        [initial, extension],
        ignore_index=True,
    )

    assert len(combined) == 213

    identity_columns = [
        "model",
        "scenario",
        "feature_group",
        "alpha",
        "learning_rate",
        "max_iter",
        "max_leaf_nodes",
    ]

    assert not combined.duplicated(
        identity_columns
    ).any()

    assert (combined["n_training"] == 13728).all()

    assert (
        combined["n_observations"] == 16848
    ).all()

    assert combined["is_default"].sum() == 13

    # Retain the same ranking and tie-breaking
    # criteria as the initial search.
    combined = combined.sort_values([
        "model",
        "scenario",
        "mae_mw",
        "rmse_mw",
        "n_features",
        "feature_group",
        "max_iter",
        "max_leaf_nodes",
        "learning_rate",
        "alpha",
    ]).reset_index(drop=True)

    best = combined.groupby(
        ["model", "scenario", "feature_group"],
        sort=False,
    ).head(1).reset_index(drop=True)

    assert len(best) == 13

    comparison = initial_best.merge(
        best,
        on=[
            "model",
            "scenario",
            "feature_group",
        ],
        suffixes=("_before", "_after"),
        validate="one_to_one",
    )

    assert len(comparison) == 13

    # Extending the search must never discard
    # a previously better-performing configuration.
    assert (
        comparison["mae_mw_after"]
        <= comparison["mae_mw_before"] + 1e-8
    ).all()

    comparison["extension_improvement_pct"] = (
        1
        - comparison["mae_mw_after"]
        / comparison["mae_mw_before"]
    ) * 100

    best_per_family = best.groupby(
        ["model", "scenario"],
        sort=False,
    ).head(1)

    assert len(best_per_family) == 4

    # Preserve the original search artifacts.
    # Write the extended results to separate files.
    extension.to_csv(
        RESULTS_DIR / "hyperparameter_extension.csv",
        index=False,
    )

    combined.to_csv(
        RESULTS_DIR / "hyperparameter_search_combined.csv",
        index=False,
    )

    best.to_csv(
        RESULTS_DIR / "hyperparameter_final_per_candidate.csv",
        index=False,
    )

    print("\n=== EXTENSION IMPROVEMENT ===")

    print(
        comparison[[
            "model",
            "scenario",
            "feature_group",
            "mae_mw_before",
            "mae_mw_after",
            "extension_improvement_pct",
        ]]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== FINAL BEST PARAMETERS PER CANDIDATE ===")

    display_columns = [
        "model",
        "scenario",
        "feature_group",
        "n_features",
        "alpha",
        "learning_rate",
        "max_iter",
        "max_leaf_nodes",
        "train_mae_mw",
        "mae_mw",
        "rmse_mw",
        "wape_pct",
        "bias_mw",
        "generalisation_gap_mw",
        "mae_improvement_pct",
    ]

    print(
        best[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== FINAL BEST MODEL PER FAMILY AND SCENARIO ===")

    print(
        best_per_family[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== SEARCH VERIFICATION ===")
    print(f"Additional experiments: {len(extension)}")
    print(f"Combined experiments: {len(combined)}")
    print(f"Final candidates: {len(best)}")
    print("Original search results retained: YES")
    print("Duplicate experiments: 0")
    print("Common evaluation sample: PASS")
    print("2026 forecasting performance evaluated: NO")


if __name__ == "__main__":
    main()