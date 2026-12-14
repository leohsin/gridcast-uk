"""Optimise shortlisted forecasting models using chronological validation."""

from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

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

from gridcast_uk.models.baselines import (
    predict_baseline,
)

from gridcast_uk.models.ridge import (
    build_ridge_model,
)

from gridcast_uk.models.gradient_boosting import (
    build_gradient_boosting_model,
)


ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    ROOT / "data" / "processed" / "features.parquet"
)

RESULTS_DIR = (
    ROOT / "reports" / "results" / "validation"
)


# Fixed reference baselines selected previously.
REFERENCE_BASELINES = {
    "conservative": "weekly_average_3",
    "recent_demand": "persistence_24_5h",
}


# Explicit search spaces for reproducibility.
RIDGE_ALPHAS = [
    0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0
]

BOOSTING_LEARNING_RATES = [0.03, 0.1]
BOOSTING_MAX_ITER = [100, 200, 400]
BOOSTING_MAX_LEAF_NODES = [15, 31, 63]


DEFAULT_PARAMETERS = {
    "ridge": {
        "alpha": 1.0,
    },
    "hist_gradient_boosting": {
        "learning_rate": 0.1,
        "max_iter": 200,
        "max_leaf_nodes": 31,
    },
}


def parameter_grid(model_name):
    """Generate all registered hyperparameter combinations."""

    if model_name == "ridge":

        return [
            {"alpha": alpha}
            for alpha in RIDGE_ALPHAS
        ]

    if model_name == "hist_gradient_boosting":

        return [
            {
                "learning_rate": learning_rate,
                "max_iter": max_iter,
                "max_leaf_nodes": max_leaf_nodes,
            }
            for learning_rate, max_iter, max_leaf_nodes
            in product(
                BOOSTING_LEARNING_RATES,
                BOOSTING_MAX_ITER,
                BOOSTING_MAX_LEAF_NODES,
            )
        ]

    raise ValueError(f"Unknown model: {model_name}")


def build_model(model_name, parameters):
    """Construct an independent model for each experiment."""

    if model_name == "ridge":
        return build_ridge_model(**parameters)

    if model_name == "hist_gradient_boosting":
        return build_gradient_boosting_model(**parameters)

    raise ValueError(f"Unknown model: {model_name}")


def main():

    features = pd.read_parquet(FEATURE_PATH)

    splits = build_evaluation_splits(features)

    train = splits.train_fit
    validation = splits.validation_selection

    y_train = train[TARGET]
    y_validation = validation[TARGET]

    shortlist = pd.read_csv(
        RESULTS_DIR / "candidate_shortlist.csv"
    )

    assert len(shortlist) == 13

    assert not shortlist.duplicated(
        ["model", "scenario", "feature_group"]
    ).any()

    # Calculate scenario-specific reference MAEs
    # from the common validation sample.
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

    total_experiments = sum(
        len(parameter_grid(row.model))
        for row in shortlist.itertuples(index=False)
    )

    assert total_experiments == 162

    print("=== HYPERPARAMETER SEARCH ===")
    print(f"Candidates: {len(shortlist)}")
    print(f"Experiments: {total_experiments}")
    print(f"Training rows: {len(train):,}")
    print(f"Validation rows: {len(validation):,}")

    records = []

    completed = 0
    reproduced_defaults = 0

    search_start = perf_counter()

    for candidate in shortlist.itertuples(index=False):

        model_name = candidate.model
        scenario = candidate.scenario
        feature_group = candidate.feature_group

        columns = FEATURE_GROUPS[feature_group]

        assert len(columns) == candidate.n_features

        X_train = train[columns]
        X_validation = validation[columns]

        for parameters in parameter_grid(model_name):

            completed += 1

            model = build_model(
                model_name,
                parameters,
            )

            # Fit exclusively on the permitted
            # initial training observations.
            model.fit(X_train, y_train)

            if model_name == "hist_gradient_boosting":
                assert model.n_iter_ == parameters["max_iter"]

            # Training predictions are used only
            # to diagnose model fitting behaviour.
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

            reference_mae = reference_maes[scenario]

            improvement = (
                1 - validation_mae / reference_mae
            ) * 100

            is_default = (
                parameters == DEFAULT_PARAMETERS[model_name]
            )

            # Original settings must reproduce the
            # previously measured ablation results.
            if is_default:

                assert np.isclose(
                    validation_mae,
                    candidate.initial_mae_mw,
                    rtol=1e-10,
                    atol=1e-8,
                ), feature_group

                assert np.isclose(
                    metrics["rmse_mw"],
                    candidate.initial_rmse_mw,
                    rtol=1e-10,
                    atol=1e-8,
                ), feature_group

                reproduced_defaults += 1

            records.append({
                "model": model_name,
                "scenario": scenario,
                "feature_group": feature_group,
                "n_features": len(columns),
                **parameters,
                "is_default": is_default,
                "n_training": len(train),
                "train_mae_mw": train_mae,
                "generalisation_gap_mw": (
                    validation_mae - train_mae
                ),
                "reference_baseline":
                    REFERENCE_BASELINES[scenario],
                "baseline_mae_mw": reference_mae,
                "mae_improvement_pct": improvement,
                "initial_mae_mw": candidate.initial_mae_mw,
                "tuning_improvement_pct": (
                    1
                    - validation_mae
                    / candidate.initial_mae_mw
                ) * 100,
                **metrics,
            })

            print(
                f"[{completed}/{total_experiments}] "
                f"{model_name} | {feature_group} | "
                f"{parameters} | "
                f"Train MAE: {train_mae:.2f} | "
                f"Validation MAE: {validation_mae:.2f}",
                flush=True,
            )

    results = pd.DataFrame(records)

    # Verify complete search coverage and reproducibility.
    assert len(results) == 162
    assert reproduced_defaults == 13
    assert results["is_default"].sum() == 13

    assert (results["n_training"] == 13728).all()
    assert (results["n_observations"] == 16848).all()

    identity_columns = [
        "model",
        "scenario",
        "feature_group",
        "alpha",
        "learning_rate",
        "max_iter",
        "max_leaf_nodes",
    ]

    assert not results.duplicated(
        identity_columns
    ).any()

    # Rank configurations using validation MAE.
    # Use RMSE and simpler settings as tie-breakers.
    results = results.sort_values([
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

    # Retain the best parameter combination
    # for every shortlisted model-feature configuration.
    best_per_candidate = results.groupby(
        ["model", "scenario", "feature_group"],
        sort=False,
    ).head(1).reset_index(drop=True)

    assert len(best_per_candidate) == 13

    # Because the search includes the original settings,
    # the selected MAE must not exceed the initial MAE.
    assert (
        best_per_candidate["mae_mw"]
        <= best_per_candidate["initial_mae_mw"] + 1e-8
    ).all()

    best_per_family = best_per_candidate.groupby(
        ["model", "scenario"],
        sort=False,
    ).head(1)

    assert len(best_per_family) == 4

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Preserve full-precision search results.
    results.to_csv(
        RESULTS_DIR / "hyperparameter_search.csv",
        index=False,
    )

    best_per_candidate.to_csv(
        RESULTS_DIR / "hyperparameter_best_per_candidate.csv",
        index=False,
    )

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
        "generalisation_gap_mw",
        "tuning_improvement_pct",
        "mae_improvement_pct",
    ]

    print("\n=== BEST PARAMETERS PER CANDIDATE ===")

    print(
        best_per_candidate[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== BEST MODEL PER FAMILY AND SCENARIO ===")

    print(
        best_per_family[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== SEARCH VERIFICATION ===")
    print(f"Total experiments: {len(results)}")
    print(f"Original configurations reproduced: {reproduced_defaults}/13")
    print("Common evaluation sample: PASS")
    print("Duplicate experiments: 0")
    print("Search coverage: PASS")
    print("Initial performance reproducibility: PASS")

    elapsed = perf_counter() - search_start

    print(f"Total search time: {elapsed:.2f}s")
    print(f"Results saved to: {RESULTS_DIR}")
    print("2026 forecasting performance evaluated: NO")


if __name__ == "__main__":
    main()