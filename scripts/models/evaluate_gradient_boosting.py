"""Evaluate histogram gradient boosting forecasting models."""

import argparse
from pathlib import Path
from time import perf_counter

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
)

from gridcast_uk.models.baselines import (
    predict_baseline,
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


# Fixed initial hyperparameters.
# Optimisation will be conducted in a separate stage.
LEARNING_RATE = 0.1
MAX_ITER = 200
MAX_LEAF_NODES = 31


REFERENCE_BASELINES = {
    "conservative": "weekly_average_3",
    "recent_demand": "persistence_24_5h",
}


INITIAL_EXPERIMENTS = {
    "conservative": "conservative",
    "conservative_weather": "conservative",
    "recent_demand": "recent_demand",
    "recent_demand_weather": "recent_demand",
}


ABLATION_EXPERIMENTS = {
    feature_group: (
        "recent_demand"
        if feature_group.startswith("recent_demand")
        else "conservative"
    )
    for feature_group in FEATURE_GROUPS
}


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate histogram gradient boosting "
            "on chronological validation data."
        )
    )

    parser.add_argument(
        "--stage",
        choices=["initial", "ablation"],
        default="initial",
    )

    args = parser.parse_args()

    experiments = (
        INITIAL_EXPERIMENTS
        if args.stage == "initial"
        else ABLATION_EXPERIMENTS
    )

    features = pd.read_parquet(FEATURE_PATH)

    splits = build_evaluation_splits(features)

    train = splits.train_fit
    validation = splits.validation_selection

    y_train = train[TARGET]
    y_validation = validation[TARGET]

    # Recalculate reference benchmarks using exactly
    # the same validation observations.
    baseline_metrics = {}

    for scenario, baseline in REFERENCE_BASELINES.items():

        predictions = predict_baseline(
            validation,
            scenario,
            baseline,
        )

        baseline_metrics[scenario] = (
            evaluate_predictions(
                y_validation,
                predictions,
            )
        )

    print("=== TRAINING PERIOD ===")
    print("Start:", train["settlement_start"].min())
    print("End:", train["settlement_start"].max())
    print(f"Observations: {len(train):,}")

    print("\n=== VALIDATION PERIOD ===")
    print("Start:", validation["settlement_start"].min())
    print("End:", validation["settlement_start"].max())
    print(f"Observations: {len(validation):,}")

    records = []

    for i, (feature_group, scenario) in enumerate(
        experiments.items(),
        start=1,
    ):

        columns = FEATURE_GROUPS[feature_group]

        X_train = train[columns]
        X_validation = validation[columns]

        print(
            f"\n[{i}/{len(experiments)}] "
            f"Training {feature_group}",
            flush=True,
        )

        # Construct an independent model for each
        # feature configuration.
        model = build_gradient_boosting_model(
            learning_rate=LEARNING_RATE,
            max_iter=MAX_ITER,
            max_leaf_nodes=MAX_LEAF_NODES,
        )

        # Tree-based models do not require scaling.
        start_time = perf_counter()

        model.fit(X_train, y_train)

        fit_seconds = perf_counter() - start_time

        assert model.n_iter_ == MAX_ITER

        predictions = pd.Series(
            model.predict(X_validation),
            index=X_validation.index,
            name="prediction_mw",
        )

        metrics = evaluate_predictions(
            y_validation,
            predictions,
        )

        reference_mae = baseline_metrics[
            scenario
        ]["mae_mw"]

        improvement = (
            1 - metrics["mae_mw"] / reference_mae
        ) * 100

        records.append({
            "model": "hist_gradient_boosting",
            "scenario": scenario,
            "feature_group": feature_group,
            "n_features": len(columns),
            "learning_rate": LEARNING_RATE,
            "max_iter": MAX_ITER,
            "max_leaf_nodes": MAX_LEAF_NODES,
            "n_training": len(train),
            "reference_baseline":
                REFERENCE_BASELINES[scenario],
            "baseline_mae_mw": reference_mae,
            "mae_improvement_pct": improvement,
            **metrics,
        })

        print(
            f"MAE: {metrics['mae_mw']:.3f} MW"
        )

        print(
            f"Training time: {fit_seconds:.2f}s"
        )

    results = pd.DataFrame(records)

    assert len(results) == len(experiments)
    assert results["feature_group"].is_unique

    assert (
        results["n_training"] == len(train)
    ).all()

    assert (
        results["n_observations"] == len(validation)
    ).all()

    results = results.sort_values(
        ["scenario", "mae_mw"]
    ).reset_index(drop=True)

    display_columns = [
        "feature_group",
        "n_features",
        "mae_mw",
        "rmse_mw",
        "wape_pct",
        "bias_mw",
        "baseline_mae_mw",
        "mae_improvement_pct",
    ]

    print(
        f"\n=== GRADIENT BOOSTING "
        f"{args.stage.upper()} VALIDATION RESULTS ==="
    )

    print(
        results[display_columns]
        .round(3)
        .to_string(index=False)
    )

    # Store full-precision performance metrics.
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        RESULTS_DIR
        / f"gradient_boosting_{args.stage}.csv"
    )

    results.to_csv(
        output_path,
        index=False,
    )

    print(f"\nResults saved to: {output_path}")
    print("2026 forecasting performance evaluated: NO")


if __name__ == "__main__":
    main()