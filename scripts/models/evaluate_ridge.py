"""Evaluate initial Ridge models on chronological validation data."""
import argparse

from pathlib import Path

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

from gridcast_uk.models.ridge import (
    build_ridge_model,
)


ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    ROOT / "data" / "processed" / "features.parquet"
)

RESULTS_DIR = (
    ROOT / "reports" / "results" / "validation"
)


# Initial regularisation strength.
# Hyperparameter optimisation will be conducted later.
ALPHA = 1.0


# Reference benchmarks selected using validation MAE.
REFERENCE_BASELINES = {
    "conservative": "weekly_average_3",
    "recent_demand": "persistence_24_5h",
}


# Start with the original four feature configurations
# before evaluating additional engineered predictors.
INITIAL_EXPERIMENTS = {
    "conservative": "conservative",
    "conservative_weather": "conservative",
    "recent_demand": "recent_demand",
    "recent_demand_weather": "recent_demand",
}

# Include every registered feature configuration
# in the controlled feature ablation experiment.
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
            "Evaluate Ridge forecasting models "
            "on chronological validation data."
        )
    )

    parser.add_argument(
        "--stage",
        choices=["initial", "ablation"],
        default="initial",
        help="Select the experimental feature configurations.",
    )

    args = parser.parse_args()

    if args.stage == "initial":
        experiments = INITIAL_EXPERIMENTS
    else:
        experiments = ABLATION_EXPERIMENTS

    features = pd.read_parquet(FEATURE_PATH)

    splits = build_evaluation_splits(features)

    train = splits.train_fit
    validation = splits.validation_selection

    y_train = train[TARGET]
    y_validation = validation[TARGET]

    # Calculate reference metrics directly from the
    # same validation observations used by Ridge.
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

    records = []

    for feature_group, scenario in experiments.items():

        columns = FEATURE_GROUPS[feature_group]

        # Use explicit predictor allowlists.
        X_train = train[columns]
        X_validation = validation[columns]

        # Construct an independent pipeline for each
        # experimental feature configuration.
        model = build_ridge_model(alpha=ALPHA)

        # Fit both scaler and Ridge on training only.
        model.fit(X_train, y_train)

        # Preserve the validation observation index.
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
            "model": "ridge",
            "scenario": scenario,
            "feature_group": feature_group,
            "n_features": len(columns),
            "alpha": ALPHA,
            "n_training": len(train),
            "reference_baseline":
                REFERENCE_BASELINES[scenario],
            "baseline_mae_mw": reference_mae,
            "mae_improvement_pct": improvement,
            **metrics,
        })

    results = pd.DataFrame(records)

    # All experiments must use identical training
    # and validation observations.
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

    print("=== TRAINING PERIOD ===")
    print("Start:", train["settlement_start"].min())
    print("End:", train["settlement_start"].max())
    print(f"Observations: {len(train):,}")

    print("\n=== VALIDATION PERIOD ===")
    print("Start:", validation["settlement_start"].min())
    print("End:", validation["settlement_start"].max())
    print(f"Observations: {len(validation):,}")

    display_columns = [
        "feature_group",
        "n_features",
        "alpha",
        "mae_mw",
        "rmse_mw",
        "wape_pct",
        "bias_mw",
        "baseline_mae_mw",
        "mae_improvement_pct",
    ]

    print(
    f"\n=== RIDGE {args.stage.upper()} "
    "VALIDATION RESULTS ==="
    )

    print(
        results[display_columns]
        .round(3)
        .to_string(index=False)
    )

    # Retain full precision for subsequent analysis.
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
    RESULTS_DIR / f"ridge_{args.stage}.csv"
    )

    results.to_csv(
        output_path,
        index=False,
    )

    print(f"\nResults saved to: {output_path}")
    print("2026 forecasting performance evaluated: NO")


if __name__ == "__main__":
    main()