"""Evaluate naive benchmarks on the development validation period."""

from pathlib import Path

import pandas as pd

from gridcast_uk.features.feature_config import TARGET

from gridcast_uk.evaluation.splits import (
    build_evaluation_splits,
)

from gridcast_uk.evaluation.metrics import (
    evaluate_predictions,
)

from gridcast_uk.models.baselines import (
    BASELINE_COLUMNS,
    predict_baseline,
)


ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    ROOT / "data" / "processed" / "features.parquet"
)

RESULTS_DIR = (
    ROOT / "reports" / "results" / "validation"
)


def main():

    features = pd.read_parquet(FEATURE_PATH)

    # Apply the fixed chronological evaluation protocol.
    splits = build_evaluation_splits(features)

    # Use only the permitted validation selection sample.
    # Do not evaluate predictions against 2026 targets.
    validation = splits.validation_selection

    y_true = validation[TARGET]

    records = []

    for scenario, baselines in BASELINE_COLUMNS.items():

        for baseline in baselines:

            predictions = predict_baseline(
                validation,
                scenario,
                baseline,
            )

            metrics = evaluate_predictions(
                y_true,
                predictions,
            )

            records.append({
                "scenario": scenario,
                "baseline": baseline,
                **metrics,
            })

    results = pd.DataFrame(records)

    # Verify that all baselines use identical observations.
    assert len(results) == 8

    assert (
        results["n_observations"] == len(validation)
    ).all()

    # Rank baselines independently within each scenario.
    results["mae_rank"] = (
        results.groupby("scenario")["mae_mw"]
        .rank(method="min")
        .astype(int)
    )

    results = results.sort_values(
        ["scenario", "mae_mw", "baseline"]
    ).reset_index(drop=True)

    print("=== VALIDATION PERIOD ===")
    print("Start:", validation["settlement_start"].min())
    print("End:", validation["settlement_start"].max())
    print(f"Observations: {len(validation):,}")

    print("\n=== BASELINE VALIDATION RESULTS ===")
    print(results.round(3).to_string(index=False))

    # Identify the lowest-MAE benchmark within each
    # information availability scenario.
    best = results.groupby(
        "scenario",
        sort=False,
    ).head(1)

    print("\n=== BEST BASELINE PER SCENARIO ===")
    print(best.round(3).to_string(index=False))
    # Persist full-precision validation results.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_DIR / "baselines.csv"

    results.to_csv(
        output_path,
        index=False,
    )

    print(f"\nResults saved to: {output_path}")

    print("\n2026 forecasting performance evaluated: NO")


if __name__ == "__main__":
    main()