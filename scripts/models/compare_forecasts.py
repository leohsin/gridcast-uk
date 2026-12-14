"""Compare paired forecasting errors using a block bootstrap."""

import numpy as np
import pandas as pd

from evaluate_final import (
    METRICS_PATH,
    PREDICTIONS_PATH,
    RESULTS_DIR,
    load_frozen_manifest,
)

from gridcast_uk.features.feature_config import TARGET

from gridcast_uk.evaluation.metrics import (
    evaluate_predictions,
)


N_BOOTSTRAP = 10_000
BLOCK_LENGTHS = [7, 14, 28]
RANDOM_SEED = 42

OUTPUT_PATH = (
    RESULTS_DIR / "statistical_comparisons.csv"
)


def bootstrap_indices(n_days, block_length):
    """Generate circular moving-block bootstrap samples."""

    if not 1 <= block_length <= n_days:
        raise ValueError("Invalid bootstrap block length.")

    rng = np.random.default_rng(RANDOM_SEED)

    # Sample enough blocks to reconstruct the
    # original number of daily observations.
    n_blocks = int(
        np.ceil(n_days / block_length)
    )

    starts = rng.integers(
        0,
        n_days,
        size=(N_BOOTSTRAP, n_blocks),
    )

    offsets = np.arange(block_length)

    # Circular indexing permits blocks to wrap
    # around the end of the evaluation period.
    indices = (
        starts[:, :, None] + offsets
    ) % n_days

    indices = indices.reshape(
        N_BOOTSTRAP, -1
    )[:, :n_days]

    return indices


def main():

    # Verify the frozen configuration and original
    # research dataset before analysing predictions.
    manifest = load_frozen_manifest()

    predictions = pd.read_parquet(
        PREDICTIONS_PATH
    )

    metrics = pd.read_csv(
        METRICS_PATH
    ).set_index("model_id")

    assert len(predictions) == 15648
    assert len(metrics) == 6
    assert metrics.index.is_unique

    timestamps = pd.DatetimeIndex(
        predictions["settlement_start"]
    ).tz_convert("UTC")

    expected = pd.date_range(
        start="2026-01-01",
        end="2026-11-23",
        freq="30min",
        tz="UTC",
        inclusive="left",
    )

    # Require the exact evaluation timestamps
    # and chronological observation ordering.
    assert timestamps.equals(expected)

    y_true = predictions[TARGET]

    model_ids = metrics.index.tolist()

    absolute_errors = {}

    # Recalculate all aggregate metrics directly
    # from the saved timestamp-level forecasts.
    for model_id in model_ids:

        forecast = predictions[model_id]

        recomputed = evaluate_predictions(
            y_true,
            forecast,
        )

        for metric, value in recomputed.items():

            np.testing.assert_allclose(
                value,
                metrics.loc[model_id, metric],
                rtol=1e-10,
                atol=1e-8,
            )

        absolute_errors[model_id] = (
            forecast - y_true
        ).abs().to_numpy()

    print("Saved evaluation metrics reproduced: PASS")

    comparisons = []

    for config in manifest["models"]:

        scenario = config["scenario"]

        baseline_id = (
            f"{scenario}__"
            f"{config['reference_baseline']}"
        )

        comparisons.append({
            "scenario": scenario,
            "reference": baseline_id,
            "candidate": config["model_id"],
            "comparison_type": (
                "primary_vs_baseline"
                if config["role"] == "primary"
                else "challenger_vs_baseline"
            ),
        })

    # Compare the two fitted model families
    # independently within each scenario.
    for scenario in manifest["reference_baselines"]:

        comparisons.append({
            "scenario": scenario,
            "reference": f"{scenario}__ridge",
            "candidate": (
                f"{scenario}__hist_gradient_boosting"
            ),
            "comparison_type": "model_family",
        })

    assert len(comparisons) == 6

    # Each complete UTC day has exactly 48 intervals.
    observations_per_day = 48

    assert len(predictions) % observations_per_day == 0

    n_days = (
        len(predictions) // observations_per_day
    )

    assert n_days == 326

    records = []

    for block_length in BLOCK_LENGTHS:

        # Use identical resampling indices for every
        # comparison at a given block length.
        indices = bootstrap_indices(
            n_days,
            block_length,
        )

        for comparison in comparisons:

            reference = comparison["reference"]
            candidate = comparison["candidate"]

            # Positive differential means that the
            # candidate has lower absolute error.
            differential = (
                absolute_errors[reference]
                - absolute_errors[candidate]
            )

            daily_differential = (
                differential.reshape(
                    n_days,
                    observations_per_day,
                ).mean(axis=1)
            )

            observed = daily_differential.mean()

            expected_difference = (
                metrics.loc[reference, "mae_mw"]
                - metrics.loc[candidate, "mae_mw"]
            )

            np.testing.assert_allclose(
                observed,
                expected_difference,
                rtol=1e-10,
                atol=1e-8,
            )

            bootstrap_means = (
                daily_differential[indices]
                .mean(axis=1)
            )

            lower, upper = np.quantile(
                bootstrap_means,
                [0.025, 0.975],
            )

            records.append({
                **comparison,
                "n_observations": len(predictions),
                "n_days": n_days,
                "block_length_days": block_length,
                "n_bootstrap": N_BOOTSTRAP,
                "mae_reduction_mw": observed,
                "ci_lower_mw": lower,
                "ci_upper_mw": upper,
                "ci_excludes_zero": (
                    lower > 0 or upper < 0
                ),
            })

    results = pd.DataFrame(records)

    assert len(results) == 18

    assert not results.duplicated([
        "reference",
        "candidate",
        "block_length_days",
    ]).any()

    assert np.isfinite(
        results[[
            "mae_reduction_mw",
            "ci_lower_mw",
            "ci_upper_mw",
        ]].to_numpy()
    ).all()

    assert (
        results["ci_lower_mw"]
        <= results["ci_upper_mw"]
    ).all()

    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    display_columns = [
        "reference",
        "candidate",
        "block_length_days",
        "mae_reduction_mw",
        "ci_lower_mw",
        "ci_upper_mw",
        "ci_excludes_zero",
    ]

    print("\n=== PRIMARY BLOCK LENGTH: 7 DAYS ===")

    print(
        results.loc[
            results["block_length_days"] == 7,
            display_columns,
        ]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== BLOCK LENGTH SENSITIVITY ===")

    print(
        results[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== STATISTICAL COMPARISON VERIFICATION ===")
    print("Evaluation observations:", len(predictions))
    print("Complete UTC days:", n_days)
    print("Paired comparisons:", len(comparisons))
    print("Bootstrap repetitions:", N_BOOTSTRAP)
    print("Statistical result rows:", len(results))
    print("Original evaluation metrics reproduced: PASS")
    print("Additional models trained: NO")
    print("Results saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()