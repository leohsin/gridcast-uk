"""Analyse monthly and seasonal electricity demand forecast errors."""

import numpy as np
import pandas as pd

from evaluate_final import (
    METRICS_PATH,
    PREDICTIONS_PATH,
    RESULTS_DIR,
    load_frozen_manifest,
)

from gridcast_uk.features.feature_config import (
    TARGET,
    TIMEZONE,
)

from gridcast_uk.evaluation.metrics import (
    evaluate_predictions,
)


SEASON_MAP = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn",
}

SEASON_ORDER = [
    "Winter",
    "Spring",
    "Summer",
    "Autumn",
]


def evaluate_groups(
    predictions,
    model_metadata,
    reference_baselines,
    group_column,
):
    """Calculate comparable metrics within temporal groups."""

    records = []

    for group, sample in predictions.groupby(
        group_column,
        observed=True,
        sort=True,
    ):

        y_true = sample[TARGET]

        # Calculate benchmark performance separately
        # within each temporal group.
        baseline_maes = {}

        for scenario, baseline in (
            reference_baselines.items()
        ):

            baseline_id = f"{scenario}__{baseline}"

            metrics = evaluate_predictions(
                y_true,
                sample[baseline_id],
            )

            baseline_maes[scenario] = (
                metrics["mae_mw"]
            )

        for model in model_metadata.itertuples(
            index=False
        ):

            model_id = model.model_id

            metrics = evaluate_predictions(
                y_true,
                sample[model_id],
            )

            reference_mae = baseline_maes[
                model.scenario
            ]

            improvement = (
                100 * (
                    1 - metrics["mae_mw"]
                    / reference_mae
                )
                if reference_mae > 0
                else np.nan
            )

            records.append({
                group_column: group,
                "scenario": model.scenario,
                "model_id": model_id,
                "model": model.model,
                "role": model.role,
                "period_start":
                    sample["settlement_start"].min(),
                "period_end":
                    sample["settlement_start"].max(),
                "mean_demand_mw": y_true.mean(),
                "baseline_mae_mw": reference_mae,
                "mae_improvement_pct": improvement,
                **metrics,
            })

    return pd.DataFrame(records)


def verify_aggregation(
    grouped_results,
    overall_metrics,
):
    """Verify that grouped metrics reconstruct overall metrics."""

    for model_id, group in grouped_results.groupby(
        "model_id"
    ):

        weights = group["n_observations"].to_numpy()

        reference = overall_metrics.loc[model_id]

        assert weights.sum() == reference["n_observations"]

        # MAE and bias are observation-weighted means.
        for metric in ["mae_mw", "bias_mw"]:

            reconstructed = np.average(
                group[metric],
                weights=weights,
            )

            np.testing.assert_allclose(
                reconstructed,
                reference[metric],
                rtol=1e-10,
                atol=1e-8,
            )

        # Reconstruct RMSE from weighted squared RMSE.
        reconstructed_rmse = np.sqrt(
            np.average(
                group["rmse_mw"] ** 2,
                weights=weights,
            )
        )

        np.testing.assert_allclose(
            reconstructed_rmse,
            reference["rmse_mw"],
            rtol=1e-10,
            atol=1e-8,
        )

        # WAPE is weighted by total absolute demand.
        # National demand is positive in this dataset.
        demand_weights = (
            group["mean_demand_mw"]
            * group["n_observations"]
        )

        reconstructed_wape = np.average(
            group["wape_pct"],
            weights=demand_weights,
        )

        np.testing.assert_allclose(
            reconstructed_wape,
            reference["wape_pct"],
            rtol=1e-10,
            atol=1e-8,
        )


def main():

    manifest = load_frozen_manifest()

    predictions = pd.read_parquet(
        PREDICTIONS_PATH
    )

    overall_metrics = pd.read_csv(
        METRICS_PATH
    )

    assert len(predictions) == 15648
    assert len(overall_metrics) == 6

    assert overall_metrics["model_id"].is_unique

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

    assert timestamps.equals(expected)

    assert (predictions[TARGET] > 0).all()

    # Calendar-based error analysis uses UK local time,
    # rather than UTC, to reflect local demand behaviour.
    local_time = predictions[
        "settlement_start"
    ].dt.tz_convert(TIMEZONE)

    predictions["month"] = local_time.dt.strftime(
        "%Y-%m"
    )

    predictions["season"] = (
        local_time.dt.month.map(SEASON_MAP)
    )

    predictions["season"] = pd.Categorical(
        predictions["season"],
        categories=SEASON_ORDER,
        ordered=True,
    )

    assert predictions["season"].notna().all()

    reference_baselines = manifest[
        "reference_baselines"
    ]

    monthly = evaluate_groups(
        predictions,
        overall_metrics,
        reference_baselines,
        group_column="month",
    )

    seasonal = evaluate_groups(
        predictions,
        overall_metrics,
        reference_baselines,
        group_column="season",
    )

    assert len(monthly) == 11 * 6
    assert len(seasonal) == 4 * 6

    assert not monthly.duplicated(
        ["month", "model_id"]
    ).any()

    assert not seasonal.duplicated(
        ["season", "model_id"]
    ).any()

    overall_indexed = overall_metrics.set_index(
        "model_id"
    )

    verify_aggregation(
        monthly,
        overall_indexed,
    )

    verify_aggregation(
        seasonal,
        overall_indexed,
    )

    monthly.to_csv(
        RESULTS_DIR / "monthly_metrics.csv",
        index=False,
    )

    seasonal.to_csv(
        RESULTS_DIR / "seasonal_metrics.csv",
        index=False,
    )

    print("=== MONTHLY OBSERVATION COUNTS ===")

    print(
        predictions.groupby("month")
        .size()
        .to_string()
    )

    print("\n=== MONTHLY MAE (MW) ===")

    print(
        monthly.pivot(
            index="month",
            columns="model_id",
            values="mae_mw",
        )
        .round(2)
        .to_string()
    )

    print("\n=== MONTHLY WAPE (%) ===")

    print(
        monthly.pivot(
            index="month",
            columns="model_id",
            values="wape_pct",
        )
        .round(3)
        .to_string()
    )

    print("\n=== MONTHLY BIAS (MW) ===")

    print(
        monthly.pivot(
            index="month",
            columns="model_id",
            values="bias_mw",
        )
        .round(2)
        .to_string()
    )

    print("\n=== SEASONAL PERFORMANCE ===")

    display_columns = [
        "season",
        "model_id",
        "n_observations",
        "mean_demand_mw",
        "mae_mw",
        "rmse_mw",
        "wape_pct",
        "bias_mw",
        "mae_improvement_pct",
    ]

    print(
        seasonal[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== TEMPORAL ANALYSIS VERIFICATION ===")
    print("Evaluation observations:", len(predictions))
    print("Monthly result rows:", len(monthly))
    print("Seasonal result rows:", len(seasonal))
    print("Monthly metric reconstruction: PASS")
    print("Seasonal metric reconstruction: PASS")
    print("Additional models trained: NO")


if __name__ == "__main__":
    main()