"""Investigate extreme and persistent forecasting failures."""

import numpy as np
import pandas as pd

from analyse_temporal_errors import (
    evaluate_groups,
    verify_aggregation,
)

from analyse_conditional_errors import WEATHER_COLUMNS

from analyse_intraday_errors import MODEL_LABELS

from evaluate_final import (
    METRICS_PATH,
    PREDICTIONS_PATH,
    RESULTS_DIR,
    load_frozen_manifest,
)

from tune_models import FEATURE_PATH

from gridcast_uk.features.feature_config import (
    TARGET,
    TIMEZONE,
)


TOP_INTERVALS = 10
TOP_DAYS = 5


def main():

    manifest = load_frozen_manifest()

    predictions = pd.read_parquet(PREDICTIONS_PATH)

    overall_metrics = pd.read_csv(METRICS_PATH)

    assert len(predictions) == 15648
    assert len(overall_metrics) == 6
    assert overall_metrics["model_id"].is_unique

    expected = pd.date_range(
        start="2026-01-01",
        end="2026-11-23",
        freq="30min",
        tz="UTC",
        inclusive="left",
    )

    # Retrieve weather conditions from the frozen
    # forecasting dataset.
    context = pd.read_parquet(
        FEATURE_PATH,
        columns=[
            "settlement_start",
            TARGET,
            *WEATHER_COLUMNS,
        ],
    ).rename(columns={
        TARGET: "feature_target_mw",
    })

    predictions = predictions.merge(
        context,
        on="settlement_start",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    assert len(predictions) == 15648

    timestamps = pd.DatetimeIndex(
        predictions["settlement_start"]
    ).tz_convert("UTC")

    assert timestamps.equals(expected)

    np.testing.assert_array_equal(
        predictions[TARGET].to_numpy(),
        predictions["feature_target_mw"].to_numpy(),
    )

    assert np.isfinite(
        predictions[WEATHER_COLUMNS].to_numpy()
    ).all()

    assert (predictions[TARGET] > 0).all()

    predictions["local_date"] = (
        predictions["settlement_start"]
        .dt.tz_convert(TIMEZONE)
        .dt.strftime("%Y-%m-%d")
    )

    # Analyse complete local calendar days.
    # DST transition days contain 46 or 50 intervals.
    daily_counts = predictions.groupby(
        "local_date"
    ).size()

    assert len(daily_counts) == 326
    assert daily_counts.isin([46, 48, 50]).all()

    reference_baselines = manifest[
        "reference_baselines"
    ]

    daily_metrics = evaluate_groups(
        predictions,
        overall_metrics,
        reference_baselines,
        group_column="local_date",
    )

    assert len(daily_metrics) == 326 * 6

    verify_aggregation(
        daily_metrics,
        overall_metrics.set_index("model_id"),
    )

    # Identify the worst forecasting intervals.
    interval_records = []

    for config in manifest["models"]:

        model_id = config["model_id"]

        baseline_id = (
            f"{config['scenario']}__"
            f"{config['reference_baseline']}"
        )

        errors = predictions[model_id] - predictions[TARGET]

        sample = predictions[[
            "settlement_start",
            "forecast_origin",
            "local_date",
            *WEATHER_COLUMNS,
        ]].copy()

        sample["actual_mw"] = predictions[TARGET]
        sample["prediction_mw"] = predictions[model_id]

        sample["baseline_prediction_mw"] = (
            predictions[baseline_id]
        )

        sample["signed_error_mw"] = errors
        sample["absolute_error_mw"] = errors.abs()

        sample["baseline_absolute_error_mw"] = (
            predictions[baseline_id]
            - predictions[TARGET]
        ).abs()

        # Deterministic selection in case of tied errors.
        worst = sample.sort_values(
            ["absolute_error_mw", "settlement_start"],
            ascending=[False, True],
        ).head(TOP_INTERVALS).copy()

        worst.insert(
            0,
            "rank",
            range(1, len(worst) + 1),
        )

        worst.insert(0, "model_id", model_id)
        worst.insert(0, "scenario", config["scenario"])
        worst.insert(0, "role", config["role"])

        interval_records.append(worst)

    worst_intervals = pd.concat(
        interval_records,
        ignore_index=True,
    )

    assert len(worst_intervals) == 4 * TOP_INTERVALS

    assert not worst_intervals.duplicated([
        "model_id",
        "settlement_start",
    ]).any()

    # Summarise actual demand and forecast weather
    # conditions for each complete calendar day.
    daily_context = predictions.groupby(
        "local_date"
    ).agg(
        min_demand_mw=(TARGET, "min"),
        max_demand_mw=(TARGET, "max"),
        daily_mean_temperature_c=(
            "temperature_mean_c", "mean"
        ),
        daily_mean_radiation_wm2=(
            "shortwave_radiation_mean_wm2", "mean"
        ),
        daily_max_radiation_wm2=(
            "shortwave_radiation_mean_wm2", "max"
        ),
        daily_mean_cloud_pct=(
            "cloud_cover_mean_pct", "mean"
        ),
        daily_mean_wind_kmh=(
            "wind_speed_mean_kmh", "mean"
        ),
    ).reset_index()

    daily_metrics = daily_metrics.merge(
        daily_context,
        on="local_date",
        how="left",
        validate="many_to_one",
    )

    assert len(daily_metrics) == 1956

    fitted_daily = daily_metrics.loc[
        daily_metrics["role"] != "baseline"
    ].copy()

    # Select difficult days independently for each
    # fitted model, rather than individual intervals.
    worst_days = (
        fitted_daily.sort_values(
            ["model_id", "mae_mw", "local_date"],
            ascending=[True, False, True],
        )
        .groupby("model_id", sort=False)
        .head(TOP_DAYS)
        .copy()
    )

    worst_days["rank"] = (
        worst_days.groupby("model_id")
        .cumcount() + 1
    )

    assert len(worst_days) == 4 * TOP_DAYS

    assert not worst_days.duplicated([
        "model_id",
        "local_date",
    ]).any()

    # Count how many different fitted models identify
    # each date as one of their five worst days.
    shared_days = (
        worst_days.groupby("local_date")
        .agg(
            n_models=("model_id", "nunique"),
            models=(
                "model_id",
                lambda ids: ";".join(
                    MODEL_LABELS[model_id]
                    for model_id in ids
                ),
            ),
        )
        .reset_index()
        .sort_values(
            ["n_models", "local_date"],
            ascending=[False, True],
        )
    )

    # Save complete results for later visualisation.
    daily_metrics.to_csv(
        RESULTS_DIR / "daily_metrics.csv",
        index=False,
    )

    worst_intervals.to_csv(
        RESULTS_DIR / "worst_intervals.csv",
        index=False,
    )

    worst_days.to_csv(
        RESULTS_DIR / "worst_days.csv",
        index=False,
    )

    shared_days.to_csv(
        RESULTS_DIR / "shared_worst_days.csv",
        index=False,
    )

    print("=== WORST FORECAST INTERVALS ===")

    interval_columns = [
        "model_id",
        "rank",
        "settlement_start",
        "actual_mw",
        "prediction_mw",
        "signed_error_mw",
        "absolute_error_mw",
        "baseline_absolute_error_mw",
        "temperature_mean_c",
        "shortwave_radiation_mean_wm2",
        "cloud_cover_mean_pct",
        "wind_speed_mean_kmh",
    ]

    for model_id, group in worst_intervals.groupby(
        "model_id"
    ):

        print(f"\n{MODEL_LABELS[model_id]}")

        display = group[interval_columns[1:]].copy()

        # Round numeric values without modifying timestamps.
        numeric_columns = display.select_dtypes(
            include="number",
        ).columns

        display[numeric_columns] = (
            display[numeric_columns].round(2)
        )

    print(display.to_string(index=False))

    print("\n=== WORST FORECASTING DAYS ===")

    day_columns = [
        "rank",
        "local_date",
        "mae_mw",
        "baseline_mae_mw",
        "bias_mw",
        "wape_pct",
        "mean_demand_mw",
        "daily_mean_temperature_c",
        "daily_max_radiation_wm2",
        "daily_mean_wind_kmh",
    ]

    for model_id, group in worst_days.groupby(
        "model_id"
    ):

        print(f"\n{MODEL_LABELS[model_id]}")

        print(
            group[day_columns]
            .round(2)
            .to_string(index=False)
        )

    print("\n=== SHARED DIFFICULT DAYS ===")

    print(
        shared_days.loc[
            shared_days["n_models"] >= 2
        ].to_string(index=False)
    )

    print("\n=== EXTREME ERROR ANALYSIS VERIFICATION ===")
    print("Evaluation observations:", len(predictions))
    print("Local calendar days:", len(daily_counts))
    print("Daily result rows:", len(daily_metrics))
    print("Extreme forecast intervals:", len(worst_intervals))
    print("Worst model-day combinations:", len(worst_days))
    print("Weather and target alignment: PASS")
    print("Daily metric reconstruction: PASS")
    print("Additional models trained: NO")


if __name__ == "__main__":
    main()