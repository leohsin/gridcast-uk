"""Analyse forecasting errors under different demand and weather conditions."""

import numpy as np
import pandas as pd

from analyse_temporal_errors import (
    evaluate_groups,
    verify_aggregation,
)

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


WEATHER_COLUMNS = [
    "temperature_mean_c",
    "shortwave_radiation_mean_wm2",
    "cloud_cover_mean_pct",
    "wind_speed_mean_kmh",
]

OUTPUT_PATH = RESULTS_DIR / "conditional_metrics.csv"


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

    # Load the exact weather predictors used during
    # forecasting, rather than observed weather data.
    weather = pd.read_parquet(
        FEATURE_PATH,
        columns=[
            "settlement_start",
            TARGET,
            *WEATHER_COLUMNS,
        ],
    ).rename(columns={
        TARGET: "feature_target_mw",
    })

    assert weather["settlement_start"].is_unique

    predictions = predictions.merge(
        weather,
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

    # Verify that targets match the canonical dataset.
    np.testing.assert_array_equal(
        predictions[TARGET].to_numpy(),
        predictions["feature_target_mw"].to_numpy(),
    )

    assert np.isfinite(
        predictions[WEATHER_COLUMNS].to_numpy()
    ).all()

    assert (predictions[TARGET] > 0).all()

    assert (
        predictions["shortwave_radiation_mean_wm2"] >= 0
    ).all()

    assert predictions["cloud_cover_mean_pct"].between(
        0, 100
    ).all()

    assert (
        predictions["wind_speed_mean_kmh"] >= 0
    ).all()

    # Retain the local date to assess how many
    # distinct days contribute to each condition.
    predictions["local_date"] = (
        predictions["settlement_start"]
        .dt.tz_convert(TIMEZONE)
        .dt.date
    )

    # Left-closed demand bands: [20, 25), etc.
    predictions["demand_band"] = pd.cut(
        predictions[TARGET] / 1000,
        bins=[0, 20, 25, 30, 35, np.inf],
        labels=[
            "<20 GW",
            "20-25 GW",
            "25-30 GW",
            "30-35 GW",
            "35+ GW",
        ],
        right=False,
    )

    predictions["temperature_band"] = pd.cut(
        predictions["temperature_mean_c"],
        bins=[
            -np.inf, 5, 10, 15, 21, np.inf
        ],
        labels=[
            "<5 C",
            "5-10 C",
            "10-15 C",
            "15-21 C",
            "21+ C",
        ],
        right=False,
    )

    # Separate zero radiation from positive radiation.
    predictions["radiation_band"] = pd.cut(
        predictions["shortwave_radiation_mean_wm2"],
        bins=[
            -np.inf, 0, 100, 300, 500, np.inf
        ],
        labels=[
            "Zero",
            ">0-100 W/m2",
            ">100-300 W/m2",
            ">300-500 W/m2",
            ">500 W/m2",
        ],
        right=True,
    )

    predictions["cloud_band"] = pd.cut(
        predictions["cloud_cover_mean_pct"],
        bins=[0, 25, 50, 75, 100],
        labels=[
            "0-25%",
            ">25-50%",
            ">50-75%",
            ">75-100%",
        ],
        include_lowest=True,
        right=True,
    )

    predictions["wind_band"] = pd.cut(
        predictions["wind_speed_mean_kmh"],
        bins=[0, 5, 10, 20, np.inf],
        labels=[
            "<5 km/h",
            "5-10 km/h",
            "10-20 km/h",
            "20+ km/h",
        ],
        right=False,
    )

    group_columns = [
        "demand_band",
        "temperature_band",
        "radiation_band",
        "cloud_band",
        "wind_band",
    ]

    reference_baselines = manifest["reference_baselines"]

    overall_indexed = overall_metrics.set_index(
        "model_id"
    )

    all_results = []

    for group_column in group_columns:

        # Every observation must belong to one band.
        assert predictions[group_column].notna().all()

        grouped = evaluate_groups(
            predictions,
            overall_metrics,
            reference_baselines,
            group_column=group_column,
        )

        n_groups = predictions[group_column].nunique()

        assert len(grouped) == n_groups * 6

        assert not grouped.duplicated([
            group_column,
            "model_id",
        ]).any()

        # Each conditional analysis must reconstruct
        # the original aggregate evaluation metrics.
        verify_aggregation(
            grouped,
            overall_indexed,
        )

        distinct_days = predictions.groupby(
            group_column,
            observed=True,
        )["local_date"].nunique()

        grouped["n_days"] = (
            grouped[group_column]
            .map(distinct_days)
            .astype(int)
        )

        # Standardise the output schema so all
        # five analyses can share a single CSV.
        grouped = grouped.rename(columns={
            group_column: "condition",
        })

        grouped.insert(
            0,
            "analysis",
            group_column,
        )

        grouped["condition"] = (
            grouped["condition"].astype(str)
        )

        all_results.append(grouped)

        print(f"\n=== {group_column.upper()} ===")

        counts = grouped.loc[
            grouped["role"] == "baseline",
            [
                "condition",
                "n_observations",
                "n_days",
            ],
        ].drop_duplicates("condition")

        print("\nObservation coverage:")
        print(counts.to_string(index=False))

        for metric in [
            "mae_mw",
            "wape_pct",
            "bias_mw",
        ]:

            table = grouped.pivot(
                index="condition",
                columns="model_id",
                values=metric,
            ).rename(columns=MODEL_LABELS)

            table = table.reindex(
                counts["condition"]
            )

            print(f"\n{metric.upper()}:")

            print(
                table[list(MODEL_LABELS.values())]
                .round(2)
                .to_string()
            )

        print("\nMetric reconstruction: PASS")

    results = pd.concat(
        all_results,
        ignore_index=True,
    )

    assert not results.duplicated([
        "analysis",
        "condition",
        "model_id",
    ]).any()

    assert results["analysis"].nunique() == 5

    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n=== CONDITIONAL ANALYSIS VERIFICATION ===")
    print("Evaluation observations:", len(predictions))
    print("Conditional analyses:", len(group_columns))
    print("Result rows:", len(results))
    print("Weather predictor alignment: PASS")
    print("Target alignment: PASS")
    print("All metric reconstructions: PASS")
    print("Additional models trained: NO")
    print("Results saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()