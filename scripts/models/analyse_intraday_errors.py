"""Analyse intraday and day-type forecasting performance."""

import numpy as np
import pandas as pd

from analyse_temporal_errors import (
    evaluate_groups,
    verify_aggregation,
)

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


HOLIDAY_COLUMNS = [
    "is_england_wales_holiday",
    "is_scotland_holiday",
]

DAY_TYPE_ORDER = [
    "Weekday",
    "Weekend",
    "Bank holiday",
]


# Short labels improve terminal readability.
MODEL_LABELS = {
    "conservative__weekly_average_3": "C_Base",
    "conservative__ridge": "C_Ridge",
    "conservative__hist_gradient_boosting": "C_HGB",
    "recent_demand__persistence_24_5h": "R_Base",
    "recent_demand__ridge": "R_Ridge",
    "recent_demand__hist_gradient_boosting": "R_HGB",
}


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

    # Retrieve the existing holiday indicators.
    # Do not regenerate the holiday calendar.
    calendar = pd.read_parquet(
        FEATURE_PATH,
        columns=[
            "settlement_start",
            *HOLIDAY_COLUMNS,
        ],
    )

    assert calendar["settlement_start"].is_unique

    predictions = predictions.merge(
        calendar,
        on="settlement_start",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    # Confirm the merge has preserved the exact
    # evaluation sample and chronological ordering.
    assert len(predictions) == 15648

    assert pd.DatetimeIndex(
        predictions["settlement_start"]
    ).tz_convert("UTC").equals(expected)

    for column in HOLIDAY_COLUMNS:

        assert predictions[column].notna().all()

        assert predictions[column].isin(
            [0, 1]
        ).all()

    # Use local clock time for demand behaviour.
    local_time = predictions[
        "settlement_start"
    ].dt.tz_convert(TIMEZONE)

    predictions["time_of_day"] = (
        local_time.dt.strftime("%H:%M")
    )

    assert predictions["time_of_day"].nunique() == 48

    # A holiday in either region is classified
    # as a bank holiday for this analysis.
    is_holiday = (
        predictions[HOLIDAY_COLUMNS]
        .eq(1)
        .any(axis=1)
    )

    is_weekend = (
        local_time.dt.dayofweek >= 5
    )

    # Holiday classification takes precedence.
    predictions["day_type"] = np.select(
        [
            is_holiday.to_numpy(),
            is_weekend.to_numpy(),
        ],
        [
            "Bank holiday",
            "Weekend",
        ],
        default="Weekday",
    )

    predictions["day_type"] = pd.Categorical(
        predictions["day_type"],
        categories=DAY_TYPE_ORDER,
        ordered=True,
    )

    assert predictions["day_type"].notna().all()

    reference_baselines = manifest[
        "reference_baselines"
    ]

    # Reuse the existing grouped evaluation logic.
    intraday = evaluate_groups(
        predictions,
        overall_metrics,
        reference_baselines,
        group_column="time_of_day",
    )

    day_type = evaluate_groups(
        predictions,
        overall_metrics,
        reference_baselines,
        group_column="day_type",
    )

    assert len(intraday) == 48 * 6
    assert len(day_type) == 3 * 6

    assert not intraday.duplicated(
        ["time_of_day", "model_id"]
    ).any()

    assert not day_type.duplicated(
        ["day_type", "model_id"]
    ).any()

    # Every grouping must reconstruct the original
    # aggregate evaluation metrics.
    overall_indexed = overall_metrics.set_index(
        "model_id"
    )

    verify_aggregation(
        intraday,
        overall_indexed,
    )

    verify_aggregation(
        day_type,
        overall_indexed,
    )

    intraday.to_csv(
        RESULTS_DIR / "intraday_metrics.csv",
        index=False,
    )

    day_type.to_csv(
        RESULTS_DIR / "day_type_metrics.csv",
        index=False,
    )

    print("=== INTRADAY OBSERVATION COUNTS ===")

    counts = predictions.groupby(
        "time_of_day"
    ).size()

    print(counts.to_string())

    print("\n=== INTRADAY MAE (MW) ===")

    intraday_mae = intraday.pivot(
        index="time_of_day",
        columns="model_id",
        values="mae_mw",
    ).rename(columns=MODEL_LABELS)

    column_order = list(MODEL_LABELS.values())

    print(
        intraday_mae[column_order]
        .round(2)
        .to_string()
    )

    print("\n=== INTRADAY BIAS (MW) ===")

    intraday_bias = intraday.pivot(
        index="time_of_day",
        columns="model_id",
        values="bias_mw",
    ).rename(columns=MODEL_LABELS)

    print(
        intraday_bias[column_order]
        .round(2)
        .to_string()
    )

    print("\n=== DAY-TYPE OBSERVATION COUNTS ===")

    print(
        predictions.groupby(
            "day_type",
            observed=True,
        ).size().to_string()
    )

    print("\n=== DAY-TYPE PERFORMANCE ===")

    display = day_type.copy()

    display["model_id"] = (
        display["model_id"].map(MODEL_LABELS)
    )

    columns = [
        "day_type",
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
        display[columns]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== WORST 5 TIME SLOTS PER FITTED MODEL ===")

    fitted = intraday.loc[
        intraday["role"] != "baseline"
    ].copy()

    for model_id, group in fitted.groupby(
        "model_id"
    ):

        worst = group.nlargest(
            5,
            "mae_mw",
        )

        print(f"\n{model_id}")

        print(
            worst[[
                "time_of_day",
                "n_observations",
                "mean_demand_mw",
                "mae_mw",
                "wape_pct",
                "bias_mw",
            ]]
            .round(3)
            .to_string(index=False)
        )

    print("\n=== INTRADAY ANALYSIS VERIFICATION ===")
    print("Evaluation observations:", len(predictions))
    print("Intraday result rows:", len(intraday))
    print("Day-type result rows:", len(day_type))
    print("Holiday indicator alignment: PASS")
    print("Intraday metric reconstruction: PASS")
    print("Day-type metric reconstruction: PASS")
    print("Additional models trained: NO")


if __name__ == "__main__":
    main()