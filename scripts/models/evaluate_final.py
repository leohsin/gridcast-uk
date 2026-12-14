"""Evaluate frozen forecasting models on the 2026 period."""

import json

import numpy as np
import pandas as pd

from freeze_models import (
    OUTPUT_PATH as MANIFEST_PATH,
    SOURCE_PATH,
    sha256_file,
)

from tune_models import (
    ROOT,
    FEATURE_PATH,
    REFERENCE_BASELINES,
    build_model,
)

from gridcast_uk.features.feature_config import (
    TARGET,
    FEATURE_GROUPS,
    FORECAST_HORIZON_HOURS,
)

from gridcast_uk.evaluation.splits import (
    VALIDATION_START,
    EVALUATION_START,
    EVALUATION_END,
    LABEL_PUBLICATION_BUFFER,
    SETTLEMENT_DURATION,
    build_evaluation_splits,
)

from gridcast_uk.evaluation.metrics import (
    evaluate_predictions,
)

from gridcast_uk.models.baselines import (
    predict_baseline,
)


# Pin the exact configuration manifest established
# before examining final evaluation performance.
EXPECTED_MANIFEST_SHA256 = (
    "39f9748cd39f80bc9f7496ab8d4bb2906"
    "fd4868cb9e3855b49d79e051216d4c9"
)


RESULTS_DIR = (
    ROOT / "reports" / "results" / "evaluation"
)

METRICS_PATH = RESULTS_DIR / "final_metrics.csv"

PREDICTIONS_PATH = (
    ROOT
    / "data"
    / "processed"
    / "final_predictions.parquet"
)


def load_frozen_manifest():
    """Verify the frozen configuration and research inputs."""

    manifest_hash = sha256_file(MANIFEST_PATH)

    if manifest_hash != EXPECTED_MANIFEST_SHA256:
        raise ValueError(
            "Frozen manifest fingerprint mismatch."
        )

    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    # Confirm that the underlying dataset and model
    # selection results have not changed.
    if (
        sha256_file(FEATURE_PATH)
        != manifest["dataset"]["sha256"]
    ):
        raise ValueError("Dataset fingerprint mismatch.")

    if (
        sha256_file(SOURCE_PATH)
        != manifest["selection_source"]["sha256"]
    ):
        raise ValueError(
            "Model selection source fingerprint mismatch."
        )

    assert manifest["schema_version"] == 1
    assert manifest["target"] == TARGET
    assert manifest["selection_metric"] == "mae_mw"

    assert (
        manifest["reference_baselines"]
        == REFERENCE_BASELINES
    )

    # Verify that the active evaluation settings
    # remain consistent with the frozen protocol.
    protocol = manifest["evaluation_protocol"]

    assert (
        protocol["validation_start"]
        == VALIDATION_START.isoformat()
    )

    assert (
        protocol["evaluation_start"]
        == EVALUATION_START.isoformat()
    )

    assert (
        protocol["evaluation_end_exclusive"]
        == EVALUATION_END.isoformat()
    )

    assert (
        protocol["forecast_horizon_hours"]
        == FORECAST_HORIZON_HOURS
    )

    assert (
        protocol["label_publication_buffer_days"]
        == LABEL_PUBLICATION_BUFFER
        / pd.Timedelta(days=1)
    )

    assert (
        protocol["settlement_duration_minutes"]
        == SETTLEMENT_DURATION
        / pd.Timedelta(minutes=1)
    )

    assert protocol["training_strategy"] == "fixed_model"

    models = manifest["models"]

    assert len(models) == 4

    assert len({
        model["model_id"]
        for model in models
    }) == 4

    for scenario in REFERENCE_BASELINES:

        scenario_models = [
            model for model in models
            if model["scenario"] == scenario
        ]

        assert len(scenario_models) == 2

        assert {
            model["role"]
            for model in scenario_models
        } == {"primary", "challenger"}

        assert {
            model["model"]
            for model in scenario_models
        } == {"ridge", "hist_gradient_boosting"}

    # Verify exact feature membership and ordering.
    for model in models:

        columns = model["feature_columns"]

        assert columns == list(
            FEATURE_GROUPS[model["feature_group"]]
        )

        assert len(columns) == model["n_features"]
        assert len(columns) == len(set(columns))

        assert not {
            TARGET,
            "settlement_start",
            "forecast_origin",
            "weather_valid_time",
        }.intersection(columns)

        assert (
            model["reference_baseline"]
            == REFERENCE_BASELINES[model["scenario"]]
        )

    print("Frozen manifest verification: PASS")
    print("Dataset fingerprint verification: PASS")
    print("Selection source verification: PASS")
    print("Feature configuration verification: PASS")
    print("Evaluation protocol verification: PASS")

    return manifest


def main():

    # Protect the original evaluation artifacts
    # against accidental overwriting.
    for path in [METRICS_PATH, PREDICTIONS_PATH]:

        if path.exists():
            raise FileExistsError(
                f"Evaluation artifact already exists: {path}"
            )

    manifest = load_frozen_manifest()

    protocol = manifest["evaluation_protocol"]

    features = pd.read_parquet(FEATURE_PATH)

    splits = build_evaluation_splits(features)

    train = splits.final_fit
    evaluation = splits.evaluation

    assert (
        len(splits.train_fit)
        == protocol["n_initial_training"]
    )

    assert (
        len(splits.validation_selection)
        == protocol["n_validation_selection"]
    )

    assert len(train) == protocol["n_final_training"]

    assert (
        len(evaluation)
        == protocol["n_final_evaluation"]
    )

    # Every fitting label must be available before
    # the first evaluation forecast is generated.
    label_available_time = (
        train["settlement_start"]
        + SETTLEMENT_DURATION
        + LABEL_PUBLICATION_BUFFER
    )

    assert (
        label_available_time
        <= splits.evaluation_origin
    ).all()

    assert (
        train["settlement_start"].max()
        < evaluation["settlement_start"].min()
    )

    print("\n=== FINAL TRAINING PERIOD ===")
    print("Start:", train["settlement_start"].min())
    print("End:", train["settlement_start"].max())
    print(f"Observations: {len(train):,}")

    print("\n=== FINAL EVALUATION PERIOD ===")
    print("Start:", evaluation["settlement_start"].min())
    print("End:", evaluation["settlement_start"].max())
    print(f"Observations: {len(evaluation):,}")
    print("First forecast origin:", splits.evaluation_origin)

    y_train = train[TARGET]

    # Keep timestamp-level forecasts in wide format.
    # Each forecasting configuration has one column.
    predictions = evaluation[[
        "settlement_start",
        "forecast_origin",
    ]].copy()

    prediction_metadata = []

    # Generate the two frozen naive benchmarks.
    for scenario, baseline in (
        manifest["reference_baselines"].items()
    ):

        model_id = f"{scenario}__{baseline}"

        predictions[model_id] = predict_baseline(
            evaluation,
            scenario,
            baseline,
        )

        prediction_metadata.append({
            "model_id": model_id,
            "model": baseline,
            "scenario": scenario,
            "role": "baseline",
            "feature_group": None,
            "n_training": 0,
            "reference_baseline": baseline,
        })

    # Refit all four frozen machine learning models.
    for config in manifest["models"]:

        model_id = config["model_id"]
        columns = config["feature_columns"]
        parameters = config["parameters"]

        print(f"\nRefitting: {model_id}", flush=True)
        print("Parameters:", parameters)
        print("Predictors:", len(columns))

        X_train = train[columns]
        X_evaluation = evaluation[columns]

        model = build_model(
            config["model"],
            parameters,
        )

        # No evaluation targets are passed to fit().
        model.fit(X_train, y_train)

        if config["model"] == "hist_gradient_boosting":

            assert (
                model.n_iter_
                == parameters["max_iter"]
            )

            assert model.early_stopping is False

        predictions[model_id] = pd.Series(
            model.predict(X_evaluation),
            index=X_evaluation.index,
        )

        prediction_metadata.append({
            "model_id": model_id,
            "model": config["model"],
            "scenario": config["scenario"],
            "role": config["role"],
            "feature_group": config["feature_group"],
            "n_features": config["n_features"],
            "n_training": len(train),
            "reference_baseline":
                config["reference_baseline"],
        })

    # Confirm that every configuration generated a
    # complete forecast before calculating any errors.
    prediction_columns = [
        item["model_id"]
        for item in prediction_metadata
    ]

    assert len(prediction_columns) == 6

    assert len(set(prediction_columns)) == 6

    assert predictions[
        "settlement_start"
    ].is_unique

    assert len(predictions) == 15648

    assert np.isfinite(
        predictions[prediction_columns].to_numpy()
    ).all()

    pd.testing.assert_series_equal(
        predictions["settlement_start"],
        evaluation["settlement_start"],
    )

    # Evaluation targets are used for scoring only,
    # after all six forecast series are generated.
    predictions.insert(
        2,
        TARGET,
        evaluation[TARGET],
    )

    y_true = predictions[TARGET]

    baseline_metrics = {}

    for scenario, baseline in (
        manifest["reference_baselines"].items()
    ):

        model_id = f"{scenario}__{baseline}"

        baseline_metrics[scenario] = (
            evaluate_predictions(
                y_true,
                predictions[model_id],
            )
        )

    records = []

    for metadata in prediction_metadata:

        model_id = metadata["model_id"]
        scenario = metadata["scenario"]

        metrics = evaluate_predictions(
            y_true,
            predictions[model_id],
        )

        reference_mae = (
            baseline_metrics[scenario]["mae_mw"]
        )

        improvement = (
            1 - metrics["mae_mw"] / reference_mae
        ) * 100

        records.append({
            **metadata,
            "baseline_mae_mw": reference_mae,
            "mae_improvement_pct": improvement,
            **metrics,
        })

    results = pd.DataFrame(records)

    assert len(results) == 6

    assert results["model_id"].is_unique

    assert (
        results["n_observations"]
        == len(evaluation)
    ).all()

    # Sort for presentation only. Do not redefine
    # the frozen primary and challenger roles.
    role_order = {
        "baseline": 0,
        "primary": 1,
        "challenger": 2,
    }

    results["role_order"] = (
        results["role"].map(role_order)
    )

    results = (
        results.sort_values(
            ["scenario", "role_order"]
        )
        .drop(columns="role_order")
        .reset_index(drop=True)
    )

    # Record provenance alongside the aggregate results.
    results["manifest_sha256"] = (
        EXPECTED_MANIFEST_SHA256
    )

    results["dataset_sha256"] = (
        manifest["dataset"]["sha256"]
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions.to_parquet(
        PREDICTIONS_PATH,
        index=False,
    )

    results.to_csv(
        METRICS_PATH,
        index=False,
    )

    # Verify exact preservation after saving.
    saved_predictions = pd.read_parquet(
        PREDICTIONS_PATH
    )

    pd.testing.assert_frame_equal(
        predictions.reset_index(drop=True),
        saved_predictions,
        check_exact=True,
    )

    display_columns = [
        "scenario",
        "model",
        "role",
        "n_features",
        "n_observations",
        "mae_mw",
        "rmse_mw",
        "wape_pct",
        "bias_mw",
        "mae_improvement_pct",
    ]

    print("\n=== FINAL 2026 EVALUATION RESULTS ===")

    print(
        results[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== FINAL EVALUATION VERIFICATION ===")
    print("Frozen configurations preserved: YES")
    print("Final training rows:", len(train))
    print("Final evaluation rows:", len(evaluation))
    print("Forecasting configurations:", len(results))
    print("Predictions per configuration:", len(predictions))

    print(
        "Total forecast values:",
        len(predictions) * len(prediction_columns),
    )

    print("Missing or infinite predictions: 0")
    print("Common evaluation timestamps: PASS")
    print("Training label availability: PASS")
    print("Saved prediction integrity: PASS")
    print("Additional hyperparameter optimisation: NO")
    print("2026 forecasting performance evaluated: YES")

    print("\nMetrics saved to:", METRICS_PATH)
    print("Predictions saved to:", PREDICTIONS_PATH)


if __name__ == "__main__":
    main()