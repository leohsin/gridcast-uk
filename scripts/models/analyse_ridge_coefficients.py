"""Interpret the coefficients of the frozen Ridge models."""

import numpy as np
import pandas as pd

from evaluate_final import (
    PREDICTIONS_PATH,
    RESULTS_DIR,
    load_frozen_manifest,
)

from tune_models import (
    FEATURE_PATH,
    build_model,
)

from gridcast_uk.features.feature_config import TARGET

from gridcast_uk.evaluation.splits import (
    build_evaluation_splits,
)


OUTPUT_PATH = (
    RESULTS_DIR / "ridge_coefficients.csv"
)


def main():

    manifest = load_frozen_manifest()

    features = pd.read_parquet(FEATURE_PATH)

    saved_predictions = pd.read_parquet(
        PREDICTIONS_PATH
    )

    splits = build_evaluation_splits(features)

    train = splits.final_fit
    evaluation = splits.evaluation

    assert len(train) == 31248
    assert len(evaluation) == 15648

    # Confirm that the reconstructed evaluation sample
    # matches the saved forecasts.
    pd.testing.assert_series_equal(
        evaluation["settlement_start"].reset_index(
            drop=True
        ),
        saved_predictions["settlement_start"].reset_index(
            drop=True
        ),
    )

    np.testing.assert_array_equal(
        evaluation[TARGET].to_numpy(),
        saved_predictions[TARGET].to_numpy(),
    )

    ridge_configs = [
        config
        for config in manifest["models"]
        if config["model"] == "ridge"
    ]

    assert len(ridge_configs) == 2

    records = []

    for config in ridge_configs:

        model_id = config["model_id"]
        columns = config["feature_columns"]

        X_train = train[columns]
        X_evaluation = evaluation[columns]

        y_train = train[TARGET]

        # Reconstruct the exact frozen model.
        model = build_model(
            config["model"],
            config["parameters"],
        )

        model.fit(X_train, y_train)

        reproduced_predictions = model.predict(
            X_evaluation
        )

        # Interpretation is permitted only if the
        # original forecasts are reproduced.
        np.testing.assert_allclose(
            reproduced_predictions,
            saved_predictions[model_id].to_numpy(),
            rtol=1e-10,
            atol=1e-8,
        )

        scaler = model.named_steps["scaler"]
        ridge = model.named_steps["ridge"]

        coefficients = ridge.coef_

        assert coefficients.shape == (len(columns),)

        assert list(
            scaler.feature_names_in_
        ) == columns

        assert np.isfinite(coefficients).all()

        # Convert coefficients back to original
        # feature units for supplementary interpretation.
        raw_coefficients = (
            coefficients / scaler.scale_
        )

        coefficient_table = pd.DataFrame({
            "model_id": model_id,
            "scenario": config["scenario"],
            "role": config["role"],
            "feature": columns,
            "alpha": config["parameters"]["alpha"],
            "training_mean": scaler.mean_,
            "training_std": np.sqrt(scaler.var_),
            "standardised_coefficient_mw": coefficients,
            "raw_coefficient_mw": raw_coefficients,
            "absolute_standardised_coefficient_mw":
                np.abs(coefficients),
        })

        coefficient_table = (
            coefficient_table.sort_values(
                [
                    "absolute_standardised_coefficient_mw",
                    "feature",
                ],
                ascending=[False, True],
            )
            .reset_index(drop=True)
        )

        coefficient_table.insert(
            0,
            "rank",
            range(1, len(columns) + 1),
        )

        records.append(coefficient_table)

        print(f"\n=== {model_id.upper()} ===")

        print("Predictors:", len(columns))
        print("Alpha:", config["parameters"]["alpha"])

        print(
            "Intercept (MW):",
            round(float(ridge.intercept_), 3),
        )

        print("Saved predictions reproduced: PASS")

        display_columns = [
            "rank",
            "feature",
            "training_std",
            "standardised_coefficient_mw",
            "raw_coefficient_mw",
        ]

        print("\nTop 15 absolute coefficients:")

        print(
            coefficient_table[display_columns]
            .head(15)
            .round(3)
            .to_string(index=False)
        )

    results = pd.concat(
        records,
        ignore_index=True,
    )

    # Conservative Ridge: 36 predictors.
    # Recent-demand Ridge: 45 predictors.
    assert len(results) == 81

    assert not results.duplicated([
        "model_id",
        "feature",
    ]).any()

    assert np.isfinite(
        results["raw_coefficient_mw"]
    ).all()

    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n=== COEFFICIENT ANALYSIS VERIFICATION ===")
    print("Frozen Ridge models reconstructed: 2")
    print("Original predictions reproduced: PASS")
    print("Coefficient result rows:", len(results))
    print("Training observations:", len(train))
    print("Hyperparameters changed: NO")
    print("Feature configurations changed: NO")
    print("Additional optimisation: NO")
    print("Results saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()