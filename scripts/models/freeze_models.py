"""Freeze final forecasting configurations before evaluation."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from gridcast_uk.features.feature_config import (
    FEATURE_GROUPS,
    TARGET,
)

from gridcast_uk.evaluation.splits import (
    VALIDATION_START,
    EVALUATION_START,
    EVALUATION_END,
    LABEL_PUBLICATION_BUFFER,
)

from tune_models import (
    FEATURE_PATH,
    RESULTS_DIR,
    REFERENCE_BASELINES,
)


ROOT = Path(__file__).resolve().parents[2]

SOURCE_PATH = (
    RESULTS_DIR / "hyperparameter_final_per_candidate.csv"
)

OUTPUT_PATH = (
    ROOT
    / "reports"
    / "results"
    / "final_model_config.json"
)


def sha256_file(path):
    """Calculate a file fingerprint without loading it into memory."""

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def extract_parameters(row):
    """Extract model-specific parameters using native Python types."""

    if row.model == "ridge":

        return {
            "alpha": float(row.alpha),
        }

    if row.model == "hist_gradient_boosting":

        return {
            "learning_rate": float(row.learning_rate),
            "max_iter": int(row.max_iter),
            "max_leaf_nodes": int(row.max_leaf_nodes),
        }

    raise ValueError(f"Unknown model: {row.model}")


def main():

    candidates = pd.read_csv(SOURCE_PATH)

    assert len(candidates) == 13

    assert not candidates.duplicated(
        ["model", "scenario", "feature_group"]
    ).any()

    assert (candidates["n_training"] == 13728).all()

    assert (
        candidates["n_observations"] == 16848
    ).all()

    # Select the best configuration within each
    # model family and information scenario.
    ranked = candidates.sort_values([
        "scenario",
        "model",
        "mae_mw",
        "rmse_mw",
        "n_features",
        "feature_group",
    ])

    selected = ranked.groupby(
        ["scenario", "model"],
        sort=False,
    ).head(1).copy()

    assert len(selected) == 4

    # Select one primary model per scenario
    # using validation MAE.
    selected = selected.sort_values([
        "scenario",
        "mae_mw",
        "rmse_mw",
        "n_features",
        "model",
    ])

    selected["role"] = "challenger"

    primary_indices = selected.groupby(
        "scenario",
        sort=False,
    ).head(1).index

    selected.loc[
        primary_indices,
        "role",
    ] = "primary"

    models = []

    for row in selected.itertuples(index=False):

        columns = FEATURE_GROUPS[row.feature_group]

        assert len(columns) == row.n_features
        assert len(columns) == len(set(columns))
        assert TARGET not in columns

        model_id = f"{row.scenario}__{row.model}"

        models.append({
            "model_id": model_id,
            "model": row.model,
            "scenario": row.scenario,
            "role": row.role,
            "feature_group": row.feature_group,
            "feature_columns": list(columns),
            "n_features": int(row.n_features),
            "parameters": extract_parameters(row),
            "reference_baseline":
                REFERENCE_BASELINES[row.scenario],
            "validation_metrics": {
                "n_observations": int(row.n_observations),
                "mae_mw": float(row.mae_mw),
                "rmse_mw": float(row.rmse_mw),
                "wape_pct": float(row.wape_pct),
                "bias_mw": float(row.bias_mw),
                "baseline_mae_mw": float(
                    row.baseline_mae_mw
                ),
                "mae_improvement_pct": float(
                    row.mae_improvement_pct
                ),
            },
        })

    manifest = {
        "schema_version": 1,
        "selection_metric": "mae_mw",
        "target": TARGET,
        "dataset": {
            "path": str(
                FEATURE_PATH.relative_to(ROOT).as_posix()
            ),
            "sha256": sha256_file(FEATURE_PATH),
        },
        "selection_source": {
            "path": str(
                SOURCE_PATH.relative_to(ROOT).as_posix()
            ),
            "sha256": sha256_file(SOURCE_PATH),
        },
        "evaluation_protocol": {
            "validation_start": VALIDATION_START.isoformat(),
            "evaluation_start": EVALUATION_START.isoformat(),
            "evaluation_end_exclusive":
                EVALUATION_END.isoformat(),
            "label_publication_buffer_days": int(
                LABEL_PUBLICATION_BUFFER
                / pd.Timedelta(days=1)
            ),
            "forecast_horizon_hours": 24,
            "settlement_duration_minutes": 30,
            "training_strategy": "fixed_model",
            "n_initial_training": 13728,
            "n_validation_selection": 16848,
            "n_final_training": 31248,
            "n_final_evaluation": 15648,
        },
        "reference_baselines": REFERENCE_BASELINES,
        "models": models,
        "evaluation_limitations": {
            "verified_publication_latency": False,
            "untouched_evaluation_holdout": False,
        },
    }

    content = json.dumps(
        manifest,
        indent=2,
        allow_nan=False,
    ) + "\n"

    # Prevent accidental changes to an existing freeze.
    if OUTPUT_PATH.exists():

        existing = OUTPUT_PATH.read_text(
            encoding="utf-8"
        )

        if existing != content:
            raise FileExistsError(
                "The frozen configuration differs from "
                "the current selection. Do not overwrite it."
            )

        print("Existing manifest reproduced exactly: YES")

    else:

        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        OUTPUT_PATH.write_text(
            content,
            encoding="utf-8",
        )

    print("=== FROZEN MODEL CONFIGURATIONS ===")

    for model in models:

        print(f"\nModel ID: {model['model_id']}")
        print("Role:", model["role"])
        print("Feature group:", model["feature_group"])
        print("Predictors:", model["n_features"])
        print("Parameters:", model["parameters"])

        print(
            "Validation MAE:",
            round(
                model["validation_metrics"]["mae_mw"],
                3,
            ),
        )

    print("\n=== FREEZE VERIFICATION ===")
    print("Fitted model configurations:", len(models))
    print("Primary models:", sum(
        model["role"] == "primary"
        for model in models
    ))
    print("Reference baselines:", len(REFERENCE_BASELINES))
    print("Dataset SHA256:", manifest["dataset"]["sha256"])
    print("Manifest SHA256:", sha256_file(OUTPUT_PATH))
    print("Additional models trained: NO")
    print("2026 forecasting performance evaluated: NO")
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()