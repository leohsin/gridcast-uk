"""Export a compact, validated snapshot for the GridCast UK research dashboard.

Run from the project root with uv run --locked python
scripts/dashboard/prepare_dashboard_data.py. No source inputs are changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TARGET = "national_demand_mw"
TIME = "settlement_start"
ORIGIN = "forecast_origin"
MODEL_IDS = [
    "conservative__weekly_average_3",
    "conservative__ridge",
    "conservative__hist_gradient_boosting",
    "recent_demand__persistence_24_5h",
    "recent_demand__ridge",
    "recent_demand__hist_gradient_boosting",
]
BASELINES = {
    "conservative": MODEL_IDS[0],
    "recent_demand": MODEL_IDS[3],
}
PREDICTION_COLUMNS = [TIME, ORIGIN, TARGET, *MODEL_IDS]
DEMAND_COLUMNS = [TIME, TARGET]


def require(condition: bool, message: str) -> None:
    """Raise a useful error even when Python assertions are disabled."""
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    missing = set(columns) - set(frame.columns)
    require(not missing, f"Missing columns: {sorted(missing)}")
    return frame.loc[:, columns].copy()


def normalise_time(frame: pd.DataFrame, column: str) -> None:
    # Reject naive timestamps instead of silently interpreting local time as UTC.
    require(isinstance(frame[column].dtype, pd.DatetimeTZDtype),
            f"{column} must be a timezone-aware datetime column")
    frame[column] = frame[column].dt.tz_convert("UTC")
    require(not frame[column].isna().any(), f"Missing {column}")


def validate_series(frame: pd.DataFrame, value_columns: list[str]) -> None:
    require(not frame.empty, "Empty dataset")
    require(frame[TIME].is_monotonic_increasing, "Timestamps must be sorted")
    require(not frame[TIME].duplicated().any(), "Duplicate settlement timestamps")
    require(frame[TIME].diff().iloc[1:].eq(pd.Timedelta(minutes=30)).all(),
            "Missing or irregular half-hourly intervals")
    require(frame[TIME].eq(frame[TIME].dt.floor("30min")).all(),
            "Timestamps are not aligned to settlement intervals")
    for col in value_columns:
        require(pd.api.types.is_numeric_dtype(frame[col]), f"Non-numeric column: {col}")
        require(np.isfinite(frame[col].to_numpy(dtype=float)).all(), f"Invalid values: {col}")
    require(frame[TARGET].gt(0).all(), "Actual demand must be positive")


def prepare_frames(raw_demand: pd.DataFrame, raw_predictions: pd.DataFrame,
                   expected_count: int, evaluation_start: str,
                   evaluation_end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    demand = select_columns(raw_demand, DEMAND_COLUMNS)
    predictions = select_columns(raw_predictions, PREDICTION_COLUMNS)
    for frame in (demand, predictions):
        normalise_time(frame, TIME)
    normalise_time(predictions, ORIGIN)
    # Preserve both autumn clock-change intervals by retaining UTC timestamps.
    validate_series(demand, [TARGET])
    validate_series(predictions, [TARGET, *MODEL_IDS])
    require(len(predictions) == expected_count, "Evaluation row count mismatch")
    require((predictions[TIME] - predictions[ORIGIN]).eq(pd.Timedelta(hours=24)).all(),
            "Forecast horizon is not exactly 24 elapsed hours")

    def boundary(value: str) -> pd.Timestamp:
        t = pd.Timestamp(value)
        return (t.tz_localize("Europe/London") if t.tzinfo is None else t).tz_convert("UTC")

    expected = pd.date_range(boundary(evaluation_start), boundary(evaluation_end),
                             freq="30min", inclusive="left")
    require(pd.DatetimeIndex(predictions[TIME]).equals(expected),
            "Predictions do not match frozen evaluation boundaries")
    # Join by timestamp, not row position, and verify the evaluation target.
    matched = demand.set_index(TIME)[TARGET].reindex(predictions[TIME])
    require(not matched.isna().any(), "Evaluation timestamps missing from demand data")
    require(np.array_equal(matched.to_numpy(), predictions[TARGET].to_numpy()),
            "Evaluation targets differ from historical demand")
    # If classification is available, all evaluation source rows must be actual.
    if "forecast_actual_indicator" in raw_demand.columns:
        indicators = raw_demand["forecast_actual_indicator"].copy()
        indicators.index = pd.DatetimeIndex(demand[TIME])
        require(indicators.reindex(predictions[TIME]).eq("A").fillna(False).all(),
                "Evaluation contains non-actual or unclassified demand rows")
    return demand, predictions


def verify_metrics(predictions: pd.DataFrame, metrics: pd.DataFrame) -> None:
    require(len(metrics) == len(MODEL_IDS) and metrics["model_id"].is_unique
            and set(metrics["model_id"]) == set(MODEL_IDS), "Unexpected final metric model IDs")
    actual = predictions[TARGET].to_numpy(dtype=float)
    index = metrics.set_index("model_id")
    calculated = {}
    for model_id in MODEL_IDS:
        errors = predictions[model_id].to_numpy(dtype=float) - actual
        calculated[model_id] = {
            "mae_mw": float(np.mean(np.abs(errors))),
            "rmse_mw": float(np.sqrt(np.mean(errors**2))),
            "wape_pct": float(100 * np.sum(np.abs(errors)) / np.sum(np.abs(actual))),
            "bias_mw": float(np.mean(errors)),
        }
    for model_id, values in calculated.items():
        row = index.loc[model_id]
        require(int(row["n_observations"]) == len(predictions), f"Count mismatch: {model_id}")
        baseline_id = BASELINES[model_id.split("__")[0]]
        baseline_mae = calculated[baseline_id]["mae_mw"]
        require(baseline_mae > 0, "Reference MAE must be positive")
        values["mae_improvement_pct"] = 100 * (1 - values["mae_mw"] / baseline_mae)
        for metric, value in values.items():
            # Allow a tiny absolute tolerance for stored CSV decimal rounding.
            tolerance = 0.001 if metric.endswith("_pct") else 0.01
            require(np.isclose(value, float(row[metric]), rtol=0, atol=tolerance),
                    f"Metric mismatch: {model_id} {metric}: {value} vs {row[metric]}")
        print(f"  {model_id}: MAE {values['mae_mw']:,.2f} MW | PASS")


README = """# GridCast UK dashboard data

These compact datasets are generated from the existing historical research snapshot.
They are not live data or newly generated forecasts. The full modelling feature
matrix is deliberately excluded. Timestamps are UTC; display them in Europe/London
for local calendar analysis. Demand and predictions are measured in MW.

- `historical_demand.parquet`: timestamp and national demand, selected from processed demand.
- `evaluation_predictions.parquet`: timestamp, forecast origin, observed demand and six frozen prediction series.
- `data_manifest.json`: source fingerprints, exported file fingerprints and coverage.

## Source attribution

Supported by National Energy SO Open Data

NESO Historic Demand Data: https://www.neso.energy/data-portal/historic-demand-data

NESO Open Data Licence: https://www.neso.energy/data-portal/neso-open-licence

Weather forecast inputs used to train/evaluate the models: Open-Meteo
(https://open-meteo.com/), licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).
Archived forecast source: https://open-meteo.com/en/docs/previous-runs-api

GridCast UK selects and standardises historical demand columns and produces model
predictions from engineered demand, calendar and weather features. Predictions and
research metrics are GridCast UK research outputs, not forecasts issued by NESO
or Open-Meteo. No endorsement is implied.

## Research limitations

The information availability scenarios are hypothetical: source publication and
weather delivery times are unverified. The evaluation period was explored in an
earlier project version. The October 2026 Demand Data Update notice has not been
linked conclusively to this historical snapshot. See the technical report for details.

Regenerate with `uv run --locked python scripts/dashboard/prepare_dashboard_data.py`.
The original local research snapshot is required to reproduce these files exactly.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Validate without exporting")
    args = parser.parse_args()
    inputs = {
        "demand": ROOT / "data/processed/demand.parquet",
        "predictions": ROOT / "data/processed/final_predictions.parquet",
        "features": ROOT / "data/processed/features.parquet",
        "model_manifest": ROOT / "reports/results/final_model_config.json",
        "metrics": ROOT / "reports/results/evaluation/final_metrics.csv",
    }
    for path in inputs.values():
        require(path.is_file(), f"Required file missing: {path}")
    hashes = {name: sha256(path) for name, path in inputs.items()}
    manifest = json.loads(inputs["model_manifest"].read_text(encoding="utf-8"))
    protocol = manifest["evaluation_protocol"]
    require(hashes["features"] == manifest["dataset"]["sha256"], "Frozen feature dataset hash mismatch")
    metrics = pd.read_csv(inputs["metrics"])
    require(metrics["manifest_sha256"].eq(hashes["model_manifest"]).all(), "Metrics manifest hash mismatch")
    require(metrics["dataset_sha256"].eq(hashes["features"]).all(), "Metrics dataset hash mismatch")
    require(int(protocol["forecast_horizon_hours"]) == 24, "Unexpected frozen horizon")
    print("Frozen research provenance: PASS")
    demand, predictions = prepare_frames(
        pd.read_parquet(inputs["demand"]), pd.read_parquet(inputs["predictions"]),
        int(protocol["n_final_evaluation"]), protocol["evaluation_start"],
        protocol["evaluation_end_exclusive"],
    )
    # This exporter targets the completed 2021–2026 research snapshot.
    require(len(demand) == 103296, "Unexpected historical snapshot size")
    require(demand[TIME].iloc[0] == pd.Timestamp("2021-01-01", tz="UTC"), "Unexpected demand start")
    require(demand[TIME].iloc[-1] == predictions[TIME].iloc[-1], "Demand and evaluation end differ")
    print(f"Historical demand: {len(demand):,} rows | PASS")
    print(f"Evaluation predictions: {len(predictions):,} rows | PASS")
    print("UTC timestamps, coverage, forecast origins and target agreement: PASS")
    verify_metrics(predictions, metrics)
    print("All six model metrics: PASS")
    if args.check_only:
        print("Input verification complete; no dashboard files written.")
        return
    output = ROOT / "data/dashboard"
    output.mkdir(parents=True, exist_ok=True)
    records = {}
    # Write and verify temporary artifacts before replacing any existing exports.
    # Publish the manifest last so a partial write cannot silently validate.
    with TemporaryDirectory(dir=output) as temporary:
        tmp = Path(temporary)
        for name, frame in (("historical_demand.parquet", demand),
                            ("evaluation_predictions.parquet", predictions)):
            path = tmp / name
            frame.to_parquet(path, index=False, compression="zstd", engine="pyarrow")
            pd.testing.assert_frame_equal(pd.read_parquet(path), frame.reset_index(drop=True), check_exact=True)
            records[name] = {
                "rows": len(frame), "columns": list(frame.columns),
                "start_utc": frame[TIME].iloc[0].isoformat(),
                "end_utc": frame[TIME].iloc[-1].isoformat(),
                "size_bytes": path.stat().st_size, "sha256": sha256(path),
            }
        (tmp / "README.md").write_text(README, encoding="utf-8")
        exported = {
            "schema_version": 1, "timezone": "UTC", "display_timezone": "Europe/London",
            "target": TARGET, "model_ids": MODEL_IDS,
            "evaluation_protocol": protocol,
            "sources": {name: {"path": path.relative_to(ROOT).as_posix(), "sha256": hashes[name]}
                        for name, path in inputs.items()},
            "files": records,
        }
        (tmp / "data_manifest.json").write_text(json.dumps(exported, indent=2) + "\n", encoding="utf-8")
        require(all(sha256(path) == hashes[name] for name, path in inputs.items()),
                "Source inputs changed during export")
        for name in (*records, "README.md", "data_manifest.json"):
            (tmp / name).replace(output / name)
    for name, record in records.items():
        require(sha256(output / name) == record["sha256"], f"Export fingerprint mismatch: {name}")
        print(f"Exported {name}: {record['rows']:,} rows | {record['size_bytes'] / 1024**2:.2f} MiB")
    print("Parquet round-trip and file fingerprints: PASS")
    print("Data manifest and source attribution written.")
    print("Source datasets unchanged. Models trained: NO")


if __name__ == "__main__":
    main()
