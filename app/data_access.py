"""Read-only data access for GridCast UK's historical research dashboard.

The pure loading/metric functions can be tested independently of Streamlit.
Use get_dashboard() in UI pages for Streamlit's shared data cache.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TIME = "settlement_start"
ORIGIN = "forecast_origin"
TARGET = "national_demand_mw"
DISPLAY_TZ = "Europe/London"

BASELINES = {
    "conservative": "conservative__weekly_average_3",
    "recent_demand": "recent_demand__persistence_24_5h",
}
SCENARIO_LABELS = {"conservative": "Conservative", "recent_demand": "Recent demand"}
ACTUAL_COLOR = "#1E293B"


@dataclass(frozen=True)
class ModelInfo:
    model_id: str
    scenario: str
    label: str
    role: str
    color: str
    baseline_id: str


# Order is stable across pages. Roles reflect validation, not final rankings.
MODELS = {
    model_id: ModelInfo(model_id, scenario, label, role, color, BASELINES[scenario])
    for model_id, scenario, label, role, color in [
        (BASELINES["conservative"], "conservative", "Historical benchmark", "baseline", "#94A3B8"),
        ("conservative__ridge", "conservative", "Ridge", "primary", "#2563EB"),
        ("conservative__hist_gradient_boosting", "conservative", "Histogram gradient boosting", "challenger", "#0F766E"),
        (BASELINES["recent_demand"], "recent_demand", "Persistence benchmark", "baseline", "#94A3B8"),
        ("recent_demand__ridge", "recent_demand", "Ridge", "challenger", "#2563EB"),
        ("recent_demand__hist_gradient_boosting", "recent_demand", "Histogram gradient boosting", "primary", "#0F766E"),
    ]
}
MODEL_IDS = tuple(MODELS)
DEMAND_COLUMNS = [TIME, TARGET]
PREDICTION_COLUMNS = [TIME, ORIGIN, TARGET, *MODEL_IDS]
EXPORT_COLUMNS = {"historical_demand.parquet": DEMAND_COLUMNS,
                  "evaluation_predictions.parquet": PREDICTION_COLUMNS}
SOURCE_PATHS = {
    "model_manifest": "reports/results/final_model_config.json",
    "metrics": "reports/results/evaluation/final_metrics.csv",
}
SELECTION_PATH = "reports/results/validation/hyperparameter_final_per_candidate.csv"


@dataclass
class DashboardData:
    demand: pd.DataFrame
    predictions: pd.DataFrame
    final_metrics: pd.DataFrame
    manifest: dict
    model_config: dict


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_hash(path: Path, expected: str) -> None:
    # Use raw bytes: do not normalise line endings in fingerprinted artifacts.
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            f"SHA-256 mismatch: {path}")


def verify_export(path: Path, metadata: dict, columns: list[str]) -> pd.DataFrame:
    verify_hash(path, metadata["sha256"])
    require(path.stat().st_size == metadata["size_bytes"], f"Size mismatch: {path.name}")
    frame = pd.read_parquet(path)
    require(list(frame.columns) == columns == metadata["columns"], f"Schema mismatch: {path.name}")
    require(len(frame) == metadata["rows"] and not frame.empty, f"Row count mismatch: {path.name}")
    for col in (TIME, ORIGIN) if ORIGIN in columns else (TIME,):
        require(isinstance(frame[col].dtype, pd.DatetimeTZDtype), f"Naive timestamp: {col}")
        require(str(frame[col].dt.tz) == "UTC", f"Expected UTC timestamps: {col}")
        require(not frame[col].isna().any(), f"Missing timestamps: {col}")
        # Parquet and date_range can use different datetime resolutions or UTC
        # timezone implementations. Standardise in memory, never on disk.
        # Conversion to nanoseconds is exact for this modern UTC snapshot.
        frame[col] = pd.DatetimeIndex(frame[col]).tz_convert("UTC").as_unit("ns")
    time = frame[TIME]
    require(time.is_monotonic_increasing and time.is_unique, f"Invalid time order: {path.name}")
    require(time.diff().iloc[1:].eq(pd.Timedelta(minutes=30)).all(), f"Time gaps: {path.name}")
    require(time.eq(time.dt.floor("30min")).all(), f"Off-grid timestamps: {path.name}")
    require(time.iloc[0] == pd.Timestamp(metadata["start_utc"]) and
            time.iloc[-1] == pd.Timestamp(metadata["end_utc"]), f"Coverage mismatch: {path.name}")
    for col in set(columns) - {TIME, ORIGIN}:
        require(pd.api.types.is_numeric_dtype(frame[col]), f"Non-numeric values: {col}")
        require(np.isfinite(frame[col].to_numpy(dtype=float)).all(), f"Invalid values: {col}")
    require(frame[TARGET].gt(0).all(), "Actual demand must be positive")
    return frame


def _error_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    error = predicted - actual
    denominator = float(np.abs(actual).sum())
    require(denominator > 0, "WAPE requires positive absolute actual demand")
    return {
        "n_observations": len(actual),
        "mae_mw": float(np.abs(error).mean()),
        "rmse_mw": float(np.sqrt(np.mean(error**2))),
        "wape_pct": float(100 * np.abs(error).sum() / denominator),
        "bias_mw": float(error.mean()),
    }


def calculate_metrics(frame: pd.DataFrame, model_id: str) -> dict:
    """Evaluate a selected model and its own baseline on exactly the same rows.

    Positive bias means overprediction. Improvement is undefined if the
    reference MAE is zero (possible on a very short user-selected interval).
    """
    model = MODELS[model_id]
    require(not frame.empty, "Cannot evaluate an empty date selection")
    actual = frame[TARGET].to_numpy(dtype=float)
    prediction = frame[model_id].to_numpy(dtype=float)
    baseline = frame[model.baseline_id].to_numpy(dtype=float)
    require(np.isfinite(np.column_stack((actual, prediction, baseline))).all(),
            "Metric input contains missing or non-finite values")
    result = _error_metrics(actual, prediction)
    reference = _error_metrics(actual, baseline)["mae_mw"]
    result["baseline_mae_mw"] = reference
    result["mae_improvement_pct"] = 100 * (1 - result["mae_mw"] / reference) if reference > 0 else None
    return result


def date_bounds(frame: pd.DataFrame) -> tuple[date, date]:
    """Inclusive UK calendar dates for date widgets."""
    require(not frame.empty, "No dates in empty dataset")
    local = frame[TIME].dt.tz_convert(DISPLAY_TZ)
    return local.min().date(), local.max().date()


def filter_dates(frame: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Select inclusive UK calendar dates, while retaining UTC timestamps.

    Localise each midnight separately; adding 24 elapsed hours to an already
    timezone-aware midnight would be wrong on a clock-change day.
    """
    require(start <= end, "Start date must not follow end date")
    first = pd.Timestamp(start).tz_localize(DISPLAY_TZ).tz_convert("UTC")
    stop = pd.Timestamp(end + timedelta(days=1)).tz_localize(DISPLAY_TZ).tz_convert("UTC")
    return frame.loc[frame[TIME].ge(first) & frame[TIME].lt(stop)].copy()


def load_dashboard(root: Path = ROOT) -> DashboardData:
    """Load and verify deployable artifacts; never require private processed data."""
    root = Path(root)
    directory = root / "data/dashboard"
    manifest = read_json(directory / "data_manifest.json")
    require(manifest["schema_version"] == 1 and manifest["timezone"] == "UTC" and
            manifest["display_timezone"] == DISPLAY_TZ and manifest["target"] == TARGET,
            "Unsupported dashboard manifest")
    require(manifest["model_ids"] == list(MODEL_IDS), "Unexpected model IDs/order")
    require(set(manifest["files"]) == set(EXPORT_COLUMNS), "Unexpected dashboard export files")
    for key, relative in SOURCE_PATHS.items():
        source = manifest["sources"][key]
        require(source["path"] == relative, f"Unexpected source path: {key}")
        verify_hash(root / relative, source["sha256"])
    config = read_json(root / SOURCE_PATHS["model_manifest"])
    selection = config["selection_source"]
    require(selection["path"] == SELECTION_PATH, "Unexpected selection source path")
    verify_hash(root / SELECTION_PATH, selection["sha256"])
    require(config["dataset"]["sha256"] == manifest["sources"]["features"]["sha256"],
            "Frozen feature provenance mismatch")
    protocol = config["evaluation_protocol"]
    require(protocol == manifest["evaluation_protocol"] and protocol["forecast_horizon_hours"] == 24,
            "Frozen evaluation protocol mismatch")
    roles = {row["model_id"]: row["role"] for row in config["models"]}
    require(len(config["models"]) == 4 and roles == {key: m.role for key, m in MODELS.items() if m.role != "baseline"},
            "Frozen model roles mismatch")
    frames = {name: verify_export(directory / name, manifest["files"][name], columns)
              for name, columns in EXPORT_COLUMNS.items()}
    demand = frames["historical_demand.parquet"]
    predictions = frames["evaluation_predictions.parquet"]
    require(len(demand) == 103296 and len(predictions) == protocol["n_final_evaluation"],
            "Unexpected snapshot observation count")
    def utc_boundary(value: str) -> pd.Timestamp:
        stamp = pd.Timestamp(value)
        return (stamp.tz_localize(DISPLAY_TZ) if stamp.tzinfo is None else stamp).tz_convert("UTC")
    require(demand[TIME].iloc[0] == pd.Timestamp("2021-01-01", tz="UTC") and
            demand[TIME].iloc[-1] == predictions[TIME].iloc[-1], "Unexpected historical coverage")
    expected = pd.date_range(utc_boundary(protocol["evaluation_start"]),
                             utc_boundary(protocol["evaluation_end_exclusive"]), freq="30min", inclusive="left")
    # DatetimeIndex.equals also compares dtype, so use a common resolution
    # for the frozen boundaries and the loaded timestamps.
    actual_times = pd.DatetimeIndex(predictions[TIME]).tz_convert("UTC").as_unit("ns")
    expected_times = expected.tz_convert("UTC").as_unit("ns")
    require(actual_times.equals(expected_times),
            f"Unexpected evaluation coverage: actual {actual_times[0]} to {actual_times[-1]} "
            f"({len(actual_times)} intervals); expected {expected_times[0]} to "
            f"{expected_times[-1]} ({len(expected_times)} intervals)")
    require((predictions[TIME] - predictions[ORIGIN]).eq(pd.Timedelta(hours=24)).all(),
            "Invalid forecast horizon")
    matched = demand.set_index(TIME)[TARGET].reindex(predictions[TIME])
    require(np.array_equal(matched.to_numpy(), predictions[TARGET].to_numpy()), "Actual demand mismatch")
    metrics = pd.read_csv(root / SOURCE_PATHS["metrics"])
    require(metrics["model_id"].is_unique and set(metrics["model_id"]) == set(MODEL_IDS), "Invalid metric model IDs")
    require(metrics["manifest_sha256"].eq(manifest["sources"]["model_manifest"]["sha256"]).all() and
            metrics["dataset_sha256"].eq(config["dataset"]["sha256"]).all(), "Metric provenance mismatch")
    indexed = metrics.set_index("model_id")
    for model_id, model in MODELS.items():
        row = indexed.loc[model_id]
        require(row["role"] == model.role and row["scenario"] == model.scenario, "Metric metadata mismatch")
        calculated = calculate_metrics(predictions, model_id)
        for key, value in calculated.items():
            tolerance = 0 if key == "n_observations" else (0.001 if key.endswith("_pct") else 0.01)
            require(value is not None and np.isclose(value, float(row[key]), atol=tolerance, rtol=0),
                    f"Metric mismatch: {model_id} / {key}")
    return DashboardData(demand, predictions, metrics, manifest, config)


def _signature(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _load_for_cache(root: str, signature: tuple) -> DashboardData:
    # signature is deliberately part of the cache key so file updates invalidate it.
    return load_dashboard(Path(root))


@lru_cache(maxsize=1)
def _cached_loader():
    import streamlit as st
    return st.cache_data(show_spinner=False, max_entries=4)(_load_for_cache)


def get_dashboard(root: Path = ROOT) -> DashboardData:
    """UI entry point. Streamlit returns a separate cached data copy per caller."""
    root = Path(root).resolve()
    paths = ["data/dashboard/data_manifest.json", *[f"data/dashboard/{name}" for name in EXPORT_COLUMNS],
             *SOURCE_PATHS.values(), SELECTION_PATH]
    signature = tuple(_signature(root / path) for path in paths)
    return _cached_loader()(str(root), signature)


def _read_result(path: str, signature: tuple) -> pd.DataFrame:
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def _cached_result_loader():
    import streamlit as st
    return st.cache_data(show_spinner=False, max_entries=32)(_read_result)


def load_result(section: str, filename: str, root: Path = ROOT) -> pd.DataFrame:
    """Read supplemental research tables. Only final_metrics has a verified hash."""
    require(section in {"validation", "evaluation"}, "Unknown results section")
    require(Path(filename).name == filename and filename.endswith(".csv") and
            "/" not in filename and "\\" not in filename, "Expected a CSV filename")
    path = Path(root).resolve() / "reports/results" / section / filename
    if section == "evaluation" and filename == "final_metrics.csv":
        return get_dashboard(root).final_metrics
    return _cached_result_loader()(str(path), _signature(path))
