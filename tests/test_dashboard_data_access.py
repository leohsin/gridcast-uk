"""Tests for the dashboard's independent, read-only data access layer."""
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.data_access import (
    BASELINES, DEMAND_COLUMNS, MODEL_IDS, MODELS, ORIGIN, PREDICTION_COLUMNS,
    SELECTION_PATH, SOURCE_PATHS, TARGET, TIME, calculate_metrics, date_bounds,
    filter_dates, load_dashboard, verify_hash,
)


def test_metrics_and_signed_bias():
    baseline = BASELINES["recent_demand"]
    model = "recent_demand__hist_gradient_boosting"
    frame = pd.DataFrame({TARGET: [100, 200], baseline: [80, 240], model: [110, 180]})
    result = calculate_metrics(frame, model)
    assert result["n_observations"] == 2
    assert result["mae_mw"] == 15
    assert result["rmse_mw"] == pytest.approx(np.sqrt(250))
    assert result["bias_mw"] == -5
    assert result["wape_pct"] == 10
    assert result["baseline_mae_mw"] == 30
    assert result["mae_improvement_pct"] == 50
    assert calculate_metrics(frame, baseline)["mae_improvement_pct"] == 0


def test_perfect_baseline_has_undefined_improvement():
    baseline = BASELINES["conservative"]
    model = "conservative__ridge"
    frame = pd.DataFrame({TARGET: [100], baseline: [100], model: [101]})
    assert calculate_metrics(frame, model)["mae_improvement_pct"] is None


def test_empty_metrics_rejected():
    with pytest.raises(ValueError, match="empty"):
        calculate_metrics(pd.DataFrame(), MODEL_IDS[0])


def test_nonfinite_metrics_rejected():
    baseline = BASELINES["conservative"]
    with pytest.raises(ValueError, match="non-finite"):
        calculate_metrics(pd.DataFrame({TARGET: [100], baseline: [np.nan]}), baseline)


@pytest.mark.parametrize("day,count", [(date(2026, 3, 29), 46), (date(2026, 10, 25), 50), (date(2026, 4, 1), 48)])
def test_local_calendar_day(day, count):
    start = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=1)
    frame = pd.DataFrame({TIME: pd.date_range(start, periods=144, freq="30min")})
    selected = filter_dates(frame, day, day)
    assert len(selected) == count
    assert selected[TIME].is_unique
    assert date_bounds(selected) == (day, day)
    assert str(selected[TIME].dt.tz) == "UTC"


def test_reversed_dates_rejected():
    with pytest.raises(ValueError, match="Start date"):
        filter_dates(pd.DataFrame(), date(2026, 4, 2), date(2026, 4, 1))


def test_fingerprint_preserves_crlf(tmp_path):
    path = tmp_path / "artifact.csv"
    original = b"header\r\nvalue\r\n"
    expected = hashlib.sha256(original).hexdigest()
    path.write_bytes(original)
    verify_hash(path, expected)
    path.write_bytes(original.replace(b"\r\n", b"\n"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_hash(path, expected)


def test_roles_are_frozen():
    assert MODELS["conservative__ridge"].role == "primary"
    assert MODELS["conservative__hist_gradient_boosting"].role == "challenger"
    assert MODELS["recent_demand__hist_gradient_boosting"].role == "primary"


@pytest.mark.parametrize("demand_unit,prediction_unit", [("ns", "ns"), ("ns", "us")])
def test_load_verified_snapshot(tmp_path, monkeypatch, demand_unit, prediction_unit):
    # Synthetic full-coverage fixture with genuine hashes. Mock only the
    # Parquet reader so this test isolates data-access validation from PyArrow.
    def write(relative, content):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return hashlib.sha256(content).hexdigest()

    demand = pd.DataFrame({TIME: pd.date_range("2021-01-01", periods=103296, freq="30min", tz="UTC"), TARGET: 25000.0})
    predictions = demand.iloc[-15648:].copy().reset_index(drop=True)
    predictions[ORIGIN] = predictions[TIME] - pd.Timedelta(hours=24)
    for i, model in enumerate(MODEL_IDS):
        predictions[model] = predictions[TARGET] + 100 + i * 20
    predictions = predictions[PREDICTION_COLUMNS]
    # Simulate different timestamp resolutions returned by Parquet readers.
    demand[TIME] = pd.DatetimeIndex(demand[TIME]).as_unit(demand_unit)
    predictions[TIME] = pd.DatetimeIndex(predictions[TIME]).as_unit(prediction_unit)
    predictions[ORIGIN] = pd.DatetimeIndex(predictions[ORIGIN]).as_unit(prediction_unit)
    protocol = {"forecast_horizon_hours": 24, "n_final_evaluation": 15648,
                "evaluation_start": "2026-01-01", "evaluation_end_exclusive": "2026-11-23"}
    feature_hash = "a" * 64
    selection_hash = write(SELECTION_PATH, b"test\r\n")
    config = {"evaluation_protocol": protocol, "dataset": {"sha256": feature_hash},
              "selection_source": {"path": SELECTION_PATH, "sha256": selection_hash},
              "models": [{"model_id": key, "role": m.role} for key, m in MODELS.items() if m.role != "baseline"]}
    config_hash = write(SOURCE_PATHS["model_manifest"], json.dumps(config).encode())
    metrics = pd.DataFrame([{"model_id": key, "scenario": m.scenario, "role": m.role,
                             "manifest_sha256": config_hash, "dataset_sha256": feature_hash,
                             **calculate_metrics(predictions, key)} for key, m in MODELS.items()])
    metrics_hash = write(SOURCE_PATHS["metrics"], metrics.to_csv(index=False).encode())
    frames = {"historical_demand.parquet": demand[DEMAND_COLUMNS], "evaluation_predictions.parquet": predictions}
    files = {}
    for name, frame in frames.items():
        content = name.encode()
        digest = write(f"data/dashboard/{name}", content)
        files[name] = {"sha256": digest, "size_bytes": len(content), "rows": len(frame), "columns": list(frame.columns),
                       "start_utc": frame[TIME].iloc[0].isoformat(), "end_utc": frame[TIME].iloc[-1].isoformat()}
    manifest = {"schema_version": 1, "timezone": "UTC", "display_timezone": "Europe/London", "target": TARGET,
                "model_ids": list(MODEL_IDS), "evaluation_protocol": protocol, "files": files,
                "sources": {"model_manifest": {"path": SOURCE_PATHS["model_manifest"], "sha256": config_hash},
                            "metrics": {"path": SOURCE_PATHS["metrics"], "sha256": metrics_hash},
                            "features": {"sha256": feature_hash}}}
    write("data/dashboard/data_manifest.json", json.dumps(manifest).encode())
    monkeypatch.setattr(pd, "read_parquet", lambda path: frames[path.name].copy())
    bundle = load_dashboard(tmp_path)
    assert bundle.demand.shape == (103296, 2)
    assert bundle.predictions.shape == (15648, 9)
    assert len(bundle.final_metrics) == 6
    assert bundle.demand[TIME].dtype == pd.DatetimeTZDtype(unit="ns", tz="UTC")
    assert bundle.predictions[TIME].dtype == pd.DatetimeTZDtype(unit="ns", tz="UTC")
    # Alter the committed bytes and ensure the loader rejects the snapshot.
    write(SOURCE_PATHS["model_manifest"], b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_dashboard(tmp_path)


def test_committed_dashboard_snapshot():
    """Exercise the real Parquet reader and deployed snapshot, not a mock."""
    root = Path(__file__).resolve().parents[1]
    if not (root / "data/dashboard/data_manifest.json").is_file():
        pytest.skip("Committed dashboard snapshot unavailable in this environment")
    data = load_dashboard(root)
    assert data.demand.shape == (103296, 2)
    assert data.predictions.shape == (15648, 9)
    assert date_bounds(data.predictions) == (date(2026, 1, 1), date(2026, 11, 22))
    assert calculate_metrics(data.predictions, "recent_demand__hist_gradient_boosting")["mae_mw"] == pytest.approx(1017.324, abs=0.01)
