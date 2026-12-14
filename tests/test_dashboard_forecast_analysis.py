"""Regression tests for forecast filtering, aggregation and diagnostics."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.data_access import BASELINES, MODEL_IDS, MODELS, ORIGIN, TARGET, TIME, filter_dates
from app.forecast_analysis import forecast_series, scenario_models, scorecard, worst_intervals

FOCUS = "recent_demand__hist_gradient_boosting"


def sample(start="2026-03-28", end="2026-03-31"):
    times = pd.date_range(start, end, freq="30min", tz="UTC", inclusive="left")
    frame = pd.DataFrame({TIME: times, ORIGIN: times - pd.Timedelta(hours=24), TARGET: 20000.0})
    for key in MODEL_IDS:
        frame[key] = frame[TARGET] + (1000 if MODELS[key].role == "baseline" else 200)
    return frame


def test_scenario_models_preserve_roles():
    ids = scenario_models("conservative")
    assert len(ids) == 3 and ids[0] == BASELINES["conservative"]
    assert MODELS[ids[1]].role == "primary"
    with pytest.raises(ValueError, match="Unknown"):
        scenario_models("invalid")


def test_scorecard_uses_common_interval_sample():
    frame = sample()
    result = scorecard(frame, "recent_demand")
    assert result["n_observations"].eq(len(frame)).all()
    row = result.set_index("model_id").loc[FOCUS]
    assert row["mae_mw"] == 200
    assert row["wape_pct"] == 1
    assert row["mae_improvement_pct"] == 80
    assert row["role"] == "primary"


@pytest.mark.parametrize("start,end,day,count", [
    ("2026-03-28", "2026-03-31", date(2026, 3, 29), 46),
    ("2026-10-24", "2026-10-27", date(2026, 10, 25), 50),
])
def test_daily_aggregation_preserves_dst(start, end, day, count):
    selected = filter_dates(sample(start, end), day, day)
    series = forecast_series(selected, (FOCUS,), "Daily")
    assert len(series) == 1
    assert series.loc[0, "n_observations"] == count
    assert series.loc[0, "period"] == pd.Timestamp(day)
    assert series.loc[0, FOCUS] == 20200


def test_signed_error_cancellation_is_not_mae():
    frame = sample().iloc[:2].copy()
    frame[FOCUS] = [19000, 21000]
    series = forecast_series(frame, (FOCUS,), "Daily")
    assert series.loc[0, f"error__{FOCUS}"] == 0
    assert scorecard(frame, "recent_demand").set_index("model_id").loc[FOCUS, "mae_mw"] == 1000


def test_half_hourly_keeps_timestamps_and_sign():
    frame = sample().iloc[:2].copy()
    frame[FOCUS] = [19500, 20700]
    series = forecast_series(frame, (FOCUS,), "Half-hourly")
    assert series["period"].equals(frame[TIME])
    np.testing.assert_array_equal(series[f"error__{FOCUS}"], [-500, 700])
    assert series["n_observations"].eq(1).all()


def test_worst_intervals_rank_absolute_error_and_break_ties():
    frame = sample().iloc[:4].copy()
    frame[FOCUS] = [21000, 18000, 22000, 20500]
    worst = worst_intervals(frame, FOCUS, 2)
    assert worst[TIME].tolist() == frame[TIME].iloc[1:3].tolist()
    assert worst["signed_error_mw"].tolist() == [-2000, 2000]
    assert (worst[TIME] - worst[ORIGIN]).eq(pd.Timedelta(hours=24)).all()


def test_plot_data_rejects_invalid_resolution_and_empty_frame():
    frame = sample()
    with pytest.raises(ValueError, match="resolution"):
        forecast_series(frame, (FOCUS,), "Monthly")
    with pytest.raises(ValueError, match="empty"):
        forecast_series(frame.iloc[:0], (FOCUS,), "Daily")
