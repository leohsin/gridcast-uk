from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.data_access import TIME, TARGET, filter_dates
from app.demand_analysis import calendar_view, demand_trend, intraday_profiles, annual_summary


def sample(start, stop):
    times = pd.date_range(start, stop, freq="30min", inclusive="left", tz="UTC")
    return pd.DataFrame({TIME: times, TARGET: np.arange(len(times), dtype=float) + 20000})


@pytest.mark.parametrize("day,expected", [(date(2026, 3, 29), 46), (date(2026, 10, 25), 50)])
def test_local_day_counts(day, expected):
    data = sample(f"{day - pd.Timedelta(days=1)}", f"{day + pd.Timedelta(days=2)}")
    view = calendar_view(filter_dates(data, day, day))
    assert len(view) == expected
    assert view[TIME].is_unique
    assert demand_trend(view, "Daily").iloc[0]["n_observations"] == expected
    counts = intraday_profiles(view, "day_type")["n_observations"]
    assert counts.sum() == expected
    if expected == 50:
        assert (counts == 2).sum() == 2


def test_seasons_and_weekdays():
    times = pd.to_datetime(["2025-12-01 00:00", "2026-03-01 00:00", "2026-06-01 00:00", "2026-09-01 00:00"], utc=True)
    view = calendar_view(pd.DataFrame({TIME: times, TARGET: [1, 2, 3, 4]}))
    assert view["season"].tolist() == ["Winter", "Spring", "Summer", "Autumn"]
    assert view["day_type"].tolist() == ["Weekday", "Weekend", "Weekday", "Weekday"]
    assert view["slot"].tolist() == [0, 0, 2, 2]


def test_aggregates_interval_weighted():
    view = calendar_view(sample("2026-03-28", "2026-03-31"))
    for resolution in ("Half-hourly", "Daily", "Weekly", "Monthly"):
        trend = demand_trend(view, resolution)
        assert trend["n_observations"].sum() == len(view)
        assert np.average(trend["mean_mw"], weights=trend["n_observations"]) == pytest.approx(view[TARGET].mean())


def test_annual_coverage_and_no_input_mutation():
    data = sample("2025-12-31", "2026-01-02")
    original = data.copy(deep=True)
    result = annual_summary(calendar_view(data))
    assert result["year"].tolist() == [2025, 2026]
    assert result["n_observations"].tolist() == [48, 48]
    assert result["last_date"].dt.strftime("%Y-%m-%d").tolist() == ["2025-12-31", "2026-01-01"]
    pd.testing.assert_frame_equal(data, original)


def test_invalid_group_or_resolution():
    view = calendar_view(sample("2026-01-01", "2026-01-02"))
    with pytest.raises(ValueError):
        demand_trend(view, "Invalid")
    with pytest.raises(ValueError):
        intraday_profiles(view, "Invalid")
