"""Pure, read-only historical demand summaries for the Demand Explorer."""
from __future__ import annotations

import pandas as pd

from app.data_access import DISPLAY_TZ, TARGET, TIME

SEASONS = ("Winter", "Spring", "Summer", "Autumn")
DAY_TYPES = ("Weekday", "Weekend")
RESOLUTIONS = ("Half-hourly", "Daily", "Weekly", "Monthly")


def calendar_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive local calendar labels, preserving both repeated autumn intervals."""
    view = frame[[TIME, TARGET]].copy()
    local = view[TIME].dt.tz_convert(DISPLAY_TZ)
    # The naive wall-clock value is used ONLY for grouping calendar labels.
    # The original UTC settlement timestamp remains unique and unchanged.
    wall = local.dt.tz_localize(None)
    view["local_date"] = wall.dt.normalize()
    view["year"] = wall.dt.year
    view["slot"] = wall.dt.hour * 2 + wall.dt.minute // 30
    view["day_type"] = wall.dt.dayofweek.map(lambda d: "Weekday" if d < 5 else "Weekend")
    month_to_season = {m: SEASONS[(m % 12) // 3] for m in range(1, 13)}
    view["season"] = wall.dt.month.map(month_to_season)
    return view


def demand_trend(view: pd.DataFrame, resolution: str) -> pd.DataFrame:
    """Mean power (MW), weighted by observed half-hour intervals, not daily means."""
    if resolution not in RESOLUTIONS:
        raise ValueError(f"Unknown resolution: {resolution}")
    if resolution == "Half-hourly":
        return (view[[TIME, TARGET]].rename(columns={TIME: "period", TARGET: "mean_mw"})
                .assign(n_observations=1).sort_values("period").reset_index(drop=True))
    dates = view["local_date"]
    if resolution == "Weekly":
        dates = dates.dt.to_period("W-SUN").dt.start_time
    elif resolution == "Monthly":
        dates = dates.dt.to_period("M").dt.start_time
    return (view.assign(period=dates).groupby("period", sort=True)[TARGET]
            .agg(mean_mw="mean", n_observations="size").reset_index())


def intraday_profiles(view: pd.DataFrame, group: str) -> pd.DataFrame:
    """Observed-interval means by local clock slot and season or day type."""
    if group not in {"season", "day_type"}:
        raise ValueError(f"Unknown profile grouping: {group}")
    return (view.groupby([group, "slot"], sort=True)[TARGET]
            .agg(mean_mw="mean", n_observations="size").reset_index())


def annual_summary(view: pd.DataFrame) -> pd.DataFrame:
    """Report actual selected coverage; never imply a partial year is complete."""
    return (view.groupby("year", sort=True)
            .agg(first_date=("local_date", "min"), last_date=("local_date", "max"),
                 n_observations=(TARGET, "size"), mean_mw=(TARGET, "mean"),
                 min_mw=(TARGET, "min"), max_mw=(TARGET, "max"))
            .reset_index())
