"""Explore the verified historical demand snapshot, without fitting any models."""
from __future__ import annotations

from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import sys
from pathlib import Path

# Ensure local modules are importable on Streamlit Community Cloud.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import components as ui, theme
from app.data_access import TARGET, date_bounds, filter_dates
from app.demand_analysis import (
    DAY_TYPES, RESOLUTIONS, SEASONS, annual_summary, calendar_view,
    demand_trend, intraday_profiles,
)

SEASON_COLORS = {"Winter": theme.BLUE, "Spring": theme.TEAL,
                 "Summer": theme.AMBER, "Autumn": "#9A6048"}
DAY_COLORS = {"Weekday": theme.NAVY, "Weekend": theme.TEAL}


def trend_chart(trend: pd.DataFrame, resolution: str) -> go.Figure:
    """UTC for raw interval chronology; UK calendar labels for aggregated data."""
    raw = resolution == "Half-hourly"
    # Explicit timezone labels in hover prevent browser timezone ambiguity.
    periods = trend["period"]
    if raw:
        hover_time = periods.dt.tz_convert("Europe/London").dt.strftime("%d %b %Y %H:%M %Z")
        x = periods.dt.tz_localize(None)  # Naive display values represent UTC.
    else:
        hover_time = periods.dt.strftime("%d %b %Y")
        x = periods
    fig = go.Figure(go.Scatter(
        x=x, y=trend["mean_mw"] / 1000, mode="lines+markers" if len(trend) == 1 else "lines",
        line=dict(color=theme.ACTUAL, width=1.8),
        customdata=list(zip(hover_time, trend["n_observations"])),
        hovertemplate="%{customdata[0]}<br>Demand: %{y:.2f} GW<br>Intervals: %{customdata[1]}<extra></extra>",
        connectgaps=False,
    ))
    theme.style_chart(fig, height=365, x_title="Settlement time (UTC)" if raw else "Period start (UK calendar)",
                      y_title="Demand (GW)", legend=False)
    fig.update_xaxes(rangeslider_visible=False)
    return fig


def profile_chart(profiles: pd.DataFrame, group: str) -> go.Figure:
    """Compare each local half-hour slot; omitted slots remain gaps."""
    order, colors = (SEASONS, SEASON_COLORS) if group == "season" else (DAY_TYPES, DAY_COLORS)
    fig = go.Figure()
    for label in order:
        subset = profiles.loc[profiles[group].eq(label)].set_index("slot")
        if subset.empty:
            continue
        subset = subset.reindex(range(48))
        fig.add_trace(go.Scatter(
            x=list(range(48)), y=subset["mean_mw"] / 1000, name=label,
            mode="lines+markers" if subset["mean_mw"].notna().sum() == 1 else "lines",
            line=dict(color=colors[label], width=2.4), connectgaps=False,
            customdata=list(zip([f"{i//2:02d}:{30*(i%2):02d}" for i in range(48)], subset["n_observations"])),
            hovertemplate="%{fullData.name} · %{customdata[0]}<br>Mean: %{y:.2f} GW<br>Intervals: %{customdata[1]:.0f}<extra></extra>",
        ))
    theme.style_chart(fig, height=335, x_title="UK local time", y_title="Mean demand (GW)")
    fig.update_xaxes(tickmode="array", tickvals=list(range(0, 48, 8)) + [47],
                     ticktext=[f"{i//2:02d}:00" for i in range(0, 48, 8)] + ["23:30"], range=[0, 47])
    return fig


def main() -> None:
    ui.configure_page("Demand Explorer")
    ui.page_header("Demand Explorer", "Explore Great Britain's observed national electricity demand and recurring consumption patterns.", section="HISTORICAL DEMAND")
    data = ui.dashboard_or_stop()
    first, last = date_bounds(data.demand)
    st.caption(f"Frozen historical snapshot: {first:%d %b %Y} – {last:%d %b %Y}. All summaries below reflect the selected dates.")
    left, right = st.columns([2, 1])
    with left:
        dates = st.date_input("UK calendar date range", value=(first, last), min_value=first, max_value=last, key="demand_dates")
    with right:
        resolution = st.selectbox("Trend resolution", RESOLUTIONS, index=1, key="demand_resolution")
    if not isinstance(dates, (tuple, list)) or len(dates) != 2:
        st.info("Select both the first and last date to update the analysis.")
        return
    start, end = dates
    selected = filter_dates(data.demand, start, end)
    if selected.empty:
        st.warning("No observations in the selected dates.")
        return
    view = calendar_view(selected)
    ui.kpi_row([
        ui.KPI("Mean demand", f"{view[TARGET].mean()/1000:.2f} GW", help="Arithmetic mean of the observed half-hour power values."),
        ui.KPI("Peak demand", f"{view[TARGET].max()/1000:.2f} GW"),
        ui.KPI("Minimum demand", f"{view[TARGET].min()/1000:.2f} GW"),
        ui.KPI("Observations", f"{len(view):,}", help="UK clock-change days may contain 46 or 50 intervals."),
    ])
    ui.section_header("Historical demand trend", "Power in gigawatts (GW), not energy consumption in GWh.")
    if resolution == "Half-hourly" and end - start >= timedelta(days=31):
        st.info("For half-hourly plots, select a range of at most 31 calendar days, or choose a coarser resolution. Other summaries still use the entire selected range.")
    else:
        trend = demand_trend(view, resolution)
        ui.render_chart(trend_chart(trend, resolution), key="demand_trend",
                        caption="Aggregated periods are interval-weighted means within the selected dates; first/last periods may be partial. Half-hourly plots use UTC with UK local time in hover labels.")
    ui.section_header("Recurring intraday patterns", "Explore how demand varies with local time, season and the working week.")
    seasonal, calendar = st.tabs(["Seasonal profiles", "Weekday vs weekend"])
    with seasonal:
        ui.render_chart(profile_chart(intraday_profiles(view, "season"), "season"), key="demand_seasonal",
                        caption="Meteorological seasons: Dec–Feb, Mar–May, Jun–Aug, Sep–Nov. Only seasons present in the selected range are shown.")
    with calendar:
        ui.render_chart(profile_chart(intraday_profiles(view, "day_type"), "day_type"), key="demand_day_type",
                        caption="Weekdays are Monday–Friday; weekends are Saturday–Sunday. Bank holidays are not separated here.")
    st.caption("Profiles average observed intervals in each UK clock slot. Both occurrences of repeated autumn clock slots are retained; missing spring slots are not filled. These descriptive profiles do not establish causal effects.")
    ui.section_header("Annual demand summary", "Coverage and observed interval statistics for each selected calendar year.")
    annual = annual_summary(view)
    for col in ("first_date", "last_date"):
        annual[col] = annual[col].dt.strftime("%Y-%m-%d")
    for col in ("mean_mw", "min_mw", "max_mw"):
        annual[col] = annual[col] / 1000
    annual = annual.rename(columns={"year": "Year", "first_date": "First date", "last_date": "Last date",
                                     "n_observations": "Intervals", "mean_mw": "Mean (GW)", "min_mw": "Min (GW)", "max_mw": "Peak (GW)"})
    ui.render_table(annual)
    st.caption("The historical snapshot ends in November 2026. Partial calendar years and seasonal composition should be considered when comparing annual means.")
    with st.expander("How to interpret this page"):
        st.write("This is descriptive exploration of the selected historical snapshot, not a new model-selection experiment. Historical outturn data may be revised by the provider. The current research used development-period EDA; viewing 2026 here does not create an independent holdout.")
    ui.source_footer()


if __name__ == "__main__":
    main()
