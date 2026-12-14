"""Interactive historical forecast inspection; no live predictions or fitting."""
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
from app.data_access import (
    DISPLAY_TZ, MODELS, ORIGIN, SCENARIO_LABELS, TARGET, TIME,
    calculate_metrics, date_bounds, filter_dates,
)
from app.forecast_analysis import PRESETS, forecast_series, scenario_models, scorecard, worst_intervals


def _plot_coordinates(series: pd.DataFrame, resolution: str):
    period = series["period"]
    if resolution == "Half-hourly":
        # Preserve elapsed-time chronology (including the repeated autumn hour).
        # Explicit local offset in hover distinguishes the two clock slots.
        return (period.dt.tz_localize(None),
                period.dt.tz_convert(DISPLAY_TZ).dt.strftime("%d %b %Y %H:%M %Z (%z)"),
                "Settlement time (UTC)")
    return period, period.dt.strftime("%d %b %Y"), "UK calendar date"


def profile_chart(series: pd.DataFrame, ids: tuple[str, ...], resolution: str) -> go.Figure:
    x, labels, axis = _plot_coordinates(series, resolution)
    custom = list(zip(labels, series["n_observations"]))
    fig = go.Figure()
    mode = "lines+markers" if len(series) == 1 else "lines"
    for key in (*ids, TARGET):
        actual = key == TARGET
        label = "Actual demand" if actual else MODELS[key].label
        fig.add_trace(go.Scatter(
            x=x, y=series[key] / 1000, name=label, mode=mode,
            line=dict(color=theme.ACTUAL if actual else MODELS[key].color,
                      width=2.6 if actual else 1.8,
                      dash="dash" if not actual and MODELS[key].role == "baseline" else "solid"),
            customdata=custom, connectgaps=False,
            hovertemplate="%{fullData.name}<br>%{customdata[0]}<br>%{y:.2f} GW<br>Intervals: %{customdata[1]}<extra></extra>",
        ))
    return theme.style_chart(fig, height=420, x_title=axis, y_title="Demand (GW)")


def error_chart(series: pd.DataFrame, model_id: str, resolution: str) -> go.Figure:
    x, labels, axis = _plot_coordinates(series, resolution)
    values = series[f"error__{model_id}"] / 1000
    fig = go.Figure(go.Bar(
        x=x, y=values, name=MODELS[model_id].label,
        marker_color=[theme.AMBER if v > 0 else theme.BLUE for v in values],
        customdata=list(zip(labels, series["n_observations"])),
        hovertemplate="%{customdata[0]}<br>Signed error: %{y:+.2f} GW<br>Intervals: %{customdata[1]}<extra></extra>",
    ))
    theme.style_chart(fig, height=310, x_title=axis,
                      y_title="Signed error (GW)" if resolution == "Half-hourly" else "Mean signed error (GW)", legend=False)
    fig.add_hline(y=0, line_color=theme.ACTUAL, line_width=1)
    return fig


def main() -> None:
    ui.configure_page("Forecast Explorer")
    ui.page_header("Forecast Explorer", "Inspect actual demand, frozen predictions and individual forecast errors across the historical evaluation sample.", section="FORECAST EVALUATION")
    data = ui.dashboard_or_stop()
    first, last = date_bounds(data.predictions)
    st.caption(f"Evaluation coverage: {first:%d %b %Y} – {last:%d %b %Y}. Forecast horizon: 24 elapsed hours.")
    ui.research_notice()
    left, right = st.columns(2)
    with left:
        scenario = st.radio("Information availability", list(SCENARIO_LABELS), index=1,
                            format_func=SCENARIO_LABELS.__getitem__, horizontal=True, key="forecast_scenario")
    ids = scenario_models(scenario)
    fitted = tuple(key for key in ids if MODELS[key].role != "baseline")
    primary = next(key for key in fitted if MODELS[key].role == "primary")
    with right:
        focus = st.selectbox("Model to inspect", fitted, index=fitted.index(primary),
                             format_func=lambda key: f"{MODELS[key].label} ({MODELS[key].role})",
                             key=f"forecast_focus_{scenario}")
    left, right = st.columns(2)
    with left:
        preset = st.selectbox("Evaluation window", [*PRESETS, "Full evaluation", "Custom dates"], key="forecast_preset")
    if preset == "Custom dates":
        dates = st.date_input("UK calendar date range", value=(first, min(first + timedelta(days=6), last)),
                              min_value=first, max_value=last, key="forecast_dates")
        if not isinstance(dates, (tuple, list)) or len(dates) != 2:
            st.info("Select both dates to update the analysis.")
            return
        start, end = dates
    else:
        start, end = (first, last) if preset == "Full evaluation" else PRESETS[preset]
    if start > end or start < first or end > last:
        st.warning("Select dates within the frozen evaluation coverage.")
        return
    selected = filter_dates(data.predictions, start, end)
    if selected.empty:
        st.warning("No evaluation observations in the selected dates.")
        return
    with right:
        resolutions = ["Half-hourly", "Daily"] if end - start < timedelta(days=31) else ["Daily"]
        resolution = st.radio("Chart resolution", resolutions, horizontal=True,
                              key=f"forecast_resolution_{len(resolutions)}")
    if len(resolutions) == 1:
        st.caption("Daily charts are used for windows longer than 31 calendar days. All metrics still use half-hourly observations.")
    if preset in PRESETS and preset != "First week of evaluation":
        st.caption("This diagnostic case was selected retrospectively from the evaluation period; it is not independent validation.")
    st.caption(f"{start:%d %b %Y} – {end:%d %b %Y} · {len(selected):,} half-hourly intervals · UK calendar dates")
    metrics = calculate_metrics(selected, focus)
    improvement = metrics["mae_improvement_pct"]
    ui.kpi_row([
        ui.KPI("MAE", f"{metrics['mae_mw']:,.2f} MW"),
        ui.KPI("RMSE", f"{metrics['rmse_mw']:,.2f} MW"),
        ui.KPI("WAPE", f"{metrics['wape_pct']:.3f}%"),
        ui.KPI("MAE reduction vs benchmark", "N/A" if improvement is None else f"{improvement:+.2f}%",
               help="Negative means the fitted model performs worse than its scenario benchmark. Undefined when benchmark MAE is zero."),
    ])
    st.caption(f"Metrics: {MODELS[focus].label} ({MODELS[focus].role}); mean signed error {metrics['bias_mw']:+,.2f} MW. Roles remain fixed from validation.")
    ui.section_header("Actual versus predicted demand", "All series use the same target settlement intervals.")
    compare = st.checkbox("Show benchmark and alternative model", value=True, key="forecast_compare")
    visible = ids if compare else (focus,)
    series = forecast_series(selected, visible, resolution)
    ui.render_chart(profile_chart(series, visible, resolution), key="forecast_profile",
                    caption="Half-hourly chronology uses UTC; hover labels show UK local time and offset. Daily means use observed intervals within UK calendar days.")
    ui.section_header("Signed forecast errors", "Positive = overprediction; negative = underprediction. Amber above zero, blue below zero.")
    ui.render_chart(error_chart(series, focus, resolution), key="forecast_errors",
                    caption="Daily mean signed errors may cancel within a day; they are not daily MAE. The KPI and scorecard metrics use all original intervals.")
    ui.section_header("Selected-period scorecard", "All three configurations evaluated on identical half-hourly observations, irrespective of chart visibility.")
    table = scorecard(selected, scenario)[["model", "role", "mae_mw", "rmse_mw", "wape_pct", "bias_mw", "mae_improvement_pct"]].rename(columns={
        "model": "Model", "role": "Frozen role", "mae_mw": "MAE (MW)", "rmse_mw": "RMSE (MW)",
        "wape_pct": "WAPE (%)", "bias_mw": "Bias (MW)", "mae_improvement_pct": "MAE reduction (%)"})
    ui.render_table(table)
    ui.section_header("Largest individual forecast errors", f"Ten worst intervals for {MODELS[focus].label} within the selected dates, ranked by absolute error.")
    worst = worst_intervals(selected, focus)
    display = worst.copy()
    for col in (TIME, ORIGIN):
        display[col] = display[col].dt.tz_convert(DISPLAY_TZ).dt.strftime("%Y-%m-%d %H:%M %Z (%z)")
    display = display.rename(columns={TIME: "Target (UK)", ORIGIN: "Forecast origin (UK)",
        "actual_mw": "Actual (MW)", "prediction_mw": "Predicted (MW)",
        "signed_error_mw": "Signed error (MW)", "absolute_error_mw": "Absolute error (MW)"})
    ui.render_table(display)
    st.caption("The forecast origin is 24 elapsed hours before the target; local clock times may differ around daylight-saving transitions.")
    with st.expander("Interpretation and limitations"):
        st.write("All forecasts were generated from fixed research models. The selected period can favour a different architecture from the frozen primary. This is retrospective diagnosis, not model selection or evidence that switching models would improve live performance. Neither information scenario verifies operational data availability, and the evaluation period was previously explored.")
    ui.source_footer()


if __name__ == "__main__":
    main()
