"""GridCast UK landing page: a read-only introduction to the frozen research."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import sys
from pathlib import Path

# Ensure local modules are importable on Streamlit Community Cloud.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import components as ui, theme
from app.data_access import MODELS, BASELINES, SCENARIO_LABELS, calculate_metrics, date_bounds

METRICS = {"mae_mw": "MAE", "rmse_mw": "RMSE", "wape_pct": "WAPE"}
SCENARIO_DESCRIPTIONS = {
    "conservative": "Older demand observations only: 14-, 21- and 28-day lags before the target, with historical summaries.",
    "recent_demand": "Also permits 24.5-hour, two-day and seven-day demand lags and related historical summaries.",
}


def comparison_chart(ids: list[str], results: dict, metric: str, axis_max: float) -> go.Figure:
    """A common zero-based scale makes switching scenarios comparable."""
    values = [results[key][metric] for key in ids]
    is_pct = metric == "wape_pct"
    unit = "%" if is_pct else "MW"
    labels = [MODELS[key].label for key in ids]
    roles = [MODELS[key].role.title() for key in ids]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", customdata=roles,
        marker_color=[MODELS[key].color for key in ids],
        text=[f"{value:.3f}%" if is_pct else f"{value:,.2f} MW" for value in values],
        textposition="outside", cliponaxis=False,
        hovertemplate=(f"%{{y}} · %{{customdata}}<br>{METRICS[metric]}: "
                       + ("%{x:.3f}%" if is_pct else "%{x:,.2f} MW")
                       + "<extra></extra>"),
    ))
    theme.style_chart(fig, height=300, x_title=f"{METRICS[metric]} ({unit})", legend=False)
    fig.update_xaxes(range=[0, axis_max * 1.25], showgrid=True, gridcolor=theme.GRID)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(margin=dict(l=24, r=32, t=10, b=45))
    return fig


def main() -> None:
    ui.configure_page("Overview")
    st.caption("GRIDCAST UK / APPLIED DATA SCIENCE · ENERGY SYSTEMS")
    st.title("GridCast UK")
    st.markdown("**24-hour-ahead electricity demand forecasting for Great Britain**")
    st.write("How much can machine learning improve electricity demand forecasts, and how does that improvement depend on the information available at forecast time?")
    data = ui.dashboard_or_stop()
    first, last = date_bounds(data.predictions)
    st.caption(f"Historical evaluation: {first:%d %b %Y} – {last:%d %b %Y} · Half-hourly targets · Fixed models")
    ui.research_notice()

    # Calculate every model on the same verified evaluation sample. The
    # selected scenario determines the KPI panel and chart, not the dataset.
    results = {key: calculate_metrics(data.predictions, key) for key in MODELS}
    left, right = st.columns(2)
    with left:
        scenario = st.radio("Information availability", list(SCENARIO_LABELS),
                            index=1, horizontal=True, format_func=SCENARIO_LABELS.__getitem__,
                            key="overview_scenario")
    with right:
        metric = st.radio("Comparison metric", list(METRICS), horizontal=True,
                          format_func=METRICS.__getitem__, key="overview_metric")
    st.caption(SCENARIO_DESCRIPTIONS[scenario] + " Both scenarios assume archived weather forecasts are available.")
    ids = [key for key, model in MODELS.items() if model.scenario == scenario]
    fitted_ids = [key for key in ids if MODELS[key].role != "baseline"]
    best_id = min(fitted_ids, key=lambda key: results[key]["mae_mw"])
    best = results[best_id]
    baseline = results[BASELINES[scenario]]
    improvement = best["mae_improvement_pct"]
    ui.kpi_row([
        ui.KPI("MAE reduction", f"{improvement:.2f}%" if improvement is not None else "N/A",
               help="Relative to the scenario-specific reference benchmark."),
        ui.KPI("Best-MAE model error", f"{best['mae_mw']:,.0f} MW", help="Mean absolute error."),
        ui.KPI("Best-MAE model WAPE", f"{best['wape_pct']:.3f}%", help="Total absolute error divided by total absolute demand."),
        ui.KPI("Evaluation intervals", f"{len(data.predictions):,}"),
    ])
    st.caption(f"Best fitted model by evaluation MAE: {MODELS[best_id].label} · Frozen role: {MODELS[best_id].role}.")
    ui.section_header("Forecasting performance", "All configurations are compared on identical evaluation intervals. Lower error is better.")
    fig = comparison_chart(ids, results, metric, max(row[metric] for row in results.values()))
    ui.render_chart(fig, key="overview_comparison", caption="The horizontal scale is shared between scenarios for the selected metric.")
    primary_id = next(key for key in fitted_ids if MODELS[key].role == "primary")
    if best_id != primary_id:
        st.write("The conservative HGB challenger achieves lower evaluation MAE than the validation-selected Ridge primary. The original model roles remain unchanged.")
    else:
        st.write(f"{MODELS[best_id].label} retains its validation-selected primary role. Its MAE is {best['mae_mw']:,.2f} MW versus {baseline['mae_mw']:,.2f} MW for the reference benchmark.")

    ui.section_header("What the research reveals")
    first_col, second_col, third_col = st.columns(3)
    with first_col:
        st.markdown("**Information availability matters**")
        st.write("Both recent-demand models achieve lower observed MAE than their conservative counterparts. Other feature and hyperparameter differences prevent a causal interpretation.")
    with second_col:
        st.markdown("**Weather and time of day matter**")
        st.write("Errors increase around midday and under strong forecast solar radiation. The overall model ranking can reverse under specific weather conditions.")
    with third_col:
        st.markdown("**Aggregate accuracy hides failures**")
        st.write("The strongest overall model overpredicts demand by 8.27 GW during Easter Sunday. It also underperforms persistence on Easter Monday.")
    st.caption("These findings refer to the full frozen evaluation, independently of the comparison controls above.")

    ui.section_header("Explore the dashboard", "Choose a research question to investigate in more detail.")
    links = [
        ("pages/01_Demand_Explorer.py", "Demand Explorer", "Historical demand and recurring patterns"),
        ("pages/02_Forecast_Explorer.py", "Forecast Explorer", "Actual versus predicted demand"),
        ("pages/03_Model_Performance.py", "Model Performance", "Benchmarks and statistical evidence"),
        ("pages/04_Error_Analysis.py", "Error Analysis", "Conditional errors and failure cases"),
        ("pages/05_Model_Interpretation.py", "Model Interpretation", "Coefficients and model reliance"),
    ]
    for start in range(0, len(links), 3):
        for col, (path, label, description) in zip(st.columns(3), links[start:start + 3]):
            col.page_link(path, label=label)
            col.caption(description)

    ui.section_header("Research at a glance")
    protocol = data.model_config["evaluation_protocol"]
    ui.kpi_row([
        ui.KPI("Historical observations", f"{len(data.demand):,}"),
        ui.KPI("Final training intervals", f"{protocol['n_final_training']:,}"),
        ui.KPI("Candidate predictors", "77"),
        ui.KPI("Hyperparameter trials", "213"),
    ])
    with st.expander("Methodology and interpretation", expanded=False):
        st.markdown("""- **Data:** NESO national demand, archived Open-Meteo forecasts for eight locations and engineered calendar features.
- **Protocol:** rolling 24-elapsed-hour forecast origins; chronological 2025 validation and 2026 evaluation; fixed parameters during evaluation.
- **Models:** Ridge regression and histogram gradient boosting against scenario-specific historical benchmarks.
- **Selection:** 44 feature ablation experiments and 213 hyperparameter search experiments, with primary and challenger roles frozen before final evaluation.
- **Evidence:** paired circular moving-block bootstrap comparisons, conditional errors and permutation importance.""")
        st.caption("The feature and experiment counts are documented in the companion technical report.")
    with st.expander("Research limitations", expanded=False):
        st.write("The technical report documents a 21-day Historic Demand Data publication delay. Some of the experimental lag and training-label assumptions are shorter. Historical demand publication and archived weather delivery timestamps were not verified. The 2026 period was explored in an earlier project version, and the applicability of the October 2026 Demand Data Update notice to the frozen snapshot remains unknown. These results do not establish live operational performance.")

    ui.section_header("Read the research", "The portfolio report summarises the findings; the technical report documents the full experiment.")
    ui.report_downloads()
    ui.source_footer()


if __name__ == "__main__":
    main()
