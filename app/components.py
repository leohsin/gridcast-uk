"""Reusable native Streamlit components for every GridCast research page."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import theme
from app.data_access import DashboardData, ROOT, get_dashboard

LIMITATION = (
    "Historical evaluation under assumed information availability. "
    "Not a live operational forecasting service or a completely untouched holdout."
)


@dataclass(frozen=True)
class KPI:
    label: str
    value: str
    help: str | None = None
    delta: str | None = None
    delta_color: str = "off"


def configure_page(title: str) -> None:
    """Call before rendering page widgets."""
    st.set_page_config(page_title=f"{title} | GridCast UK", page_icon="⚡",
                       layout="wide", initial_sidebar_state="expanded")


def page_header(title: str, subtitle: str, *, section: str = "RESEARCH DASHBOARD") -> None:
    st.caption(f"GRIDCAST UK / {section}")
    st.title(title)
    st.write(subtitle)


def section_header(title: str, description: str | None = None) -> None:
    st.subheader(title)
    if description:
        st.caption(description)


def kpi_row(items: Sequence[KPI]) -> None:
    """Use native metrics to preserve accessibility and formatting."""
    if not items:
        return
    for col, item in zip(st.columns(len(items)), items):
        col.metric(item.label, item.value, delta=item.delta,
                   delta_color=item.delta_color, help=item.help, border=True)


def render_chart(fig: go.Figure, *, key: str, caption: str | None = None) -> None:
    """Render a styled figure; caller supplies a unique stable widget key."""
    st.plotly_chart(fig, theme=None, width="stretch", config=theme.chart_config(), key=key)
    if caption:
        st.caption(caption)


def render_table(frame: pd.DataFrame) -> None:
    """Use one display formatter, preserving numeric sorting and raw data."""
    st.dataframe(theme.table_style(frame), hide_index=True, width="stretch")


def research_notice(*, expanded: bool = False) -> None:
    st.info(LIMITATION)
    if expanded:
        st.caption("The historical demand publication and weather delivery times are not verified. "
                   "The 2026 period was explored in an earlier project version. "
                   "Model roles remain fixed from validation.")


def source_footer() -> None:
    st.divider()
    st.caption("Supported by National Energy SO Open Data. "
               "Weather forecasts: Open-Meteo (CC BY 4.0). "
               "Research figures and model results: GridCast UK.")
    st.markdown("[NESO Historic Demand Data](https://www.neso.energy/data-portal/historic-demand-data) · "
                "[Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api) · "
                "[GitHub repository](https://github.com/leohsin/gridcast-uk)")


def report_downloads(root: Path = ROOT) -> None:
    """Serve local report artifacts rather than guessing a deployed branch URL."""
    directory = root / "reports/research_report"
    reports = [("Portfolio report (PDF)", "GridCast_UK_Portfolio_Report.pdf"),
               ("Technical report (PDF)", "GridCast_UK_Research_Report.pdf")]
    for col, (label, name) in zip(st.columns(2), reports):
        path = directory / name
        if path.is_file():
            col.download_button(label, path.read_bytes(), file_name=name,
                               mime="application/pdf", key=f"download_{name}")
        else:
            col.caption(f"{label} is not available in this deployment.")


def dashboard_or_stop() -> DashboardData:
    """Fail closed rather than display results from an invalid snapshot."""
    try:
        return get_dashboard()
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        st.error("The research snapshot could not be loaded or verified. "
                 "No unverified results will be displayed.")
        # Keep paths and internal details out of the public UI; retain them in logs.
        import logging
        logging.getLogger(__name__).exception("Dashboard snapshot validation failed")
        st.stop()
        raise RuntimeError("Streamlit did not stop execution") from exc
