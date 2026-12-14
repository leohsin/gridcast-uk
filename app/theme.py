"""Shared Plotly design tokens; keep chart styling separate from data logic."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

NAVY = "#102A43"
TEAL = "#0F766E"
BLUE = "#2563EB"
SLATE = "#94A3B8"
ACTUAL = "#1E293B"
AMBER = "#D97706"
MUTED = "#475569"
GRID = "#E2E8F0"
WHITE = "#FFFFFF"


def style_chart(fig: go.Figure, *, height: int = 400, x_title: str | None = None,
                y_title: str | None = None, legend: bool = True) -> go.Figure:
    """Apply a light theme without replacing trace-specific model colours.

    Axis labels and hover units remain the caller's responsibility. A vertical
    comparison or time-series chart can override these layout defaults later.
    """
    fig.update_layout(
        template="plotly_white", height=height, autosize=True,
        paper_bgcolor=WHITE, plot_bgcolor=WHITE,
        font=dict(family="Arial, sans-serif", size=13, color=NAVY),
        colorway=[TEAL, BLUE, SLATE, AMBER, ACTUAL],
        margin=dict(l=24, r=24, t=30, b=36),
        legend=dict(orientation="h", x=0, y=1.04, yanchor="bottom", font=dict(size=12)),
        showlegend=legend, hoverlabel=dict(bgcolor=WHITE, font_color=NAVY),
    )
    fig.update_xaxes(title_text=x_title, showgrid=False, automargin=True,
                     linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(title_text=y_title, gridcolor=GRID, zerolinecolor=GRID,
                     automargin=True, tickfont=dict(color=MUTED))
    return fig


def chart_config() -> dict:
    """Allow zooming and downloads, without Plotly branding."""
    return {"displaylogo": False, "responsive": True,
            "modeBarButtonsToRemove": ["select2d", "lasso2d"],
            "toImageButtonOptions": {"format": "png", "scale": 2}}


def table_style(frame: pd.DataFrame):
    """Format display values without rounding or converting underlying numbers.

    Keep year labels ungrouped, WAPE at three decimal places and other
    error metrics at two. Raw coefficients and training SD have varied units,
    so retain six significant digits for those columns.
    """
    formats = {}
    for column in frame.select_dtypes(include="number").columns:
        name = str(column)
        if name == "Year":
            formats[column] = "{:.0f}"
        elif pd.api.types.is_integer_dtype(frame[column].dtype):
            formats[column] = "{:,.0f}"
        elif name.startswith("WAPE"):
            formats[column] = "{:,.3f}"
        elif name.startswith("Raw coefficient") or name == "Training SD":
            formats[column] = "{:,.6g}"
        else:
            formats[column] = "{:,.2f}"
    return frame.reset_index(drop=True).style.format(formats, na_rep="—")


def padded_axis(values, *, include_zero: bool = False) -> tuple[float, float]:
    """Return a readable linear range that includes all supplied values."""
    values = [float(v) for v in values]
    if not values:
        raise ValueError("Cannot determine a range from an empty sequence")
    if include_zero:
        values.append(0.0)
    lo, hi = min(values), max(values)
    pad = max((hi - lo) * 0.10, 1.0)
    return lo - pad, hi + pad
