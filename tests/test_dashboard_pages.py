"""Smoke tests for all six GridCast UK dashboard pages."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
ENTRY_POINT = ROOT / "app" / "Home.py"

PAGES = [
    None,
    "pages/01_Demand_Explorer.py",
    "pages/02_Forecast_Explorer.py",
    "pages/03_Model_Performance.py",
    "pages/04_Error_Analysis.py",
    "pages/05_Model_Interpretation.py",
]


@pytest.mark.parametrize(
    "page",
    PAGES,
    ids=[
        "overview",
        "demand_explorer",
        "forecast_explorer",
        "model_performance",
        "error_analysis",
        "model_interpretation",
    ],
)
def test_dashboard_page_loads(page):
    """Verify each page executes without application errors."""

    app = AppTest.from_file(
        str(ENTRY_POINT),
        default_timeout=60,
    )

    # Navigate through the actual multipage entry point.
    if page is not None:
        app.switch_page(page)

    app.run()

    # Detect unhandled exceptions.
    assert not app.exception, [
        exception.message
        for exception in app.exception
    ]

    # Detect errors explicitly displayed by the application.
    assert not app.error, [
        error.value
        for error in app.error
    ]

    # Confirm that the page produced visible content.
    assert len(app.title) + len(app.header) > 0
