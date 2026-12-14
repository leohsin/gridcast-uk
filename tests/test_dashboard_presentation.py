"""Presentation-only regression tests; no research artifacts are modified."""
import pandas as pd
from pandas.testing import assert_frame_equal
from app import theme


def test_table_format_preserves_values_and_units():
    frame = pd.DataFrame({"Year": [2026], "Intervals": [15648],
                          "MAE (MW)": [1017.324], "WAPE (%)": [3.952],
                          "Bias (MW)": [-25.884]})
    original = frame.copy(deep=True)
    styled = theme.table_style(frame)
    html = styled.to_html()
    for value in ("2026", "15,648", "1,017.32", "3.952", "-25.88"):
        assert value in html
    assert_frame_equal(styled.data, original)
    assert_frame_equal(frame, original)


def test_zoomed_axis_includes_all_scenarios():
    values = [1017.32, 1364.86, 1380.77, 1145.51]
    lo, hi = theme.padded_axis(values)
    assert 0 < lo < min(values) < max(values) < hi


def test_bootstrap_axis_contains_zero_and_interval_endpoints():
    lo, hi = theme.padded_axis([108.68, 1648.67], include_zero=True)
    assert lo < 0 < 1648.67 < hi
