"""Pure transformations of frozen forecasts for the interactive explorer."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import pandas as pd

from app.data_access import DISPLAY_TZ, MODELS, ORIGIN, TARGET, TIME, calculate_metrics, require

PRESETS = {
    "First week of evaluation": (date(2026, 1, 1), date(2026, 1, 7)),
    "Winter demand (5–9 January)": (date(2026, 1, 5), date(2026, 1, 9)),
    "Easter (5–6 April)": (date(2026, 4, 5), date(2026, 4, 6)),
    "Summer difficulty (26 June)": (date(2026, 6, 26), date(2026, 6, 26)),
}


def scenario_models(scenario: str) -> tuple[str, ...]:
    """Registry order preserves the frozen benchmark and architecture labels."""
    ids = tuple(key for key, model in MODELS.items() if model.scenario == scenario)
    require(bool(ids), "Unknown information scenario")
    return ids


def scorecard(frame: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """Recalculate all three configurations on identical selected intervals."""
    return pd.DataFrame([
        {"model_id": key, "model": MODELS[key].label, "role": MODELS[key].role,
         **calculate_metrics(frame, key)}
        for key in scenario_models(scenario)
    ])


def forecast_series(frame: pd.DataFrame, model_ids: Sequence[str], resolution: str) -> pd.DataFrame:
    """Align actuals, predictions and signed errors for plotting only.

    Daily aggregation uses UK calendar days, with interval-weighted means.
    Evaluation metrics must still be calculated from the original intervals.
    """
    require(resolution in {"Half-hourly", "Daily"}, "Unknown forecast resolution")
    require(not frame.empty, "Cannot plot an empty selection")
    require(bool(model_ids) and all(key in MODELS for key in model_ids), "Unknown or empty model selection")
    require(len(set(model_ids)) == len(model_ids), "Duplicate model selection")
    require(frame[TIME].is_unique and frame[TIME].is_monotonic_increasing, "Invalid timestamp order")
    view = frame[[TIME, TARGET, *model_ids]].copy()
    for key in model_ids:
        # Positive errors are overpredictions, as in the research artifacts.
        view[f"error__{key}"] = view[key] - view[TARGET]
    if resolution == "Half-hourly":
        view = view.rename(columns={TIME: "period"})
        view["n_observations"] = 1
        return view
    # Strip timezone only after converting to the local calendar, so date
    # labels are not displaced by the browser's timezone or DST changes.
    view["period"] = view[TIME].dt.tz_convert(DISPLAY_TZ).dt.tz_localize(None).dt.normalize()
    grouped = view.drop(columns=TIME).groupby("period", sort=True)
    result = grouped.mean()
    result["n_observations"] = grouped.size()
    return result.reset_index()


def worst_intervals(frame: pd.DataFrame, model_id: str, n: int = 10) -> pd.DataFrame:
    """Rank intervals by absolute error; break ties chronologically."""
    require(model_id in MODELS, "Unknown model")
    require(isinstance(n, int) and n > 0, "Number of intervals must be positive")
    view = frame[[TIME, ORIGIN, TARGET, model_id]].copy()
    view = view.rename(columns={TARGET: "actual_mw", model_id: "prediction_mw"})
    view["signed_error_mw"] = view["prediction_mw"] - view["actual_mw"]
    view["absolute_error_mw"] = view["signed_error_mw"].abs()
    return view.sort_values(["absolute_error_mw", TIME], ascending=[False, True]).head(n).reset_index(drop=True)
