"""Validate chronological splits and label availability."""

import pandas as pd
import pytest

from gridcast_uk.features.feature_config import (
    TARGET,
    FEATURE_GROUPS,
    WEATHER_START,
)

from gridcast_uk.evaluation.splits import (
    EVALUATION_END,
    LABEL_PUBLICATION_BUFFER,
    SETTLEMENT_DURATION,
    select_available_labels,
    build_evaluation_splits,
)


@pytest.fixture(scope="module")
def synthetic_features():
    """Construct a complete synthetic modelling dataset."""

    timestamps = pd.date_range(
        start=WEATHER_START.tz_convert("UTC"),
        end=EVALUATION_END.tz_convert("UTC"),
        freq="30min",
        inclusive="left",
    )

    predictors = sorted({
        column
        for columns in FEATURE_GROUPS.values()
        for column in columns
    })

    data = {
        "settlement_start": timestamps.tz_convert(
            "Europe/London"
        ),
        "forecast_origin": (
            timestamps - pd.Timedelta(hours=24)
        ),
        TARGET: 25000.0,
    }

    # Synthetic predictors are sufficient because
    # these tests examine partitioning, not feature
    # calculation or forecasting performance.
    data.update({
        column: 1.0
        for column in predictors
    })

    return pd.DataFrame(data)


def test_label_availability_boundary():
    """Include labels available exactly at the cutoff."""

    origin = pd.Timestamp(
        "2025-12-31 00:00",
        tz="UTC",
    )

    cutoff = (
        origin
        - LABEL_PUBLICATION_BUFFER
        - SETTLEMENT_DURATION
    )

    df = pd.DataFrame({
        "settlement_start": [
            cutoff - pd.Timedelta(minutes=30),
            cutoff,
            cutoff + pd.Timedelta(minutes=30),
        ],
        TARGET: [24000, 25000, 26000],
    })

    result = select_available_labels(
        df,
        origin,
    )

    # The first two labels are available.
    # The third label is not yet available.
    assert len(result) == 2

    assert result[TARGET].tolist() == [
        24000, 25000
    ]


def test_evaluation_split_sizes(synthetic_features):
    """Verify the fixed research partition sizes."""

    splits = build_evaluation_splits(
        synthetic_features
    )

    assert len(splits.train_fit) == 13728
    assert len(splits.validation_selection) == 16848
    assert len(splits.final_fit) == 31248
    assert len(splits.evaluation) == 15648


def test_temporal_label_integrity(synthetic_features):
    """Every fitting label must satisfy its cutoff."""

    splits = build_evaluation_splits(
        synthetic_features
    )

    configurations = [
        (
            splits.train_fit,
            splits.validation_origin,
        ),
        (
            splits.validation_selection,
            splits.evaluation_origin,
        ),
        (
            splits.final_fit,
            splits.evaluation_origin,
        ),
    ]

    for frame, origin in configurations:

        available_time = (
            frame["settlement_start"]
            + SETTLEMENT_DURATION
            + LABEL_PUBLICATION_BUFFER
        )

        assert (available_time <= origin).all()


def test_no_evaluation_overlap(synthetic_features):
    """Evaluation targets must not enter model fitting."""

    splits = build_evaluation_splits(
        synthetic_features
    )

    evaluation_times = set(
        splits.evaluation["settlement_start"]
    )

    for frame in [
        splits.train_fit,
        splits.validation_selection,
        splits.final_fit,
    ]:

        assert evaluation_times.isdisjoint(
            frame["settlement_start"]
        )


def test_reject_incomplete_timestamps(synthetic_features):
    """Reject missing observations rather than dropping rows."""

    incomplete = synthetic_features.drop(
        index=1000
    )

    with pytest.raises(
        ValueError,
        match="Invalid|invalid",
    ):
        build_evaluation_splits(incomplete)


def test_reject_incorrect_forecast_origin(
    synthetic_features,
):
    """Reject a forecast that violates the fixed horizon."""

    modified = synthetic_features.copy()

    modified.loc[1000, "forecast_origin"] += (
        pd.Timedelta(hours=1)
    )

    with pytest.raises(
        ValueError,
        match="Invalid forecast origins",
    ):
        build_evaluation_splits(modified)


def test_reject_missing_predictors(synthetic_features):
    """Require a common complete modelling sample."""

    modified = synthetic_features.copy()

    modified.loc[1000, "hour_sin"] = float("nan")

    with pytest.raises(
        ValueError,
        match="Missing values",
    ):
        build_evaluation_splits(modified)