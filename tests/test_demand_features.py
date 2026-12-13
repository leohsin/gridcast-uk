import pandas as pd
import pytest

from gridcast_uk.features.demand_features import (
    add_holiday_features,
)


@pytest.mark.parametrize(
    "date, expected_ew, expected_scotland",
    [
        # Ordinary weekday.
        ("2025-01-07", 0, 0),

        # Bank holiday shared across Great Britain.
        ("2025-01-01", 1, 1),

        # England and Wales only.
        ("2025-04-21", 1, 0),

        # Scotland only.
        ("2025-01-02", 0, 1),

        # Original weekend dates and substitute holidays.
        ("2024-11-30", 0, 0),
        ("2024-12-02", 0, 1),
        ("2025-11-30", 0, 0),
        ("2025-12-01", 0, 1),

        # Christmas and Boxing Day substitute holidays.
        ("2021-12-25", 0, 0),
        ("2021-12-26", 0, 0),
        ("2021-12-27", 1, 1),
        ("2021-12-28", 1, 1),

        # Exceptional bank holidays.
        ("2022-09-19", 1, 1),
        ("2023-05-08", 1, 1),
        ("2026-06-15", 0, 1),
    ],
)
def test_regional_holiday_flags(
    date,
    expected_ew,
    expected_scotland,
):
    """Verify regional and substitute holiday definitions."""
    df = pd.DataFrame({
        "settlement_start": [
            pd.Timestamp(date, tz="Europe/London")
        ]
    })

    result = add_holiday_features(df)

    assert (
        result["is_england_wales_holiday"].iloc[0]
        == expected_ew
    )

    assert (
        result["is_scotland_holiday"].iloc[0]
        == expected_scotland
    )

    # The combined indicator must represent the union
    # of the two regional holiday calendars.
    assert (
        result["is_gb_holiday"].iloc[0]
        == int(expected_ew or expected_scotland)
    )


def test_annual_holiday_counts():
    """Check annual counts against the audited calendars."""
    df = pd.DataFrame({
        "settlement_start": pd.date_range(
            "2021-01-01",
            "2026-12-31",
            freq="D",
            tz="Europe/London",
        )
    })

    result = add_holiday_features(df)

    columns = [
        "is_england_wales_holiday",
        "is_scotland_holiday",
        "is_gb_holiday",
    ]

    summary = result.groupby(
        result["settlement_start"].dt.year
    )[columns].sum()

    expected = [
        [8, 9, 11],
        [10, 11, 13],
        [9, 10, 12],
        [8, 9, 11],
        [8, 9, 11],
        [8, 10, 12],
    ]

    assert summary.values.tolist() == expected

    # Within the validated research period, official
    # bank holidays occur on weekdays.
    weekend = (
        result["settlement_start"].dt.dayofweek >= 5
    )

    assert result.loc[
        weekend, "is_gb_holiday"
    ].sum() == 0


def test_holiday_uses_local_calendar_date():
    """Ensure UTC timestamps use the correct GB date."""
    df = pd.DataFrame({
        "settlement_start": pd.to_datetime(
            [
                "2025-05-04 22:30:00",
                "2025-05-04 23:30:00",
            ],
            utc=True,
        )
    })

    # During British Summer Time, 23:30 UTC on 4 May
    # corresponds to 00:30 local time on 5 May,
    # the Early May bank holiday.
    result = add_holiday_features(df)

    assert result[
        "is_england_wales_holiday"
    ].tolist() == [0, 1]

    assert result[
        "is_scotland_holiday"
    ].tolist() == [0, 1]


def test_holiday_features_preserve_input():
    """Ensure feature engineering does not mutate its input."""
    df = pd.DataFrame({
        "settlement_start": pd.date_range(
            "2025-01-01",
            periods=48,
            freq="30min",
            tz="Europe/London",
        ),
        "national_demand_mw": 25000,
    })

    original = df.copy(deep=True)

    result = add_holiday_features(df)

    # Feature engineering must preserve existing rows,
    # timestamps, demand values and the original object.
    pd.testing.assert_frame_equal(df, original)

    pd.testing.assert_frame_equal(
        result[original.columns],
        original,
    )