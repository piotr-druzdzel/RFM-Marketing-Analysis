from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rfm import (
    SEGMENTS,
    cohort_activity,
    concentration_curve,
    customer_summary,
    kmeans_scan,
    quintile_score,
    segment,
    top_share,
    value_score,
)


def test_customer_summary_counts_orders_and_nets_out_cancellations() -> None:
    lines = pd.DataFrame(
        {
            "CustomerID": [1, 1, 1, 1, 2, 3, 4, 4, 4],
            "InvoiceNo": ["10", "10", "11", "C12", "13", "C14", "15", "15", "C16"],
            "InvoiceDate": pd.to_datetime(
                [
                    "2011-01-01 09:00",
                    "2011-01-01 09:00",
                    "2011-03-01 17:30",
                    "2011-03-02 08:00",
                    "2011-03-09 23:00",
                    "2011-03-09 10:00",
                    "2011-02-01 10:00",
                    "2011-02-01 10:00",
                    "2011-02-01 11:00",
                ]
            ),
            "Revenue": [10.0, 5.0, 20.0, -8.0, 4.0, -3.0, 0.1, 0.2, -0.3],
            "Cancelled": [False, False, False, True, False, True, False, False, True],
        }
    )

    summary = customer_summary(lines, pd.Timestamp("2011-03-10 12:00"))

    assert list(summary.index) == [1, 2, 4]  # customer 3 only cancelled, and has no order
    assert summary.loc[1, "frequency"] == 2  # two lines of order 10 make one order
    assert summary.loc[1, "monetary"] == pytest.approx(27.0)
    assert summary.loc[1, "recency"] == 9  # the cancellation does not count as activity
    assert summary.loc[2, "recency"] == 1  # late in the evening before the snapshot day
    assert summary.loc[4, "monetary"] == 0  # 0.1 + 0.2 - 0.3 is not 5.6e-17 pounds


def test_quintile_score_splits_distinct_values_into_equal_fifths() -> None:
    values = pd.Series(range(10))

    assert quintile_score(values).tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert quintile_score(values, higher_is_better=False).tolist() == [5, 5, 4, 4, 3, 3, 2, 2, 1, 1]


def test_quintile_score_gives_equal_values_the_same_score() -> None:
    orders = pd.Series([1, 1, 1, 1, 2, 2, 3, 5, 8, 13])

    scores = quintile_score(orders)

    assert scores.tolist() == [1, 1, 1, 1, 3, 3, 4, 4, 5, 5]
    assert scores.between(1, 5).all()


def test_quintile_score_refuses_missing_values() -> None:
    with pytest.raises(ValueError, match="missing"):
        quintile_score(pd.Series([1.0, np.nan]))


def test_value_score_is_the_mean_rounded_up() -> None:
    frequency = pd.Series([1, 1, 2, 5, 4])
    monetary = pd.Series([1, 2, 2, 4, 5])

    assert value_score(frequency, monetary).tolist() == [1, 2, 2, 5, 5]


@pytest.mark.parametrize(
    ("recency", "value", "expected"),
    [
        (5, 5, "Champions"),
        (4, 4, "Champions"),
        (3, 5, "Loyal"),
        (5, 3, "Loyal"),
        (5, 1, "New or promising"),
        (4, 2, "New or promising"),
        (3, 2, "Cooling"),
        (2, 5, "At risk"),
        (1, 3, "At risk"),
        (2, 2, "Lost"),
        (1, 1, "Lost"),
    ],
)
def test_segment_rules(recency: int, value: int, expected: str) -> None:
    assert segment(pd.Series([recency]), pd.Series([value])).iloc[0] == expected


def test_every_cell_of_the_grid_gets_exactly_one_known_segment() -> None:
    grid = pd.MultiIndex.from_product([range(1, 6), range(1, 6)], names=["r", "v"]).to_frame()

    names = segment(grid["r"], grid["v"])

    assert names.notna().all()
    assert set(names) == set(SEGMENTS)
    assert list(names.cat.categories) == list(SEGMENTS)


def test_top_share_and_the_concentration_curve_agree() -> None:
    revenue = pd.Series([50.0, 20.0, 10.0, 10.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0])

    curve = concentration_curve(revenue)

    assert top_share(revenue, 0.2) == pytest.approx(0.7)
    assert top_share(revenue, 0.15) == pytest.approx(0.7)  # 1.5 customers round up to 2
    assert curve.iloc[0].tolist() == [0.0, 0.0]
    assert curve.iloc[-1].tolist() == pytest.approx([1.0, 1.0])
    assert curve.loc[2, "revenue_share"] == pytest.approx(0.7)
    assert curve["revenue_share"].is_monotonic_increasing


def test_top_share_refuses_an_impossible_fraction() -> None:
    with pytest.raises(ValueError):
        top_share(pd.Series([1.0]), 0)


def test_cohort_activity_counts_customers_by_months_since_their_first_order() -> None:
    customer = pd.Series([1, 1, 1, 2, 2, 3, 3])
    dates = pd.to_datetime(
        [
            "2011-01-05",
            "2011-01-20",  # same month again: counted once
            "2011-03-02",
            "2011-02-10",
            "2011-03-15",
            "2011-03-01",
            "2011-04-02",  # after the last month: ignored
        ]
    )

    activity = cohort_activity(customer, pd.Series(dates), last_month=pd.Period("2011-03", "M"))

    expected = pd.DataFrame(
        {0: [1, 1, 1], 1: [np.nan, 1, np.nan], 2: [1, np.nan, np.nan]},
        index=pd.PeriodIndex(["2011-01", "2011-02", "2011-03"], freq="M", name="cohort"),
    )
    expected.columns.name = "age"
    pd.testing.assert_frame_equal(activity, expected, check_dtype=False)


def test_kmeans_scan_finds_well_separated_groups_and_is_stable() -> None:
    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    X = np.vstack([centre + rng.normal(size=(40, 2)) for centre in centres])

    scan = kmeans_scan(X, ks=range(2, 6), seeds=range(3))

    assert scan["silhouette"].idxmax() == 3
    assert scan["silhouette"].max() > 0.7
    assert scan.loc[3, "stability"] == pytest.approx(1.0)
