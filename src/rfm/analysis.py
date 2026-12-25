"""RFM scores, segments, revenue concentration, cohort retention and a k-means scan.

Each function takes plain pandas or NumPy data and is tested on small hand-made examples, so
the notebook only has to put them together and draw the charts.
"""

from __future__ import annotations

from collections.abc import Iterable
from math import ceil

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

# Display order: from the customers a shop most wants to keep to those it has already lost.
SEGMENTS = ("Champions", "Loyal", "New or promising", "Cooling", "At risk", "Lost")


def customer_summary(lines: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """One row per customer with the three RFM measures.

    ``lines`` are clean invoice lines with the columns ``CustomerID``, ``InvoiceNo``,
    ``InvoiceDate``, ``Revenue`` and ``Cancelled``.

    - recency: days from the last order to ``snapshot`` (calendar days, so an order on the
      day before the snapshot is 1 day old);
    - frequency: number of distinct orders, cancellations not counted;
    - monetary: net revenue, i.e. orders minus cancellations, rounded to the penny.

    Customers who only appear in cancellations have no order and are left out.
    """
    orders = lines[~lines["Cancelled"]]
    by_customer = orders.groupby("CustomerID")
    summary = pd.DataFrame(
        {
            "first_order": by_customer["InvoiceDate"].min(),
            "last_order": by_customer["InvoiceDate"].max(),
            "frequency": by_customer["InvoiceNo"].nunique(),
        }
    )
    summary["recency"] = (snapshot.normalize() - summary["last_order"].dt.normalize()).dt.days
    # Rounded to the penny: otherwise an order cancelled in full can leave 0.0000000000001.
    net = lines.groupby("CustomerID")["Revenue"].sum().round(2)
    summary["monetary"] = net.reindex(summary.index)
    return summary[["recency", "frequency", "monetary", "first_order", "last_order"]]


def quintile_score(values: pd.Series, *, higher_is_better: bool = True) -> pd.Series:
    """Score from 1 (worst fifth of the customers) to 5 (best fifth).

    A customer's score is one plus the number of whole fifths of the customers who do strictly
    worse. Equal values always get the same score, which matters for the order count: a third
    of the customers have a single order, and they cannot be split fairly into two scores.
    """
    if values.isna().any():
        raise ValueError("values must not contain missing entries")
    oriented = values if higher_is_better else -values
    strictly_worse = oriented.rank(method="min") - 1
    return (1 + (5 * strictly_worse // len(values))).astype(int)


def value_score(frequency_score: pd.Series, monetary_score: pd.Series) -> pd.Series:
    """Average of the frequency and the monetary score, rounded up to a whole score."""
    return (frequency_score + monetary_score + 1) // 2


def segment(recency_score: pd.Series, value_score: pd.Series) -> pd.Series:
    """Name each customer's segment from the recency score and the value score (both 1-5).

    | Segment          | Recency | Value | In words                                         |
    |------------------|---------|-------|--------------------------------------------------|
    | Champions        | 4-5     | 4-5   | ordered recently, often and for a lot            |
    | Loyal            | 3-5     | 3-5   | the rest of the active, valuable customers       |
    | New or promising | 4-5     | 1-2   | ordered recently, but little so far              |
    | Cooling          | 3       | 1-2   | small customers whose last order is a while ago  |
    | At risk          | 1-2     | 3-5   | valuable customers who have stopped ordering     |
    | Lost             | 1-2     | 1-2   | small customers who have stopped ordering        |
    """
    r = recency_score.to_numpy()
    v = value_score.to_numpy()
    names = np.select(
        [(r >= 4) & (v >= 4), (r >= 3) & (v >= 3), r >= 4, r == 3, v >= 3],
        list(SEGMENTS[:5]),
        default=SEGMENTS[5],
    )
    return pd.Series(
        pd.Categorical(names, categories=SEGMENTS, ordered=True),
        index=recency_score.index,
        name="segment",
    )


def top_share(values: pd.Series, fraction: float) -> float:
    """Share of the total held by the largest ``fraction`` of the values (rounded up)."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    ordered = values.sort_values(ascending=False)
    count = ceil(round(fraction * len(ordered), 9))  # 0.2 * 4325 must give 865, not 866
    return float(ordered.iloc[:count].sum() / ordered.sum())


def concentration_curve(values: pd.Series) -> pd.DataFrame:
    """Cumulative share of the total against the share of customers, largest first.

    Starts at (0, 0) and ends at (1, 1). A straight diagonal would mean every customer brings
    the same; the higher the curve bends, the more a few customers matter.
    """
    ordered = values.sort_values(ascending=False).to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "customer_share": np.arange(len(ordered) + 1) / len(ordered),
            "revenue_share": np.concatenate([[0.0], np.cumsum(ordered) / ordered.sum()]),
        }
    )


def cohort_activity(
    customer: pd.Series, order_date: pd.Series, *, last_month: pd.Period
) -> pd.DataFrame:
    """Customers active in each month, by the month of their first order (the cohort).

    Rows are cohorts, columns the number of months since the first order (0 = the month of the
    first order, where every customer of the cohort is active). Months after ``last_month``
    are ignored, so an incomplete last month does not look like a drop in activity.
    """
    month = order_date.dt.to_period("M")
    frame = pd.DataFrame({"customer": customer.to_numpy(), "month": month.to_numpy()})
    frame["cohort"] = frame.groupby("customer")["month"].transform("min")
    frame = frame[frame["month"] <= last_month]
    frame["age"] = [
        (m.year - c.year) * 12 + m.month - c.month
        for m, c in zip(frame["month"], frame["cohort"], strict=True)
    ]
    return frame.drop_duplicates(["customer", "month"]).pivot_table(
        index="cohort", columns="age", values="customer", aggfunc="count"
    )


def kmeans_scan(X: np.ndarray, ks: Iterable[int], seeds: Iterable[int]) -> pd.DataFrame:
    """Fit k-means for every k and seed; report the silhouette and the agreement between seeds.

    The silhouette runs from -1 to 1: near 0 means the clusters touch and the data have no
    clear groups, above 0.5 means well-separated groups. ``stability`` is the lowest adjusted
    Rand index between the first seed's clustering and every other seed's (1 = identical).
    """
    seeds = list(seeds)
    rows = []
    for k in ks:
        labels = [KMeans(k, n_init=10, random_state=seed).fit_predict(X) for seed in seeds]
        silhouettes = [silhouette_score(X, labelling) for labelling in labels]
        agreement = [adjusted_rand_score(labels[0], other) for other in labels[1:]]
        rows.append(
            {
                "k": k,
                "silhouette": float(np.mean(silhouettes)),
                "silhouette_spread": float(np.std(silhouettes)),
                "stability": float(min(agreement, default=1.0)),
            }
        )
    return pd.DataFrame(rows).set_index("k")
