"""The numbers in the README must be the ones the notebook wrote to results/summary.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS: dict[str, Any] = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
SEGMENTS: dict[str, dict[str, float]] = RESULTS["segments"]
CLUSTERS: dict[str, dict[str, float]] = RESULTS["kmeans"]["clusters"]


def pct(share: float) -> str:
    return f"{share:.0%}"


def count(number: float) -> str:
    return f"{number:,.0f}"


def gbp(amount: float) -> str:
    return f"£{amount:,.0f}"


def segment_row(name: str) -> str:
    row = SEGMENTS[name]
    return (
        f"| {name} | {count(row['customers'])} ({pct(row['share_of_customers'])}) "
        f"| {pct(row['share_of_revenue'])} | {count(row['median_days_since_last_order'])} days ago "
        f"| {count(row['median_orders'])} | {gbp(row['median_net_revenue'])} |"
    )


def cleaning_row(step: str, left: int) -> str:
    return f"| {step} | {count(RESULTS['cleaning'][step])} | {count(left)} |"


def expected_phrases() -> list[str]:
    top = RESULTS["top_share"]
    retention = RESULTS["retention"]
    kmeans = RESULTS["kmeans"]
    champions, at_risk = SEGMENTS["Champions"], SEGMENTS["At risk"]
    in_cluster = kmeans["segment_in_cluster"]
    stability = kmeans["stability"]
    largest = RESULTS["largest_cancellations"]
    left = RESULTS["raw_lines"]
    rows = []
    for step in RESULTS["cleaning"]:
        left -= RESULTS["cleaning"][step]
        rows.append(cleaning_row(step, left))
    return [
        # In short and the pitch
        f"{count(RESULTS['raw_lines'])} invoice lines",
        f"The top 20% of the customers bring {pct(top['top 20%'])} of the net revenue, "
        f"and the top 1%, {RESULTS['top_count']['top 1%']} customers, bring {pct(top['top 1%'])}.",
        f"They bring {pct(champions['share_of_revenue'])} of the net revenue.",
        f"**{count(at_risk['customers'])} valuable customers are drifting away.** "
        f"The At risk segment brought {gbp(at_risk['revenue'])}",
        f"last ordered {count(at_risk['median_days_since_last_order'])} days before the end",
        f"On average {pct(retention['new_cohorts_second_month_mean'])} of a month's new customers",
        f"{pct(RESULTS['one_time_share'])} of all customers ordered only once",
        f"(silhouette at most {max(kmeans['silhouette'].values()):.2f})",
        # Finding 1
        f"Of the {count(RESULTS['customers'])} customers, the {RESULTS['top_count']['top 1%']} "
        f"largest bring {pct(top['top 1%'])}",
        f"The bottom half of the customers brings {pct(1 - top['top 50%'])}.",
        f"brings as much as {count(RESULTS['top_1_to_bottom_half'])} average customers of the "
        "bottom half",
        # Finding 2
        *[segment_row(name) for name in SEGMENTS],
        f"Together they brought {gbp(at_risk['revenue'])}, {pct(at_risk['share_of_revenue'])} of",
        f"Only {RESULTS['grid']['R1 V5']} customers combine the oldest recency score with the "
        f"highest value score, and only {RESULTS['grid']['R5 V1']} the most recent with the "
        "lowest.",
        # Finding 3
        f"between {pct(retention['new_cohorts_second_month_min'])} and "
        f"{pct(retention['new_cohorts_second_month_max'])} of each month's new customers ordered "
        f"again, {pct(retention['new_cohorts_second_month_mean'])} on average",
        f"Its {pct(retention['first_cohort_second_month'])} return in the following month",
        f"in any later month, between {pct(retention['new_cohorts_later_month_min'])} and "
        f"{pct(retention['new_cohorts_later_month_max'])} of a group of new customers orders",
        f"For all {retention['cohorts_with_two_later_months']} groups from January to September "
        "2011, November 2011 is the busiest of their later months",
        # Finding 4
        f"The silhouette is highest at two clusters ({kmeans['silhouette']['2']:.2f}:",
        f"The agreement is {kmeans['agreement_with_segments']:.2f} on the adjusted Rand index",
        f"One cluster holds {pct(in_cluster['Lost']['C6'])} of the Lost customers, "
        f"another {pct(in_cluster['At risk']['C4'])} of the At risk ones.",
        f"({pct(in_cluster['New or promising']['C5'])} and {pct(in_cluster['Cooling']['C5'])} "
        "of them land in the same cluster)",
        f"its top cluster, {CLUSTERS['C1']['customers']} customers with a median of "
        f"{count(CLUSTERS['C1']['median_orders'])} orders, brings "
        f"{pct(CLUSTERS['C1']['share_of_revenue'])} of the net revenue",
        f"the top 5% of the customers by net revenue bring {pct(top['top 5%'])}",
        # Method
        *rows,
        f"carry {pct(RESULTS['no_customer_value_share'])} of the sales value",
        f"The {count(RESULTS['stock_corrections'])} stock corrections",
        f"The {count(RESULTS['cancellation_lines'])} cancellation lines are kept",
        f"(by {RESULTS['cancellation_share_of_orders']:.1%} of the order value in total)",
        "the two largest lines of the year: "
        + " and ".join(count(line["units"]) for line in largest)
        + " units of a single item, cancelled "
        + " and ".join(count(line["minutes_after_order"]) for line in largest)
        + " minutes after the order",
        f"{RESULTS['customers_only_cancelled']} customers have only cancellations and "
        f"{RESULTS['customers_not_positive']} have a net revenue of zero or less; they are left "
        f"out, which leaves {count(RESULTS['customers'])}.",
        f"{pct(RESULTS['one_time_share'])} of the customers ordered exactly once",
        f"rank correlation of {RESULTS['frequency_monetary_rank_correlation']:.2f}",
        f"at least {int(min(v for k, v in stability.items() if int(k) <= 7) * 100) / 100:.2f})",
        f"at 8 clusters it drops to {stability['8']:.2f}",
        f"{count(RESULTS['cleaning']['No customer ID'])} lines have no customer ID",
    ]


@pytest.mark.parametrize("phrase", expected_phrases())
def test_the_readme_quotes_the_results(phrase: str) -> None:
    assert phrase in README


def test_the_stock_corrections_all_lack_a_customer_id() -> None:
    assert RESULTS["stock_corrections_with_customer"] == 0
    assert RESULTS["cleaning"]["Negative quantity outside a cancellation"] == 0


def test_at_risk_brought_more_than_the_three_small_segments_together() -> None:
    small = ("New or promising", "Cooling", "Lost")
    assert SEGMENTS["At risk"]["revenue"] > sum(SEGMENTS[name]["revenue"] for name in small)


def test_november_was_the_busiest_month_of_every_new_cohort() -> None:
    retention = RESULTS["retention"]
    assert retention["cohorts_busiest_in_november"] == retention["cohorts_with_two_later_months"]


def test_the_segments_cover_every_customer_and_all_the_revenue() -> None:
    assert sum(row["customers"] for row in SEGMENTS.values()) == RESULTS["customers"]
    assert sum(row["share_of_revenue"] for row in SEGMENTS.values()) == pytest.approx(1, abs=1e-3)
    assert sum(row["revenue"] for row in SEGMENTS.values()) == pytest.approx(
        RESULTS["net_revenue"], rel=1e-9
    )
