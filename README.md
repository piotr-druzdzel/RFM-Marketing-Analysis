# RFM customer segmentation of an online retailer

[![CI](https://github.com/piotr-druzdzel/RFM-Marketing-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/RFM-Marketing-Analysis/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

**Which customers of a UK online gift shop bring the money, which are drifting away, and do new ones come back?** A recency, frequency and monetary (RFM) analysis of one year of real transactions, 541,909 invoice lines from December 2010 to December 2011, in [one notebook](rfm_analysis.ipynb).

![Paired bar chart of six customer segments: Champions are 25% of the customers and bring 69% of the net revenue; Lost customers are 25% and bring 4%.](images/segments.png)

## In short

- **Revenue is concentrated.** The top 20% of the customers bring 74% of the net revenue, and the top 1%, 44 customers, bring 30%.
- **A quarter of the customers are Champions,** who ordered recently, often and for a lot. They bring 69% of the net revenue.
- **652 valuable customers are drifting away.** The At risk segment brought £915,156, more than the New or promising, Cooling and Lost segments together, but its typical customer last ordered 127 days before the end of the data.
- **New customers rarely come back quickly.** On average 20% of a month's new customers order again in the following month, and 35% of all customers ordered only once in the year.
- **k-means finds no better groups.** The customers form a continuum, not clusters (silhouette at most 0.43), and six k-means clusters draw much the same map as the six RFM segments.

## Findings

### 1. A fifth of the customers bring three quarters of the revenue

![Concentration curve: the top 1% of the customers bring 30% of the net revenue, the top 20% bring 74%, the top 50% bring 92%.](images/concentration.png)

Of the 4,320 customers, the 44 largest bring 30% of the net revenue, and the top 20% bring 74%, close to the "80/20" rule of thumb. The bottom half of the customers brings 8%. The shop sells largely to wholesalers, so this is expected, and it has a practical consequence: an average customer of the top 1% brings as much as 184 average customers of the bottom half. Losing one of them costs as much as losing well over a hundred small ones.

### 2. Six segments from two questions

Two questions decide what a marketing team does with a customer: *is this customer still active?* and *is this customer worth a lot?* Each customer gets a **recency score** from 1 to 5 (the fifth of the customers whose last order is the oldest gets 1, the most recent fifth gets 5) and a **value score** from 1 to 5, the average of the frequency and the monetary score. The 5 × 5 grid of the two scores is cut into six segments:

![Grid of recency score against value score, with the number of customers in each cell; most customers sit near the diagonal from old and small to recent and valuable.](images/segment-map.png)

| Segment | Customers | Share of net revenue | Last order (median) | Orders (median) | Net revenue (median) | Suggested action |
|:---|---:|---:|---:|---:|---:|:---|
| Champions | 1,090 (25%) | 69% | 11 days ago | 7 | £2,287 | Keep them close: an account contact, early access to new ranges. They do not need discounts. |
| Loyal | 778 (18%) | 14% | 39 days ago | 3 | £914 | Grow them into Champions with recommendations based on what they buy. |
| New or promising | 356 (8%) | 1% | 18 days ago | 1 | £267 | Earn the second order: a follow-up after the first delivery. |
| Cooling | 350 (8%) | 1% | 52 days ago | 1 | £282 | A reminder before they drift into Lost. |
| At risk | 652 (15%) | 11% | 127 days ago | 3 | £962 | Personal win-back contact, and find out why they stopped. |
| Lost | 1,094 (25%) | 4% | 219 days ago | 1 | £244 | Cheap reactivation only, or leave them out of paid campaigns. |

The customers to call first are the **At risk** segment: they ordered several times and for real money, then stopped. Together they brought £915,156, 11% of the net revenue. Winning back a part of them is worth more than everything the New or promising, Cooling and Lost customers bring.

Most customers sit near the grid's diagonal: the recent customers are mostly also the valuable ones. Only 8 customers combine the oldest recency score with the highest value score, and only 33 the most recent with the lowest.

### 3. One new customer in five orders again the next month

![Cohort heatmap: for customers who first ordered in each month of 2011, between 15% and 24% order again in the following month; the December 2010 row, which includes established customers, stays higher, between 32% and 50%.](images/cohorts.png)

Customers are grouped by the month of their first order, and each cell is the share of the group that ordered again in a later month.

- **Most first orders are not followed by a second one soon.** In the month after their first order, between 15% and 24% of each month's new customers ordered again, 20% on average.
- **Activity does not fade with time.** The rows do not get lighter from left to right: in any later month, between 15% and 37% of a group of new customers orders.
- **The run-up to Christmas lifts everybody.** For all 9 groups from January to September 2011, November 2011 is the busiest of their later months, whatever the group's age. The darker cells at the end of each row are the season, not a property of the customers.
- **The first row is not new customers.** The data begin in December 2010, so that row holds everyone who was already a customer. Its 37% return in the following month shows what an established customer base looks like.

### 4. k-means finds no natural groups, and no better ones

![Left: silhouette of k-means from 2 to 8 clusters, highest at 0.43 for two clusters and below 0.5 everywhere. Right: where each RFM segment's customers land among six k-means clusters.](images/kmeans.png)

A clustering algorithm could, in principle, find groups the rules miss. k-means was run on the three measures, log-transformed and standardised, for 2 to 8 clusters and 5 seeds each.

- **The customers do not form natural groups.** The silhouette is highest at two clusters (0.43: active and frequent against lapsed and occasional), falls as clusters are added, and never reaches 0.5, the usual mark of well-separated groups. Any segmentation of these customers cuts a continuum.
- **Six clusters draw much the same map as six segments.** The agreement is 0.49 on the adjusted Rand index (0 = chance, 1 = identical). One cluster holds 89% of the Lost customers, another 87% of the At risk ones.
- **Where k-means differs, it is not more useful.** It merges New or promising with Cooling (93% and 98% of them land in the same cluster), ignoring the month or so of recency that decides when to send a reminder. And it spends three of its six clusters on the best customers, split by size: its top cluster, 273 customers with a median of 17 orders, brings 48% of the net revenue.

That top tier is the one idea k-means adds, and a simple rule gives it too: the top 5% of the customers by net revenue bring 49%. Rules are easier to explain, and they do not move when the model is refitted on new data, so the RFM segments are kept.

## Method

```mermaid
flowchart LR
    A[UCI download<br/>SHA-256 checked] --> B[Clean invoice lines]
    B --> C[Per customer:<br/>recency, frequency,<br/>net revenue]
    C --> D[Scores 1-5<br/>by quantiles]
    D --> E[Six segments on the<br/>recency x value grid]
    C --> F[Revenue concentration]
    B --> G[Cohort retention]
    C --> H[k-means on<br/>log-scaled RFM]
    E --> I[Compare]
    H --> I
```

**Cleaning.** Each step removes invoice lines that cannot say who bought what, when, and for how much:

| Step | Lines removed | Lines left |
|:---|---:|---:|
| Downloaded | | 541,909 |
| No customer ID | 135,080 | 406,829 |
| Negative quantity outside a cancellation | 0 | 406,829 |
| Postage, fees, discounts and manual adjustments | 1,916 | 404,913 |
| Unit price of zero or less | 34 | 404,879 |
| Exact duplicate lines | 5,220 | 399,659 |

The lines without a customer ID carry 14% of the sales value; they cannot be attributed to anybody. The 1,336 stock corrections with a negative quantity all belong to them, which is why the second step removes nothing. The 8,506 cancellation lines are kept as returns: they reduce the customer's net revenue (by 5.4% of the order value in total) but never count as orders. Dropping them instead would keep their original orders, including the two largest lines of the year: 80,995 and 74,215 units of a single item, cancelled 12 and 16 minutes after the order.

**The three measures**, for each customer, on 10 December 2011, the day after the last invoice:

| Measure | Definition |
|:---|:---|
| Recency | days since the last order; cancellations are not activity |
| Frequency | number of distinct orders (invoices); an invoice with 30 lines is one order |
| Monetary | net revenue in pounds: orders minus cancellations, rounded to the penny |

28 customers have only cancellations and 14 have a net revenue of zero or less; they are left out, which leaves 4,320.

**Scores.** A customer's score is one plus the number of whole fifths of the customers who do strictly worse. Recency and net revenue split into five nearly equal groups. The order count cannot, and should not: 35% of the customers ordered exactly once, and they all get a frequency score of 1 instead of being split by chance. Frequency and net revenue have a rank correlation of 0.81, so they are averaged (and rounded up) into one value score.

**k-means.** Run on `log(1 + x)` of the three measures, standardised; scikit-learn's `KMeans` with 10 initialisations, 5 seeds per number of clusters. For 2 to 7 clusters the five seeds give nearly the same clusters (adjusted Rand index between seeds of at least 0.94), so the result is not the luck of one seed; at 8 clusters it drops to 0.74.

## Limits

- **One year of data.** Wholesalers who stock up once a year for Christmas look "At risk" in December although they are on schedule. A second year would separate the two.
- **Only identified customers.** A quarter of the invoice lines have no customer ID. The segments describe the customers the shop can recognise.
- **Scores are relative.** A recency score of 5 means "among the most recent fifth of this shop's customers", not a fixed number of days, and the cut points move as data are added.
- **RFM describes the past.** It says who bought what, not who will respond to a campaign. Whether a win-back campaign pays off needs a test with a control group that receives nothing.
- **The documentation of the data is incomplete.** The UCI page states that the dataset has no missing values; 135,080 lines have no customer ID.

## Data

[Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), UCI Machine Learning Repository: every invoice line of a UK-based, registered, non-store online retailer from 1 December 2010 to 9 December 2011. The page describes the shop as one that "mainly sells unique all-occasion gifts" and notes that "many customers of the company are wholesalers".

- **Licence:** "This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license. This allows for the sharing and adaptation of the datasets for any purpose, provided that the appropriate credit is given."
- **Citation:** Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33.
- **Introductory paper:** Chen, D., Sain, S. L. and Guo, K. (2012). Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining. *Journal of Database Marketing and Customer Strategy Management*, 19(3).

The data are not stored in this repository. The notebook downloads the archive (23 MB) on its first run, checks its SHA-256 checksum, and caches it in `data/`, which git ignores.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
make setup        # install the locked dependencies
make notebook     # download the data on the first run, run the analysis, rewrite the charts
make ci           # lint (the notebook included), types and tests
```

The notebook runs in under 30 seconds on a laptop, the download on the first run included. Every chart in this README is written by the notebook. The notebook also writes the results to [`results/summary.json`](results/summary.json), and a test checks the README's figures against that file.

## Project structure

```
rfm_analysis.ipynb      the analysis
src/rfm/data.py         download with checksum, reading, cleaning with a log of removed lines
src/rfm/analysis.py     RFM measures, tie-safe quintile scores, segments, concentration,
                        cohort activity, k-means scan
tests/                  tests of the helpers, and of the README's numbers against the results
results/summary.json    the numbers quoted in this README, written by the notebook
images/                 the charts above, written by the notebook
```

## License

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The Online Retail data are not part of the repository and not covered by it: they are downloaded from the UCI Machine Learning Repository and keep their own licence (CC BY 4.0), listed under [Data](#data).
