# Paymob Data Science Internship Assessment
**Author:** Mohamed Osama | **Date:** June 2026

---

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook paymob_assessment.ipynb
```

Place `transactions.csv` and `campaign_responses.csv` in the same folder before running.

### Copilot Section Setup
The bonus Copilot section requires a free Groq API key:
1. Get a free key at https://console.groq.com
2. Set it before running:
```bash
# Windows
set GROQ_API_KEY=your_key_here

# Mac/Linux
export GROQ_API_KEY=your_key_here
```

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
imbalanced-learn
pytz
groq
```

---

## Project Structure

```
paymob-ds-assessment/
├── paymob_assessment.ipynb     ← main notebook (all 4 tasks)
├── target_customers.csv        ← Task 2 deliverable (457 At-Risk customers)
├── images/                     ← charts referenced in this README
├── requirements.txt
└── README.md
```

---

# Task 1 — DIGEST: Merchant & Customer Insights

## Data Quality Issues Found & How I Handled Them

| Issue | Count | Decision |
|---|---|---|
| Duplicate rows | 534 | Dropped, kept first occurrence |
| Negative `amount_egp` | 213 | Converted to absolute value — 194 were successful transactions, treated as sign errors |
| Extreme outliers > 100,000 EGP | 30 | Removed — 99.97th percentile, likely data entry errors. In production would flag for manual review |
| Mixed-case `payment_method` | ~8,000 rows | Normalised via `.str.strip().str.lower()`, mapped `cod → cash_on_delivery` |
| Missing `city` | 2,688 | Filled with `'Unknown'` |
| `failure_reason` nulls | 100,117 | Expected — only populated when `status = failed` |
| Timestamps in UTC | All rows | Converted to Africa/Cairo (UTC+2) using `tz_localize + tz_convert` |

**Final clean dataset: 106,937 rows**

---

## Headline KPIs

> **Revenue (GMV) definition:** Only `status = 'success'` counts as settled revenue.
> `refunded` = money returned → excluded. `failed` = never settled → excluded.

| Metric | Value |
|---|---|
| Total Transactions | 106,937 |
| Settled GMV | 96,658,859 EGP (~96.7M) |
| Average Ticket | 1,009.57 EGP |
| Success Rate | 89.5% |
| Failure Rate | 6.6% |
| Refund Rate | 3.9% |

**Financial impact of failures:**
- 7,054 failed transactions = 8.9M EGP potential lost GMV
- Fixing even 50% of failures recovers ~4.5M EGP

### Transaction Status Distribution
![Status Distribution](images/status_pie.png)

---

## Peak Selling Times

> All time analysis converted from UTC to **Africa/Cairo (UTC+2)**.

![Peak Times Heatmap](images/peak_times.png)

> Peak activity: **8 PM Cairo time on Fridays**. Merchants should ensure maximum uptime in the 7–10 PM window.

---

## Refund Rates by Category

![Refund by Category](images/refund_by_category.png)

> Fashion (~7.8%) and Travel (~6.1%) carry the highest refund risk — significantly above Groceries/Pharmacy (~0.9%). Merchants in these categories need proactive alerts.

---

## Key Findings for Stakeholders

**1. Failures represent 4.5M EGP recoverable revenue.**
A 6.6% failure rate across 106k+ transactions = ~7,000 lost payments. Even partial recovery through payment method improvements would have material GMV impact.

**2. Peak activity is 8 PM Cairo time on Fridays.**
Merchants should ensure maximum uptime in the 7–10 PM window, especially on Fridays.

**3. Ramadan (March 2025) shows a clear GMV and volume spike.**
Key seasonality signal the Digest product should surface for merchant planning.

**4. Wallet dominates usage but carries above-average failure rate.**
Wallet = ~33% of all transactions. Improving wallet reliability is the single highest-leverage technical intervention for GMV uplift.

**5. Fashion and Travel carry the highest refund risk.**
Fashion: ~7.8%. Travel: ~6.1% — both significantly above Groceries/Pharmacy (~0.9%).

**6. Travel dominates GMV despite not having the most transactions.**
Travel generates the highest settled GMV due to high average ticket values.

**7. Champions (535 customers) generate 50.8% of all GMV.**
Retaining this tiny segment is the single most important business priority.

---

# Task 2 — REACH: Customer Segmentation

**Method:** RFM (Recency, Frequency, Monetary) — maps directly to three actionable campaign dimensions that Reach can act on independently.

## RFM Scoring — Explicit Thresholds

| Segment | R Score | F Score | M Score | Description |
|---|---|---|---|---|
| Champions | = 4 | = 4 | = 4 | Best customers — recent, frequent, high spend |
| Loyal | >= 3 | >= 3 | Any | Regular buyers with good spend |
| Promising | >= 3 | <= 2 | Any | Recent but low frequency — growth potential |
| At-Risk | <= 2 | >= 3 | >= 3 | Were valuable, now going quiet — WIN BACK |
| Hibernating | = 1 | >= 2 | Any | Low recency, used to buy occasionally |
| Lost | Any | Low | Low | Lowest scores across all dimensions |

Scores range 1–4 per dimension (4 = best), quartile-based using `pd.qcut`.

## Segment Sizes & Behaviour

| Segment | Customers | Avg Recency (days) | Avg Frequency | Avg Spend (EGP) |
|---|---|---|---|---|
| Champions | 535 | 3 | 62 | 91,696 |
| Loyal | 1,116 | 9 | 31 | 29,281 |
| At-Risk | 457 | 36 | 24 | 20,277 |
| Promising | 609 | 9 | 8 | — |
| Hibernating | 359 | High | Low | — |
| Lost | 1,409 | High | Low | Low |

### Do Segments Actually Behave Differently?

![RFM Heatmap](images/rfm_heatmap.png)

> Champions score green (best) across all 3 dimensions. Lost is entirely red. At-Risk shows medium recency but high frequency/monetary — confirming they're worth winning back.

### Revenue Share by Segment

![Revenue Pie](images/revenue_pie.png)

> Champions represent only **11% of customers** yet generate **50.8% of total GMV**. Retaining this segment is the single most important business priority.

---

## Recommended Campaign Target: At-Risk

**Rationale backed by data:**
- 457 customers with avg 24 transactions and avg 20,277 EGP lifetime spend
- Gone quiet — avg 36 days since last purchase
- Already know the platform — zero acquisition cost needed
- Win-back campaigns on lapsed high-value customers yield the highest ROI
- Matches exactly the `Q2 High-Value Win-Back` campaign profile

**Target list exported to:** `target_customers.csv` — 457 customers sorted by total spend descending.

---

# Task 3 — REACH ROI: Predicting Campaign Response

## Anti-Leakage Approach
Campaign date: **2025-04-15**. All features computed **strictly before this date** (86,092 pre-campaign transactions). Post-campaign data never used anywhere.

## Features Engineered

| Feature | Description |
|---|---|
| `total_transactions` | Total transaction count before campaign |
| `engagement_score` | `success_count × avg_transaction` — combines frequency and spend value |
| `failed_count` | Number of failed transactions |
| `total_spend` | Lifetime settled spend before campaign |
| `max_transaction` | Single largest transaction |
| `success_rate` | Ratio of successful transactions |
| `recency_days` | Days since last purchase before campaign |
| `tenure_days` | Days between first and last transaction |
| `unique_categories` | Distinct merchant categories visited |
| `method_encoded` | Preferred payment method (label encoded) |
| `category_encoded` | Preferred merchant category (label encoded) |

## Handling Class Imbalance

Response rate: 23.5% (423 out of 1,800). SMOTE applied on **training set only** — never on test set.

```
Before SMOTE: {0: 1102, 1: 338}
After SMOTE:  {0: 1102, 1: 1102}
```

## Model Results

| Model | ROC-AUC (CV) | Precision (Responded) | Recall (Responded) | F1 (Responded) |
|---|---|---|---|---|
| **Random Forest + SMOTE** | **0.7488 ± 0.0221** | **0.52** | **0.53** | **0.53** |
| XGBoost + SMOTE | — | 0.45 | 0.56 | 0.50 |

**Final model: Random Forest** — outperformed XGBoost. Handles smaller datasets better due to lower variance from parallel independent tree building.

Accuracy deliberately excluded — with 76.5% non-responders, a naive classifier scores 76.5% while being completely useless.

### ROC Curve — Model Comparison
![ROC Curve](images/roc_curve.png)

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

## Campaign ROI Simulation

By ranking customers by predicted response probability, Reach can target fewer customers and capture most responses:

| Target % | Contacted | Responses Captured | Capture Rate | Cost Saving |
|---|---|---|---|---|
| 30% | 108 | 51 | 60.0% | 70% saved |
| 40% | 144 | 59 | 69.4% | 60% saved |
| 50% | 180 | ~65 | ~76% | 50% saved |
| 100% | 360 | 85 | 100% | 0% saved |

→ **Targeting top 40% captures ~70% of responses at 60% lower cost.**

## Honest Limitations
- Small labelled dataset (1,800 customers) limits model power
- Only one campaign available — may not generalise to other campaign types
- No demographic or channel engagement features available
- ROC-AUC 0.7488 is meaningful uplift over random (0.50) but needs more data for production

---

# Bonus — COPILOT: Explaining Merchant Failure Behaviour

## Abnormal Merchants Detected

Using IQR-based outlier detection on merchants with ≥50 transactions (threshold: 11.0%):

| Merchant | Total Transactions | Failure Rate | vs Platform Avg (6.6%) |
|---|---|---|---|
| M050 | 1,576 | 12.0% | 1.8× above average |
| M051 | 1,785 | 11.3% | 1.7× above average |

**M050 top failure reasons:**
`insufficient_funds` (54), `do_not_honor` (34), `3ds_authentication_failed` (23), `integration_error` (20)

## Copilot Design

**Stack:** Groq LLaMA 3.1 8B (free tier)
**Input:** Merchant failure rate, top failure reasons, platform benchmark
**Output:** Plain-English explanation + one recommended action + ticket escalation guidance
**Prompt design:** Structured context injection, 150-word limit, jargon-free

**Sample output for M050:**
> *"Your 12.0% failure rate is nearly double the platform average of 6.6%. Most failures are card-level issues — insufficient funds, do-not-honor, and 3DS authentication failures. Action: notify your top customers that their payment was declined and ask them to retry with a different card or payment method. If integration_error failures grow beyond 10% of your total, open a support ticket immediately."*

---

# If I Had More Time

- **Spending trend features:** 30-day spend velocity before campaign as a predictor
- **Threshold optimisation:** Full precision-recall curve to find optimal cutoff for ROI
- **Geospatial analysis:** GMV and failure rates mapped by governorate
- **Cohort retention curves:** Monthly cohorts to measure churn and LTV
- **Probability calibration:** Platt scaling for better probability quality in ROI targeting
- **Copilot eval framework:** Rubric to score LLM explanations on accuracy, clarity, and actionability

---

*Paymob Data Science Internship Assessment — Mohamed Osama, June 2026*
