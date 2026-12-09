# RavenStack: SaaS Churn & Revenue Retention Analysis

![Python](https://img.shields.io/badge/Python-pandas%20%7C%20scipy%20%7C%20scikit--learn-3776AB?logo=python&logoColor=white)
![SQL Server](https://img.shields.io/badge/SQL%20Server-Schema%20%26%20Data%20Checks-CC2927?logo=microsoftsqlserver&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-3--page%20dashboard-F2C811?logo=powerbi&logoColor=black)

> The same dataset gives a churn rate of 22%, 62%, 70% or 0%, depending on the definition.
> This project establishes which number reflects revenue, corrects the MRR figure, and tests the common retention theories without overstating the results.

![Dashboard overview](page1.png)

## 1. Executive Summary and Business Problem

**Problem.** Reporting on churn was ambiguous, and the MRR figure was inflated. Without one definition and one revenue base, no retention decision (where to intervene, what to fund) can be sized.

**Decision framing.** Which metric becomes the retention KPI, which segment to investigate first, and which popular levers (upgrades, beta features, support speed) deserve budget.

| Finding | Number |
|---|---|
| Point-in-time MRR (2024-12-31) | **10,159,608**. Summing all subscription history gives 11,338,747, an overstatement of 1,179,139 (11.6%) |
| MRR lost in trailing 12 months | **93,558** (7.4% of a 1,262,113 base). GRR **92.6%** |
| Where the loss sits | Enterprise: 27.0% of starting MRR, 47.8% of lost MRR. GRR 86.9% vs Pro 92.5% and Basic 97.3% |
| Trend | Churn events per 100 accounts: 10.9 (2023Q1) to 36.0 (2024Q4). Calendar-time effect, not account age |
| Upgrades reduce churn? | No evidence. 6.4 pt gap, 95% CI −4.2 to +16.9, p = 0.24 |
| Usage/support predict churn? | No. AUC 0.520 (95% CI 0.395 to 0.647), permutation p = 0.381 |

## 2. Data: Source, Size, Challenges

Five tables, snapshot date 2024-12-31.

| Table | Rows | One row is |
|---|---|---|
| accounts | 500 | an account |
| subscriptions | 5,000 | a subscription (several per account) |
| churn_events | 600 | a churn event |
| support_tickets | 2,000 | a ticket |
| feature_usage | 25,000 (24,979 after cleaning) | a usage record |

Challenges found:

- **Four non-reconciling churn definitions.**

| Definition | Accounts counted as churned |
|---|---|
| `accounts.churn_flag` is true | 22.0% (110) |
| Any subscription has ended | 62.4% |
| Any churn event | 70.4% (352 accounts, 600 events) |
| No active subscription on 2024-12-31 | 0.0% |

  All 500 accounts still hold an active subscription, so the flag does not mean "stopped paying". Revenue retention (GRR from subscription end dates) is therefore the KPI used.
- **Inflated MRR.** Summing history counts subscriptions that already ended.
- **Join explosion.** One account has many subscriptions and usage rows.
- **21 duplicate `usage_id` values** in feature_usage.

## 3. Cleaning, Modelling and Method Choices

| Step | What was done | Why this choice |
|---|---|---|
| Data Ingestion & Schema | Loaded raw tables into a dedicated SQL Server database via Python and enforced relational table links | Centralizes raw data and validates primary/foreign key integrity |
| MRR | Snapshot of subscriptions live on 2024-12-31 | History double counts ended subscriptions |
| Joins | Aggregate each table to account level first, then join with a one-to-one check | Prevents row multiplication |
| Duplicates | Dropped repeated `usage_id` (25,000 to 24,979) | Usage counts were inflated |
| Revenue retention | GRR over 2023-12-31 to 2024-12-31 from subscription end dates | Measures money, unlike the flag |
| Confidence intervals | Bootstrap that re-sums the denominator on each resample | A fixed denominator produced CIs up to 114% |
| Upgrade vs churn | Landmark analysis at day 60 | A naive comparison suffers from immortal-time bias |
| Trend | Period-versus-cohort test | Separates calendar time from account age |
| Early-warning model | Features from days 0 to 30, target days 31 to 180, cross-validation, permutation test | No leakage, and a null reference for AUC |
| Beta lift | Stratified ATT and IPW on plan, seats, tenure | Beta users differ from non-users |
| Dashboard | Exported processed datasets directly from Python to Power BI (3 pages), headline numbers checked against Python | One set of numbers across tools without redundant SQL re-imports |

## 4. Key Results

**Revenue retention by plan (trailing 12 months)**

| Plan tier | MRR at start | MRR lost | GRR | 95% CI |
|---|---|---|---|---|
| Basic | 425,042 | 11,495 | 97.3% | 93.8 to 99.8 |
| Pro | 496,490 | 37,370 | 92.5% | 87.3 to 96.3 |
| Enterprise | 340,581 | 44,693 | 86.9% | 79.1 to 93.6 |
| Total | 1,262,113 | 93,558 | 92.6% | |

**Churn over time.** Events per 100 accounts by quarter, 2023Q1 to 2024Q4: 10.9, 10.1, 10.5, 15.9, 17.7, 22.1, 25.5, 36.0. Mean 30-day cohort retention: 92.5% (2023 cohorts) vs 77.7% (2024 cohorts).

**Hypotheses that did not hold**

- Upgrades: no significant effect (p = 0.24).
- Early-warning model: AUC 0.52, no signal.
- Beta adoption: raw lift +8.94 pt becomes +1.94 pt after adjustment (CI −3.63 to +5.62).
- Support speed: churn 67.52% (fast) vs 70.39% (slow), and the gap changes sign across seat tiers (+2.99, +1.73, +13.17, −5.91 pt).

**Channels.** Trial-to-paid conversion 87.6% (n = 89). Organic 95.5%, partner 94.1%, ads 92.3%, other 78.9%, event 77.8%. Confidence intervals overlap.

**Win-back.** 55 of 352 accounts with a churn event reactivated (15.62%), median 45 days to return. Post-reactivation 12-month LTV: mean 8,446.64, median 5,921.62 (n = 49).

## 5. Actionable Recommendations

| # | Action | Evidence | Expected impact |
|---|---|---|---|
| 1 | Make GRR from subscription end dates the retention KPI, and label every logo-churn figure with its definition | Definitions range 0.0% to 70.4% | Removes ambiguity. No revenue effect claimed |
| 2 | Review every Enterprise subscription that ended in the window (44,693 MRR) by seats, tenure and reason code | GRR 86.9% vs 92.5% (Pro). 27% of base, 48% of loss | Arithmetic scenario: matching Pro's GRR would have kept about 19,000 more MRR. The Enterprise and Pro CIs overlap, so the gap is not yet proven |
| 3 | Pull pricing, packaging and onboarding change dates for 2023 and 2024 and compare them to quarterly churn by reason code | Churn events per 100 accounts 10.9 to 36.0 | None until a cause is identified. The data does not identify one |
| 4 | Pilot win-back on the 297 accounts with a churn event and no return, with a cost cap per account | At an assumed 10% lift the 3:1 cost cap is 281.55 per target (mean LTV). Break-even 844.66 (mean) or 592.16 (median) | The lift is an assumption. The pilot exists to measure it |
| 5 | Hold channel budget changes until each channel has at least 100 trial accounts | n = 89 in total, overlapping CIs | Avoids moving spend on noise |
| 6 | Do not fund upgrade campaigns or beta pushes as churn levers on this evidence | p = 0.24, ATT CI includes zero, AUC 0.52 | Avoids spend the data does not support. It does not prove these levers are useless |

## 6. Assumptions and Limitations

- One snapshot date and one 12-month window.
- Small groups: EdTech 24 accounts, non-beta users 35, trial cohort 89, accounts with no tickets 33.
- All comparisons are observational. No causal claims.
- NRR in the code is a proxy, not true net revenue retention.
- Reason attribution (usage drop, support friction, price pressure) is a rule-based scoring with documented assumptions, not an observed cause. The 7,139,868 attributed is current MRR of accounts with a churn event, which is exposure, not loss. The 10/20/30% recovery scenarios on a 713,986.80 budget are hypothetical.
- Cohort retention is churn-event based. A subscription-span definition gives different values (30 days: 83.64% vs 66.46%).
- Three dashboard measures are named differently from what they compute: "Upgrade Rate" and "Downgrade Rate" are the share of churn events preceded by an upgrade or downgrade (the subscription-level rates in Python are 10.58% and 4.36%), and "Median 12M LTV" sums MRR of subscriptions started after a churn event date.
- Weak relationships throughout are consistent with a synthetic or low-signal dataset. That is an inference, not verified.

## 7. Power BI Dashboard

- **Download Interactive Dashboard (.pbix):** [Download from Releases](https://github.com/baymn8181-create/Raven-Stack/releases/latest)

### Page 1 — Executive Overview
![Page 1](raven1.png)

### Page 2 — Cohort & Plan Retention
![Page 2](raven2.png)

### Page 3 — Churn Drivers & Win-Back
![Page 3](raven3.png)

## 8. Repository Structure
Raven-Stack/
├── README.md
├── Project_Report.pdf        written report, 5 pages
├── project2_fixed.py         main analysis (8 business questions)
├── ravenstack_fixes.py       helper functions
├── sql/                      SQL scripts (schema setup & duplicate checks)
├── results/                  processed CSVs exported from Python to Power BI
├── page1.png                 dashboard screenshot (page 1)
├── page2.png                 dashboard screenshot (page 2)
└── page3.png                 dashboard screenshot (page 3)

## 9. Run

```bash
pip install pandas numpy scipy scikit-learn statsmodels
# 1. Load the 5 raw CSVs into SQL Server via Python and run schema/duplicate checks
# 2. Execute the main analysis and export clean outputs for Power BI:
python -X utf8 project2_fixed.py > output.txt 2>&1
