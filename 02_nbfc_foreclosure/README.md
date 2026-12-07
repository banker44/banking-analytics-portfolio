# 02 · NBFC loan foreclosure prediction, with a leakage audit

**Question:** which home-loan customers of an NBFC are likely to foreclose (pre-close) their loan, so a retention team can act first?

**Data:** 20,012 loan agreements, 53 aggregated transaction fields, foreclosure rate 9.0%. Supplied for a postgraduate capstone and **not redistributed in this repository**. Column definitions are in [`data/data_dictionary.csv`](data/data_dictionary.csv).

**Notebook:** [`nbfc_foreclosure.ipynb`](nbfc_foreclosure.ipynb) (outputs are saved, so it reads without the data)

## Why this project is here
I first built this model in R in 2020 and it scored very highly. This rebuild asks where that accuracy comes from. The audit is the main result.

## Findings

1. **One field encodes the outcome.** `latest_transaction_month` alone ranks foreclosures with AUC 0.883; the next best single field reaches 0.706. Accounts still transacting in month 12 foreclose at 1.0%. The field is only known after a loan has closed.
2. **Closed loans are frozen in the past.** Calendar loan age minus months-on-book is 0.1 months (median) for live loans and 22.8 months for foreclosed loans, and that gap alone gives AUC 0.931. Foreclosed accounts are observed about two years earlier than live ones, so the dataset compares accounts at different points in time.
3. **Reported performance is therefore an upper bound.**

| Feature set (LightGBM, hold-out of 6,671 loans) | AUC | KS | PR-AUC |
| --- | --- | --- | --- |
| A. Naive, leak field included | 0.995 | 0.958 | 0.961 |
| B. Leak field removed | 0.981 | 0.866 | 0.892 |
| C. Strict, doubtful receipt fields also removed | 0.981 | 0.866 | 0.884 |
| Baseline: product only | 0.823 | 0.508 | 0.234 |

Within home loans only, set B reaches AUC 0.964. The split is by customer ID, so no customer can appear in both train and test.

![Leakage audit](img/01_leakage_audit.png)
![Model performance](img/02_model_performance.png)

## What the analysis supports
- Foreclosure in this book is a home-loan phenomenon; loan-against-property products almost never foreclose.
- After product, the main drivers are loan age, receipt size and movement in the loan's interest rate.
- A forward-looking model needs monthly snapshots labelled with foreclosure in the following one to three months, tested out of time. The notebook sets out that design.

## Running it with your own copy of the data
Place the Excel file at `data/loan_data.xlsx` with the columns listed in the data dictionary, then run the notebook.
