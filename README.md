# Banking Analytics Portfolio

Applied analytics for banks and NBFCs by **Pushpraj Singh**: credit risk, loan retention, payments fraud, cash management and collections.

I spent 23 years running banking operations at ICICI Bank and YES Bank, most recently as Executive Vice President, Operations and Service Delivery, and I teach data analytics and machine learning. These projects are built the way a bank would have to use them: each starts from an operating question, compares the model with the rule a team already follows, and states what the result does not prove.

## Projects

| # | Project | Operating question | Headline result | Data |
| --- | --- | --- | --- | --- |
| 01 | [Credit scoring](01_credit_scoring) | Where should the approval cut-off sit? | Test AUC 0.851, KS 0.57; riskiest decile 2.9x the average bad rate; points scorecard with cut-off table | Public |
| 02 | [NBFC foreclosure, with a leakage audit](02_nbfc_foreclosure) | Which home-loan customers will pre-close? | Found a field that encodes the outcome (AUC 0.88 alone) and a snapshot-timing flaw; results reported as an upper bound | Private, not included |
| 03 | [Mule-account detection](03_fraud_mule_detection) | What goes into the investigator's queue? | Same 242 alerts: model catches 69 of 71 mules, rules catch 54 | Synthetic |
| 04 | [ATM cash forecasting](04_cash_demand_forecasting) | How much cash should each ATM hold? | Forecast error 19.8% to 14.5% WAPE; 28% less idle cash at the same cash-out rate | Synthetic |
| 05 | [Collections early warning](05_collections_early_warning) | Which accounts roll to 30+ DPD next month? | Working 5% of accounts reaches 68% of rollers, against 51% for the DPD rule (out of time) | Synthetic |

## How the work is done
- **A baseline first.** Every model is compared with the rule a banker would use without it.
- **No leakage.** Splits are made before any fitting; time-based problems use out-of-time tests; project 02 is a worked leakage audit.
- **Sized to capacity.** Results are stated at the workload a team can staff: alerts per day, accounts called, cash-out target.
- **Limits stated.** Each notebook ends with what the analysis does not show.

## About the data
- Project 01 uses a public teaching dataset.
- Project 02 uses a capstone dataset that I may not redistribute. The notebook is saved with its outputs.
- Projects 03 to 05 use **synthetic data** produced by the `generate_data.py` script in each folder, with fixed seeds. Their figures demonstrate the method and are not results from any bank.
- Nothing in this repository comes from, or describes, any employer's internal data.

## Run it

```bash
git clone https://github.com/banker44/banking-analytics-portfolio.git
cd banking-analytics-portfolio
pip install -r requirements.txt
cd 03_fraud_mule_detection
python generate_data.py          # projects 03-05 only
jupyter lab                      # open the notebook and Run All
```

Tested with Python 3.13. Shared chart style and metric helpers (KS, gains table, PSI) live in [`common/style.py`](common/style.py).

## Stack
Python, pandas, NumPy, scikit-learn, LightGBM, Matplotlib, Jupyter.

## Contact
Pushpraj Singh · Noida, India · [LinkedIn](https://www.linkedin.com/in/pushpraj-singh-795357167) · pushpinluck@gmail.com

Licensed under the MIT License.
