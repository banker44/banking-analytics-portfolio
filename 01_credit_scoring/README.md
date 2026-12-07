# 01 · Credit scoring: from loan ledger to scorecard

**Question:** can application data rank consumer-loan applicants by default risk well enough to set an approval cut-off?

**Data:** 4,454 consumer-loan files from a Spanish lender, public teaching dataset ([source](https://github.com/gastonstat/CreditScoring)). Bad rate 28.2%.

**Notebook:** [`credit_scoring.ipynb`](credit_scoring.ipynb)

## Results on the 30% hold-out (1,337 loans)

| Model | 5-fold CV AUC | Test AUC | Gini | KS |
| --- | --- | --- | --- | --- |
| Logistic regression (champion) | 0.831 ± 0.013 | 0.851 | 0.702 | 0.568 |
| Gradient boosting (challenger) | 0.839 ± 0.017 | 0.855 | 0.709 | 0.561 |

- The challenger's edge (+0.004 AUC) does not justify losing an explainable model, so the logistic regression is kept.
- The riskiest decile has an 82% bad rate, 2.9 times the average; the riskiest three deciles hold 69% of all bad loans.
- Scorecard scaling: 600 points at 50:1 odds, 20 points to double the odds. A cut-off of 500 approves 70% of applicants at a 12.5% bad rate, against 28.2% with no cut-off.
- Score stability (PSI, train vs test): 0.008.

![Model performance](img/03_model_performance.png)
![Scorecard cut-off](img/04_scorecard_cutoff.png)

## What is in the notebook
1. Cleaning: missing outcome, coded categories, `99999999` filler values
2. Information Value for every factor
3. Champion and challenger models with leakage-safe pipelines and cross-validation
4. ROC, KS, decile gains and calibration
5. Points scorecard and approval-rate / bad-rate trade-off
6. Drivers and limitations (no out-of-time sample, no reject inference)
