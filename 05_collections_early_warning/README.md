# 05 · Collections early warning: who rolls into 30+ DPD next month?

**Question:** among loans that are current or 1-29 days past due, which will be 30+ DPD next month, and how should a collections team split its effort?

**Data:** fully **synthetic**. 12,000 retail loans tracked for 16 months. Built by [`generate_data.py`](generate_data.py). Results show the method, not a real portfolio.

**Notebook:** [`collections_early_warning.ipynb`](collections_early_warning.ipynb)

## Out-of-time results
Trained on scoring months 6 to 12 (78,985 loan-months), tested on months 13 to 15 (33,613 loan-months, roll rate 1.7%).

| Ranking method | AUC | KS | PR-AUC | Rollers reached working 5% | Working 10% |
| --- | --- | --- | --- | --- | --- |
| Current DPD only (the usual rule) | 0.925 | 0.710 | 0.193 | 51% | 70% |
| Logistic regression | 0.956 | 0.785 | 0.332 | 68% | 84% |
| LightGBM | 0.957 | 0.795 | 0.327 | 67% | 86% |

- Working the riskiest 5% of accounts (about 560 a month), the logistic regression reaches 68% of next month's rollers against 51% for the DPD rule.
- AUC by test month: 0.950, 0.953, 0.963; score PSI below 0.001.
- The two models are close, so the simpler logistic regression is used for the treatment bands.

## Treatment bands (cut-offs fixed on training scores)

| Band | Share of accounts | Roll rate | Share of rollers | Treatment |
| --- | --- | --- | --- | --- |
| Critical | 2.9% | 29.9% | 51% | Field visit or restructuring review |
| High | 7.0% | 7.9% | 33% | Tele-calling within 3 days of due date |
| Watch | 19.7% | 1.3% | 15% | SMS and app nudge before due date |
| Low | 70.4% | 0.03% | 1% | Standard reminder only |

![Model performance](img/02_model_performance.png)
![Risk bands](img/03_risk_bands.png)

## What is in the notebook
1. Monthly roll-rate matrix
2. Behaviour features from six months of history: bounces, DPD trend, part payments, contactability
3. Baseline rule, logistic regression and LightGBM with out-of-time validation
4. Workload-based capture table, risk bands and treatments, limitations
