# 03 · Mule-account detection: rules versus a model

**Question:** a payments monitoring team can review a fixed number of accounts. Does a model put more real mule accounts in that queue than threshold rules do?

**Data:** fully **synthetic**. 12,000 accounts and 803,452 UPI / IMPS / NEFT / card transactions over 60 days, 2.0% mule accounts in three styles, with legitimate look-alikes (merchants, banking agents, new online sellers, family remitters, group collections). Built by [`generate_data.py`](generate_data.py). Results show the method, not a real portfolio.

**Notebook:** [`mule_detection.ipynb`](mule_detection.ipynb)

## Results on the 30% hold-out (3,600 accounts, 71 mules)

| Approach | Alerts | Mules caught | Precision | Recall |
| --- | --- | --- | --- | --- |
| Rules (two or more of four thresholds) | 242 | 54 | 22% | 76% |
| LightGBM, same number of alerts | 242 | 69 | 29% | 97% |
| LightGBM, top 75 alerts | 75 | 55 | 73% | 77% |

- At the same workload the model catches 69 of 71 mules against 54 for the rules.
- With 75 alerts, less than a third of the rules' workload, the model already catches 55.
- PR-AUC: LightGBM 0.85, logistic regression 0.25. With a 2% event rate, PR-AUC and precision at the alert budget are the measures that matter.

![Rules versus model](img/01_rules_vs_model.png)

## What is in the notebook
1. Fourteen behaviour features built from raw transactions, each tied to an investigator's question
2. A rules baseline, a logistic regression and LightGBM with cross-validation
3. Alert-budget table: precision and recall at 25 to 200 alerts
4. Recall by mule style, operating notes and limitations
