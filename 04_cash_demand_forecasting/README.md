# 04 · ATM cash-demand forecasting and the cost of cash

**Question:** how much cash should each ATM hold? Does forecast-driven loading hold less idle cash than a flat buffer at the same service level?

**Data:** fully **synthetic**. 40 ATMs, 669 days of daily withdrawals (Rs 1,664 crore in total) with weekday, salary-week, month-end, festival and outage effects. Built by [`generate_data.py`](generate_data.py). Results show the method, not a real network.

**Notebook:** [`cash_forecasting.ipynb`](cash_forecasting.ipynb)

## Forecast accuracy on the last 90 days (3,600 ATM-days, never used in training)

| Method | WAPE | MAE (Rs lakh) | Bias |
| --- | --- | --- | --- |
| Same weekday last week | 26.2% | 1.64 | +0.5% |
| Average of last 4 same weekdays | 19.8% | 1.24 | +0.2% |
| LightGBM (features at least 7 days old) | 14.5% | 0.91 | -2.0% |

The model beats the four-week average at 40 of 40 ATMs.

## From forecast to loading
Both loading policies are swept across their settings and compared at the same service target: a cash-out on at most 2% of ATM-days.

| Policy at the target | Cash-out days | Average idle cash per ATM |
| --- | --- | --- |
| Flat buffer (1.4 x trailing average) | 1.6% | Rs 13.8 lakh |
| Forecast + safety stock (z = 2.00) | 1.6% | Rs 9.9 lakh |

Idle cash falls by 28%, or Rs 1.55 crore across the 40 ATMs, worth about Rs 10.9 lakh a year at a 7% funding cost.

![Forecast accuracy](img/02_forecast_accuracy.png)
![Cost of cash](img/03_cost_of_cash.png)

## What is in the notebook
1. Demand patterns by site type, weekday and day of month
2. Two planner baselines and a global LightGBM model with a strict time split
3. A replenishment simulation tracing idle cash against cash-out days for both policies
4. Limitations: only funding cost is priced; trips, insurance limits and denominations are the next layer
