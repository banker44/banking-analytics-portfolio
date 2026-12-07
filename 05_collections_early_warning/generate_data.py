"""Generate a synthetic retail-loan repayment panel for an NBFC.

Nothing here comes from a real lender. Each loan has a fixed underlying risk (linked to bureau
score and instalment burden) and a month-to-month stress level that drifts, with rare shocks
such as income loss. Days past due (DPD) follow that stress with a lag, while bounces, part
payments and unanswered calls react in the same month. About one loan in five belongs to a
habitual late payer who pays late every month but rarely rolls forward.

Run: python generate_data.py  ->  data/loan_month_panel.csv, data/loans.csv
"""
import numpy as np
import pandas as pd

SEED, N_LOANS, MONTHS = 23, 12000, 16


def build():
    rng = np.random.default_rng(SEED)
    base = rng.normal(0, 1, N_LOANS)
    loans = pd.DataFrame({
        "loan_id": np.arange(500000, 500000 + N_LOANS),
        "product": rng.choice(["two_wheeler", "personal", "consumer_durable", "small_business"], N_LOANS, p=[0.3, 0.3, 0.25, 0.15]),
        "employment": rng.choice(["salaried", "self_employed", "daily_wage"], N_LOANS, p=[0.5, 0.35, 0.15]),
        "bureau_score": np.clip(np.round(715 - 38 * base + rng.normal(0, 40, N_LOANS)), 300, 900).astype(int),
        "emi_to_income": np.clip(0.28 + 0.05 * base + rng.normal(0, 0.09, N_LOANS), 0.05, 0.85).round(3),
        "loan_amount": np.round(rng.lognormal(np.log(90000), 0.7, N_LOANS), -2),
        "months_on_book_start": rng.integers(3, 30, N_LOANS),
    })
    risk = base + 0.35 * (loans.employment == "daily_wage") + 0.2 * (loans.employment == "self_employed") + 0.25 * (loans["product"] == "small_business")
    habitual = rng.random(N_LOANS) < 0.18                    # always pay late in the month, rarely roll
    late_day = rng.uniform(6, 24, N_LOANS)
    stress = rng.normal(0, 0.6, N_LOANS); shock = np.zeros(N_LOANS); dpd = np.zeros(N_LOANS); prev = 0.55 * risk + stress
    rows = []
    for m in range(1, MONTHS + 1):
        shock = shock * 0.8 + np.where(rng.random(N_LOANS) < 0.012, rng.uniform(1.8, 3.2, N_LOANS), 0.0)
        stress = 0.7 * stress + rng.normal(0, 0.55, N_LOANS)
        pressure = 0.55 * risk + stress + shock
        # arrears follow pressure with a lag: half of this month's stress shows up in next month's DPD
        core = np.clip(np.round(0.78 * dpd + 9.5 * (0.5 * pressure + 0.5 * prev) + rng.normal(0, 8, N_LOANS) - 9.0), 0, 180)
        dpd = core
        shown = np.where(habitual, np.maximum(core, np.clip(np.round(rng.normal(late_day, 4)), 0, 28)), core)
        # early signals react to this month's pressure: bounces, part payments, unanswered calls
        bounce = rng.random(N_LOANS) < 1 / (1 + np.exp(-(1.5 * pressure - 2.6)))
        paid_ratio = np.clip(1 - 0.07 * np.maximum(pressure, 0) - core / 250 + rng.normal(0, 0.16, N_LOANS), 0, 1.2)
        contact = rng.random(N_LOANS) < np.clip(0.95 - 0.09 * np.maximum(pressure, 0), 0.3, 0.98)
        prev = pressure
        rows.append(pd.DataFrame({"loan_id": loans.loan_id, "month": m, "dpd": shown.astype(int), "bounced": bounce.astype(int),
                                  "paid_ratio": paid_ratio.round(3), "contactable": contact.astype(int)}))
    return loans, pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    loans, panel = build()
    loans.to_csv("data/loans.csv", index=False); panel.to_csv("data/loan_month_panel.csv", index=False)
    last = panel[panel.month == MONTHS]
    print(f"{len(loans):,} loans x {MONTHS} months | month-{MONTHS} mix: current {np.mean(last.dpd == 0):.1%}, "
          f"1-29 {np.mean((last.dpd > 0) & (last.dpd < 30)):.1%}, 30+ {np.mean(last.dpd >= 30):.1%}")
