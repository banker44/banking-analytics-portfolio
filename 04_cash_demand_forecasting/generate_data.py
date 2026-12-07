"""Generate synthetic daily ATM cash-withdrawal data.

Nothing here comes from a real bank or cash-logistics company. Demand patterns follow widely
known behaviour: weekday shape, a salary-week lift, a month-end dip, festival spikes, slow
growth or decline per site, random noise and occasional outage days.
The festival calendar is illustrative, not an official holiday list.

Run: python generate_data.py  ->  data/atm_daily_withdrawals.csv
"""
import numpy as np
import pandas as pd

SEED, N_ATMS = 11, 40
START, END = "2025-01-01", "2026-10-31"
FESTIVALS = ["2025-01-14", "2025-03-14", "2025-03-31", "2025-08-15", "2025-10-02", "2025-10-20",
             "2025-10-21", "2025-12-25", "2026-01-14", "2026-03-04", "2026-03-21", "2026-08-15",
             "2026-10-02"]
TYPES = {  # weekday multipliers Mon..Sun, salary-week lift, festival lift
    "office":      ([1.10, 1.05, 1.05, 1.05, 1.20, 0.60, 0.35], 1.45, 0.80),
    "residential": ([0.95, 0.90, 0.90, 0.95, 1.05, 1.25, 1.15], 1.30, 1.50),
    "market":      ([0.90, 0.90, 0.95, 1.00, 1.15, 1.35, 1.30], 1.15, 1.80),
    "transit":     ([1.05, 1.00, 1.00, 1.00, 1.15, 1.10, 1.00], 1.10, 1.30),
}


def build():
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(START, END, freq="D")
    fest = pd.to_datetime(FESTIVALS)
    out = []
    for i in range(N_ATMS):
        kind = rng.choice(list(TYPES), p=[0.25, 0.35, 0.25, 0.15])
        wk, sal, fl = TYPES[kind]
        base = rng.lognormal(np.log(6.0), 0.45)                   # Rs lakh per day
        growth = rng.normal(0.0, 0.00035)
        t = np.arange(len(dates))
        d = base * (1 + growth * t) * np.array(wk)[dates.dayofweek]
        dom = dates.day.values
        d = d * np.where(dom <= 7, sal - (sal - 1) * (dom - 1) / 7, 1.0)      # salary week, fading
        d = d * np.where(dom >= 25, 0.90, 1.0)                               # month-end dip
        for f in fest:                                                        # festival and the two days before
            for back, m in [(0, fl), (1, 1 + (fl - 1) * 0.7), (2, 1 + (fl - 1) * 0.4)]:
                d = d * np.where(dates == f - pd.Timedelta(days=back), m, 1.0)
        d = d * rng.lognormal(0, 0.16, len(dates))
        outage = rng.random(len(dates)) < 0.008
        d = np.where(outage, d * rng.uniform(0, 0.25, len(dates)), d)
        out.append(pd.DataFrame({"atm_id": f"ATM{i + 1:03d}", "site_type": kind, "date": dates,
                                 "withdrawal_lakh": np.round(np.clip(d, 0, None), 3),
                                 "is_festival": dates.isin(fest).astype(int), "outage": outage.astype(int)}))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    df = build()
    df.to_csv("data/atm_daily_withdrawals.csv", index=False)
    print(f"{df.atm_id.nunique()} ATMs x {df.date.nunique()} days = {len(df):,} rows; "
          f"total Rs {df.withdrawal_lakh.sum() / 100:,.0f} crore")
