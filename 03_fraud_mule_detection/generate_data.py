"""Generate a synthetic payments dataset with mule accounts.

Nothing here comes from a real bank. Behaviour patterns are written from general, publicly
described mule-account typologies: fast pass-through of funds, many unrelated senders,
dormant accounts that suddenly activate, and new accounts with high turnover.
Legitimate look-alikes (merchants, banking agents, new online sellers, family remitters,
group collections) are included on purpose
so the problem is not trivially separable.

Run: python generate_data.py  ->  data/transactions.csv.gz, data/accounts.csv
"""
import numpy as np
import pandas as pd

SEED, N_ACCOUNTS, DAYS = 7, 12000, 60
rng = np.random.default_rng(SEED)

SEGMENTS = {  # share, daily txn rate, credit share, median amount, counterparties pool
    "salaried":  (0.48, 0.55, 0.12, 900, 12),
    "new_seller": (0.03, 0.30, 0.20, 500, 15),    # new online sellers: many buyers in, few suppliers out
    "agent":     (0.03, 4.00, 0.50, 2500, 300),   # banking correspondents: high, balanced, same-day flow
    "student":   (0.14, 0.45, 0.25, 350, 10),
    "merchant":  (0.12, 3.20, 0.80, 450, 400),
    "senior":    (0.10, 0.20, 0.15, 1500, 6),
    "gig_worker": (0.10, 1.10, 0.45, 600, 150),
}
MULE_RATE = 0.02


def build():
    seg = rng.choice(list(SEGMENTS), N_ACCOUNTS, p=[v[0] for v in SEGMENTS.values()])
    acc = pd.DataFrame({"account_id": np.arange(100000, 100000 + N_ACCOUNTS), "segment": seg})
    acc["account_age_days"] = rng.gamma(2.0, 400, N_ACCOUNTS).astype(int) + 5
    acc["kyc_type"] = rng.choice(["full", "minimum"], N_ACCOUNTS, p=[0.8, 0.2])
    acc["is_mule"] = (rng.random(N_ACCOUNTS) < MULE_RATE).astype(int)
    seller = acc.segment == "new_seller"
    acc.loc[seller, "account_age_days"] = rng.integers(5, 150, seller.sum())
    acc.loc[seller & (rng.random(N_ACCOUNTS) < 0.4), "kyc_type"] = "minimum"
    mule = acc.is_mule == 1
    # mule accounts skew new or long-dormant and minimum-KYC, but not exclusively
    newish = mule & (rng.random(N_ACCOUNTS) < 0.55)
    acc.loc[newish, "account_age_days"] = rng.integers(5, 90, newish.sum())
    acc.loc[mule & (rng.random(N_ACCOUNTS) < 0.5), "kyc_type"] = "minimum"
    acc["mule_style"] = np.where(mule, rng.choice(["pass_through", "dormant_burst", "low_and_slow"],
                                                   N_ACCOUNTS, p=[0.5, 0.25, 0.25]), "none")
    rows = []
    for r in acc.itertuples(index=False):
        _, rate, cr_share, med_amt, pool = SEGMENTS[r.segment]
        rate *= rng.lognormal(0, 0.45)
        n = rng.poisson(rate * DAYS)
        day = rng.integers(0, DAYS, n)
        hour = np.clip(rng.normal(14, 4.5, n), 0, 23.99)
        credit = rng.random(n) < cr_share
        amt = rng.lognormal(np.log(med_amt), 0.9, n)
        cp = rng.integers(0, pool, n) + r.account_id * 1000
        if r.segment == "salaried" and n > 0:                      # monthly salary credits
            remitter = rng.random() < 0.10                         # sends most of the salary home the same day
            for d in (1, 31):
                sal = rng.lognormal(np.log(45000), 0.4)
                day = np.append(day, d); hour = np.append(hour, 10.0); credit = np.append(credit, True)
                amt = np.append(amt, sal); cp = np.append(cp, r.account_id * 1000 + 999)
                if remitter:
                    day = np.append(day, d); hour = np.append(hour, 18.0); credit = np.append(credit, False)
                    amt = np.append(amt, sal * rng.uniform(0.6, 0.9)); cp = np.append(cp, r.account_id * 1000 + 998)
        if r.segment in ("gig_worker", "student") and rng.random() < 0.08:   # group collections: many senders, one pay-out
            k0 = rng.integers(6, 20); d0 = rng.integers(0, DAYS - 2)
            day = np.concatenate([day, np.full(k0, d0), [d0 + 1]]); hour = np.concatenate([hour, rng.uniform(9, 22, k0), [11.0]])
            a0 = rng.lognormal(np.log(1200), 0.5, k0)
            credit = np.concatenate([credit, np.ones(k0, bool), [False]]); amt = np.concatenate([amt, a0, [a0.sum() * 0.97]])
            cp = np.concatenate([cp, rng.integers(10**9, 2 * 10**9, k0), [r.account_id * 1000 + 997]])
        if r.segment == "new_seller":
            k1 = rng.integers(6, 40); s1 = rng.integers(DAYS - 40, DAYS - 8)
            d1 = np.clip(s1 + rng.integers(0, rng.integers(6, 30), k1), 0, DAYS - 1); h1 = np.clip(rng.normal(15, 5, k1), 0, 23.99)
            a1 = rng.lognormal(np.log(2800), 0.7, k1); dl = rng.exponential(14, k1)
            day = np.concatenate([day, d1, np.clip(d1 + ((h1 + dl) // 24).astype(int), 0, DAYS - 1)])
            hour = np.concatenate([hour, h1, (h1 + dl) % 24]); credit = np.concatenate([credit, np.ones(k1, bool), np.zeros(k1, bool)])
            amt = np.concatenate([amt, a1, a1 * rng.uniform(0.75, 0.97, k1)])
            cp = np.concatenate([cp, rng.integers(10**9, 2 * 10**9, k1), rng.integers(0, 3, k1) + r.account_id * 1000 + 600])
        if r.is_mule:
            if r.mule_style == "dormant_burst":
                keep = day < rng.integers(5, 15); day, hour, credit, amt, cp = day[keep], hour[keep], credit[keep], amt[keep], cp[keep]
            start = rng.integers(DAYS - 25, DAYS - 6)
            span = {"pass_through": 8, "dormant_burst": 6, "low_and_slow": 22}[r.mule_style]
            k = {"pass_through": rng.integers(5, 18), "dormant_burst": rng.integers(4, 12),
                 "low_and_slow": rng.integers(4, 9)}[r.mule_style]
            d_in = start + rng.integers(0, span, k)
            h_in = np.clip(rng.normal(15.5, 5, k), 0, 23.99)
            a_in = rng.lognormal(np.log(3500 if r.mule_style != "low_and_slow" else 1800), 0.7, k)
            cp_in = rng.integers(10**9, 2 * 10**9, k)                   # unrelated senders
            delay = rng.exponential(9 if r.mule_style != "low_and_slow" else 40, k)     # hours to move out
            d_out = np.clip(d_in + ((h_in + delay) // 24).astype(int), 0, DAYS - 1)
            h_out = (h_in + delay) % 24
            a_out = a_in * rng.uniform(0.88, 0.99, k)
            cp_out = np.where(rng.random(k) < 0.7, rng.integers(0, 3, k) + r.account_id * 1000 + 500,
                              rng.integers(2 * 10**9, 3 * 10**9, k))    # mostly a few collector accounts
            day = np.concatenate([day, d_in, d_out]); hour = np.concatenate([hour, h_in, h_out])
            credit = np.concatenate([credit, np.ones(k, bool), np.zeros(k, bool)])
            amt = np.concatenate([amt, a_in, a_out]); cp = np.concatenate([cp, cp_in, cp_out])
        rows.append(pd.DataFrame({"account_id": r.account_id, "day": day, "hour": np.round(hour, 2),
                                  "direction": np.where(credit, "credit", "debit"),
                                  "amount": np.round(amt, 2), "counterparty_id": cp}))
    txn = pd.concat(rows, ignore_index=True).sort_values(["account_id", "day", "hour"]).reset_index(drop=True)
    txn["channel"] = rng.choice(["UPI", "IMPS", "NEFT", "CARD"], len(txn), p=[0.68, 0.17, 0.08, 0.07])
    return acc.drop(columns="mule_style"), txn, acc[["account_id", "mule_style"]]


if __name__ == "__main__":
    acc, txn, style = build()
    acc.to_csv("data/accounts.csv", index=False)
    txn.to_csv("data/transactions.csv.gz", index=False)
    style.to_csv("data/mule_style_answer_key.csv", index=False)
    print(f"{len(acc):,} accounts ({acc.is_mule.sum()} mules), {len(txn):,} transactions")
