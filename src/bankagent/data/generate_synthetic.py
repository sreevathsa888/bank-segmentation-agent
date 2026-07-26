"""Synthetic retail-banking dataset generator.

Creates two raw tables that mimic a core-banking export:
  customers.csv     - one row per customer (demographics, KYC, products held)
  transactions.csv  - one row per transaction (12 months of history)

Three latent behaviour archetypes are baked in (priority / regular / dormant)
so that clustering quality can be validated, but the label is NEVER used by the
agent - it is only kept in `latent_type` for evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import CUSTOMERS_CSV, RAW_DIR, TRANSACTIONS_CSV

CITIES = ["Chennai", "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Kolkata", "Coimbatore"]
OCCUPATIONS = ["Salaried", "Self-Employed", "Business Owner", "Student", "Retired", "Government"]
CHANNELS = ["Mobile App", "Net Banking", "UPI", "ATM", "Branch", "POS"]
DIGITAL_CHANNELS = {"Mobile App", "Net Banking", "UPI"}
CATEGORIES = ["Groceries", "Utilities", "Travel", "Dining", "Shopping", "Fuel",
              "Healthcare", "Education", "Investment", "Salary", "Rent", "Entertainment"]
PRODUCTS = ["Savings Account", "Credit Card", "Personal Loan", "Fixed Deposit",
            "Mutual Fund", "Home Loan", "Insurance", "Demat Account"]

ARCHETYPES = {
    "priority": dict(share=0.20, balance=(11.4, 0.60), txn_rate=13.0, ticket=(8.0, 0.7),
                     income=(13.9, 0.40), digital=0.72, credit=(755, 55), products=(2, 6)),
    "regular":  dict(share=0.55, balance=(10.4, 0.65), txn_rate=6.5, ticket=(7.4, 0.7),
                     income=(13.3, 0.45), digital=0.55, credit=(705, 65), products=(1, 5)),
    "dormant":  dict(share=0.25, balance=(9.7, 0.70), txn_rate=1.1, ticket=(7.0, 0.8),
                     income=(12.8, 0.50), digital=0.32, credit=(660, 75), products=(1, 3)),
}


def generate(n_customers: int = 2000, months: int = 12, seed: int = 42,
             write: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(months=months)

    types = rng.choice(list(ARCHETYPES), size=n_customers,
                       p=[ARCHETYPES[t]["share"] for t in ARCHETYPES])

    rows, txns = [], []
    for i, t in enumerate(types):
        a = ARCHETYPES[t]
        cid = f"CUST{i + 1:05d}"
        income = float(np.round(rng.lognormal(*a["income"]), 0))
        opening = float(np.round(rng.lognormal(*a["balance"]), 2))
        tenure = int(rng.integers(6, 220))
        age = int(np.clip(rng.normal(41, 13), 19, 82))
        credit = int(np.clip(rng.normal(*a["credit"]), 300, 900))
        n_prod = int(rng.integers(a["products"][0], a["products"][1] + 1))
        held = list(rng.choice(PRODUCTS, size=n_prod, replace=False))
        if "Savings Account" not in held:
            held[0] = "Savings Account"

        rows.append(dict(
            customer_id=cid,
            age=age,
            gender=rng.choice(["M", "F"], p=[0.54, 0.46]),
            city=rng.choice(CITIES),
            occupation=rng.choice(OCCUPATIONS),
            annual_income=income,
            tenure_months=tenure,
            credit_score=credit,
            opening_balance=opening,
            num_products=len(held),
            products_held="|".join(sorted(held)),
            latent_type=t,
        ))

        # ---- transaction stream -------------------------------------------
        # per-customer noise makes the archetypes overlap, so clustering is a
        # real problem rather than a lookup of three obviously separate blobs
        rate = a["txn_rate"] * float(rng.lognormal(0.0, 0.55))
        balance = opening
        if t == "dormant":
            active_months = int(rng.integers(1, 6))
        elif rng.random() < 0.12:
            active_months = int(rng.integers(4, months))   # an active customer who went quiet
        else:
            active_months = months
        for m in range(months):
            if m >= active_months:
                continue
            n = rng.poisson(rate)
            if n == 0:
                continue
            m_start = start + pd.DateOffset(months=m)
            for _ in range(int(n)):
                day = int(rng.integers(0, 28))
                date = m_start + pd.Timedelta(days=day)
                amount = float(np.round(rng.lognormal(*a["ticket"]), 2))
                kind = "CREDIT" if rng.random() < 0.47 else "DEBIT"
                balance = max(500.0, balance + amount if kind == "CREDIT" else balance - amount)
                channel = (rng.choice(list(DIGITAL_CHANNELS))
                           if rng.random() < a["digital"]
                           else rng.choice(["ATM", "Branch", "POS"]))
                txns.append((f"TXN{len(txns) + 1:07d}", cid, date, kind,
                             amount, channel, rng.choice(CATEGORIES), round(balance, 2)))

    customers = pd.DataFrame(rows)
    transactions = pd.DataFrame(
        txns, columns=["txn_id", "customer_id", "txn_date", "txn_type",
                       "amount", "channel", "category", "balance_after"])
    transactions["txn_date"] = pd.to_datetime(transactions["txn_date"])

    # inject realistic dirtiness so the EDA tool has something to report
    miss = rng.choice(customers.index, size=int(0.02 * len(customers)), replace=False)
    customers.loc[miss, "annual_income"] = np.nan
    miss2 = rng.choice(customers.index, size=int(0.01 * len(customers)), replace=False)
    customers.loc[miss2, "credit_score"] = np.nan
    dupes = customers.sample(n=max(1, int(0.005 * len(customers))), random_state=seed)
    customers = pd.concat([customers, dupes], ignore_index=True)

    if write:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        customers.to_csv(CUSTOMERS_CSV, index=False)
        transactions.to_csv(TRANSACTIONS_CSV, index=False)
    return customers, transactions


if __name__ == "__main__":  # pragma: no cover
    c, t = generate()
    print(f"customers={len(c)} transactions={len(t)} -> {CUSTOMERS_CSV.parent}")
