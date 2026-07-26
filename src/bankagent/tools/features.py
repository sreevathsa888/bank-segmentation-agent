"""Feature Engineering Tool - turns raw tables into one behavioural row per customer."""
from __future__ import annotations

import numpy as np
import pandas as pd

DIGITAL_CHANNELS = {"Mobile App", "Net Banking", "UPI"}

FEATURE_GLOSSARY = {
    "avg_monthly_balance": "Mean of the month-end balance across the observation window",
    "max_monthly_balance": "Highest month-end balance maintained",
    "min_monthly_balance": "Lowest month-end balance maintained",
    "balance_volatility": "Std-dev of month-end balances (stability of funds)",
    "txn_count": "Total number of transactions in the window",
    "txn_freq_per_month": "Transactions per month (activity intensity)",
    "avg_txn_amount": "Average ticket size",
    "total_debit": "Sum of outflows",
    "total_credit": "Sum of inflows",
    "net_flow": "Credits minus debits (are they accumulating or draining?)",
    "recency_days": "Days since the last transaction",
    "active_months": "Number of distinct months with at least one transaction",
    "digital_ratio": "Share of transactions on Mobile / Net Banking / UPI",
    "category_diversity": "Distinct spend categories used",
    "annual_income": "Declared annual income",
    "credit_score": "Bureau score",
    "tenure_months": "Months since account opening",
    "num_products": "Count of bank products already held",
    "age": "Customer age",
    "balance_to_income": "Average balance as a share of monthly income",
}

BEHAVIOURAL = ["avg_monthly_balance", "max_monthly_balance", "balance_volatility",
               "txn_freq_per_month", "avg_txn_amount", "net_flow", "recency_days",
               "active_months", "digital_ratio", "category_diversity"]

CLUSTER_FEATURES = BEHAVIOURAL + ["annual_income", "credit_score", "tenure_months", "num_products"]


def build_features(customers: pd.DataFrame, transactions: pd.DataFrame,
                   ref_date: pd.Timestamp | None = None) -> pd.DataFrame:
    ref = ref_date or transactions["txn_date"].max()
    months_idx = pd.period_range(transactions["month"].min(), transactions["month"].max(), freq="M")

    # --- month-end balance matrix (forward filled, seeded with opening balance)
    mb = (transactions.sort_values("txn_date")
          .groupby(["customer_id", "month"])["balance_after"].last()
          .unstack().reindex(columns=months_idx))
    mb = mb.reindex(customers["customer_id"].unique())
    mb = mb.ffill(axis=1)
    opening = customers.set_index("customer_id")["opening_balance"]
    mb = mb.apply(lambda col: col.fillna(opening), axis=0)

    f = pd.DataFrame(index=mb.index)
    f.index.name = "customer_id"
    f["avg_monthly_balance"] = mb.mean(axis=1)
    f["max_monthly_balance"] = mb.max(axis=1)
    f["min_monthly_balance"] = mb.min(axis=1)
    f["balance_volatility"] = mb.std(axis=1).fillna(0)

    g = transactions.groupby("customer_id")
    f["txn_count"] = g.size()
    f["active_months"] = g["month"].nunique()
    f["avg_txn_amount"] = g["amount"].mean()
    f["max_txn_amount"] = g["amount"].max()
    f["total_debit"] = transactions[transactions.txn_type == "DEBIT"].groupby("customer_id")["amount"].sum()
    f["total_credit"] = transactions[transactions.txn_type == "CREDIT"].groupby("customer_id")["amount"].sum()
    f["last_txn_date"] = g["txn_date"].max()
    f["digital_ratio"] = g["channel"].apply(lambda s: s.isin(DIGITAL_CHANNELS).mean())
    f["category_diversity"] = g["category"].nunique()

    f[["txn_count", "active_months", "total_debit", "total_credit",
       "digital_ratio", "category_diversity"]] = f[
        ["txn_count", "active_months", "total_debit", "total_credit",
         "digital_ratio", "category_diversity"]].fillna(0)
    f[["avg_txn_amount", "max_txn_amount"]] = f[["avg_txn_amount", "max_txn_amount"]].fillna(0)

    f["txn_freq_per_month"] = f["txn_count"] / max(len(months_idx), 1)
    f["net_flow"] = f["total_credit"] - f["total_debit"]
    f["recency_days"] = (ref - f["last_txn_date"]).dt.days
    f["recency_days"] = f["recency_days"].fillna(len(months_idx) * 30).astype(float)

    static = customers.set_index("customer_id")[
        ["age", "annual_income", "tenure_months", "credit_score", "num_products",
         "products_held", "city", "occupation", "gender"]]
    if "latent_type" in customers:
        static = static.join(customers.set_index("customer_id")["latent_type"])
    f = f.join(static)

    f["balance_to_income"] = (f["avg_monthly_balance"] / (f["annual_income"] / 12)).replace(
        [np.inf, -np.inf], np.nan).fillna(0)
    f = f.drop(columns=["last_txn_date"])
    return f.round(3)


def scale_matrix(features: pd.DataFrame, cols: list[str] | None = None):
    """Log1p the skewed money columns then z-score. Returns (X, cols, scaler)."""
    from sklearn.preprocessing import StandardScaler

    cols = cols or [c for c in CLUSTER_FEATURES if c in features.columns]
    X = features[cols].copy()
    for c in X.columns:
        if X[c].min() >= 0 and abs(X[c].skew()) > 1.5:
            X[c] = np.log1p(X[c])
    scaler = StandardScaler().fit(X)
    return scaler.transform(X), cols, scaler
