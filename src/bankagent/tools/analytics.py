"""Analytics Tool - generic group-by aggregation so ad-hoc questions get answered.

Maps everyday banking words ('transaction size', 'balance') onto engineered
columns, so 'What is the average size of transactions for priority and regular
customers?' becomes a single deterministic pandas operation.
"""
from __future__ import annotations

import pandas as pd

METRIC_ALIASES = {
    "transaction size": "avg_txn_amount",
    "size of transaction": "avg_txn_amount",
    "size of transactions": "avg_txn_amount",
    "transaction value": "avg_txn_amount",
    "value of transaction": "avg_txn_amount",
    "spend per transaction": "avg_txn_amount",
    "transaction amount": "avg_txn_amount",
    "ticket size": "avg_txn_amount",
    "avg transaction": "avg_txn_amount",
    "transaction": "txn_freq_per_month",
    "transactions": "txn_freq_per_month",
    "transaction frequency": "txn_freq_per_month",
    "activity": "txn_freq_per_month",
    "balance": "avg_monthly_balance",
    "monthly balance": "avg_monthly_balance",
    "maximum balance": "max_monthly_balance",
    "income": "annual_income",
    "credit score": "credit_score",
    "age": "age",
    "tenure": "tenure_months",
    "products": "num_products",
    "recency": "recency_days",
    "digital": "digital_ratio",
    "net flow": "net_flow",
    "count": "txn_count",
}

AGG_ALIASES = {"average": "mean", "avg": "mean", "mean": "mean", "median": "median",
               "total": "sum", "sum": "sum", "max": "max", "maximum": "max",
               "min": "min", "minimum": "min", "count": "count", "std": "std"}


def resolve_metric(text: str, columns) -> str | None:
    t = (text or "").lower()
    for c in columns:                       # exact column name wins
        if c.lower() in t:
            return c
    best = None
    for alias, col in METRIC_ALIASES.items():
        if alias in t and col in columns and (best is None or len(alias) > len(best[0])):
            best = (alias, col)
    return best[1] if best else None


def aggregate(f: pd.DataFrame, labels: pd.Series, metric: str, agg: str = "mean",
              segments: list[str] | None = None) -> pd.DataFrame:
    if metric not in f.columns:
        raise KeyError(f"unknown metric '{metric}'")
    agg = AGG_ALIASES.get(agg, agg)
    df = f.assign(segment=labels.values)
    if segments:
        want = {s.lower() for s in segments}
        df = df[df["segment"].str.lower().isin(want)]
        if df.empty:
            raise ValueError(f"no customers in segments {segments}")
    out = (df.groupby("segment")[metric].agg([agg, "count"])
             .rename(columns={agg: f"{agg}_{metric}", "count": "customers"}))
    return out.round(2).sort_values(f"{agg}_{metric}", ascending=False)


def segment_profile(f: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    cols = ["avg_monthly_balance", "txn_freq_per_month", "avg_txn_amount", "recency_days",
            "digital_ratio", "num_products", "credit_score", "annual_income", "age"]
    cols = [c for c in cols if c in f.columns]
    out = f.assign(segment=labels.values).groupby("segment")[cols].mean().round(2)
    out.insert(0, "customers", labels.value_counts().reindex(out.index).values)
    return out
