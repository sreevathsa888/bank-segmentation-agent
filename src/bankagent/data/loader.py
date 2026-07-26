"""Data ingestion + cleaning. Any CSV pair with the same schema can be dropped in."""
from __future__ import annotations

import pandas as pd

from ..config import CUSTOMERS_CSV, SETTINGS, TRANSACTIONS_CSV


def ensure_data(force: bool = False) -> None:
    """Generate the synthetic dataset if raw files are missing."""
    if force or not CUSTOMERS_CSV.exists() or not TRANSACTIONS_CSV.exists():
        from .generate_synthetic import generate
        generate(SETTINGS.n_customers, SETTINGS.months, SETTINGS.random_seed)


def load_customers(path=None) -> pd.DataFrame:
    ensure_data()
    df = pd.read_csv(path or CUSTOMERS_CSV)
    before = len(df)
    df = df.drop_duplicates(subset="customer_id", keep="first").reset_index(drop=True)
    df.attrs["duplicates_removed"] = before - len(df)
    # median imputation keeps the pipeline reproducible and skew-robust
    for col in ("annual_income", "credit_score"):
        if col in df and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    return df


def load_transactions(path=None) -> pd.DataFrame:
    ensure_data()
    df = pd.read_csv(path or TRANSACTIONS_CSV, parse_dates=["txn_date"])
    df = df[df["amount"] > 0].copy()
    df["month"] = df["txn_date"].dt.to_period("M")
    return df
