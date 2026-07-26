"""EDA Tool - understands the composition of the customer base."""
from __future__ import annotations

import numpy as np
import pandas as pd


def run_eda(customers: pd.DataFrame, transactions: pd.DataFrame) -> dict:
    num = customers.select_dtypes(include=np.number)
    missing = (customers.isna().sum() / len(customers) * 100).round(2)
    corr = num.drop(columns=[c for c in ["customer_id"] if c in num], errors="ignore").corr(numeric_only=True)

    report = {
        "shape": {"customers": customers.shape, "transactions": transactions.shape},
        "date_range": {
            "from": str(transactions["txn_date"].min().date()),
            "to": str(transactions["txn_date"].max().date()),
        },
        "missing_values_pct": missing[missing > 0].to_dict(),
        "duplicates_removed": customers.attrs.get("duplicates_removed", 0),
        "numeric_summary": num.describe().T.round(2),
        "correlations": corr.round(3),
        "top_correlations": _top_corr(corr),
        "categorical_distribution": {
            c: customers[c].value_counts(normalize=True).mul(100).round(1).to_dict()
            for c in ["gender", "city", "occupation"] if c in customers
        },
        "transaction_mix": {
            "by_type": transactions["txn_type"].value_counts(normalize=True).mul(100).round(1).to_dict(),
            "by_channel": transactions["channel"].value_counts(normalize=True).mul(100).round(1).to_dict(),
            "top_categories": transactions["category"].value_counts().head(5).to_dict(),
        },
        "skewness": num.skew(numeric_only=True).round(2).to_dict(),
        "outliers_iqr": _iqr_outliers(num),
    }
    return report


def _top_corr(corr: pd.DataFrame, n: int = 5) -> list[tuple[str, str, float]]:
    if corr.empty:
        return []
    m = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    m = m.reindex(m.abs().sort_values(ascending=False).index)
    return [(a, b, round(float(v), 3)) for (a, b), v in m.head(n).items()]


def _iqr_outliers(num: pd.DataFrame) -> dict:
    out = {}
    for c in num.columns:
        q1, q3 = num[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        mask = (num[c] < q1 - 1.5 * iqr) | (num[c] > q3 + 1.5 * iqr)
        if mask.sum():
            out[c] = int(mask.sum())
    return out


def eda_markdown(report: dict) -> str:
    L = ["## Exploratory Data Analysis", ""]
    L.append(f"- Customers: **{report['shape']['customers'][0]:,}** rows x "
             f"{report['shape']['customers'][1]} columns")
    L.append(f"- Transactions: **{report['shape']['transactions'][0]:,}** rows "
             f"({report['date_range']['from']} to {report['date_range']['to']})")
    L.append(f"- Duplicate customer records dropped during ingestion: "
             f"**{report['duplicates_removed']}**")
    mv = report["missing_values_pct"]
    L.append("- Missing values: " + (", ".join(f"`{k}` {v}%" for k, v in mv.items())
                                     if mv else "none") + " (median-imputed)")
    L.append("")
    L.append("**Strongest correlations**")
    for a, b, v in report["top_correlations"]:
        L.append(f"- `{a}` vs `{b}`: {v}")
    L.append("")
    L.append("**Transaction mix**")
    L.append("- Type: " + ", ".join(f"{k} {v}%" for k, v in report["transaction_mix"]["by_type"].items()))
    ch = report["transaction_mix"]["by_channel"]
    L.append("- Channel: " + ", ".join(f"{k} {v}%" for k, v in list(ch.items())[:4]))
    sk = {k: v for k, v in report["skewness"].items() if abs(v) > 1}
    if sk:
        L.append("")
        L.append("**Highly skewed (log-transform candidates):** " +
                 ", ".join(f"`{k}` ({v})" for k, v in sk.items()))
    return "\n".join(L)
