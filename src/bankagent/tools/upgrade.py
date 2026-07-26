"""Upgrade-path Tool - which Regular customers can become Priority, and how.

A logistic-regression propensity model is trained on the current segmentation
(Priority = 1). Regular customers with a high probability are 'near-misses';
the gap table then says exactly which behaviour has to move.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..config import SETTINGS
from .features import scale_matrix

ACTION_LIBRARY = {
    "avg_monthly_balance": "Offer a sweep-in FD + salary credit routing to lift the average balance held with us.",
    "max_monthly_balance": "Time a deposit campaign around the customer's peak-inflow month.",
    "txn_freq_per_month": "Push UPI autopay, bill-pay mandates and card-on-file to raise transaction frequency.",
    "avg_txn_amount": "Cross-sell a higher-limit card so large-ticket spend moves from other banks to us.",
    "num_products": "Bundle: FD + insurance + card in a single pre-approved offer to deepen the relationship.",
    "digital_ratio": "Onboard onto the mobile app with a guided first transaction and cashback.",
    "net_flow": "Set up automated inflow (salary/rent credit) so the account accumulates rather than drains.",
    "credit_score": "Enrol in the credit-health programme; a secured card rebuilds the score in 6-9 months.",
    "category_diversity": "Category-linked cashback to broaden usage beyond a single spend type.",
    "active_months": "Re-engagement journey to convert sporadic months into continuous activity.",
    "recency_days": "Immediate reactivation nudge - the account has been quiet too long.",
    "annual_income": "Income is a static attribute - focus on share of wallet instead.",
    "tenure_months": "Tenure grows on its own - protect it with a loyalty milestone reward.",
}

GAP_FEATURES = ["avg_monthly_balance", "txn_freq_per_month", "avg_txn_amount",
                "num_products", "digital_ratio", "net_flow"]


def upgrade_candidates(f: pd.DataFrame, labels: pd.Series, source: str = "Regular",
                       target: str = "Priority", top_n: int = 25,
                       threshold: float | None = None) -> dict:
    threshold = threshold if threshold is not None else SETTINGS.upgrade_probability_threshold
    if target not in set(labels) or source not in set(labels):
        return {"error": f"segments must be among {sorted(set(labels))}"}

    X, cols, _ = scale_matrix(f)
    y = (labels.values == target).astype(int)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, y)
    proba = pd.Series(clf.predict_proba(X)[:, 1], index=f.index, name="upgrade_propensity")

    mask = labels.values == source
    cand = (proba[mask].sort_values(ascending=False))
    cand = cand[cand >= threshold].head(top_n)

    tgt_median = f[labels.values == target][GAP_FEATURES].median()
    rows = []
    for cid, p in cand.items():
        row = f.loc[cid]
        gaps = {c: float(tgt_median[c] - row[c]) for c in GAP_FEATURES}
        worst = sorted(gaps.items(), key=lambda kv: -kv[1])[:3]
        rows.append({
            "customer_id": cid,
            "upgrade_propensity": round(float(p), 3),
            "avg_monthly_balance": round(float(row["avg_monthly_balance"]), 0),
            "txn_freq_per_month": round(float(row["txn_freq_per_month"]), 2),
            "num_products": int(row["num_products"]),
            "biggest_gaps": "; ".join(
                f"{k} needs +{v:,.1f}" for k, v in worst if v > 0) or "already at par - flag for RM review",
            "recommended_actions": " | ".join(ACTION_LIBRARY.get(k, "") for k, v in worst if v > 0),
        })

    coef = pd.Series(clf.coef_[0], index=cols).sort_values(key=np.abs, ascending=False)
    return {
        "source": source, "target": target,
        "candidates": pd.DataFrame(rows),
        "n_candidates": len(rows),
        "target_profile": tgt_median.round(2).to_dict(),
        "model_drivers": coef.head(6).round(3).to_dict(),
        "threshold": threshold,
    }
