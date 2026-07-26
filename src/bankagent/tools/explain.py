"""Explainability Tool - why does this customer sit in this segment?

Two complementary views:
  1. Global  : a shallow surrogate decision tree fitted on the cluster labels,
               converted into human-readable IF/THEN rules (+ fidelity score).
  2. Local   : per-customer z-score deviation from the population, ranked, so the
               top drivers can be read like a SHAP-style contribution list.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from .features import CLUSTER_FEATURES


def _matrix(f: pd.DataFrame, cols=None):
    cols = cols or [c for c in CLUSTER_FEATURES if c in f.columns]
    return f[cols], cols


def surrogate_rules(f: pd.DataFrame, labels: pd.Series, max_depth: int = 3) -> dict:
    X, cols = _matrix(f)
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=25, random_state=42).fit(X, labels)
    fidelity = float((tree.predict(X) == labels.values).mean())
    return {
        "rules_text": export_text(tree, feature_names=list(cols), decimals=1),
        "fidelity": round(fidelity, 4),
        "feature_importance": (pd.Series(tree.feature_importances_, index=cols)
                               .sort_values(ascending=False).round(4)),
        "tree": tree,
        "cols": cols,
    }


def explain_segment(f: pd.DataFrame, labels: pd.Series, segment: str, top_n: int = 6) -> dict:
    X, cols = _matrix(f)
    pop_mu, pop_sd = X.mean(), X.std().replace(0, 1e-9)
    seg = X[labels.values == segment]
    if seg.empty:
        return {"segment": segment, "error": "segment not found",
                "available": sorted(labels.unique().tolist())}
    z = ((seg.mean() - pop_mu) / pop_sd).sort_values(key=np.abs, ascending=False)
    drivers = [{
        "feature": k,
        "segment_avg": round(float(seg[k].mean()), 2),
        "population_avg": round(float(pop_mu[k]), 2),
        "z_score": round(float(v), 2),
        "direction": "above" if v > 0 else "below",
    } for k, v in z.head(top_n).items()]
    return {"segment": segment, "size": int(len(seg)),
            "share_pct": round(len(seg) / len(X) * 100, 1), "drivers": drivers}


def explain_customer(f: pd.DataFrame, labels: pd.Series, customer_id: str, top_n: int = 5) -> dict:
    if customer_id not in f.index:
        return {"error": f"{customer_id} not found"}
    X, cols = _matrix(f)
    seg = labels.loc[customer_id]
    pop_mu, pop_sd = X.mean(), X.std().replace(0, 1e-9)
    row = X.loc[customer_id]
    z = ((row - pop_mu) / pop_sd).sort_values(key=np.abs, ascending=False)

    sur = surrogate_rules(f, labels)
    tree, tcols = sur["tree"], sur["cols"]
    node_idx = tree.decision_path(X.loc[[customer_id]]).indices
    t = tree.tree_
    path = []
    for n in node_idx:
        if t.children_left[n] == -1:
            continue
        feat, thr = tcols[t.feature[n]], t.threshold[n]
        went_left = X.loc[customer_id, feat] <= thr
        path.append(f"{feat} {'<=' if went_left else '>'} {thr:,.1f}  "
                    f"(actual {X.loc[customer_id, feat]:,.1f})")

    return {
        "customer_id": customer_id, "segment": seg,
        "decision_path": path,
        "top_drivers": [{"feature": k, "value": round(float(row[k]), 2),
                         "population_avg": round(float(pop_mu[k]), 2),
                         "z_score": round(float(v), 2)} for k, v in z.head(top_n).items()],
        "surrogate_fidelity": sur["fidelity"],
    }


def persona_card(f: pd.DataFrame, labels: pd.Series, segment: str) -> str:
    e = explain_segment(f, labels, segment)
    if "error" in e:
        return f"Segment `{segment}` not found."
    sub = f[labels.values == segment]
    L = [f"### {segment}  -  {e['size']:,} customers ({e['share_pct']}%)", ""]
    L.append(f"- Avg monthly balance: Rs {sub['avg_monthly_balance'].mean():,.0f}")
    L.append(f"- Transactions / month: {sub['txn_freq_per_month'].mean():.1f}")
    L.append(f"- Avg ticket size: Rs {sub['avg_txn_amount'].mean():,.0f}")
    L.append(f"- Days since last activity: {sub['recency_days'].mean():.0f}")
    L.append(f"- Digital channel share: {sub['digital_ratio'].mean()*100:.0f}%")
    L.append(f"- Products held: {sub['num_products'].mean():.1f} | "
             f"Credit score: {sub['credit_score'].mean():.0f} | "
             f"Median age: {sub['age'].median():.0f}")
    L.append("")
    L.append("**What makes this segment distinct**")
    for d in e["drivers"][:4]:
        L.append(f"- `{d['feature']}` is {d['direction']} the base average "
                 f"({d['segment_avg']:,} vs {d['population_avg']:,}, z={d['z_score']})")
    return "\n".join(L)
