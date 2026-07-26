"""Segmentation Tool - transparent rules, KMeans clustering, or a hybrid of both."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

from ..config import SETTINGS
from .features import scale_matrix


@dataclass
class SegmentationResult:
    labels: pd.Series                 # customer_id -> segment name
    method: str
    feature_cols: list = field(default_factory=list)
    rules: dict = field(default_factory=dict)
    model: object = None
    scaler: object = None
    X: np.ndarray = None
    k: int = 0
    metrics: dict = field(default_factory=dict)
    edge_cases: pd.DataFrame = None
    disagreements: pd.Index = None

    def summary(self) -> pd.DataFrame:
        return (self.labels.value_counts()
                .rename_axis("segment").to_frame("customers")
                .assign(share_pct=lambda d: (d.customers / d.customers.sum() * 100).round(1)))


# ----------------------------------------------------------------------------- rules
def rule_segments(f: pd.DataFrame, s=SETTINGS) -> tuple[pd.Series, dict]:
    bal_hi = f["avg_monthly_balance"].quantile(s.priority_balance_quantile)
    txn_hi = f["txn_freq_per_month"].quantile(s.priority_txn_quantile)

    dormant = (f["recency_days"] > s.dormant_recency_days) | (f["txn_freq_per_month"] < s.dormant_txn_per_month)
    priority = (~dormant) & (f["avg_monthly_balance"] >= bal_hi) & (f["txn_freq_per_month"] >= txn_hi)

    labels = pd.Series("Regular", index=f.index, name="segment")
    labels[priority] = "Priority"
    labels[dormant] = "Dormant"

    rules = {
        "Priority": [f"avg_monthly_balance >= {bal_hi:,.2f} "
                     f"(P{int(s.priority_balance_quantile*100)} of the base)",
                     f"txn_freq_per_month >= {txn_hi:.2f} "
                     f"(P{int(s.priority_txn_quantile*100)} of the base)",
                     f"recency_days <= {s.dormant_recency_days}"],
        "Dormant": [f"recency_days > {s.dormant_recency_days} "
                    f"OR txn_freq_per_month < {s.dormant_txn_per_month}"],
        "Regular": ["everything that is neither Priority nor Dormant"],
        "thresholds": {"balance_cut": float(bal_hi), "txn_freq_cut": float(txn_hi),
                       "dormant_recency_days": s.dormant_recency_days},
    }
    return labels, rules


# ----------------------------------------------------------------------------- ml
def _best_k(X, lo, hi, seed):
    scores = {}
    for k in range(lo, hi + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        scores[k] = silhouette_score(X, km.labels_)
    return max(scores, key=scores.get), scores


def ml_segments(f: pd.DataFrame, k: int | None = None, s=SETTINGS):
    X, cols, scaler = scale_matrix(f)
    search = {}
    if k is None:
        k, search = _best_k(X, s.k_search[0], s.k_search[1], s.random_seed)
    km = KMeans(n_clusters=k, n_init=10, random_state=s.random_seed).fit(X)

    # order clusters by a value+activity composite so names are meaningful
    tmp = f.assign(_c=km.labels_)
    z = lambda c: (tmp[c] - tmp[c].mean()) / (tmp[c].std() + 1e-9)
    tmp["_score"] = (z("avg_monthly_balance") + z("txn_freq_per_month")
                     + 0.5 * z("num_products") - z("recency_days"))
    order = tmp.groupby("_c")["_score"].mean().sort_values(ascending=False).index.tolist()

    if k == 3:
        names = list(SETTINGS.segment_names)                     # Priority, Regular, Dormant
    else:
        names = [f"Tier {i+1}" for i in range(k)]
        names[-1] = "Dormant"
    mapping = {c: names[i] for i, c in enumerate(order)}
    labels = pd.Series([mapping[c] for c in km.labels_], index=f.index, name="segment")

    sil = silhouette_samples(X, km.labels_)
    metrics = {"k": k, "silhouette": float(silhouette_score(X, km.labels_)),
               "k_search_scores": {int(a): round(float(b), 4) for a, b in search.items()}}
    return labels, dict(model=km, scaler=scaler, X=X, cols=cols, sil=sil,
                        mapping=mapping, metrics=metrics, k=k)


def detect_edge_cases(f, labels, sil, X, model, thresh) -> pd.DataFrame:
    d = model.transform(X)
    part = np.partition(d, 1, axis=1)
    ratio = part[:, 0] / (part[:, 1] + 1e-9)          # 1.0 => exactly on the boundary
    edge = pd.DataFrame({"segment": labels.values,
                         "silhouette": np.round(sil, 3),
                         "boundary_ratio": np.round(ratio, 3)}, index=f.index)
    edge["is_edge_case"] = (edge.silhouette < thresh) | (edge.boundary_ratio > 0.85)
    return edge


def segment_customers(f: pd.DataFrame, method: str | None = None,
                      k: int | None = None, s=SETTINGS) -> SegmentationResult:
    method = (method or s.method).lower()
    r_labels, rules = rule_segments(f, s)

    if method == "rules":
        return SegmentationResult(labels=r_labels, method="rules", rules=rules,
                                  feature_cols=list(f.columns))

    m_labels, aux = ml_segments(f, k if k is not None else s.k, s)
    edge = detect_edge_cases(f, m_labels, aux["sil"], aux["X"], aux["model"], s.edge_case_silhouette)
    disagree = f.index[(m_labels.values != r_labels.values)]

    labels = m_labels
    if method == "hybrid":
        # rules win on the two unambiguous extremes; ML keeps the middle nuance
        hard_dormant = (f["recency_days"] > s.dormant_recency_days) & (f["txn_freq_per_month"] < s.dormant_txn_per_month)
        labels = m_labels.copy()
        labels[hard_dormant] = "Dormant"

    return SegmentationResult(
        labels=labels, method=method, feature_cols=aux["cols"], rules=rules,
        model=aux["model"], scaler=aux["scaler"], X=aux["X"], k=aux["k"],
        metrics=aux["metrics"], edge_cases=edge, disagreements=disagree)
