"""Model Evaluation Tool - internal validity, stability and surrogate fidelity."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)

from ..config import METRICS_JSON, SETTINGS


def evaluate_segmentation(f: pd.DataFrame, result, save: bool = True) -> dict:
    from .explain import surrogate_rules

    labels = result.labels
    codes = pd.Categorical(labels).codes
    m: dict = {"method": result.method, "k": int(result.k or labels.nunique())}

    if result.X is not None and len(set(codes)) > 1:
        X = result.X
        m["silhouette"] = round(float(silhouette_score(X, codes)), 4)
        m["davies_bouldin"] = round(float(davies_bouldin_score(X, codes)), 4)
        m["calinski_harabasz"] = round(float(calinski_harabasz_score(X, codes)), 1)
        m["stability_ari_bootstrap"] = _stability(X, m["k"])
        m["k_search_scores"] = result.metrics.get("k_search_scores", {})

    sur = surrogate_rules(f, labels)
    m["surrogate_tree_fidelity"] = sur["fidelity"]
    m["top_features"] = sur["feature_importance"].head(6).to_dict()

    sizes = labels.value_counts()
    m["segment_sizes"] = sizes.to_dict()
    m["segment_share_pct"] = (sizes / sizes.sum() * 100).round(1).to_dict()
    m["balance_ratio_largest_smallest"] = round(float(sizes.max() / max(sizes.min(), 1)), 2)

    if result.edge_cases is not None:
        m["edge_cases"] = int(result.edge_cases["is_edge_case"].sum())
        m["edge_case_pct"] = round(float(result.edge_cases["is_edge_case"].mean() * 100), 2)
    if result.disagreements is not None:
        m["rule_vs_ml_disagreement_pct"] = round(len(result.disagreements) / len(labels) * 100, 2)

    if "latent_type" in f.columns:      # only available on the synthetic dataset
        truth = f["latent_type"].str.title().values
        m["external_ari_vs_ground_truth"] = round(float(adjusted_rand_score(truth, labels.values)), 4)
        m["accuracy_vs_ground_truth"] = round(float((truth == labels.values).mean()), 4)

    m["interpretation"] = _interpret(m)
    if save:
        METRICS_JSON.write_text(json.dumps(_jsonable(m), indent=2), encoding="utf-8")
    return m


def _stability(X, k, n_boot: int = 5, frac: float = 0.8) -> float:
    rng = np.random.default_rng(SETTINGS.random_seed)
    base = KMeans(n_clusters=k, n_init=10, random_state=SETTINGS.random_seed).fit(X)
    scores = []
    for i in range(n_boot):
        idx = rng.choice(len(X), size=int(frac * len(X)), replace=False)
        km = KMeans(n_clusters=k, n_init=10, random_state=100 + i).fit(X[idx])
        scores.append(adjusted_rand_score(base.labels_[idx], km.labels_))
    return round(float(np.mean(scores)), 4)


def _interpret(m: dict) -> str:
    s = m.get("silhouette")
    parts = []
    if s is not None:
        q = "strong" if s > 0.5 else "reasonable" if s > 0.3 else "weak but usable"
        parts.append(f"Silhouette {s} indicates {q} separation between segments.")
    if m.get("stability_ari_bootstrap") is not None:
        parts.append(f"Bootstrap ARI {m['stability_ari_bootstrap']} shows the clusters are "
                     f"{'stable' if m['stability_ari_bootstrap'] > 0.7 else 'moderately stable'} "
                     "under resampling.")
    parts.append(f"A depth-3 surrogate tree reproduces {m['surrogate_tree_fidelity']*100:.1f}% "
                 "of the assignments, so the segmentation is explainable with simple rules.")
    if "external_ari_vs_ground_truth" in m:
        parts.append(f"Against the held-out behavioural archetypes, ARI is "
                     f"{m['external_ari_vs_ground_truth']}.")
    return " ".join(parts)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o
