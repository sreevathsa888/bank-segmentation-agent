"""Visualization Tool - static PNGs so CLI, API and Streamlit all share one renderer."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ..config import PLOTS_DIR

PALETTE = {"Priority": "#1b5e20", "Regular": "#1565c0", "Dormant": "#b71c1c"}
FALLBACK = ["#1b5e20", "#1565c0", "#b71c1c", "#ef6c00", "#6a1b9a", "#00838f", "#4e342e"]


def _colors(names):
    extra = iter(FALLBACK)
    return [PALETTE.get(n, next(extra)) for n in names]


def segment_sizes(labels: pd.Series, path=None):
    path = path or PLOTS_DIR / "segment_sizes.png"
    vc = labels.value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(vc.index, vc.values, color=_colors(vc.index))
    for i, v in enumerate(vc.values):
        ax.text(i, v, f"{v:,}\n({v/vc.sum()*100:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_title("Customers per segment")
    ax.set_ylabel("customers")
    ax.margins(y=0.15)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return str(path)


def balance_vs_activity(f, labels, path=None):
    path = path or PLOTS_DIR / "balance_vs_activity.png"
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, sub in f.groupby(labels.values):
        ax.scatter(sub["txn_freq_per_month"], sub["avg_monthly_balance"], s=12, alpha=0.55,
                   label=name, color=_colors([name])[0])
    ax.set_yscale("log")
    ax.set_xlabel("transactions per month"); ax.set_ylabel("avg monthly balance (log)")
    ax.set_title("Segments in the balance x activity plane"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return str(path)


def pca_scatter(X, labels, path=None):
    path = path or PLOTS_DIR / "pca_clusters.png"
    p = PCA(n_components=2, random_state=42).fit(X)
    Z = p.transform(X)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name in pd.unique(labels):
        m = labels.values == name
        ax.scatter(Z[m, 0], Z[m, 1], s=12, alpha=0.6, label=name, color=_colors([name])[0])
    ax.set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]*100:.0f}% var)")
    ax.set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]*100:.0f}% var)")
    ax.set_title("Cluster separation (PCA projection)"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return str(path)


def correlation_heatmap(f, path=None):
    path = path or PLOTS_DIR / "correlation_heatmap.png"
    num = f.select_dtypes(include=np.number)
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=7)
    fig.colorbar(im, shrink=0.8); ax.set_title("Feature correlation matrix")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return str(path)


def segment_profile_bars(f, labels, path=None):
    path = path or PLOTS_DIR / "segment_profiles.png"
    cols = ["avg_monthly_balance", "txn_freq_per_month", "avg_txn_amount",
            "recency_days", "digital_ratio", "num_products"]
    cols = [c for c in cols if c in f.columns]
    prof = f.assign(seg=labels.values).groupby("seg")[cols].mean()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, c in zip(axes.ravel(), cols):
        ax.bar(prof.index, prof[c], color=_colors(prof.index))
        ax.set_title(c, fontsize=9); ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Segment profiles across key behaviours")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return str(path)


def make_all_plots(f, labels, X=None) -> list[str]:
    paths = [segment_sizes(labels), balance_vs_activity(f, labels),
             segment_profile_bars(f, labels), correlation_heatmap(f)]
    if X is not None:
        paths.append(pca_scatter(X, labels))
    return paths
