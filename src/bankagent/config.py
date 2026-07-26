"""Central paths + tunable settings (loaded from config/config.yaml when present)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT / "config" / "config.yaml"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"

for _p in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR, PLOTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)


def _load_yaml() -> dict:
    if yaml is None or not CONFIG_FILE.exists():
        return {}
    with open(CONFIG_FILE, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@dataclass
class Settings:
    # data
    n_customers: int = 2000
    months: int = 12
    random_seed: int = 42
    # segmentation
    method: str = "hybrid"
    k: int | None = 3
    k_search: tuple = (3, 7)
    priority_balance_quantile: float = 0.75
    priority_txn_quantile: float = 0.60
    dormant_recency_days: int = 90
    dormant_txn_per_month: float = 1.0
    edge_case_silhouette: float = 0.05
    # recommendation
    top_n_products: int = 3
    upgrade_probability_threshold: float = 0.35
    # llm
    model: str = "llama-3.3-70b-versatile"
    max_tokens: int = 1200
    segment_names: tuple = ("Priority", "Regular", "Dormant")

    @classmethod
    def load(cls) -> "Settings":
        cfg = _load_yaml()
        s = cls()
        d, seg, rec, llm = (cfg.get("data", {}), cfg.get("segmentation", {}),
                            cfg.get("recommendation", {}), cfg.get("llm", {}))
        s.n_customers = d.get("n_customers", s.n_customers)
        s.months = d.get("months", s.months)
        s.random_seed = d.get("random_seed", s.random_seed)
        s.method = seg.get("method", s.method)
        s.k = seg.get("k", s.k)
        s.k_search = tuple(seg.get("k_search", s.k_search))
        s.priority_balance_quantile = seg.get("priority_balance_quantile", s.priority_balance_quantile)
        s.priority_txn_quantile = seg.get("priority_txn_quantile", s.priority_txn_quantile)
        s.dormant_recency_days = seg.get("dormant_recency_days", s.dormant_recency_days)
        s.dormant_txn_per_month = seg.get("dormant_txn_per_month", s.dormant_txn_per_month)
        s.edge_case_silhouette = seg.get("edge_case_silhouette", s.edge_case_silhouette)
        s.top_n_products = rec.get("top_n_products", s.top_n_products)
        s.upgrade_probability_threshold = rec.get("upgrade_probability_threshold", s.upgrade_probability_threshold)
        s.model = os.getenv("LLM_MODEL", llm.get("model", s.model))
        s.max_tokens = llm.get("max_tokens", s.max_tokens)
        return s

    @property
    def llm_enabled(self) -> bool:
        from .agent import llm as _llm
        return _llm.available()


SETTINGS = Settings.load()

CUSTOMERS_CSV = RAW_DIR / "customers.csv"
TRANSACTIONS_CSV = RAW_DIR / "transactions.csv"
FEATURES_CSV = PROCESSED_DIR / "customer_features.csv"
SEGMENTS_CSV = OUTPUT_DIR / "customer_segments.csv"
PERSONAS_MD = OUTPUT_DIR / "personas.md"
METRICS_JSON = OUTPUT_DIR / "evaluation_metrics.json"
RECOMMENDATIONS_CSV = OUTPUT_DIR / "recommendations.csv"
UPGRADE_CSV = OUTPUT_DIR / "upgrade_candidates.csv"
