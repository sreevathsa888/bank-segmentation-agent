"""Natural-language intent router.

Tries the LLM first (when ANTHROPIC_API_KEY is set) and falls back to a
deterministic keyword+regex router, so the demo never depends on the network.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..tools.analytics import AGG_ALIASES, METRIC_ALIASES
from . import llm
from .prompts import ROUTER_SYSTEM

INTENTS = ["EDA", "SEGMENT", "EXPLAIN", "AGGREGATE", "RECOMMEND", "UPGRADE",
           "EVALUATE", "VISUALIZE", "PERSONA", "RETENTION", "UNKNOWN"]

KEYWORDS = {
    "EDA": ["eda", "missing", "null", "distribution", "correlat", "describe the data",
            "explore", "data quality", "how many rows", "dataset", "outlier", "skew"],
    "SEGMENT": ["segment", "cluster", "group customers", "divide", "bucket", "classify customers"],
    "EXPLAIN": ["why", "on what basis", "explain", "reason", "rules used", "how did you decide",
                "basis were", "which features", "driver"],
    "AGGREGATE": ["average", "avg", "mean", "median", "total", "sum", "how much", "compare",
                  "count of", "what is the"],
    "RECOMMEND": ["recommend", "cross-sell", "cross sell", "up-sell", "upsell", "offer",
                  "product", "pitch", "next best"],
    "UPGRADE": ["convert", "upgrade", "move up", "potential", "can become", "promote",
                "transition", "graduate"],
    "EVALUATE": ["evaluat", "accuracy", "silhouette", "how good", "validate", "metric",
                 "performance of the model", "score of the model"],
    "VISUALIZE": ["plot", "chart", "graph", "visual", "show me a", "dashboard"],
    "PERSONA": ["persona", "profile", "describe each", "characteristics", "who are the",
                "summary of segments"],
    "RETENTION": ["retention", "retain", "churn", "win back", "winback", "loyalty"],
}

SEGMENT_WORDS = ["priority", "regular", "dormant", "premium", "vip"]


@dataclass
class Intent:
    intent: str = "UNKNOWN"
    params: dict = field(default_factory=dict)
    missing: list = field(default_factory=list)
    rationale: str = ""
    source: str = "rules"

    def get(self, key, default=None):
        v = self.params.get(key, default)
        return default if v in (None, [], "") else v


def _rule_route(q: str) -> Intent:
    t = q.lower()
    scores = {i: sum(1 for kw in kws if kw in t) for i, kws in KEYWORDS.items()}
    # a metric word plus an aggregation word is a strong AGGREGATE signal
    if any(a in t for a in AGG_ALIASES) and any(m in t for m in METRIC_ALIASES):
        scores["AGGREGATE"] += 2
    if re.search(r"\bcust\d+\b", t, re.I):
        scores["EXPLAIN"] += 1
    if t.strip().startswith("why") or "on what basis" in t:
        scores["EXPLAIN"] += 2
    if "convert" in t or "can be converted" in t:
        scores["UPGRADE"] += 2

    # tie-break towards the more specific intent, not the first key in the dict
    priority = {name: i for i, name in enumerate(
        ["UPGRADE", "EXPLAIN", "PERSONA", "RETENTION", "EVALUATE", "RECOMMEND",
         "VISUALIZE", "AGGREGATE", "EDA", "SEGMENT"])}
    intent = max(scores, key=lambda k: (scores[k], -priority.get(k, 99)))
    if scores[intent] == 0:
        intent = "UNKNOWN"

    params: dict = {}
    segs = sorted((s for s in SEGMENT_WORDS if s in t), key=t.index)
    segs = [s.title() for s in segs]                      # keep the user's own order
    if segs:
        params["segments"] = segs
    m = re.search(r"(cust\d{3,})", q, re.I)
    if m:
        params["customer_id"] = m.group(1).upper()
    hits = [(alias, col) for alias, col in METRIC_ALIASES.items() if alias in t]
    if hits:                                              # longest alias wins
        params["metric"] = max(hits, key=lambda kv: len(kv[0]))[1]
    if "size" in t and "transaction" in t:                # 'average size of transactions'
        params["metric"] = "avg_txn_amount"
    for alias, fn in AGG_ALIASES.items():
        if re.search(rf"\b{alias}\b", t):
            params["agg"] = fn
            break
    m = re.search(r"\b(\d+)\s*(?:segments|clusters|groups)\b", t)
    if m:
        params["k"] = int(m.group(1))
    if intent == "UPGRADE":
        params.setdefault("source", segs[0] if segs else "Regular")
        params.setdefault("target", segs[1] if len(segs) > 1 else "Priority")
    if "rule" in t and "ml" not in t:
        params["method"] = "rules"
    if "kmeans" in t or "k-means" in t or "clustering model" in t:
        params["method"] = "ml"

    missing = []
    if intent == "AGGREGATE" and "metric" not in params:
        missing.append("metric")
    return Intent(intent=intent, params=params, missing=missing,
                  rationale=f"keyword match ({scores[intent]} hits)", source="rules")


def parse_query(query: str, context: dict | None = None) -> Intent:
    ctx = context or {}
    payload = (f"Available segments: {ctx.get('segments', ['Priority', 'Regular', 'Dormant'])}\n"
               f"Available feature columns: {ctx.get('columns', [])}\n\n"
               f"User question: {query}")
    data = llm.complete_json(ROUTER_SYSTEM, payload)
    if data and data.get("intent") in INTENTS:
        base = _rule_route(query)
        params = {k: v for k, v in (data.get("params") or {}).items() if v not in (None, [], "")}
        merged = {**base.params, **params}
        return Intent(intent=data["intent"], params=merged,
                      missing=data.get("missing") or base.missing,
                      rationale=data.get("rationale", ""), source="llm")
    return _rule_route(query)
