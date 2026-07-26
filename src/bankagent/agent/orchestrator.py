"""Agent orchestrator - parses intent, plans the tool chain, executes, narrates.

State is cached across turns (features and segments are computed once), so a
conversation like:
    "segment customers ..."  ->  "on what basis were priority customers selected?"
    ->  "which regular customers can become priority?"
works exactly as described in the problem statement.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ..config import (PERSONAS_MD, RECOMMENDATIONS_CSV, SEGMENTS_CSV, SETTINGS,
                      UPGRADE_CSV, FEATURES_CSV)
from ..data.loader import load_customers, load_transactions
from ..tools import analytics, eda, evaluate, explain, features, recommend, segmentation, upgrade, visualize
from . import llm
from .prompts import INSIGHT_SYSTEM
from .router import Intent, parse_query


@dataclass
class AgentResponse:
    answer: str
    intent: str = "UNKNOWN"
    steps: list = field(default_factory=list)
    tables: dict = field(default_factory=dict)
    artifacts: list = field(default_factory=list)
    plots: list = field(default_factory=list)
    needs_input: str | None = None       # human-in-the-loop question

    def __str__(self) -> str:
        out = [self.answer]
        for name, tbl in self.tables.items():
            out.append(f"\n**{name}**\n\n{tbl.to_string()}")
        if self.artifacts:
            out.append("\nSaved: " + ", ".join(self.artifacts))
        return "\n".join(out)


class BankingAgent:
    def __init__(self, settings=SETTINGS, verbose: bool = True):
        self.s = settings
        self.verbose = verbose
        self.customers = self.transactions = None
        self.features: pd.DataFrame | None = None
        self.result: segmentation.SegmentationResult | None = None
        self.eda_report: dict | None = None
        self.steps: list[str] = []
        self.pending: Intent | None = None

    # ------------------------------------------------------------------ plumbing
    def _log(self, msg: str):
        self.steps.append(msg)
        if self.verbose:
            print(f"  [tool] {msg}")

    def ingest(self):
        if self.customers is None:
            self.customers = load_customers()
            self.transactions = load_transactions()
            self._log(f"DataLoader: {len(self.customers):,} customers, "
                      f"{len(self.transactions):,} transactions ingested and cleaned")
        return self.customers, self.transactions

    def run_eda(self):
        c, t = self.ingest()
        if self.eda_report is None:
            self.eda_report = eda.run_eda(c, t)
            self._log("EDATool: profiled missing values, distributions, correlations, outliers")
        return self.eda_report

    def build_features(self):
        if self.features is None:
            c, t = self.ingest()
            self.features = features.build_features(c, t)
            self.features.to_csv(FEATURES_CSV)
            recommend.fit_thresholds(self.features)   # catalogue adapts to this portfolio
            self._log(f"FeatureEngineeringTool: derived {self.features.shape[1]} customer-level "
                      f"features for {len(self.features):,} customers")
        return self.features

    def segment(self, method=None, k=None, force=False):
        f = self.build_features()
        if self.result is None or force:
            self.result = segmentation.segment_customers(f, method=method, k=k, s=self.s)
            self._log(f"SegmentationTool: method='{self.result.method}', "
                      f"k={self.result.k or self.result.labels.nunique()}, "
                      f"segments={sorted(self.result.labels.unique())}")
            self.export_segments()
        return self.result

    def export_segments(self) -> str:
        f, r = self.features, self.result
        out = f[["avg_monthly_balance", "max_monthly_balance", "txn_count", "txn_freq_per_month",
                 "avg_txn_amount", "recency_days", "digital_ratio", "num_products",
                 "credit_score", "annual_income"]].copy()
        out.insert(0, "segment", r.labels)
        if r.edge_cases is not None:
            out["is_edge_case"] = r.edge_cases["is_edge_case"]
            out["confidence"] = (1 - r.edge_cases["boundary_ratio"]).round(3)
        out.to_csv(SEGMENTS_CSV)
        self._log(f"Export: {SEGMENTS_CSV.name} written ({len(out):,} rows)")
        return str(SEGMENTS_CSV)

    def context(self) -> dict:
        return {"segments": sorted(self.result.labels.unique()) if self.result else
                list(self.s.segment_names),
                "columns": list(self.features.columns) if self.features is not None else []}

    def narrate(self, facts: str, question: str) -> str:
        """LLM polish when a key is available; the deterministic text is already complete."""
        txt = llm.complete(INSIGHT_SYSTEM, f"Question: {question}\n\nComputed facts:\n{facts}")
        return txt.strip() if txt else ""

    # ------------------------------------------------------------------ entry point
    def ask(self, query: str) -> AgentResponse:
        self.steps = []
        if self.pending is not None:                      # answering a clarification
            merged = self.pending
            follow = parse_query(query, self.context())
            merged.params.update({k: v for k, v in follow.params.items() if v})
            merged.missing = [m for m in merged.missing if m not in merged.params]
            intent, self.pending = merged, None
        else:
            intent = parse_query(query, self.context())

        self._log(f"Router: intent={intent.intent} params={intent.params} ({intent.source})")

        if intent.missing:
            self.pending = intent
            q = ("I need one more detail before I can answer: **"
                 + ", ".join(intent.missing) + "**. "
                 + _clarify_hint(intent.missing, self.features))
            return AgentResponse(answer=q, intent=intent.intent, steps=self.steps, needs_input=q)

        handler = {
            "EDA": self._h_eda, "SEGMENT": self._h_segment, "EXPLAIN": self._h_explain,
            "AGGREGATE": self._h_aggregate, "RECOMMEND": self._h_recommend,
            "UPGRADE": self._h_upgrade, "EVALUATE": self._h_evaluate,
            "VISUALIZE": self._h_visualize, "PERSONA": self._h_persona,
            "RETENTION": self._h_retention,
        }.get(intent.intent, self._h_unknown)
        return handler(query, intent)

    # ------------------------------------------------------------------ handlers
    def _h_eda(self, q, i):
        rep = self.run_eda()
        md = eda.eda_markdown(rep)
        return AgentResponse(answer=md, intent="EDA", steps=self.steps,
                             tables={"Numeric summary": rep["numeric_summary"]})

    def _h_segment(self, q, i):
        self.run_eda()
        r = self.segment(method=i.get("method"), k=i.get("k"), force=True)
        summary = r.summary()
        prof = analytics.segment_profile(self.features, r.labels)
        lines = [f"Segmented **{len(r.labels):,} customers** into **{r.labels.nunique()} groups** "
                 f"using the `{r.method}` strategy.", ""]
        lines.append("**How the pipeline ran**")
        for s in self.steps:
            lines.append(f"1. {s}")
        lines.append("")
        for seg in summary.index:
            sub = self.features[r.labels.values == seg]
            lines.append(f"- **{seg}** - {len(sub):,} customers "
                         f"({len(sub)/len(self.features)*100:.1f}%), "
                         f"avg balance Rs {sub['avg_monthly_balance'].mean():,.0f}, "
                         f"{sub['txn_freq_per_month'].mean():.1f} txns/month")
        if r.edge_cases is not None:
            n = int(r.edge_cases["is_edge_case"].sum())
            lines.append(f"\n{n} customers ({n/len(r.labels)*100:.1f}%) sit close to a segment "
                         "boundary and are flagged `is_edge_case=True` in the CSV for manual review.")
        lines.append(f"\nCSV written to `{SEGMENTS_CSV}`.")
        extra = self.narrate("\n".join(lines) + "\n" + prof.to_string(), q)
        if extra:
            lines += ["", "---", extra]
        return AgentResponse("\n".join(lines), "SEGMENT", self.steps,
                             {"Segment sizes": summary, "Segment profile": prof},
                             [str(SEGMENTS_CSV)])

    def _h_explain(self, q, i):
        r = self.segment()
        cid = i.get("customer_id")
        if cid:
            e = explain.explain_customer(self.features, r.labels, cid)
            if "error" in e:
                return AgentResponse(e["error"], "EXPLAIN", self.steps)
            L = [f"**{cid}** was placed in **{e['segment']}**.", "", "**Decision path**"]
            L += [f"{n}. {p}" for n, p in enumerate(e["decision_path"], 1)]
            L += ["", "**Top drivers vs the customer base**"]
            for d in e["top_drivers"]:
                L.append(f"- `{d['feature']}` = {d['value']:,} vs base average "
                         f"{d['population_avg']:,} (z = {d['z_score']})")
            L.append(f"\nSurrogate-tree fidelity: {e['surrogate_fidelity']*100:.1f}%")
            self._log("ExplainabilityTool: local explanation (decision path + z-score drivers)")
            return AgentResponse("\n".join(L), "EXPLAIN", self.steps)

        segs = i.get("segments") or [self._default_segment(r)]
        sur = explain.surrogate_rules(self.features, r.labels)
        self._log("ExplainabilityTool: surrogate decision tree + per-segment driver z-scores")
        L = []
        if r.method in ("rules", "hybrid"):
            L += ["**Explicit rules applied**", ""]
            for seg in segs:
                for rule in r.rules.get(seg, []):
                    L.append(f"- {seg}: `{rule}`")
            L.append("")
        for seg in segs:
            e = explain.explain_segment(self.features, r.labels, seg)
            if "error" in e:
                L.append(f"Segment `{seg}` not found. Available: {e['available']}")
                continue
            L.append(f"**{seg}** ({e['size']:,} customers, {e['share_pct']}%) - "
                     "distinguishing features:")
            for d in e["drivers"]:
                L.append(f"- `{d['feature']}`: {d['segment_avg']:,} vs base {d['population_avg']:,} "
                         f"({d['direction']} average, z = {d['z_score']})")
            L.append("")
        L += ["**Learned rules (depth-3 surrogate tree, "
              f"fidelity {sur['fidelity']*100:.1f}%)**", "```", sur["rules_text"].strip(), "```"]
        return AgentResponse("\n".join(L), "EXPLAIN", self.steps,
                             {"Feature importance": sur["feature_importance"].head(8).to_frame("importance")})

    def _h_aggregate(self, q, i):
        r = self.segment()
        metric = i.get("metric") or analytics.resolve_metric(q, self.features.columns)
        agg = i.get("agg", "mean")
        if not metric:
            self.pending = Intent("AGGREGATE", i.params, ["metric"])
            msg = ("Which metric should I aggregate? e.g. `avg_txn_amount`, "
                   "`avg_monthly_balance`, `txn_freq_per_month`, `num_products`.")
            return AgentResponse(msg, "AGGREGATE", self.steps, needs_input=msg)
        tbl = analytics.aggregate(self.features, r.labels, metric, agg, i.get("segments"))
        self._log(f"AnalyticsTool: {agg}({metric}) grouped by segment")
        col = tbl.columns[0]
        L = [f"**{agg.title()} of `{metric}` by segment**", ""]
        for seg, row in tbl.iterrows():
            L.append(f"- **{seg}**: {row[col]:,.2f}  (n = {int(row['customers']):,})")
        if len(tbl) > 1:
            hi, lo = tbl[col].idxmax(), tbl[col].idxmin()
            ratio = tbl[col].max() / max(abs(tbl[col].min()), 1e-9)
            L.append(f"\n{hi} customers run **{ratio:.1f}x** the {lo} level on this metric.")
        return AgentResponse("\n".join(L), "AGGREGATE", self.steps, {"Result": tbl})

    def _h_recommend(self, q, i):
        r = self.segment()
        cid = i.get("customer_id")
        if cid and cid in self.features.index:
            recs = recommend.recommend_for_customer(self.features.loc[cid], r.labels.loc[cid])
            self._log("RecommendationTool: scored the eligible catalogue for one customer")
            L = [f"**Next best offers for {cid}** (segment: {r.labels.loc[cid]})", ""]
            for n, rec in enumerate(recs, 1):
                L.append(f"{n}. **{rec['product']}** ({rec['family']}, score {rec['score']}) - {rec['reason']}")
            return AgentResponse("\n".join(L), "RECOMMEND", self.steps)

        segs = i.get("segments") or sorted(r.labels.unique())
        L = []
        for seg in segs:
            out = recommend.recommend_for_segment(self.features, r.labels, seg)
            if "error" in out:
                continue
            L.append(f"### {seg} ({out['segment_size']:,} customers)")
            for n, p in enumerate(out["products"], 1):
                L.append(f"{n}. **{p['product']}** - eligible for {p['coverage_pct']}% of the segment "
                         f"(avg score {p['avg_score']}). {p['reason']}")
            L.append(f"\n*Go-to-market:* {out['strategy']}\n")
        tbl = recommend.recommend_table(self.features, r.labels)
        tbl.to_csv(RECOMMENDATIONS_CSV, index=False)
        self._log(f"RecommendationTool: {len(tbl):,} customer-product offers written to "
                  f"{RECOMMENDATIONS_CSV.name}")
        return AgentResponse("\n".join(L), "RECOMMEND", self.steps,
                             {"Offer mix": tbl.groupby(["segment", "product"]).size()
                              .rename("customers").reset_index()
                              .sort_values("customers", ascending=False).head(12)},
                             [str(RECOMMENDATIONS_CSV)])

    def _h_upgrade(self, q, i):
        r = self.segment()
        src, tgt = i.get("source", "Regular"), i.get("target", "Priority")
        if src == tgt:
            src, tgt = "Regular", "Priority"
        out = upgrade.upgrade_candidates(self.features, r.labels, src, tgt, top_n=25)
        if "error" in out:
            return AgentResponse(out["error"], "UPGRADE", self.steps)
        cand = out["candidates"]
        cand.to_csv(UPGRADE_CSV, index=False)
        self._log(f"UpgradeTool: logistic propensity model, {out['n_candidates']} "
                  f"{src} customers above threshold {out['threshold']}")
        L = [f"**{out['n_candidates']} {src} customers** have a realistic path to **{tgt}** "
             f"(propensity >= {out['threshold']}).", "",
             f"*{tgt} benchmark:* " + ", ".join(f"{k} {v:,.1f}" for k, v in out["target_profile"].items()),
             "", "**Top candidates**"]
        for _, row in cand.head(8).iterrows():
            L.append(f"- `{row.customer_id}` (p = {row.upgrade_propensity}) - "
                     f"balance Rs {row.avg_monthly_balance:,.0f}, "
                     f"{row.txn_freq_per_month} txns/mo. Gap: {row.biggest_gaps}")
        L += ["", "**What to do**"]
        acts = sorted({a.strip() for s in cand["recommended_actions"].head(10)
                       for a in str(s).split("|") if a.strip()})
        L += [f"- {a}" for a in acts[:6]]
        L.append(f"\nFull list: `{UPGRADE_CSV}`")
        return AgentResponse("\n".join(L), "UPGRADE", self.steps,
                             {"Candidates": cand.head(15)}, [str(UPGRADE_CSV)])

    def _h_evaluate(self, q, i):
        r = self.segment()
        m = evaluate.evaluate_segmentation(self.features, r)
        self._log("EvaluationTool: silhouette / Davies-Bouldin / Calinski-Harabasz / "
                  "bootstrap ARI / surrogate fidelity")
        L = ["**Segmentation quality**", ""]
        for k in ["silhouette", "davies_bouldin", "calinski_harabasz",
                  "stability_ari_bootstrap", "surrogate_tree_fidelity",
                  "external_ari_vs_ground_truth", "edge_case_pct",
                  "rule_vs_ml_disagreement_pct"]:
            if k in m:
                L.append(f"- `{k}`: {m[k]}")
        L += ["", "**Segment balance**"]
        for k, v in m["segment_share_pct"].items():
            L.append(f"- {k}: {v}% ({m['segment_sizes'][k]:,} customers)")
        L += ["", m["interpretation"]]
        return AgentResponse("\n".join(L), "EVALUATE", self.steps,
                             {"Top features": pd.Series(m["top_features"]).to_frame("importance")})

    def _h_visualize(self, q, i):
        r = self.segment()
        paths = visualize.make_all_plots(self.features, r.labels, r.X)
        self._log(f"VisualizationTool: {len(paths)} charts rendered")
        return AgentResponse("Charts rendered:\n" + "\n".join(f"- `{p}`" for p in paths),
                             "VISUALIZE", self.steps, plots=paths, artifacts=paths)

    def _h_persona(self, q, i):
        r = self.segment()
        segs = i.get("segments") or sorted(r.labels.unique())
        cards = [explain.persona_card(self.features, r.labels, s) for s in segs]
        for s in segs:
            cards.append("")
            cards.append(f"**Retention plays for {s}**")
            cards += [f"- {a}" for a in recommend.retention_actions(s)]
        md = "## Customer personas\n\n" + "\n\n".join(cards)
        PERSONAS_MD.write_text(md, encoding="utf-8")
        self._log(f"PersonaTool: {len(segs)} persona cards written to {PERSONAS_MD.name}")
        return AgentResponse(md, "PERSONA", self.steps, artifacts=[str(PERSONAS_MD)])

    def _h_retention(self, q, i):
        r = self.segment()
        segs = i.get("segments") or sorted(r.labels.unique())
        L = []
        for s in segs:
            L.append(f"### Retaining {s}")
            L += [f"- {a}" for a in recommend.retention_actions(s)]
            L.append("")
        return AgentResponse("\n".join(L), "RETENTION", self.steps)

    def _h_unknown(self, q, i):
        msg = ("I can help with: exploratory analysis, segmenting the customer base, "
               "explaining why a customer sits in a segment, aggregate metrics per segment, "
               "cross-sell recommendations, upgrade candidates, model evaluation, personas, "
               "retention plays and charts.\n\nTry: *\"Segment customers into priority, regular "
               "and dormant based on balance and transaction frequency\"*.")
        return AgentResponse(msg, "UNKNOWN", self.steps, needs_input=msg)

    @staticmethod
    def _default_segment(r) -> str:
        return "Priority" if "Priority" in set(r.labels) else sorted(set(r.labels))[0]


def _clarify_hint(missing, features) -> str:
    if "metric" in missing:
        cols = list(features.columns)[:8] if features is not None else ["avg_txn_amount"]
        return "Available metrics include: " + ", ".join(f"`{c}`" for c in cols)
    return "Please specify it and I will continue."
