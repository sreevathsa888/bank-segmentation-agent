"""End-to-end batch pipeline: ingest -> EDA -> features -> segment -> explain ->
recommend -> evaluate -> visualize -> export. One call, every deliverable."""
from __future__ import annotations

import json

from .agent.orchestrator import BankingAgent
from .config import (METRICS_JSON, OUTPUT_DIR, PERSONAS_MD, RECOMMENDATIONS_CSV,
                     SEGMENTS_CSV, UPGRADE_CSV)
from .tools import eda, evaluate, recommend, upgrade, visualize

INSIGHTS_MD = OUTPUT_DIR / "insights_report.md"


def run(method: str | None = None, k: int | None = None, verbose: bool = True) -> dict:
    ag = BankingAgent(verbose=verbose)
    report = ag.run_eda()
    ag.build_features()
    res = ag.segment(method=method, k=k, force=True)

    metrics = evaluate.evaluate_segmentation(ag.features, res)
    plots = visualize.make_all_plots(ag.features, res.labels, res.X)
    recs = recommend.recommend_table(ag.features, res.labels)
    recs.to_csv(RECOMMENDATIONS_CSV, index=False)
    up = upgrade.upgrade_candidates(ag.features, res.labels, "Regular", "Priority", top_n=50)
    if "candidates" in up:
        up["candidates"].to_csv(UPGRADE_CSV, index=False)

    personas = ag.ask("describe the personas of each segment").answer

    md = ["# Customer Segmentation & Personalization - Insights Report", "",
          eda.eda_markdown(report), "", "## Segmentation", "",
          f"Method: `{res.method}`  |  segments: {res.labels.nunique()}", "",
          res.summary().to_markdown(), "", personas, "",
          "## Cross-sell / up-sell shortlist", ""]
    for seg in sorted(res.labels.unique()):
        out = recommend.recommend_for_segment(ag.features, res.labels, seg)
        md.append(f"**{seg}** - " + "; ".join(
            f"{p['product']} ({p['coverage_pct']}%)" for p in out["products"][:3]))
    md += ["", "## Model evaluation", "",
           "```json", json.dumps({k: v for k, v in metrics.items()
                                  if k not in ("top_features",)}, indent=2, default=str), "```",
           "", metrics["interpretation"], "", "## Charts", ""]
    md += [f"- `{p}`" for p in plots]
    INSIGHTS_MD.write_text("\n".join(md), encoding="utf-8")

    artifacts = [str(p) for p in (SEGMENTS_CSV, RECOMMENDATIONS_CSV, UPGRADE_CSV,
                                  PERSONAS_MD, METRICS_JSON, INSIGHTS_MD)] + plots
    if verbose:
        print("\nArtifacts:")
        for a in artifacts:
            print("  -", a)
    return {"metrics": metrics, "artifacts": artifacts, "agent": ag}
