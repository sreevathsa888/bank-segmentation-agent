"""FastAPI service.  uvicorn bankagent.api:app --reload --port 8000

  GET  /health
  POST /ask            {"query": "..."}          -> agent answer + trace
  GET  /segments       ?limit=50                 -> segmented customer table
  GET  /segments/summary
  GET  /customers/{id}/explain
  GET  /customers/{id}/recommendations
  GET  /evaluate
  POST /pipeline       -> regenerate every artifact
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .agent.orchestrator import BankingAgent
from .tools import evaluate, explain, recommend

app = FastAPI(title="Customer Segmentation & Personalization Agent", version="0.1.0")
agent = BankingAgent(verbose=False)


class Query(BaseModel):
    query: str


@app.get("/health")
def health():
    return {"status": "ok", "segmented": agent.result is not None}


@app.post("/ask")
def ask(q: Query):
    r = agent.ask(q.query)
    return {
        "intent": r.intent,
        "answer": r.answer,
        "steps": r.steps,
        "needs_input": r.needs_input,
        "artifacts": r.artifacts,
        "tables": {k: v.reset_index().to_dict(orient="records")[:50] for k, v in r.tables.items()},
    }


@app.get("/segments")
def segments(limit: int = 50):
    r = agent.segment()
    df = agent.features.assign(segment=r.labels).reset_index()
    return df.head(limit).to_dict(orient="records")


@app.get("/segments/summary")
def summary():
    r = agent.segment()
    from .tools.analytics import segment_profile
    return {"sizes": r.summary().reset_index().to_dict(orient="records"),
            "profile": segment_profile(agent.features, r.labels).reset_index().to_dict(orient="records")}


@app.get("/customers/{customer_id}/explain")
def explain_customer(customer_id: str):
    r = agent.segment()
    out = explain.explain_customer(agent.features, r.labels, customer_id.upper())
    if "error" in out:
        raise HTTPException(404, out["error"])
    return out


@app.get("/customers/{customer_id}/recommendations")
def recommendations(customer_id: str):
    r = agent.segment()
    cid = customer_id.upper()
    if cid not in agent.features.index:
        raise HTTPException(404, f"{cid} not found")
    return {"customer_id": cid, "segment": r.labels.loc[cid],
            "recommendations": recommend.recommend_for_customer(agent.features.loc[cid], r.labels.loc[cid])}


@app.get("/evaluate")
def evaluate_model():
    r = agent.segment()
    m = evaluate.evaluate_segmentation(agent.features, r)
    return {k: v for k, v in m.items() if k != "top_features"} | {
        "top_features": {str(k): float(v) for k, v in m["top_features"].items()}}


@app.post("/pipeline")
def run_pipeline():
    from .pipeline import run
    out = run(verbose=False)
    return {"artifacts": out["artifacts"],
            "silhouette": out["metrics"].get("silhouette"),
            "segments": out["metrics"]["segment_sizes"]}
