# Customer Segmentation & Personalization Agent for Retail Banking

An agent-driven analytics system that reads a bank's customer and transaction data, answers
natural-language questions about it, segments the customer base, explains every assignment,
and recommends the next best product for each segment and each customer.

Built for the VIT Campus Hackathon problem statement.

---

## What it does

| Requirement in the problem statement | Where it lives |
|---|---|
| Automated data ingestion and preprocessing | `src/bankagent/data/loader.py` |
| Interaction via chat, API **and** a front-end | `cli.py` (chat) · `api.py` (REST) · `app.py` (Streamlit) |
| Dynamic EDA from user queries | `tools/eda.py` |
| Data preprocessing pipelines | `tools/features.py` (`build_features`, `scale_matrix`) |
| Rule-based **and** ML recommendation engine | `tools/recommend.py`, `tools/upgrade.py` |
| Segment profiling and persona generation | `tools/explain.py` (`persona_card`), `tools/analytics.py` |
| Cross-sell / up-sell logic | `tools/recommend.py` (10-product catalogue with eligibility rules) |
| Explainability (why this segment?) | `tools/explain.py` (surrogate tree + z-score drivers) |
| Model evaluation | `tools/evaluate.py` (silhouette, Davies-Bouldin, Calinski-Harabasz, bootstrap ARI, surrogate fidelity) |
| Visualization | `tools/visualize.py` (5 charts) |
| Human-in-the-loop | `agent/orchestrator.py` (`needs_input` clarification loop) |

## The four reference queries

```
"Segment customers into priority, regular and dormant customers based on balance
 being maintained and frequency of transactions"
"On what basis were priority customers selected?"
"What is the average size of transactions for priority and regular customers?"
"Which regular customers can be converted to priority customers? What should be done?"
```

All four are answered end to end:

```bash
python -m bankagent.cli demo
```

---

## Quick start

```bash
git clone https://github.com/<your-username>/bank-segmentation-agent.git
cd bank-segmentation-agent

python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

python -m bankagent.cli generate --customers 2000 --months 12   # build the dataset
python -m bankagent.cli pipeline                                # every artifact, one command
streamlit run src/bankagent/app.py                              # the front-end
```

Optional, for LLM-written commentary and smarter intent parsing:

```bash
cp .env.example .env        # then paste your ANTHROPIC_API_KEY
```

Without a key the agent still works: a deterministic keyword router takes over, so the
demo never depends on the network.

## Interfaces

```bash
# chat in the terminal
python -m bankagent.cli chat
python -m bankagent.cli ask "Which products should we cross-sell to dormant customers?"

# REST API
uvicorn bankagent.api:app --reload --port 8000     # docs at http://localhost:8000/docs
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"query":"On what basis were priority customers selected?"}'

# front-end
streamlit run src/bankagent/app.py
```

## Architecture

```
                       ┌──────────────────────────────┐
   natural language ──►│  Intent Router                │  LLM (Claude) with a
                       │  intent + params + missing    │  deterministic fallback
                       └──────────────┬───────────────┘
                                      ▼
                       ┌──────────────────────────────┐
                       │  Orchestrator                │  plans the tool chain,
                       │  caches state across turns   │  asks when input is missing
                       └──────────────┬───────────────┘
        ┌───────────┬─────────────┬───┴────────┬─────────────┬──────────────┐
        ▼           ▼             ▼            ▼             ▼              ▼
     EDA Tool   Feature Eng.  Segmentation  Explainability  Recommend    Evaluate
                                                            + Upgrade    + Visualize
        └───────────┴─────────────┴────────────┴─────────────┴──────────────┘
                                      ▼
              segments.csv · recommendations.csv · upgrade_candidates.csv
              personas.md · insights_report.md · evaluation_metrics.json · plots/
```

Details in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Segmentation approach

Three interchangeable strategies, selected with `--method` or from the sidebar:

- **`rules`** — transparent quantile thresholds on balance, transaction frequency and recency.
  Every boundary is a number a business user can argue with.
- **`ml`** — KMeans on 14 scaled behavioural features (skewed money columns are log1p'd first).
  Clusters are named by ranking them on a value-and-activity composite, so "Priority" always
  means the top group rather than an arbitrary cluster id.
- **`hybrid`** (default) — ML clusters carry the nuance in the middle of the distribution while
  the unambiguous dormancy rule overrides the model at the edge. The disagreement rate between
  the two views is reported as a metric.

Customers close to a boundary are flagged `is_edge_case=True` with a confidence score, so the
bank reviews them manually instead of mailing them the wrong offer.

## Evaluation

`python -m bankagent.cli ask "how good is the segmentation model?"`

| Metric | Meaning |
|---|---|
| Silhouette | separation between segments (higher is better) |
| Davies-Bouldin | cluster compactness vs separation (lower is better) |
| Calinski-Harabasz | variance ratio criterion |
| Bootstrap ARI | do the segments survive resampling? |
| Surrogate fidelity | % of assignments reproducible by a depth-3 rule tree |
| Edge-case % | share of customers near a boundary |
| Rule-vs-ML disagreement | where the two strategies differ |

## Outputs

| File | Contents |
|---|---|
| `data/outputs/customer_segments.csv` | every customer, segment, key features, confidence, edge-case flag |
| `data/outputs/recommendations.csv` | ranked product offers per customer with the reason |
| `data/outputs/upgrade_candidates.csv` | Regular customers who can become Priority + the gap to close |
| `data/outputs/personas.md` | persona card and retention plays per segment |
| `data/outputs/insights_report.md` | the full narrative report |
| `data/outputs/evaluation_metrics.json` | all model metrics |
| `data/outputs/plots/*.png` | 5 charts |

## Using your own data

Drop two CSVs into `data/raw/` and the whole pipeline runs unchanged.

`customers.csv`: `customer_id, age, gender, city, occupation, annual_income, tenure_months,
credit_score, opening_balance, num_products, products_held` (pipe-separated)

`transactions.csv`: `txn_id, customer_id, txn_date, txn_type` (DEBIT/CREDIT)`, amount, channel,
category, balance_after`

## Tests

```bash
pytest -q          # 28 tests: features, segmentation, router, explainability, agent end to end
```

## Repository layout

```
src/bankagent/
├── config.py            settings + paths
├── data/                generator and ingestion
├── tools/               eda · features · segmentation · explain · recommend
│                        upgrade · analytics · evaluate · visualize
├── agent/               llm · prompts · router · orchestrator
├── pipeline.py          batch run of everything
├── cli.py               chat / ask / demo / pipeline
├── api.py               FastAPI
└── app.py               Streamlit
```

## License

MIT
