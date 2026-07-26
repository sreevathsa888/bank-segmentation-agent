# Customer Segmentation & Personalization Agent for Retail Banking

An agent-driven analytics system that reads a bank's customer and transaction data, answers
natural-language questions about it, segments the customer base, explains every assignment,
and recommends the next best product for each segment and each customer.

Built for the VIT Campus Hackathon problem statement.

### ▶ [Try the live demo](https://bank-segmentation-agent-zdzembv9xtbfspkfuzmahr.streamlit.app/)

<https://bank-segmentation-agent-zdzembv9xtbfspkfuzmahr.streamlit.app/>

The hosted app generates its dataset on first load, so give it a few seconds to warm up.
Start on the **Chat** tab and paste one of the reference queries below.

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

## LLM configuration (optional)

The agent uses an LLM for two things only: parsing intent from the question, and writing the
prose around the numbers. **No figure is ever produced by a language model** — every value comes
from pandas or scikit-learn. Remove the key and the segments, CSVs and metrics are identical;
only the intent routing falls back to keyword matching and the commentary to templates.

Default provider is **Groq**, whose free tier needs no credit card:

```bash
cp .env.example .env        # then paste your GROQ_API_KEY
```

```
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxx
LLM_MODEL=llama-3.3-70b-versatile
```

Get a key at [console.groq.com/keys](https://console.groq.com/keys).

Groq, xAI and Gemini all expose OpenAI-compatible endpoints, so switching provider is an
environment variable rather than a code change:

| Provider | Env vars |
|---|---|
| Groq (default) | `LLM_PROVIDER=groq` · `GROQ_API_KEY=gsk_...` · `LLM_MODEL=llama-3.3-70b-versatile` |
| xAI (Grok) | `LLM_PROVIDER=xai` · `XAI_API_KEY=xai-...` · `LLM_MODEL=grok-4-1-fast` |
| Gemini | `LLM_PROVIDER=gemini` · `GEMINI_API_KEY=AIza...` · `LLM_MODEL=gemini-2.0-flash` |

Model names get deprecated regularly. To see what your key can actually call:

```bash
python -c "from bankagent.agent import llm; print(llm.list_models())"
```

A wrong model name returns a 404, which the adapter catches and falls back from silently — so
check this rather than assuming the LLM path is live. Look for `(llm)` instead of `(rules)` in
the router trace line to confirm.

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
   natural language ──►│  Intent Router                │  Groq / OpenAI-compatible LLM
                       │  intent + params + missing    │  with a deterministic fallback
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

| Metric | Meaning | Latest run |
|---|---|---|
| Silhouette | separation between segments (higher is better) | 0.28 |
| Davies-Bouldin | cluster compactness vs separation (lower is better) | 1.48 |
| Calinski-Harabasz | variance ratio criterion | 990 |
| Bootstrap ARI | do the segments survive resampling? | 0.99 |
| Surrogate fidelity | % of assignments reproducible by a depth-3 rule tree | 97.1% |
| Edge-case % | share of customers near a boundary | 7.9% |
| Rule-vs-ML disagreement | where the two strategies differ | 21.5% |

A silhouette of 0.28 is modest, and it is reported rather than tuned away: real customer
behaviour overlaps, and a high-balance customer who transacts rarely is a real person, not noise.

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

Drop two CSVs into `data/raw/` and the whole pipeline runs unchanged. Thresholds are quantiles
rather than fixed rupee amounts, so they transfer to a portfolio of any size.

`customers.csv`: `customer_id, age, gender, city, occupation, annual_income, tenure_months,
credit_score, opening_balance, num_products, products_held` (pipe-separated)

`transactions.csv`: `txn_id, customer_id, txn_date, txn_type` (DEBIT/CREDIT)`, amount, channel,
category, balance_after`

## Deploying to Streamlit Community Cloud

1. Push the repo to GitHub (public).
2. On [share.streamlit.io](https://share.streamlit.io), point the app at `src/bankagent/app.py`,
   with `requirements.txt` at the repo root.
3. Add the key under **App settings → Secrets**, in TOML form:

   ```toml
   LLM_PROVIDER = "groq"
   GROQ_API_KEY = "gsk_xxxxxxxxxxxxxxxxxxxxxxxx"
   LLM_MODEL = "llama-3.3-70b-versatile"
   ```

Streamlit secrets are read through `st.secrets`, so `app.py` bridges them into the environment
before anything imports the agent. That is what lets one `llm.py` work locally from `.env` and
in the cloud from secrets:

```python
import os, streamlit as st
for k, v in st.secrets.items():
    os.environ.setdefault(k, str(v))
```

The hosted filesystem is ephemeral: raw CSVs are gitignored, so the app regenerates the dataset
on first load and again after any container restart. That is by design — nothing needs to be
committed for the demo to work.

## Tests

```bash
pytest -q          # 30 tests: features, segmentation, router, explainability, agent end to end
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
