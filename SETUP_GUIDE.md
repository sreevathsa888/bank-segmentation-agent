# Step-by-step: from empty GitHub repo to a finished submission

Follow these in order. Everything is copy-paste ready.

---

## Step 0 — Install what you need (once)

- Python 3.10+ — `python --version`
- Git — `git --version`
- VS Code, with the **Python** extension
- A GitHub account

---

## Step 1 — Create the GitHub repository

On github.com: **New repository** → name `bank-segmentation-agent` → **Public** →
do **not** tick "Add a README" (we already have one) → **Create repository**.

Copy the HTTPS URL it shows you.

---

## Step 2 — Get the project onto your machine

You already have the full project folder. Put it wherever you keep code, then open it:

```bash
cd path/to/bank-segmentation-agent
code .
```

In VS Code: **Terminal → New Terminal** for everything below.

---

## Step 3 — Create the virtual environment and install

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` is what makes `python -m bankagent.cli ...` work from anywhere in the repo.

In VS Code press `Ctrl+Shift+P` → **Python: Select Interpreter** → pick the one inside `.venv`.

---

## Step 4 — Generate the dataset and prove it runs

```bash
python -m bankagent.cli generate --customers 2000 --months 12
python -m bankagent.cli pipeline
```

You should now see files appear under `data/outputs/`. Then:

```bash
pytest -q                 # expect: 28 passed
python -m bankagent.cli demo
```

`demo` runs the four queries from the problem statement plus two more. If this prints
segments, rules, aggregates and upgrade candidates, the project is working.

---

## Step 5 — Create the commit history

Do **not** dump everything in one commit — reviewers look at the history. This script
creates 18 logical commits in the right order:

```bash
bash scripts/init_repo.sh
```

On Windows without bash, use Git Bash (installed with Git), or run the commits manually
from the list in Step 5b.

Then push:

```bash
git remote add origin https://github.com/<your-username>/bank-segmentation-agent.git
git push -u origin main
```

### Step 5b — The commit list (if you prefer doing it by hand)

```bash
git init -b main

git add .gitignore LICENSE requirements.txt pyproject.toml setup.cfg Makefile .env.example config/ data/
git commit -m "chore: scaffold project structure, tooling and license"

git add src/bankagent/__init__.py src/bankagent/config.py
git commit -m "feat(config): central settings loader and path layout"

git add src/bankagent/data/
git commit -m "feat(data): synthetic retail-banking dataset generator and ingestion layer"

git add src/bankagent/tools/eda.py
git commit -m "feat(eda): automated exploratory data analysis tool"

git add src/bankagent/tools/features.py
git commit -m "feat(features): customer-level feature engineering pipeline"

git add src/bankagent/tools/segmentation.py
git commit -m "feat(segmentation): rule-based, KMeans and hybrid segmentation with edge-case detection"

git add src/bankagent/tools/explain.py
git commit -m "feat(explain): surrogate decision tree and z-score explainability tool"

git add src/bankagent/tools/recommend.py src/bankagent/tools/upgrade.py
git commit -m "feat(reco): product recommendation engine and upgrade-propensity model"

git add src/bankagent/tools/analytics.py
git commit -m "feat(analytics): natural-language aggregation tool"

git add src/bankagent/tools/evaluate.py
git commit -m "feat(eval): clustering validity, stability and fidelity metrics"

git add src/bankagent/tools/visualize.py src/bankagent/tools/__init__.py
git commit -m "feat(viz): segment visualisation tool and tool registry"

git add src/bankagent/agent/__init__.py src/bankagent/agent/llm.py src/bankagent/agent/prompts.py src/bankagent/agent/router.py
git commit -m "feat(agent): intent router with LLM parsing and deterministic fallback"

git add src/bankagent/agent/orchestrator.py
git commit -m "feat(agent): orchestrator with tool planning and human-in-the-loop clarification"

git add src/bankagent/pipeline.py src/bankagent/cli.py
git commit -m "feat(pipeline): one-command batch pipeline and CLI entry point"

git add src/bankagent/api.py
git commit -m "feat(api): FastAPI service exposing the agent and its artifacts"

git add src/bankagent/app.py
git commit -m "feat(ui): Streamlit front-end with chat, workbench, drill-down and scorecard"

git add tests/
git commit -m "test: unit and end-to-end coverage for tools, router and agent"

git add README.md docs/ SETUP_GUIDE.md scripts/
git commit -m "docs: README, architecture notes, demo script and setup guide"
```

---

## Step 6 — Add your API key (optional but nice for the demo)

```bash
cp .env.example .env       # Windows: copy .env.example .env
```

Open `.env` and paste your key. Then load it before running:

```bash
# macOS / Linux
export $(cat .env | xargs)
# Windows PowerShell
Get-Content .env | ForEach-Object { $p=$_.Split('='); [Environment]::SetEnvironmentVariable($p[0],$p[1]) }
```

With a key: the LLM parses intent and writes the narrative commentary.
Without one: the keyword router and templated narration take over. **Never commit `.env`** —
it is already in `.gitignore`.

---

## Step 7 — Run each interface once before you present

```bash
streamlit run src/bankagent/app.py                  # front-end at localhost:8501
uvicorn bankagent.api:app --reload --port 8000      # API docs at localhost:8000/docs
python -m bankagent.cli chat                        # terminal chat
```

---

## Step 8 — Work on it in VS Code

Useful commands (`Ctrl+Shift+P`):

- **Python: Select Interpreter** — point at `.venv`
- **Python: Configure Tests** → pytest → `tests` — gives you the test runner in the sidebar
- **Source Control** panel (`Ctrl+Shift+G`) — stage, write a message, commit, push

Commit as you go, in small pieces, with messages in the same `type(scope): summary` style.

---

## Step 9 — Demo script for the judges (5 minutes)

1. **Problem, in one line.** The bank markets one-size-fits-all; we make it per-segment
   and per-customer, from raw transaction data, driven by natural language.
2. **Open the Streamlit app → Chat tab.** Paste query 1
   ("Segment customers into priority, regular and dormant..."). Point at the **tool trace**:
   the agent chose the tools itself — ingest, EDA, feature engineering, segmentation, export.
3. **Query 2** ("On what basis were priority customers selected?"). Show both the explicit
   quantile rules **and** the learned surrogate tree — this is the explainability requirement.
4. **Query 3** ("What is the average size of transactions..."). Instant aggregation.
5. **Query 4** ("Which regular customers can be converted..."). Show the candidate list,
   the gap for each customer, and the specific action to close it.
6. **Workbench tab.** Personas, charts, cross-sell table, downloadable CSV.
7. **Scorecard tab.** Silhouette, stability, surrogate fidelity, edge cases.
8. **Close on the honest bit:** ~7% of customers sit near a boundary and are flagged for
   human review rather than auto-targeted, and the rule and ML views disagree on ~20% —
   we surface that instead of hiding it.

Keep `python -m bankagent.cli demo` running in a second terminal as a backup in case the
UI misbehaves.

---

## Step 10 — Before you submit

- [ ] `pytest -q` passes
- [ ] `python -m bankagent.cli pipeline` regenerates every artifact from scratch
- [ ] README renders correctly on GitHub
- [ ] `.env` is **not** in the repo (`git log --all --name-only | grep .env` returns nothing but `.env.example`)
- [ ] Repo is public, and the submission link points at it
- [ ] Add 3-4 screenshots to `docs/screenshots/` and link them in the README
- [ ] Record a 2-3 minute screen capture of the demo as a fallback

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: bankagent` | `pip install -e .` from the repo root, with the venv active |
| `streamlit: command not found` | activate the venv, then `pip install -r requirements.txt` |
| Streamlit shows stale data | press **Run / re-run segmentation** in the sidebar, or restart it |
| Plots do not appear | `python -m bankagent.cli pipeline` writes them to `data/outputs/plots/` |
| `git push` rejected | `git pull --rebase origin main` then push again |
| Want a different customer count | `python -m bankagent.cli generate --customers 5000 --months 18` |
| Want more segments | `python -m bankagent.cli pipeline --k 5`, or the sidebar slider |
