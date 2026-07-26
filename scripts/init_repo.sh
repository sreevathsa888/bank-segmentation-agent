#!/usr/bin/env bash
# Builds a clean, reviewable commit history for this project.
# Run ONCE from the repository root:  bash scripts/init_repo.sh
set -e

if [ ! -d .git ]; then
  git init -b main
fi

commit () {              # commit <message> <files...>
  msg="$1"; shift
  git add "$@" 2>/dev/null || true
  if git diff --cached --quiet; then
    echo "  skip (nothing staged): $msg"
  else
    git commit -q -m "$msg"
    echo "  ok: $msg"
  fi
}

echo "Creating commit history..."

commit "chore: scaffold project structure, tooling and license" \
  .gitignore LICENSE requirements.txt pyproject.toml setup.cfg Makefile .env.example \
  config/config.yaml data/raw/.gitkeep data/processed/.gitkeep \
  data/outputs/.gitkeep data/outputs/plots/.gitkeep

commit "feat(config): central settings loader and path layout" \
  src/bankagent/__init__.py src/bankagent/config.py

commit "feat(data): synthetic retail-banking dataset generator and ingestion layer" \
  src/bankagent/data/

commit "feat(eda): automated exploratory data analysis tool" \
  src/bankagent/tools/eda.py

commit "feat(features): customer-level feature engineering pipeline" \
  src/bankagent/tools/features.py

commit "feat(segmentation): rule-based, KMeans and hybrid segmentation with edge-case detection" \
  src/bankagent/tools/segmentation.py

commit "feat(explain): surrogate decision tree and z-score explainability tool" \
  src/bankagent/tools/explain.py

commit "feat(reco): product recommendation engine and upgrade-propensity model" \
  src/bankagent/tools/recommend.py src/bankagent/tools/upgrade.py

commit "feat(analytics): natural-language aggregation tool" \
  src/bankagent/tools/analytics.py

commit "feat(eval): clustering validity, stability and fidelity metrics" \
  src/bankagent/tools/evaluate.py

commit "feat(viz): segment visualisation tool and tool registry" \
  src/bankagent/tools/visualize.py src/bankagent/tools/__init__.py

commit "feat(agent): intent router with LLM parsing and deterministic fallback" \
  src/bankagent/agent/__init__.py src/bankagent/agent/llm.py \
  src/bankagent/agent/prompts.py src/bankagent/agent/router.py

commit "feat(agent): orchestrator with tool planning and human-in-the-loop clarification" \
  src/bankagent/agent/orchestrator.py

commit "feat(pipeline): one-command batch pipeline and CLI entry point" \
  src/bankagent/pipeline.py src/bankagent/cli.py

commit "feat(api): FastAPI service exposing the agent and its artifacts" \
  src/bankagent/api.py

commit "feat(ui): Streamlit front-end with chat, workbench, drill-down and scorecard" \
  src/bankagent/app.py

commit "test: unit and end-to-end coverage for tools, router and agent" \
  tests/

commit "docs: README, architecture notes, demo script and setup guide" \
  README.md docs/ SETUP_GUIDE.md scripts/

echo
echo "Done. History:"
git --no-pager log --oneline
echo
echo "Next:"
echo "  git remote add origin https://github.com/<your-username>/bank-segmentation-agent.git"
echo "  git push -u origin main"
