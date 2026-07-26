# Demo script (5 minutes)

Have two things open: the Streamlit app, and a terminal with
`python -m bankagent.cli demo` ready as a fallback.

---

**0:00 — The problem, one sentence.**
The bank markets the same offer to everyone. We turn raw transaction history into
segments, personas and per-customer offers, driven by plain English.

**0:30 — Query 1.** Chat tab:

> Segment customers into priority, regular and dormant customers based on balance being maintained and frequency of transactions

While it runs, open **Tool trace**. Say: the agent picked these tools itself — loader,
EDA, feature engineering, segmentation, export. It did not run the recommender, because
this question did not need it.

**1:30 — Query 2.**

> On what basis were priority customers selected?

Two answers on screen: the explicit quantile rules, and the learned surrogate tree with a
fidelity score. Point at the fidelity number — a depth-3 rule tree reproduces ~97% of the
assignments, so the model is auditable.

**2:15 — Query 3.**

> What is the average size of transactions for priority and regular customers?

Instant. Note that "size of transactions" was resolved to `avg_txn_amount`, not to
transaction *count* — the alias layer handles banking English.

**2:45 — Query 4.**

> Which regular customers can be converted to priority customers? What should be done for the same?

Show a candidate, its propensity, the specific gap ("balance needs +51,204") and the
action tied to that gap. This is the part a relationship manager can actually execute.

**3:30 — Workbench tab.** Personas, five charts, cross-sell coverage per segment,
downloadable segmented CSV.

**4:15 — Scorecard tab.** Silhouette, Davies-Bouldin, bootstrap ARI, surrogate fidelity,
and the edge-case table.

**4:45 — Close.** ~7% of customers sit near a boundary and are flagged for human review
instead of being auto-targeted, and the rule and ML views disagree on about a fifth of the
base. We report both rather than hiding them, because a bank acting on a wrong segment
loses a customer.

---

## Likely questions

**Why KMeans and not DBSCAN or hierarchical?**
Banking segments need to be exhaustive and roughly balanced — every customer must land
somewhere a campaign can target. DBSCAN leaves noise points unassigned and hierarchical
does not scale to millions of accounts for a nightly rerun. KMeans on log-scaled features
gives stable, nameable groups; bootstrap ARI confirms they survive resampling.

**Why a rule-based recommender?**
Explainability is a regulatory requirement for outbound offers, not a nice-to-have. Every
recommendation carries its eligibility condition and a written reason. The scoring
functions are the swap-in point for a learned model once there is campaign-response data
to train on.

**Is the LLM making up numbers?**
No. It only classifies intent and writes prose around figures the tools computed. Pull the
API key and every number is identical.

**What about real data?**
Two CSVs with the documented schema go in `data/raw/` and the pipeline runs unchanged. The
thresholds are quantiles, not fixed amounts, so they transfer.

**How would this run in production?**
Nightly batch for features and segments, the API for on-demand queries and for serving the
next-best-offer to the relationship-manager console, and a champion/challenger holdout to
measure incremental uptake rather than raw response rate.
