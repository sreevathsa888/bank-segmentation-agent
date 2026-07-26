# Architecture

## Design principle

The agent decides *which* tools to run; the tools themselves are deterministic. Nothing
numeric is ever produced by a language model. That split is what makes the output
defensible to a bank: every figure traces back to a pandas operation or a scikit-learn
model, and the LLM only routes intent and writes prose around numbers it was handed.

If no API key is present the router falls back to keyword matching and the narration falls
back to templates. Same numbers, same CSVs, no network dependency.

---

## Request lifecycle

```
user query
   │
   ▼
Router  ──────────────────────────────────────────────────────────────
   │   LLM call → {"intent", "params", "missing"}   (falls back to keywords)
   │   merges LLM params with regex-extracted params (customer ids, segments,
   │   metrics, k) so the two paths reinforce each other
   ▼
Orchestrator ─────────────────────────────────────────────────────────
   │   if params are missing  → return a clarification question, remember the
   │                            partial intent, merge the user's next reply
   │   else                   → resolve prerequisites lazily:
   │                            ingest → features → segmentation, each cached
   ▼
Tool chain (only the tools this intent needs)
   ▼
AgentResponse{answer, intent, steps, tables, artifacts, plots, needs_input}
```

`steps` is the audit trail printed in the CLI and shown in the Streamlit "Tool trace"
expander. It exists so a reviewer can see the agent invoked *only the relevant tools*,
which the problem statement asks for explicitly.

---

## Tools

| Tool | Module | Responsibility |
|---|---|---|
| Data loader | `data/loader.py` | de-duplicate customers, median-impute income and credit score, drop non-positive amounts, derive the month key |
| EDA | `tools/eda.py` | shape, date range, missing %, describe, correlation matrix + top pairs, categorical mix, transaction mix, skewness, IQR outliers, markdown summary |
| Feature engineering | `tools/features.py` | 20+ customer-level features from the transaction stream; `scale_matrix` log1p's skewed money columns then standardises |
| Segmentation | `tools/segmentation.py` | `rule_segments`, `ml_segments`, `detect_edge_cases`, and the hybrid combiner |
| Explainability | `tools/explain.py` | depth-3 surrogate tree with fidelity, per-segment driver z-scores, per-customer decision path, persona cards |
| Recommendation | `tools/recommend.py` | 10-product catalogue, each with an eligibility predicate, a scoring function and a written reason |
| Upgrade | `tools/upgrade.py` | logistic propensity for the target segment, gap table against the target median, action library |
| Analytics | `tools/analytics.py` | alias resolution (banking English → column name) and group-by aggregation |
| Evaluation | `tools/evaluate.py` | silhouette, Davies-Bouldin, Calinski-Harabasz, bootstrap ARI, surrogate fidelity, edge-case rate, rule-vs-ML disagreement, external ARI |
| Visualization | `tools/visualize.py` | segment sizes, balance × activity, per-feature profiles, correlation heatmap, PCA projection |

---

## Feature engineering

Month-end balances are reconstructed from `balance_after` per customer per month, forward
filled across silent months, and seeded with `opening_balance` for months before the first
transaction. Without that, dormant customers would look like they have no balance at all
rather than an untouched one — which is precisely the distinction the bank cares about.

Features fed to the clustering model:

```
avg_monthly_balance   max_monthly_balance   balance_volatility
txn_freq_per_month    avg_txn_amount        net_flow
recency_days          active_months         digital_ratio
category_diversity    annual_income         credit_score
tenure_months         num_products
```

Money columns are heavily right-skewed, so `scale_matrix` applies `log1p` where
`|skew| > 1.5` before standardising. Skipping that step lets a handful of high-net-worth
customers dominate the distance metric and collapses the other clusters.

---

## Segmentation strategies

**Rules.** Priority = balance above the 75th percentile **and** transaction frequency above
the 60th **and** active within 90 days. Dormant = inactive for 90+ days **or** fewer than
one transaction a month. Everything else is Regular. The thresholds are quantiles, not
hard-coded rupee amounts, so the same rules transfer to a different bank's data.

**ML.** KMeans on the scaled matrix. `k` defaults to 3 but can be searched over a range by
silhouette. Clusters are renamed by ranking them on
`z(balance) + z(txn_freq) + 0.5·z(products) − z(recency)`, so segment names carry meaning
across re-runs instead of shifting with the random seed.

**Hybrid (default).** Take the ML labels, then let the unambiguous dormancy rule override
them. The middle of the distribution keeps the model's nuance; the obvious cases stay
obvious. The disagreement rate between the two views is reported rather than hidden.

**Edge cases.** For each customer, the ratio of the distance to its own centroid over the
distance to the next-nearest is computed. Above 0.85, or a silhouette below the configured
floor, and the customer is flagged. These are the people who should not be auto-targeted.

---

## Explainability, two levels

*Global* — a depth-3 decision tree is fitted on the cluster labels and exported as text.
The fidelity score says what fraction of assignments those simple rules reproduce; at ~97%
the segmentation is effectively rule-expressible, which is what a compliance team wants to
hear.

*Local* — for one customer: the exact path taken through the surrogate tree, plus the
features where they deviate furthest from the population mean, ranked by |z|. That reads
like a SHAP contribution list without the runtime cost.

---

## Recommendation logic

Each catalogue entry is a triple of `eligible(row)`, `score(row)` and a fixed `reason`.
Products already held are filtered out, the remainder are scored and the top N returned
with their reason attached. Rule-based by design: a bank must be able to explain why a
customer received an offer, and a matrix-factorisation model cannot do that. The scoring
functions are the natural place to swap in a learned propensity model later — the interface
does not change.

Segment-level recommendations aggregate the per-customer results into coverage percentages,
so "Fixed Deposit, eligible for 62% of the Regular segment" becomes a campaign brief.

---

## Human in the loop

When the router cannot fill a required parameter it returns `needs_input` instead of
guessing. The partial intent is stored on the agent; the user's next message is parsed and
merged into it, then execution continues. This is why
*"what is the average for priority customers?"* produces a question about which metric,
and the follow-up *"avg_monthly_balance"* completes the original request rather than
starting a new one.

---

## Extending it

- **Real data**: match the two CSV schemas in the README; nothing else changes.
- **More products**: append to `PRODUCT_CATALOG` in `tools/recommend.py`.
- **Different clustering**: implement a function returning `(labels, aux)` and register it
  in `segment_customers`; the rest of the stack is agnostic.
- **New intent**: add keywords in `router.py`, add a `_h_<intent>` handler in
  `orchestrator.py`, add a line to the handler map.
