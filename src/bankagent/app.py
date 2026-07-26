"""Streamlit front-end:  streamlit run src/bankagent/app.py

Four surfaces on one page: a chat with the agent, the segment workbench, a
single-customer drill-down, and the model scorecard.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # allow `streamlit run src/...`

import pandas as pd
import streamlit as st

from bankagent.agent.orchestrator import BankingAgent
from bankagent.tools import analytics, evaluate, explain, recommend, upgrade, visualize

st.set_page_config(page_title="Retail Banking Segmentation Agent", layout="wide",
                   initial_sidebar_state="expanded")

ACCENT = {"Priority": "#1b5e20", "Regular": "#1565c0", "Dormant": "#b71c1c"}

STARTERS = [
    "Segment customers into priority, regular and dormant customers based on balance being maintained and frequency of transactions",
    "On what basis were priority customers selected?",
    "What is the average size of transactions for priority and regular customers?",
    "Which regular customers can be converted to priority customers? What should be done for the same?",
    "Which products should we cross-sell to dormant customers?",
    "How good is the segmentation model?",
]


@st.cache_resource(show_spinner="Loading the agent...")
def get_agent() -> BankingAgent:
    return BankingAgent(verbose=False)


agent = get_agent()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("Segmentation Agent")
    st.caption("Retail banking - EDA, clustering, personas, next best offer")
    method = st.selectbox("Segmentation strategy", ["hybrid", "ml", "rules"], index=0)
    k = st.slider("Number of segments (ML path)", 3, 7, 3)
    if st.button("Run / re-run segmentation", use_container_width=True):
        with st.spinner("Building features and clustering..."):
            agent.segment(method=method, k=k, force=True)
        st.success("Segmentation refreshed")
    st.divider()
    st.markdown("**Try asking**")
    for s in STARTERS:
        if st.button(s, key="s_" + s[:24], use_container_width=True):
            st.session_state.queued = s
    st.divider()
    st.caption("LLM narration: " + ("on" if agent.s.llm_enabled else "off (rule router active)"))

chat, workbench, drill, scorecard = st.tabs(
    ["Chat", "Segment workbench", "Customer drill-down", "Model scorecard"])

# ------------------------------------------------------------------ chat
with chat:
    if "history" not in st.session_state:
        st.session_state.history = []
    for role, content, extra in st.session_state.history:
        with st.chat_message(role):
            st.markdown(content)
            if extra is not None:
                st.dataframe(extra, use_container_width=True)

    prompt = st.chat_input("Ask about the customer base...") or st.session_state.pop("queued", None)
    if prompt:
        st.session_state.history.append(("user", prompt, None))
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Planning tools and running the analysis..."):
                r = agent.ask(prompt)
            st.markdown(r.answer)
            first = None
            for name, tbl in r.tables.items():
                st.markdown(f"**{name}**")
                st.dataframe(tbl, use_container_width=True)
                first = first if first is not None else tbl
            for p in r.plots:
                st.image(p)
            with st.expander(f"Tool trace ({len(r.steps)} steps)  -  intent: {r.intent}"):
                for s in r.steps:
                    st.write("- " + s)
            if r.artifacts:
                for a in r.artifacts:
                    if a.endswith(".csv"):
                        st.download_button(f"Download {Path(a).name}", Path(a).read_bytes(),
                                           file_name=Path(a).name, key="dl_" + a)
        st.session_state.history.append(("assistant", r.answer, first))

# ------------------------------------------------------------------ workbench
with workbench:
    res = agent.segment(method=method, k=k)
    f = agent.features
    summary = res.summary()

    cols = st.columns(len(summary) + 1)
    cols[0].metric("Customers", f"{len(f):,}")
    for c, (seg, row) in zip(cols[1:], summary.iterrows()):
        c.metric(seg, f"{int(row.customers):,}", f"{row.share_pct}% of base")

    st.subheader("Segment profile")
    st.dataframe(analytics.segment_profile(f, res.labels), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.image(visualize.segment_sizes(res.labels))
        st.image(visualize.segment_profile_bars(f, res.labels))
    with right:
        st.image(visualize.balance_vs_activity(f, res.labels))
        if res.X is not None:
            st.image(visualize.pca_scatter(res.X, res.labels))

    st.subheader("Personas & recommended plays")
    for seg in sorted(res.labels.unique()):
        with st.expander(f"{seg}"):
            st.markdown(explain.persona_card(f, res.labels, seg))
            out = recommend.recommend_for_segment(f, res.labels, seg)
            st.markdown("**Cross-sell priorities**")
            st.dataframe(pd.DataFrame(out["products"]), use_container_width=True)
            st.markdown(f"*Go-to-market:* {out['strategy']}")
            st.markdown("**Retention plays**")
            for a in recommend.retention_actions(seg):
                st.markdown(f"- {a}")

    st.subheader("Segmented customers")
    table = f.assign(segment=res.labels)
    pick = st.multiselect("Filter segments", sorted(res.labels.unique()),
                          default=sorted(res.labels.unique()))
    view = table[table.segment.isin(pick)]
    st.dataframe(view.head(500), use_container_width=True)
    st.download_button("Download the full segmented CSV",
                       table.to_csv().encode(), "customer_segments.csv")

    st.subheader("Upgrade candidates")
    up = upgrade.upgrade_candidates(f, res.labels, "Regular", "Priority", top_n=30)
    if "candidates" in up and len(up["candidates"]):
        st.caption(f"{up['n_candidates']} Regular customers above propensity {up['threshold']}")
        st.dataframe(up["candidates"], use_container_width=True)

# ------------------------------------------------------------------ drill-down
with drill:
    res = agent.segment(method=method, k=k)
    cid = st.selectbox("Customer", agent.features.index.tolist())
    if cid:
        e = explain.explain_customer(agent.features, res.labels, cid)
        seg = e["segment"]
        st.markdown(f"### {cid} - <span style='color:{ACCENT.get(seg, '#333')}'>{seg}</span>",
                    unsafe_allow_html=True)
        row = agent.features.loc[cid]
        m = st.columns(4)
        m[0].metric("Avg monthly balance", f"Rs {row.avg_monthly_balance:,.0f}")
        m[1].metric("Txns / month", f"{row.txn_freq_per_month:.1f}")
        m[2].metric("Avg ticket", f"Rs {row.avg_txn_amount:,.0f}")
        m[3].metric("Days since activity", f"{row.recency_days:.0f}")

        st.markdown("**Why this segment - decision path**")
        for n, p in enumerate(e["decision_path"], 1):
            st.markdown(f"{n}. `{p}`")
        st.markdown("**Top drivers vs the customer base**")
        st.dataframe(pd.DataFrame(e["top_drivers"]), use_container_width=True)
        st.markdown("**Next best offers**")
        st.dataframe(pd.DataFrame(recommend.recommend_for_customer(row, seg)),
                     use_container_width=True)

# ------------------------------------------------------------------ scorecard
with scorecard:
    res = agent.segment(method=method, k=k)
    m = evaluate.evaluate_segmentation(agent.features, res)
    c = st.columns(4)
    c[0].metric("Silhouette", m.get("silhouette", "-"))
    c[1].metric("Davies-Bouldin", m.get("davies_bouldin", "-"), help="lower is better")
    c[2].metric("Stability (ARI)", m.get("stability_ari_bootstrap", "-"))
    c[3].metric("Surrogate fidelity", f"{m['surrogate_tree_fidelity']*100:.1f}%")
    st.info(m["interpretation"])
    st.markdown("**Feature importance driving the segmentation**")
    st.bar_chart(pd.Series(m["top_features"]))
    st.markdown("**Learned rules (depth-3 surrogate tree)**")
    st.code(explain.surrogate_rules(agent.features, res.labels)["rules_text"])
    if res.edge_cases is not None:
        st.markdown(f"**Edge cases** - {m.get('edge_cases', 0)} customers "
                    f"({m.get('edge_case_pct', 0)}%) sit near a boundary")
        st.dataframe(res.edge_cases[res.edge_cases.is_edge_case].head(50),
                     use_container_width=True)
