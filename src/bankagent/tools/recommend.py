"""Recommendation Tool - rule-scored cross-sell / up-sell with a written reason.

Every product carries an eligibility test and a scoring function, so each
recommendation ships with the exact evidence that produced it (explainable by
construction - no black-box ranker).
"""
from __future__ import annotations

import pandas as pd

from ..config import SETTINGS


def _n(row, col, default=0.0):
    v = row.get(col, default)
    return default if pd.isna(v) else float(v)


# Eligibility cut-offs are learned from the portfolio rather than hard-coded, so the
# same catalogue transfers to a bank of any size. fit_thresholds() is called once by
# the orchestrator; the defaults below only apply if it never runs.
T = {"bal_high": 150_000.0, "bal_mid": 60_000.0, "income_high": 800_000.0,
     "income_mid": 400_000.0, "txn_active": 6.0, "score_high": 740.0,
     "score_good": 720.0, "digital_low": 0.40, "recency_dormant": 90.0}


def fit_thresholds(features: pd.DataFrame) -> dict:
    q = lambda c, p: float(features[c].quantile(p)) if c in features else T[c]
    T.update({
        "bal_high": q("avg_monthly_balance", 0.85),
        "bal_mid": q("avg_monthly_balance", 0.60),
        "income_high": q("annual_income", 0.80),
        "income_mid": q("annual_income", 0.40),
        "txn_active": q("txn_freq_per_month", 0.55),
        "score_high": q("credit_score", 0.75),
        "score_good": q("credit_score", 0.60),
        "digital_low": q("digital_ratio", 0.35),
        "recency_dormant": q("recency_days", 0.70),
    })
    return dict(T)


PRODUCT_CATALOG = [
    dict(name="Premium Wealth Advisory", blocks=['Mutual Fund', 'Demat Account'], family="Investment",
         eligible=lambda r: _n(r, "avg_monthly_balance") > T["bal_high"] and _n(r, "credit_score") > T["score_good"],
         score=lambda r: 0.9 + min(_n(r, "avg_monthly_balance") / 1_000_000, 0.6),
         reason="High and stable balances with a strong bureau score - ready for managed wealth."),
    dict(name="Platinum Credit Card", blocks=['Credit Card'], family="Cards",
         eligible=lambda r: _n(r, "credit_score") >= T["score_good"] and _n(r, "txn_freq_per_month") >= T["txn_active"],
         score=lambda r: 0.8 + _n(r, "txn_freq_per_month") / 40,
         reason="Frequent spender with an excellent score - upgrade the card tier for reward capture."),
    dict(name="Fixed Deposit / Sweep-in FD", blocks=['Fixed Deposit'], family="Deposits",
         eligible=lambda r: _n(r, "avg_monthly_balance") > T["bal_mid"] and _n(r, "balance_volatility") < _n(r, "avg_monthly_balance") * 0.8,
         score=lambda r: 0.7 + min(_n(r, "avg_monthly_balance") / 500_000, 0.5),
         reason="Idle, low-volatility funds sitting in savings - park the surplus at a better yield."),
    dict(name="Systematic Investment Plan (SIP)", blocks=['Mutual Fund'], family="Investment",
         eligible=lambda r: _n(r, "net_flow") > 0 and _n(r, "age") < 50,
         score=lambda r: 0.6 + min(_n(r, "net_flow") / 200_000, 0.4),
         reason="Consistently positive net inflow and a long horizon - ideal for a monthly SIP."),
    dict(name="Personal Loan (pre-approved)", blocks=['Personal Loan'], family="Lending",
         eligible=lambda r: _n(r, "credit_score") >= T["score_good"] - 60 and _n(r, "net_flow") < 0,
         score=lambda r: 0.55 + min(abs(_n(r, "net_flow")) / 300_000, 0.35),
         reason="Outflows exceed inflows with a serviceable score - a pre-approved line pre-empts attrition."),
    dict(name="Home Loan Balance Transfer", blocks=['Home Loan'], family="Lending",
         eligible=lambda r: _n(r, "credit_score") >= T["score_high"] and _n(r, "annual_income") > T["income_high"] and _n(r, "age") < 55,
         score=lambda r: 0.5 + min(_n(r, "annual_income") / 5_000_000, 0.4),
         reason="High income and clean credit - competitive rate on a balance transfer."),
    dict(name="Term & Health Insurance", blocks=['Insurance'], family="Insurance",
         eligible=lambda r: _n(r, "age") >= 28 and _n(r, "num_products") < 5,
         score=lambda r: 0.45 + _n(r, "age") / 200,
         reason="Protection gap in the current holding mix at this life stage."),
    dict(name="Digital Savings Upgrade + UPI Cashback", blocks=[], family="Engagement",
         eligible=lambda r: _n(r, "digital_ratio") < T["digital_low"],
         score=lambda r: 0.4 + (0.4 - _n(r, "digital_ratio")),
         reason="Mostly branch/ATM led - digital nudges lower cost-to-serve and raise stickiness."),
    dict(name="Reactivation Offer (zero-balance + cashback)", blocks=[], family="Engagement",
         eligible=lambda r: _n(r, "recency_days") > T["recency_dormant"],
         score=lambda r: 0.85 + min(_n(r, "recency_days") / 400, 0.3),
         reason="No activity for a long stretch - a fee waiver plus cashback is the cheapest win-back."),
    dict(name="Salary Account Conversion", blocks=[], family="Deposits",
         eligible=lambda r: _n(r, "annual_income") > T["income_mid"] and _n(r, "num_products") <= 2,
         score=lambda r: 0.5,
         reason="Income is banked elsewhere - converting the salary credit anchors the relationship."),
]


def _held(row) -> set:
    v = row.get("products_held", "")
    return set(str(v).split("|")) if isinstance(v, str) else set()


def recommend_for_customer(row: pd.Series, segment: str = "", top_n: int | None = None) -> list[dict]:
    top_n = top_n or SETTINGS.top_n_products
    held = _held(row)
    out = []
    for p in PRODUCT_CATALOG:
        # a held product blocks its whole family, so 'Credit Card' suppresses
        # 'Platinum Credit Card' even though the names differ
        if p["name"] in held or (held & set(p.get("blocks", []))):
            continue
        try:
            if not p["eligible"](row):
                continue
        except Exception:
            continue
        out.append({"product": p["name"], "family": p["family"],
                    "score": round(float(p["score"](row)), 3), "reason": p["reason"]})
    out.sort(key=lambda d: -d["score"])
    if not out:
        # fully penetrated or genuinely ineligible - say so instead of returning nothing
        return [{"product": "No new product offer", "family": "Relationship",
                 "score": 0.0,
                 "reason": (f"Already holds {len(held)} products and does not currently meet "
                            "the eligibility bar on balance, bureau score or activity. "
                            "Route to servicing and a credit-health nudge rather than a campaign.")}]
    return out[:top_n]


def recommend_table(f: pd.DataFrame, labels: pd.Series, top_n: int | None = None) -> pd.DataFrame:
    rows = []
    for cid, row in f.iterrows():
        seg = labels.loc[cid]
        for rank, rec in enumerate(recommend_for_customer(row, seg, top_n), start=1):
            rows.append({"customer_id": cid, "segment": seg, "rank": rank, **rec})
    return pd.DataFrame(rows)


def recommend_for_segment(f: pd.DataFrame, labels: pd.Series, segment: str,
                          top_n: int = 5) -> dict:
    sub = f[labels.values == segment]
    if sub.empty:
        return {"segment": segment, "error": "no customers in this segment"}
    tally = {}
    for _, row in sub.iterrows():
        for rec in recommend_for_customer(row, segment, top_n=5):
            t = tally.setdefault(rec["product"], {"product": rec["product"], "family": rec["family"],
                                                  "customers": 0, "avg_score": 0.0,
                                                  "reason": rec["reason"]})
            t["customers"] += 1
            t["avg_score"] += rec["score"]
    for t in tally.values():
        t["avg_score"] = round(t["avg_score"] / t["customers"], 3)
        t["coverage_pct"] = round(t["customers"] / len(sub) * 100, 1)
    ranked = sorted(tally.values(), key=lambda d: (-d["customers"], -d["avg_score"]))[:top_n]
    return {"segment": segment, "segment_size": int(len(sub)), "products": ranked,
            "strategy": SEGMENT_STRATEGY.get(segment, SEGMENT_STRATEGY["_default"])}


SEGMENT_STRATEGY = {
    "Priority": ("Relationship-manager led. Protect share of wallet: dedicated RM, "
                 "preferential FD rates, wealth advisory, invite-only card upgrades. "
                 "Measure on revenue per customer, not on campaign volume."),
    "Regular": ("Automate the up-sell. Trigger-based journeys (salary credit, large debit, "
                "balance spike) with pre-approved offers; push digital adoption to cut "
                "cost-to-serve and increase touchpoints."),
    "Dormant": ("Win back cheaply before writing off. Sequenced reactivation: fee waiver, "
                "UPI cashback for the first 3 transactions, then a survey call for the "
                "non-responders to find out where the money went."),
    "_default": ("Test-and-learn: run a small holdout, measure incremental product uptake, "
                 "then scale the winning offer."),
}

RETENTION_PLAYBOOK = {
    "Priority": ["Assign a named relationship manager and a 30-day contact cadence",
                 "Fee waivers on locker, forex markup and card annual charges",
                 "Alert on any 30%+ balance drop - that is the churn tell",
                 "Family banking: onboard spouse/children to deepen the household"],
    "Regular": ["Auto-sweep FD so idle balance earns without effort",
                "Reward the 3rd, 5th and 10th monthly transaction to build habit",
                "Pre-approved credit limit shown inside the app, no paperwork",
                "Nudge to add a 2nd product within 90 days of onboarding"],
    "Dormant": ["Zero-balance conversion so the account is never penalised into closure",
                "Cashback on the first three UPI transactions after reactivation",
                "Re-KYC via video call to remove the branch-visit friction",
                "If unresponsive after 3 waves, stop spending and move to an annual touch"],
}


def retention_actions(segment: str) -> list[str]:
    return RETENTION_PLAYBOOK.get(segment, RETENTION_PLAYBOOK["Regular"])
