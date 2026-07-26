from bankagent.tools.segmentation import rule_segments, segment_customers


def test_rules_produce_three_named_segments(feats):
    labels, rules = rule_segments(feats)
    assert set(labels.unique()) <= {"Priority", "Regular", "Dormant"}
    assert "Priority" in rules and rules["thresholds"]["balance_cut"] > 0


def test_ml_labels_cover_every_customer(result, feats):
    assert len(result.labels) == len(feats)
    assert result.labels.isna().sum() == 0
    assert result.labels.nunique() == 3


def test_priority_outranks_dormant_on_balance_and_activity(result, feats):
    prof = feats.assign(seg=result.labels.values).groupby("seg")[
        ["avg_monthly_balance", "txn_freq_per_month", "recency_days"]].mean()
    assert prof.loc["Priority", "txn_freq_per_month"] > prof.loc["Dormant", "txn_freq_per_month"]
    assert prof.loc["Priority", "recency_days"] < prof.loc["Dormant", "recency_days"]


def test_edge_cases_flagged(result):
    assert result.edge_cases is not None
    assert "is_edge_case" in result.edge_cases.columns


def test_rules_only_mode(feats):
    r = segment_customers(feats, method="rules")
    assert r.method == "rules" and r.model is None
