import pandas as pd

from bankagent.tools.features import CLUSTER_FEATURES, build_features, scale_matrix


def test_one_row_per_customer(raw, feats):
    customers, _ = raw
    assert len(feats) == customers["customer_id"].nunique()
    assert feats.index.name == "customer_id"


def test_no_missing_values_in_cluster_features(feats):
    cols = [c for c in CLUSTER_FEATURES if c in feats.columns]
    assert feats[cols].isna().sum().sum() == 0


def test_derived_columns_are_consistent(feats):
    assert (feats["txn_freq_per_month"] >= 0).all()
    assert (feats["recency_days"] >= 0).all()
    assert (feats["digital_ratio"].between(0, 1)).all()
    assert (feats["max_monthly_balance"] >= feats["min_monthly_balance"]).all()


def test_scaling_is_standardised(feats):
    X, cols, _ = scale_matrix(feats)
    assert X.shape == (len(feats), len(cols))
    assert abs(X.mean()) < 1e-6
