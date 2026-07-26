import pytest

from bankagent.data.generate_synthetic import generate
from bankagent.tools.features import build_features
from bankagent.tools.segmentation import segment_customers


@pytest.fixture(scope="session")
def raw():
    return generate(n_customers=300, months=12, seed=7, write=False)


@pytest.fixture(scope="session")
def feats(raw):
    customers, txns = raw
    customers = customers.drop_duplicates(subset="customer_id")
    customers["annual_income"] = customers["annual_income"].fillna(customers["annual_income"].median())
    customers["credit_score"] = customers["credit_score"].fillna(customers["credit_score"].median())
    txns = txns.copy()
    txns["month"] = txns["txn_date"].dt.to_period("M")
    return build_features(customers, txns)


@pytest.fixture(scope="session")
def result(feats):
    return segment_customers(feats, method="hybrid", k=3)
