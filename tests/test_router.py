import pytest

from bankagent.agent.router import parse_query


@pytest.mark.parametrize("q,expected", [
    ("Segment customers into priority, regular and dormant based on balance", "SEGMENT"),
    ("On what basis were priority customers selected?", "EXPLAIN"),
    ("What is the average size of transactions for priority and regular customers?", "AGGREGATE"),
    ("Which regular customers can be converted to priority customers?", "UPGRADE"),
    ("Which products should we cross-sell to dormant customers?", "RECOMMEND"),
    ("How good is the segmentation model? show me the silhouette", "EVALUATE"),
    ("Show me a chart of the segments", "VISUALIZE"),
    ("Describe the persona of each segment", "PERSONA"),
    ("Are there missing values in the data?", "EDA"),
])
def test_intents(q, expected):
    assert parse_query(q).intent == expected


def test_metric_and_segment_extraction():
    i = parse_query("What is the average size of transactions for priority and regular customers?")
    assert i.params["metric"] == "avg_txn_amount"
    assert i.params["agg"] == "mean"
    assert i.params["segments"] == ["Priority", "Regular"]


def test_upgrade_direction_follows_the_sentence():
    i = parse_query("Which regular customers can be converted to priority customers?")
    assert i.params["source"] == "Regular" and i.params["target"] == "Priority"


def test_customer_id_extraction():
    assert parse_query("Why is CUST00042 in its segment?").params["customer_id"] == "CUST00042"
