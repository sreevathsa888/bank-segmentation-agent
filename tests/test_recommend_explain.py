from bankagent.tools import explain, recommend, upgrade


def test_recommendations_exclude_products_already_held(feats, result):
    cid = feats.index[0]
    row = feats.loc[cid]
    held = set(str(row["products_held"]).split("|"))
    recs = recommend.recommend_for_customer(row, result.labels.loc[cid])
    assert all(r["product"] not in held for r in recs)
    assert all("reason" in r for r in recs)


def test_held_products_block_their_family(feats, result):
    """A customer holding 'Credit Card' must not be pitched 'Platinum Credit Card'."""
    holders = feats[feats["products_held"].str.contains("Credit Card", na=False)]
    assert len(holders) > 0
    for cid in holders.index[:20]:
        recs = recommend.recommend_for_customer(feats.loc[cid], result.labels.loc[cid])
        assert all("Credit Card" not in r["product"] for r in recs)


def test_fully_penetrated_customer_gets_an_explicit_no_offer(feats, result):
    """The engine never returns an empty list - it explains why instead."""
    for cid in feats.index[:200]:
        recs = recommend.recommend_for_customer(feats.loc[cid], result.labels.loc[cid])
        assert len(recs) >= 1


def test_segment_recommendation_has_strategy(feats, result):
    out = recommend.recommend_for_segment(feats, result.labels, "Dormant")
    assert out["segment_size"] > 0 and out["products"] and out["strategy"]


def test_explanation_returns_path_and_drivers(feats, result):
    cid = feats.index[3]
    e = explain.explain_customer(feats, result.labels, cid)
    assert e["segment"] in set(result.labels)
    assert e["top_drivers"] and 0 <= e["surrogate_fidelity"] <= 1


def test_surrogate_fidelity_is_high(feats, result):
    assert explain.surrogate_rules(feats, result.labels)["fidelity"] > 0.8


def test_upgrade_candidates_come_from_the_source_segment(feats, result):
    out = upgrade.upgrade_candidates(feats, result.labels, "Regular", "Priority", top_n=10)
    if out.get("n_candidates"):
        ids = out["candidates"]["customer_id"]
        assert (result.labels.loc[ids] == "Regular").all()
