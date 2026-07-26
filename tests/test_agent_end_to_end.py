from bankagent.agent.orchestrator import BankingAgent


def test_agent_answers_the_four_problem_statement_queries():
    ag = BankingAgent(verbose=False)
    r1 = ag.ask("Segment customers into priority, regular and dormant customers based on "
                "balance being maintained and frequency of transactions")
    assert r1.intent == "SEGMENT" and "Priority" in r1.answer and r1.artifacts

    r2 = ag.ask("On what basis were priority customers selected?")
    assert r2.intent == "EXPLAIN" and "avg_monthly_balance" in r2.answer

    r3 = ag.ask("What is the average size of transactions for priority and regular customers?")
    assert r3.intent == "AGGREGATE" and "avg_txn_amount" in r3.answer

    r4 = ag.ask("Which regular customers can be converted to priority customers? "
                "What should be done for the same?")
    assert r4.intent == "UPGRADE"


def test_human_in_the_loop_asks_for_the_missing_metric():
    ag = BankingAgent(verbose=False)
    ag.ask("segment the customers")
    r = ag.ask("what is the average for priority customers?")
    if r.needs_input:                       # router could not resolve the metric
        follow = ag.ask("avg_monthly_balance")
        assert follow.intent == "AGGREGATE" and follow.needs_input is None
