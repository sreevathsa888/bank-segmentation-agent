"""Command line entry point.

  python -m bankagent.cli generate --customers 2000 --months 12
  python -m bankagent.cli pipeline
  python -m bankagent.cli ask "Segment customers into priority, regular and dormant"
  python -m bankagent.cli chat
  python -m bankagent.cli demo
"""
from __future__ import annotations

import argparse

from .agent.orchestrator import BankingAgent

DEMO_QUERIES = [
    "Segment customers into priority, regular and dormant customers based on balance "
    "being maintained and frequency of transactions",
    "On what basis were priority customers selected?",
    "What is the average size of transactions for priority and regular customers?",
    "Which regular customers can be converted to priority customers? What should be done for the same?",
    "Which products should we cross-sell to dormant customers?",
    "How good is the segmentation model?",
]


def main(argv=None):
    p = argparse.ArgumentParser(prog="bankagent", description="Retail-banking segmentation agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="create the synthetic dataset")
    g.add_argument("--customers", type=int, default=2000)
    g.add_argument("--months", type=int, default=12)
    g.add_argument("--seed", type=int, default=42)

    r = sub.add_parser("pipeline", help="run the full batch pipeline")
    r.add_argument("--method", default=None, choices=["rules", "ml", "hybrid"])
    r.add_argument("--k", type=int, default=None)

    a = sub.add_parser("ask", help="ask one natural-language question")
    a.add_argument("query", nargs="+")

    sub.add_parser("chat", help="interactive REPL")
    sub.add_parser("demo", help="run the six scripted problem-statement queries")

    args = p.parse_args(argv)

    if args.cmd == "generate":
        from .data.generate_synthetic import generate
        c, t = generate(args.customers, args.months, args.seed)
        print(f"customers={len(c):,}  transactions={len(t):,}")
        return

    if args.cmd == "pipeline":
        from .pipeline import run
        run(method=args.method, k=args.k)
        return

    ag = BankingAgent()

    if args.cmd == "ask":
        print(ag.ask(" ".join(args.query)))
        return

    if args.cmd == "demo":
        for q in DEMO_QUERIES:
            print("\n" + "=" * 78 + f"\nUSER: {q}\n" + "-" * 78)
            print(ag.ask(q))
        return

    print("Interactive agent. Type 'exit' to quit.\n")
    while True:
        try:
            q = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit", "q", ""}:
            break
        print(f"\nagent >\n{ag.ask(q)}\n")


if __name__ == "__main__":
    main()
