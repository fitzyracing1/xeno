"""Command line: python -m weight_approval demo | run | compare"""
from __future__ import annotations

import argparse
import json
import sys

from . import puzzles as P
from .approvers import CLIApprover, OracleApprover, ScriptedApprover
from .core import run_search
from .demo import run_demo
from .metrics import compare, default_seeds, format_table, summarize


def _print_run(res, show_audit: bool) -> None:
    print(f"\nmode: {res.mode}; stop: {res.stop_reason}; solutions: {res.solutions or 'none'}")
    print(f"tokens spent: {res.tokens_spent} (on dead ends: {res.tokens_on_dead_ends}); "
          f"tokens to first solution: {res.tokens_to_first_solution if res.tokens_to_first_solution is not None else '-'}")
    print(f"questions asked: {res.questions_asked} (yes {res.yes_count}, no {res.no_count})")
    if show_audit:
        print("audit log:")
        print(json.dumps(res.audit, indent=2))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="weight_approval",
                                description="Approval-gated search: ask yes/no before every deeper step.")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("demo", help="run the scripted demo with PASS/FAIL checks")

    r = sub.add_parser("run", help="interactive y/n run (you answer every weight approval)")
    r.add_argument("--puzzle", choices=sorted(P.BUILT_IN), default="linear")
    r.add_argument("--budget", type=int, default=1000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--timeout", type=float, default=0.0, help="seconds before an unanswered question counts as no")
    r.add_argument("--answers", default=None, help="comma-separated scripted answers instead of prompting, e.g. y,n,y")
    r.add_argument("--oracle", action="store_true", help="let the simulated oracle answer")
    r.add_argument("--audit", action="store_true", help="print the full audit log as JSON")

    c = sub.add_parser("compare", help="gated vs ungated comparison table")
    c.add_argument("--budget", type=int, default=5000)
    c.add_argument("--seeds", type=int, default=10)

    args = p.parse_args(argv)
    if args.cmd == "demo":
        return run_demo()
    if args.cmd == "run":
        puzzle = P.BUILT_IN[args.puzzle]
        if args.oracle:
            approver = OracleApprover()
        elif args.answers is not None:
            approver = ScriptedApprover([a for a in args.answers.split(",") if a.strip()])
        else:
            approver = CLIApprover(timeout=args.timeout)
            print(f"Puzzle: {puzzle.prompt}")
            print("Answer y or n before each deeper step. A no prunes that path.")
        res = run_search(puzzle, approver, budget=args.budget, seed=args.seed)
        _print_run(res, args.audit)
        return 0
    if args.cmd == "compare":
        rows = compare(list(P.BUILT_IN.values()), list(range(args.seeds)), budget=args.budget)
        print(format_table(rows))
        print(json.dumps(summarize(rows), indent=2))
        return 0
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
