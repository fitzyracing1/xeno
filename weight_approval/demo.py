"""Scripted demo with PASS/FAIL checks."""
from __future__ import annotations

import io
from typing import List, Optional, Tuple

from . import puzzles as P
from .approvers import CLIApprover, OracleApprover, ScriptedApprover
from .core import InvariantError, Ledger, Approval, Policy, check_invariants, run_search
from .metrics import compare, default_seeds, format_table, summarize

SEEDS = default_seeds()
BUDGET = 5000


class Checks:
    def __init__(self) -> None:
        self.results: List[Tuple[str, bool]] = []

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.results.append((name, bool(ok)))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))

    def report(self) -> int:
        n = sum(1 for _, ok in self.results if ok)
        total = len(self.results)
        ok = n == total
        print(f"\nChecks: {n}/{total} passed -> {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1


def _print_audit(res, limit: Optional[int] = None) -> None:
    for e in res.audit:
        if e["event"] == "question":
            print(f"    Q{e['question']:>2} depth {e['depth']}  {e['description']:<26} "
                  f"weight {e['weight_before']:.3f} -> {e['answer']:<9} -> {e['weight_after']:.3f}"
                  f"  ({e['status_after']}, released {e['tokens_released']})")
        elif e["event"] == "spend":
            print(f"        tool {e['tool']:<16} on {e['description']:<26} spent {e['tokens']:>3} tokens"
                  f"  -> {e['outcome']} ({e['detail']}); total {e['tokens_spent_total']}")
        elif e["event"] == "solution":
            print(f"        SOLUTION {e['value']} verified={e['verified']} after {e['tokens_spent_total']} tokens")
        elif e["event"] == "auto_reject":
            print(f"        auto-reject {e['description']} ({e['reason']}, {e['tokens_left']} tokens left)")


def run_demo() -> int:
    c = Checks()
    print("weight-approval-system demo (simulated tokens, no real AI or network calls)\n")

    # 1. one gated run, question by question
    p = P.BUILT_IN["linear"]
    print(f"1) Gated search on: {p.prompt}")
    print("   The oracle stands in for a human and answers yes only for paths that lead to a real solution.")
    g = run_search(p, OracleApprover(), budget=BUDGET, seed=0)
    _print_audit(g)
    c.check("gated run found a verified solution", g.solutions and all(P.verify_solution(p, s) for s in g.solutions),
            f"solutions={g.solutions}")
    qs = [e for e in g.audit if e["event"] == "question"]
    spends = [e for e in g.audit if e["event"] == "spend"]
    c.check("every deeper step was asked about first",
            len(spends) == sum(1 for q in qs if q["answer"] == "yes") and len(qs) == g.questions_asked,
            f"{len(qs)} questions, {sum(1 for q in qs if q['answer'] == 'yes')} yes, {len(spends)} tool steps")
    c.check("every no pruned its path and spent nothing there",
            all(q["status_after"] == "pruned" for q in qs if q["answer"] != "yes") and g.tokens_on_dead_ends == 0,
            f"{g.no_count} no answers, {g.tokens_on_dead_ends} tokens on dead ends")
    c.check("every yes raised (or kept) the path weight",
            all(q["weight_after"] >= q["weight_before"] for q in qs if q["answer"] == "yes"))
    c.check("audit log passes the approval invariant", not check_invariants(g, gated=True) and g.invariant_ok)

    # 2. ungated baseline on the same puzzle and seed
    u = run_search(p, None, budget=BUDGET, seed=0, gated=False)
    print(f"\n2) Ungated greedy search on the same puzzle and seed: {u.tokens_spent} tokens, "
          f"{u.tokens_on_dead_ends} on dead ends, first solution after {u.tokens_to_first_solution} tokens")
    c.check("ungated baseline asked no questions", u.questions_asked == 0)
    c.check("ungated baseline also found a solution", bool(u.solutions))

    # 3. comparison over all puzzles and seeds
    rows = compare(list(P.BUILT_IN.values()), SEEDS, budget=BUDGET)
    s = summarize(rows)
    print(f"\n3) Comparison over {len(P.BUILT_IN)} puzzles x {len(SEEDS)} seeds (budget {BUDGET} each)")
    print(format_table(rows))
    gt, ut = s["gated"], s["ungated"]
    print(f"   totals: gated {gt['tokens_spent']} tokens ({gt['tokens_on_dead_ends']} on dead ends, "
          f"{gt['questions']} questions); ungated {ut['tokens_spent']} tokens "
          f"({ut['tokens_on_dead_ends']} on dead ends, {ut['questions']} questions)")
    c.check("gated search solved every run", gt["solved"] == s["runs"], f"{gt['solved']}/{s['runs']}")
    c.check("ungated search solved every run", ut["solved"] == s["runs"], f"{ut['solved']}/{s['runs']}")
    c.check("gated search wasted no tokens on dead ends", gt["tokens_on_dead_ends"] == 0)
    c.check("gated search spent fewer tokens on dead ends than ungated",
            gt["tokens_on_dead_ends"] < ut["tokens_on_dead_ends"],
            f"{gt['tokens_on_dead_ends']} vs {ut['tokens_on_dead_ends']}")
    c.check("gated search reached the first solution with fewer tokens on average",
            gt["avg_tokens_to_first_solution"] < ut["avg_tokens_to_first_solution"],
            f"{gt['avg_tokens_to_first_solution']} vs {ut['avg_tokens_to_first_solution']}")
    c.check("gated search never used more tokens to the first solution than ungated in any run",
            s["gated_not_worse_runs"] == s["runs"], f"{s['gated_not_worse_runs']}/{s['runs']}")
    c.check("approval invariant held in every gated run", s["invariants_ok"])

    # 4. determinism
    again = compare(list(P.BUILT_IN.values()), SEEDS, budget=BUDGET)
    a1 = [run_search(P.BUILT_IN["quadratic"], OracleApprover(), seed=3).audit for _ in range(2)]
    c.check("same seed gives the same result and audit log",
            [r["gated"].audit for r in rows] == [r["gated"].audit for r in again]
            and [r["ungated"].audit for r in rows] == [r["ungated"].audit for r in again]
            and a1[0] == a1[1])

    # 5. policies and other approvers
    print("\n4) Policies and other approvers")
    small = run_search(p, OracleApprover(), budget=60, seed=0)
    autos = [e for e in small.audit if e["event"] == "auto_reject"]
    print(f"   budget 60: spent {small.tokens_spent}, stop reason '{small.stop_reason}', "
          f"{len(autos)} auto-reject(s)")
    c.check("budget exhaustion auto-rejects without asking and never overspends",
            small.stop_reason == "budget exhausted" and small.tokens_spent <= 60 and len(autos) >= 1)

    yes_run = run_search(p, ScriptedApprover(["y"] * 3), budget=BUDGET, seed=0)
    c.check("scripted answers that run out count as no (paths pruned, search stops)",
            yes_run.stop_reason == "frontier empty" and yes_run.no_count >= 1
            and all(n["status"] != "frontier" for n in yes_run.nodes),
            f"stop '{yes_run.stop_reason}', {yes_run.no_count} no/no-answer")

    out = io.StringIO()
    cli = CLIApprover(stdin=io.StringIO("maybe\nyes\nn\n"), stdout=out)
    cli_run = run_search(p, cli, budget=BUDGET, seed=0)
    cli_qs = [e for e in cli_run.audit if e["event"] == "question"]
    c.check("CLI approver re-asks on invalid input, reads y/n, and end of input counts as no",
            "please answer y or n" in out.getvalue() and cli_run.yes_count == 1
            and [q["answer"] for q in cli_qs[:2]] == ["yes", "no"]
            and all(q["answer"] == "no_answer" for q in cli_qs[2:]),
            f"answers {[q['answer'] for q in cli_qs]}")

    led = Ledger(100)
    blocked = False
    try:
        led.spend(10, 0, None, "planner")
    except InvariantError:
        blocked = True
    led.record_approval(Approval(1, 1, 0, "no", 0))
    blocked_no = False
    try:
        led.spend(10, 0, 1, "planner")
    except InvariantError:
        blocked_no = True
    c.check("ledger refuses a spend with no approval or with a no", blocked and blocked_no and led.spent == 0)

    wrong = compare(list(P.BUILT_IN.values()), SEEDS, budget=BUDGET, mistakes=(1,))
    sw = summarize(wrong)
    print(f"   if the human wrongly says no to the very first question: gated solved "
          f"{sw['gated']['solved']}/{sw['runs']} runs")
    c.check("a wrong no on the root path loses the solution (human answers matter)",
            sw["gated"]["solved"] == 0)

    return c.report()
