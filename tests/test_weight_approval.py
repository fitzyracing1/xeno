import io
import json
import os
import subprocess
import sys

import pytest

from weight_approval import puzzles as P
from weight_approval.approvers import (
    CLIApprover, OracleApprover, Question, ScriptedApprover, parse_answer,
)
from weight_approval.core import (
    Approval, AuditLog, InvariantError, Ledger, Policy, SearchTree, check_invariants,
    child_weight, run_search, weight_after_no, weight_after_yes,
)
from weight_approval.demo import run_demo
from weight_approval.metrics import compare, default_seeds, summarize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = list(P.BUILT_IN.values())


def questions(res):
    return [e for e in res.audit if e["event"] == "question"]


def spends(res):
    return [e for e in res.audit if e["event"] == "spend"]


# ---------------------------------------------------------------- puzzles and tools

def test_built_in_solutions():
    assert P.real_solutions(P.BUILT_IN["factor"]) == [43]
    assert P.real_solutions(P.BUILT_IN["linear"]) == [21]
    assert P.real_solutions(P.BUILT_IN["quadratic"]) == [10, 17]


@pytest.mark.parametrize("p", ALL, ids=list(P.BUILT_IN))
def test_tree_leaves_cover_candidates(p):
    vals = P.leaf_values(p, ())
    assert len(vals) == len(set(vals))
    for s in P.real_solutions(p):
        assert s in vals
    assert P.leads_to_solution(p, ())


@pytest.mark.parametrize("p", ALL, ids=list(P.BUILT_IN))
def test_leads_to_solution_consistent_with_children(p):
    stack = [()]
    while stack:
        path = stack.pop()
        kids = P.children(p, path)
        if kids:
            assert P.leads_to_solution(p, path) == any(P.leads_to_solution(p, k) for k in kids)
            stack.extend(kids)
        elif path:
            assert P.leads_to_solution(p, path) == (path[-1] in P.real_solutions(p))


def test_leaf_tool_reports_solution_and_dead_end():
    import random
    p = P.BUILT_IN["linear"]
    ok = P.use_tool(p, (2, 0, 21), random.Random(0))
    bad = P.use_tool(p, (2, 0, 22), random.Random(0))
    assert ok.outcome == "solution" and ok.solution == 21
    assert bad.outcome == "dead_end" and bad.solution is None
    f = P.BUILT_IN["factor"]
    assert P.use_tool(f, (8, 43), random.Random(0)).outcome == "solution"
    assert P.use_tool(f, (0, 2), random.Random(0)).outcome == "dead_end"


def test_middle_tool_promise_is_seeded():
    import random
    p = P.BUILT_IN["linear"]
    a = P.use_tool(p, (), random.Random(5)).promises
    b = P.use_tool(p, (), random.Random(5)).promises
    c = P.use_tool(p, (), random.Random(6)).promises
    assert a == b and a != c


# ---------------------------------------------------------------- weights and ranking

def test_yes_raises_weight_toward_one():
    assert weight_after_yes(0.5) == 0.75
    assert weight_after_yes(0.75) == 0.875
    assert weight_after_yes(1.0) == 1.0
    for w in (0.0, 0.1, 0.3, 0.9):
        assert w <= weight_after_yes(w) <= 1.0


def test_no_lowers_weight():
    assert weight_after_no(0.8) == 0.2
    for w in (0.0, 0.2, 0.7, 1.0):
        assert weight_after_no(w) <= w


def test_child_weight_mixes_parent_and_promise():
    assert child_weight(0.8, 0.2) == 0.5
    assert child_weight(1.0, 1.0) == 1.0


def test_ranking_highest_weight_then_shallower_then_older():
    t = SearchTree(P.BUILT_IN["linear"])
    a = t.add_child(t.root, (0,), 0.3)
    b = t.add_child(t.root, (1,), 0.9)
    c = t.add_child(t.root, (2,), 0.9)
    t.root.status = "expanded"
    assert t.next_candidate() is b  # tie between b and c: earlier id wins
    b.weight = 0.95
    assert t.next_candidate() is b
    b.status = "pruned"
    c.status = "pruned"
    assert t.next_candidate() is a
    a.status = "pruned"
    assert t.next_candidate() is None


def test_ranking_tie_prefers_shallower():
    t = SearchTree(P.BUILT_IN["linear"])
    t.root.status = "expanded"
    a = t.add_child(t.root, (0,), 0.6)
    a.status = "expanded"
    deep = t.add_child(a, (0, 0), 0.6)
    shallow = t.add_child(t.root, (1,), 0.6)
    assert deep.id < shallow.id
    assert t.next_candidate() is shallow


def test_yes_raises_and_no_prunes_in_run():
    res = run_search(P.BUILT_IN["linear"], OracleApprover(), seed=0)
    for q in questions(res):
        if q["answer"] == "yes":
            assert q["weight_after"] >= q["weight_before"]
            assert q["tokens_released"] == q["step_cost"]
        else:
            assert q["weight_after"] < q["weight_before"]
            assert q["status_after"] == "pruned"


def test_next_question_is_highest_weight_frontier_path():
    # replay: at each question the asked node had the max weight among nodes that were
    # on the frontier at that moment. Reconstruct from the audit log.
    for p in ALL:
        for seed in range(5):
            res = run_search(p, OracleApprover(), seed=seed)
            weights = {0: 0.5}
            status = {0: "frontier"}
            depth = {0: 0}
            first_asked = {}
            for q in questions(res):
                first_asked.setdefault(q["node_id"], q["weight_before"])
            for e in res.audit:
                if e["event"] == "question":
                    frontier = [n for n, s in status.items() if s == "frontier"]
                    best = min(frontier, key=lambda n: (-weights[n], depth[n], n))
                    assert best == e["node_id"]
                    weights[e["node_id"]] = e["weight_after"]
                    if e["answer"] != "yes":
                        status[e["node_id"]] = "pruned"
                elif e["event"] == "spend":
                    n = e["node_id"]
                    if e["outcome"] == "expanded":
                        status[n] = "expanded"
                        node = res.nodes[n]
                        kids = [m for m in res.nodes if m["parent"] == n]
                        for k in kids:
                            # a child's starting weight is its weight_before at its first question,
                            # or its final weight if it was never asked about
                            weights[k["id"]] = first_asked.get(k["id"], k["weight"])
                            depth[k["id"]] = k["depth"]
                            status[k["id"]] = "frontier"
                    else:
                        status[n] = e["outcome"]


# ---------------------------------------------------------------- gate invariant

@pytest.mark.parametrize("p", ALL, ids=list(P.BUILT_IN))
def test_every_spend_has_prior_yes(p):
    for seed in range(5):
        res = run_search(p, OracleApprover(), seed=seed)
        qs = {q["approval_id"]: q for q in questions(res)}
        for s in spends(res):
            q = qs[s["approval_id"]]
            assert q["answer"] == "yes" and q["node_id"] == s["node_id"] and q["seq"] < s["seq"]
        assert len(spends(res)) == sum(1 for q in qs.values() if q["answer"] == "yes")
        assert check_invariants(res) == []


def test_ledger_refuses_spend_without_approval():
    led = Ledger(100)
    with pytest.raises(InvariantError):
        led.spend(10, 0, None, "planner")
    with pytest.raises(InvariantError):
        led.spend(10, 0, 99, "planner")
    assert led.spent == 0


def test_ledger_refuses_spend_on_no_or_other_node_or_over_release():
    led = Ledger(100)
    led.record_approval(Approval(1, 1, 0, "no", 0))
    led.record_approval(Approval(2, 2, 0, "no_answer", 0))
    led.record_approval(Approval(3, 3, 0, "yes", 20))
    for aid in (1, 2):
        with pytest.raises(InvariantError):
            led.spend(5, 0, aid, "planner")
    with pytest.raises(InvariantError):
        led.spend(5, 1, 3, "planner")
    with pytest.raises(InvariantError):
        led.spend(25, 0, 3, "planner")
    led.spend(20, 0, 3, "planner")
    with pytest.raises(InvariantError):
        led.spend(1, 0, 3, "planner")  # approval already used up
    assert led.spent == 20


def test_ungated_ledger_allows_spend_without_approval():
    led = Ledger(100, gated=False)
    led.spend(10, 0, None, "planner")
    assert led.spent == 10


def test_invariant_checker_catches_tampering():
    res = run_search(P.BUILT_IN["linear"], OracleApprover(), seed=0)
    tampered = json.loads(json.dumps(res.audit))
    for e in tampered:
        if e["event"] == "spend":
            e["approval_id"] = None
            break
    res.audit = tampered
    assert any("no recorded approval" in m for m in check_invariants(res))

    res2 = run_search(P.BUILT_IN["linear"], OracleApprover(), seed=0)
    no_q = next(q for q in questions(res2) if q["answer"] == "no")
    res2.audit.append({"seq": 999, "event": "spend", "node_id": no_q["node_id"], "path": no_q["path"],
                       "tokens": 5, "approval_id": no_q["approval_id"],
                       "tokens_spent_total": res2.tokens_spent + 5})
    res2.tokens_spent += 5
    msgs = check_invariants(res2)
    assert any("approval answer was no" in m for m in msgs)
    assert any("rejected path" in m for m in msgs)


def test_gated_requires_approver():
    with pytest.raises(ValueError):
        run_search(P.BUILT_IN["linear"], None)


# ---------------------------------------------------------------- pruning

def test_pruned_path_never_asked_or_spent_again():
    for p in ALL:
        for seed in range(5):
            res = run_search(p, OracleApprover(), seed=seed, policy=Policy(stop_on_first_solution=False))
            pruned = [tuple(q["path"]) for q in questions(res) if q["answer"] != "yes"]
            for q in questions(res):
                path = tuple(q["path"])
                assert not any(len(r) < len(path) and path[:len(r)] == r for r in pruned)
            ids = [q["node_id"] for q in questions(res)]
            assert len(ids) == len(set(ids))  # each path asked at most once
            for s in spends(res):
                path = tuple(s["path"])
                assert not any(path[:len(r)] == r for r in pruned)


def test_no_on_root_stops_everything():
    res = run_search(P.BUILT_IN["factor"], ScriptedApprover(["n"]), seed=0)
    assert res.tokens_spent == 0 and res.questions_asked == 1 and not res.solutions
    assert res.stop_reason == "frontier empty"


def test_find_all_solutions_when_not_stopping():
    p = P.BUILT_IN["quadratic"]
    res = run_search(p, OracleApprover(), seed=1, policy=Policy(stop_on_first_solution=False))
    assert sorted(res.solutions) == [10, 17]
    assert res.tokens_on_dead_ends == 0


# ---------------------------------------------------------------- budget

def test_budget_never_exceeded():
    for budget in (0, 10, 20, 45, 60, 100, 109, 110):
        for p in ALL:
            g = run_search(p, OracleApprover(), budget=budget, seed=2)
            u = run_search(p, None, budget=budget, seed=2, gated=False)
            assert g.tokens_spent <= budget and u.tokens_spent <= budget


def test_budget_exhausted_auto_rejects_without_asking():
    res = run_search(P.BUILT_IN["linear"], OracleApprover(), budget=60, seed=0)
    assert res.stop_reason == "budget exhausted"
    autos = [e for e in res.audit if e["event"] == "auto_reject"]
    assert len(autos) == 1
    assert res.tokens_spent == 50
    assert all(n["status"] != "frontier" for n in res.nodes)


def test_zero_budget():
    res = run_search(P.BUILT_IN["linear"], OracleApprover(), budget=0, seed=0)
    assert res.tokens_spent == 0 and res.questions_asked == 0 and res.stop_reason == "budget exhausted"


def test_negative_budget_rejected():
    with pytest.raises(ValueError):
        run_search(P.BUILT_IN["linear"], OracleApprover(), budget=-1)


def test_ungated_stops_when_budget_exhausted():
    res = run_search(P.BUILT_IN["linear"], None, budget=100, seed=0, gated=False)
    assert res.stop_reason == "budget exhausted" and res.tokens_spent <= 100


# ---------------------------------------------------------------- approvers

def test_parse_answer():
    assert parse_answer("Y") is True and parse_answer(" yes ") is True
    assert parse_answer("n") is False and parse_answer("NO") is False
    assert parse_answer("maybe") is None and parse_answer("") is None


def test_scripted_approver_and_running_out():
    s = ScriptedApprover(["y", "no", True])
    q = None
    assert [s.ask(q) for _ in range(4)] == [True, False, True, None]
    res = run_search(P.BUILT_IN["linear"], ScriptedApprover(["y"] * 2), seed=0)
    answers = [e["answer"] for e in questions(res)]
    assert answers[:2] == ["yes", "yes"] and set(answers[2:]) <= {"no_answer"}
    assert all(e["status_after"] == "pruned" for e in questions(res) if e["answer"] == "no_answer")


def test_cli_approver_invalid_then_answers():
    out = io.StringIO()
    cli = CLIApprover(stdin=io.StringIO("huh\ny\n"), stdout=out)
    res = run_search(P.BUILT_IN["linear"], cli, seed=0)
    assert "please answer y or n" in out.getvalue()
    assert questions(res)[0]["answer"] == "yes"


def test_cli_timeout_counts_as_no():
    r, w = os.pipe()
    try:
        with os.fdopen(r, "r") as reader:
            out = io.StringIO()
            cli = CLIApprover(timeout=0.2, stdin=reader, stdout=out)
            res = run_search(P.BUILT_IN["linear"], cli, seed=0)
        assert "timed out" in out.getvalue()
        assert res.questions_asked == 1 and questions(res)[0]["answer"] == "no_answer"
        assert res.tokens_spent == 0
    finally:
        os.close(w)


def test_cli_answer_before_timeout_is_used():
    r, w = os.pipe()
    try:
        os.write(w, b"n\n")
        with os.fdopen(r, "r") as reader:
            cli = CLIApprover(timeout=5, stdin=reader, stdout=io.StringIO())
            res = run_search(P.BUILT_IN["linear"], cli, seed=0)
        assert questions(res)[0]["answer"] == "no"
    finally:
        os.close(w)


def test_oracle_mistakes_flip_answers():
    good = run_search(P.BUILT_IN["linear"], OracleApprover(), seed=0)
    bad = run_search(P.BUILT_IN["linear"], OracleApprover(mistakes=[1]), seed=0)
    assert good.solutions == [21]
    assert bad.solutions == [] and bad.tokens_spent == 0


# ---------------------------------------------------------------- audit log

def test_audit_log_records_questions_answers_weights_and_tokens():
    res = run_search(P.BUILT_IN["quadratic"], OracleApprover(), seed=4)
    events = [e["event"] for e in res.audit]
    assert events[0] == "start" and events[-1] == "end"
    assert [e["seq"] for e in res.audit] == list(range(1, len(res.audit) + 1))
    for q in questions(res):
        for k in ("question", "answer", "weight_before", "weight_after", "tokens_released",
                  "tokens_spent_total", "description", "path", "depth"):
            assert k in q
    for s in spends(res):
        for k in ("tool", "tokens", "approval_id", "outcome", "tokens_spent_total"):
            assert k in s
    assert sum(s["tokens"] for s in spends(res)) == res.tokens_spent
    json.loads(json.dumps(res.audit))  # serializable


def test_audit_log_class():
    log = AuditLog()
    log.add("start", a=1)
    log.add("question", a=2)
    assert log.questions() == [{"seq": 2, "event": "question", "a": 2}]
    assert json.loads(log.to_json())[0]["event"] == "start"


# ---------------------------------------------------------------- determinism

@pytest.mark.parametrize("seed", [0, 1, 7])
def test_determinism_same_seed(seed):
    for p in ALL:
        a = run_search(p, OracleApprover(), seed=seed)
        b = run_search(p, OracleApprover(), seed=seed)
        assert a.audit == b.audit and a.nodes == b.nodes
        c = run_search(p, None, seed=seed, gated=False)
        d = run_search(p, None, seed=seed, gated=False)
        assert c.audit == d.audit and c.nodes == d.nodes


def test_different_seeds_change_ungated_behaviour():
    p = P.BUILT_IN["linear"]
    totals = {run_search(p, None, seed=s, gated=False).tokens_spent for s in range(6)}
    assert len(totals) > 1


# ---------------------------------------------------------------- comparison metrics

def test_comparison_metrics_favour_gated_with_oracle():
    rows = compare(ALL, default_seeds())
    s = summarize(rows)
    assert s["runs"] == 30
    assert s["gated"]["solved"] == 30 and s["ungated"]["solved"] == 30
    assert s["gated"]["tokens_on_dead_ends"] == 0
    assert s["ungated"]["tokens_on_dead_ends"] > 0
    assert s["gated"]["avg_tokens_to_first_solution"] < s["ungated"]["avg_tokens_to_first_solution"]
    assert s["gated"]["questions"] > 0 and s["ungated"]["questions"] == 0
    assert s["gated_not_worse_runs"] == 30


def test_dead_end_tokens_never_exceed_total():
    for r in compare(ALL, default_seeds()):
        for mode in ("gated", "ungated"):
            assert 0 <= r[mode].tokens_on_dead_ends <= r[mode].tokens_spent


# ---------------------------------------------------------------- CLI and demo

def _cli(*args, stdin=None):
    return subprocess.run([sys.executable, "-m", "weight_approval", *args], cwd=ROOT, input=stdin,
                          capture_output=True, text=True, timeout=120)


def test_demo_passes():
    outs = []
    for _ in range(3):
        r = _cli("demo")
        assert r.returncode == 0, r.stdout + r.stderr
        assert "Checks: 20/20 passed -> PASS" in r.stdout
        assert "[FAIL]" not in r.stdout
        outs.append(r.stdout)
    assert outs[0] == outs[1] == outs[2]


def test_run_command_scripted_and_interactive():
    r = _cli("run", "--puzzle", "linear", "--oracle", "--audit")
    assert r.returncode == 0 and "solutions: [21]" in r.stdout and "audit log" in r.stdout
    r = _cli("run", "--puzzle", "quadratic", stdin="y\ny\nn\ny\nn\ny\nn\ny\nn\nn\nn\nn\n")
    assert r.returncode == 0 and "Question 1" in r.stdout
    r = _cli("compare", "--seeds", "2")
    assert r.returncode == 0 and "gated tok" in r.stdout


def test_demo_function(capsys):
    assert run_demo() == 0
    assert "PASS" in capsys.readouterr().out
