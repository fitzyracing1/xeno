"""Core of the weight approval system.

Pieces:
* Node / SearchTree: the search tree of candidate paths, each with a weight.
  The frontier is the set of paths that have been opened but not yet dug into.
* Ledger: the simulated token budget. In gated mode every spend must carry a
  recorded yes.
* ApprovalGate: every deeper step (expanding a path, calling a tool, going a
  level deeper) must pass the gate, which asks the approver yes/no and records
  the answer.
* AuditLog: every question, answer, weight change and token spend.
* check_invariants: re-reads the audit log afterwards and confirms that no token
  was spent without a recorded yes.

Weight update rules (also in the README):
* yes: weight <- min(1.0, weight + YES_BOOST * (1 - weight)); with YES_BOOST = 0.5
  the weight moves halfway toward 1.0.
* no:  the path is pruned and weight <- weight * NO_FACTOR (NO_FACTOR = 0.25).
  A pruned path is never offered again and never spends tokens.
* no answer (scripted answers ran out, end of input, timeout): treated as no.
* options opened by an approved step start at
      CHILD_PARENT_SHARE * parent weight after the yes
    + (1 - CHILD_PARENT_SHARE) * promise
  where promise is the tool's noisy 0..1 score and CHILD_PARENT_SHARE = 0.5.
* a leaf that is checked and is not a solution becomes "dead_end".

Ranking: the next question is about the frontier path with the highest weight.
Ties go to the shallower path, then to the path that was created earlier.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import puzzles
from .approvers import Approver, Question
from .puzzles import Path, Puzzle

YES_BOOST = 0.5
NO_FACTOR = 0.25
CHILD_PARENT_SHARE = 0.5
INITIAL_WEIGHT = 0.5
MAX_QUESTIONS = 10000


class InvariantError(AssertionError):
    """Raised when tokens were spent without a recorded approval."""


# ------------------------------------------------------------------ weights

def weight_after_yes(w: float) -> float:
    return round(min(1.0, w + YES_BOOST * (1.0 - w)), 6)


def weight_after_no(w: float) -> float:
    return round(w * NO_FACTOR, 6)


def child_weight(parent_after_yes: float, promise: float) -> float:
    return round(CHILD_PARENT_SHARE * parent_after_yes + (1 - CHILD_PARENT_SHARE) * promise, 6)


# ------------------------------------------------------------------ tree

@dataclass
class Node:
    id: int
    path: Path
    parent: Optional[int]
    depth: int
    weight: float
    status: str = "frontier"   # frontier, expanded, pruned, solution, dead_end, unexplored
    approvals_yes: int = 0
    approvals_no: int = 0
    solution: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "id": self.id, "path": list(self.path), "parent": self.parent, "depth": self.depth,
            "weight": self.weight, "status": self.status, "yes": self.approvals_yes,
            "no": self.approvals_no, "solution": self.solution,
        }


class SearchTree:
    def __init__(self, puzzle: Puzzle):
        self.puzzle = puzzle
        self.nodes: Dict[int, Node] = {}
        self.root = self._add((), None, INITIAL_WEIGHT)

    def _add(self, path: Path, parent: Optional[int], weight: float) -> Node:
        n = Node(len(self.nodes), path, parent, len(path), weight)
        self.nodes[n.id] = n
        return n

    def add_child(self, parent: Node, path: Path, weight: float) -> Node:
        return self._add(path, parent.id, weight)

    def frontier(self) -> List[Node]:
        return [n for n in self.nodes.values() if n.status == "frontier"]

    def next_candidate(self) -> Optional[Node]:
        f = self.frontier()
        if not f:
            return None
        return min(f, key=lambda n: (-n.weight, n.depth, n.id))


# ------------------------------------------------------------------ ledger, audit, gate

@dataclass
class Approval:
    id: int
    question: int
    node_id: int
    answer: str           # "yes", "no", "no_answer" or "auto_no_budget"
    allowed_tokens: int   # tokens this approval releases (0 unless yes)
    spent: int = 0


class Ledger:
    def __init__(self, budget: int, gated: bool = True):
        if budget < 0:
            raise ValueError("budget must be >= 0")
        self.budget = budget
        self.gated = gated
        self.spent = 0
        self.spends: List[dict] = []
        self.approvals: Dict[int, Approval] = {}

    @property
    def remaining(self) -> int:
        return self.budget - self.spent

    def record_approval(self, a: Approval) -> None:
        if a.id in self.approvals:
            raise ValueError("duplicate approval id")
        self.approvals[a.id] = a

    def spend(self, amount: int, node_id: int, approval_id: Optional[int], tool: str) -> None:
        if amount < 0:
            raise ValueError("negative spend")
        if self.gated:
            a = self.approvals.get(approval_id) if approval_id is not None else None
            if a is None or a.answer != "yes":
                raise InvariantError(f"spend of {amount} on node {node_id} without a recorded yes")
            if a.node_id != node_id:
                raise InvariantError(f"approval {a.id} belongs to node {a.node_id}, not {node_id}")
            if a.spent + amount > a.allowed_tokens:
                raise InvariantError(f"approval {a.id} released {a.allowed_tokens} tokens, already used {a.spent}")
            a.spent += amount
        if amount > self.remaining:
            raise InvariantError("spend exceeds the budget")
        self.spent += amount
        self.spends.append({"node_id": node_id, "approval_id": approval_id, "amount": amount,
                            "tool": tool, "total_after": self.spent})


class AuditLog:
    def __init__(self) -> None:
        self.entries: List[dict] = []

    def add(self, event: str, **fields) -> dict:
        e = {"seq": len(self.entries) + 1, "event": event}
        e.update(fields)
        self.entries.append(e)
        return e

    def questions(self) -> List[dict]:
        return [e for e in self.entries if e["event"] == "question"]

    def to_json(self) -> str:
        return json.dumps(self.entries, indent=2, sort_keys=True)


@dataclass
class Policy:
    auto_reject_when_exhausted: bool = True
    stop_on_first_solution: bool = True


class ApprovalGate:
    """Every deeper step must pass through here."""

    def __init__(self, approver: Approver, ledger: Ledger, audit: AuditLog, policy: Policy):
        self.approver = approver
        self.ledger = ledger
        self.audit = audit
        self.policy = policy
        self.questions = 0
        self._next_approval = 1

    def _new_approval(self, question: int, node_id: int, answer: str, allowed: int) -> Approval:
        a = Approval(self._next_approval, question, node_id, answer, allowed)
        self._next_approval += 1
        self.ledger.record_approval(a)
        return a

    def request(self, puzzle: Puzzle, node: Node, cost: int) -> Approval:
        desc = puzzles.describe(puzzle, node.path)
        if self.policy.auto_reject_when_exhausted and self.ledger.remaining < cost:
            a = self._new_approval(0, node.id, "auto_no_budget", 0)
            self.audit.add("auto_reject", node_id=node.id, path=list(node.path), description=desc,
                           reason="budget exhausted", step_cost=cost, tokens_left=self.ledger.remaining,
                           weight_before=node.weight, approval_id=a.id)
            return a
        self.questions += 1
        q = Question(self.questions, puzzle, node.path, desc, node.depth, node.weight, cost,
                     self.ledger.remaining, puzzles.tool_name(puzzle, node.path))
        raw = self.approver.ask(q)
        answer = "yes" if raw is True else "no" if raw is False else "no_answer"
        return self._new_approval(self.questions, node.id, answer, cost if answer == "yes" else 0)


# ------------------------------------------------------------------ search

@dataclass
class RunResult:
    mode: str
    puzzle: str
    seed: int
    budget: int
    tokens_spent: int
    tokens_to_first_solution: Optional[int]
    tokens_on_dead_ends: int
    questions_asked: int
    yes_count: int
    no_count: int
    solutions: List[int]
    stop_reason: str
    audit: List[dict] = field(default_factory=list)
    nodes: List[dict] = field(default_factory=list)
    invariant_ok: bool = True

    def summary(self) -> dict:
        d = dict(self.__dict__)
        d.pop("audit")
        d.pop("nodes")
        return d


def _dead_end_tokens(puzzle: Puzzle, ledger: Ledger, tree: SearchTree) -> int:
    return sum(s["amount"] for s in ledger.spends
               if not puzzles.leads_to_solution(puzzle, tree.nodes[s["node_id"]].path))


def run_search(puzzle: Puzzle, approver: Optional[Approver], budget: int = 1000, seed: int = 0,
               gated: bool = True, policy: Optional[Policy] = None) -> RunResult:
    """Run one search.

    gated=True asks the approver before every deeper step.
    gated=False is the ungated greedy baseline: it never asks and always digs
    into the highest-weight frontier path.
    """
    if gated and approver is None:
        raise ValueError("gated search needs an approver")
    policy = policy or Policy()
    rng = random.Random(seed)
    tree = SearchTree(puzzle)
    ledger = Ledger(budget, gated=gated)
    audit = AuditLog()
    gate = ApprovalGate(approver, ledger, audit, policy) if gated and approver is not None else None
    solutions: List[int] = []
    tokens_to_first: Optional[int] = None
    yes_count = no_count = 0
    stop_reason = "frontier empty"
    audit.add("start", mode="gated" if gated else "ungated", puzzle=puzzle.prompt, budget=budget, seed=seed)

    while True:
        node = tree.next_candidate()
        if node is None:
            break
        cost = puzzles.step_cost(puzzle, node.path)
        approval_id: Optional[int] = None

        if gate is not None:
            if gate.questions >= MAX_QUESTIONS:
                stop_reason = "question limit"
                break
            a = gate.request(puzzle, node, cost)
            approval_id = a.id
            wb = node.weight
            if a.answer == "auto_no_budget":
                stop_reason = "budget exhausted"
                break
            if a.answer == "yes":
                yes_count += 1
                node.approvals_yes += 1
                node.weight = weight_after_yes(wb)
            else:
                no_count += 1
                node.approvals_no += 1
                node.weight = weight_after_no(wb)
                node.status = "pruned"
            audit.add("question", question=a.question, approval_id=a.id, node_id=node.id,
                      path=list(node.path), description=puzzles.describe(puzzle, node.path),
                      depth=node.depth, answer=a.answer, weight_before=wb, weight_after=node.weight,
                      status_after=node.status, step_cost=cost, tokens_released=a.allowed_tokens,
                      tokens_spent_total=ledger.spent)
            if a.answer != "yes":
                continue
        elif ledger.remaining < cost:
            stop_reason = "budget exhausted"
            break

        # dig one level deeper: run the simulated tool
        result = puzzles.use_tool(puzzle, node.path, rng)
        ledger.spend(result.cost, node.id, approval_id, result.tool)
        audit.add("spend", node_id=node.id, path=list(node.path),
                  description=puzzles.describe(puzzle, node.path), tool=result.tool,
                  tokens=result.cost, approval_id=approval_id, outcome=result.outcome,
                  detail=result.detail, tokens_spent_total=ledger.spent)

        if result.outcome == "solution":
            node.status = "solution"
            node.solution = result.solution
            verified = result.solution is not None and puzzles.verify_solution(puzzle, result.solution)
            audit.add("solution", node_id=node.id, value=result.solution, verified=verified,
                      tokens_spent_total=ledger.spent)
            if verified and result.solution is not None:
                solutions.append(result.solution)
                if tokens_to_first is None:
                    tokens_to_first = ledger.spent
                if policy.stop_on_first_solution:
                    stop_reason = "solution found"
                    break
        elif result.outcome == "dead_end":
            node.status = "dead_end"
        else:
            node.status = "expanded"
            for c in puzzles.children(puzzle, node.path):
                promise = (result.promises or {}).get(c, 0.5)
                tree.add_child(node, c, child_weight(node.weight, promise))

    if stop_reason != "frontier empty":
        for n in tree.frontier():
            n.status = "unexplored"
    audit.add("end", stop_reason=stop_reason, tokens_spent_total=ledger.spent, solutions=list(solutions))

    res = RunResult(
        mode="gated" if gated else "ungated", puzzle=puzzle.prompt, seed=seed, budget=budget,
        tokens_spent=ledger.spent, tokens_to_first_solution=tokens_to_first,
        tokens_on_dead_ends=_dead_end_tokens(puzzle, ledger, tree),
        questions_asked=gate.questions if gate else 0, yes_count=yes_count, no_count=no_count,
        solutions=solutions, stop_reason=stop_reason, audit=audit.entries,
        nodes=[n.to_dict() for n in tree.nodes.values()],
    )
    problems = check_invariants(res, gated=gated)
    res.invariant_ok = not problems
    if problems:
        raise InvariantError("; ".join(problems))
    return res


def _is_under(path: tuple, ancestor: tuple) -> bool:
    return len(ancestor) <= len(path) and tuple(path[:len(ancestor)]) == tuple(ancestor)


def check_invariants(res: RunResult, gated: bool = True) -> List[str]:
    """Independently re-check the audit log. Returns a list of problems (empty = OK)."""
    problems: List[str] = []
    approvals: Dict[int, dict] = {}
    used: Dict[int, int] = {}
    total = 0
    rejected: List[tuple] = []
    asked_nodes = set()
    for e in res.audit:
        ev = e["event"]
        if ev == "question":
            approvals[e["approval_id"]] = e
            asked_nodes.add(e["node_id"])
            if e["answer"] != "yes":
                rejected.append(tuple(e["path"]))
                if e["status_after"] != "pruned":
                    problems.append(f"question {e['question']}: a no did not prune the path")
                if e["tokens_released"] != 0:
                    problems.append(f"question {e['question']}: a no released tokens")
                if e["weight_after"] > e["weight_before"]:
                    problems.append(f"question {e['question']}: a no raised the weight")
            elif e["weight_after"] < e["weight_before"]:
                problems.append(f"question {e['question']}: a yes lowered the weight")
        elif ev == "auto_reject":
            rejected.append(tuple(e["path"]))
        elif ev == "spend":
            total += e["tokens"]
            if e["tokens_spent_total"] != total:
                problems.append(f"spend seq {e['seq']}: running total mismatch")
            if total > res.budget:
                problems.append("budget exceeded")
            if gated:
                aid = e["approval_id"]
                q = approvals.get(aid) if aid is not None else None
                if q is None:
                    problems.append(f"spend seq {e['seq']}: no recorded approval")
                    continue
                if q["answer"] != "yes":
                    problems.append(f"spend seq {e['seq']}: approval answer was {q['answer']}")
                if q["node_id"] != e["node_id"]:
                    problems.append(f"spend seq {e['seq']}: approval is for another path")
                if q["seq"] > e["seq"]:
                    problems.append(f"spend seq {e['seq']}: approval recorded after the spend")
                used[aid] = used.get(aid, 0) + e["tokens"]
                if used[aid] > q["tokens_released"]:
                    problems.append(f"spend seq {e['seq']}: spent more than the approval released")
            if any(_is_under(tuple(e["path"]), r) for r in rejected):
                problems.append(f"spend seq {e['seq']}: tokens spent on a rejected path")
    if total != res.tokens_spent:
        problems.append("reported tokens_spent does not match the audit log")
    return problems
