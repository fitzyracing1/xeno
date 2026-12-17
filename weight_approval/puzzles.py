"""Small built-in puzzles and the simulated tools the AI uses to dig deeper.

Everything here is deterministic and local. There are no model or network calls;
"tokens" are simulated costs attached to each step.

Search tree shapes (a path is a tuple of choices from the root):

* factor puzzles: root -> groups of trial primes -> a single trial prime (leaf).
  The tool at a leaf does trial division and reports whether that prime divides n.
* equation puzzles: root -> bands of 10 values -> groups of 5 -> a single x (leaf).
  The tool at a leaf plugs x into the equation and reports whether it holds.

The tools in the middle levels return an imperfect "promise" score for the
options they open. The score is deliberately unrelated to the truth, which
stands in for an AI whose first guess about where the answer is can be wrong.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

Path = Tuple[int, ...]


@dataclass(frozen=True)
class Puzzle:
    kind: str          # "factor", "linear", "quadratic"
    params: Tuple[int, ...]

    @property
    def prompt(self) -> str:
        if self.kind == "factor":
            return f"find the smallest prime factor of {self.params[0]} (trial primes up to {self.params[1]})"
        if self.kind == "linear":
            a, b, c = self.params
            return f"solve {a}*x + {b} = {c} for a whole number x from 0 to 29"
        if self.kind == "quadratic":
            p, q = self.params
            return f"find a whole number x from 0 to 29 with x*x - {p}*x + {q} = 0"
        raise ValueError(f"unknown puzzle kind {self.kind!r}")


BUILT_IN: Dict[str, Puzzle] = {
    "factor": Puzzle("factor", (2021, 50)),        # 43 * 47
    "linear": Puzzle("linear", (3, 4, 67)),        # x = 21
    "quadratic": Puzzle("quadratic", (27, 170)),   # (x - 10)(x - 17) = 0
}


def _is_prime(k: int) -> bool:
    if k < 2:
        return False
    for d in range(2, math.isqrt(k) + 1):
        if k % d == 0:
            return False
    return True


def primes_upto(top: int) -> List[int]:
    return [k for k in range(2, top + 1) if _is_prime(k)]


def equation_holds(puzzle: Puzzle, x: int) -> bool:
    if puzzle.kind == "linear":
        a, b, c = puzzle.params
        return a * x + b == c
    if puzzle.kind == "quadratic":
        p, q = puzzle.params
        return x * x - p * x + q == 0
    raise ValueError(puzzle.kind)


def real_solutions(puzzle: Puzzle) -> List[int]:
    """Ground truth, computed independently of the search (used by the oracle and metrics)."""
    if puzzle.kind == "factor":
        n, top = puzzle.params
        for p in primes_upto(top):
            if n % p == 0:
                return [p]
        return []
    return [x for x in range(30) if equation_holds(puzzle, x)]


def children(puzzle: Puzzle, path: Path) -> List[Path]:
    """The candidate next steps under a path (empty for a leaf)."""
    d = len(path)
    if puzzle.kind == "factor":
        primes = primes_upto(puzzle.params[1])
        if d == 0:
            return [(i,) for i in range((len(primes) + 4) // 5)]
        if d == 1:
            return [path + (p,) for p in primes[path[0] * 5:(path[0] + 1) * 5]]
        return []
    if d == 0:
        return [(i,) for i in range(3)]
    if d == 1:
        return [path + (j,) for j in range(2)]
    if d == 2:
        lo = path[0] * 10 + path[1] * 5
        return [path + (v,) for v in range(lo, lo + 5)]
    return []


def is_leaf(puzzle: Puzzle, path: Path) -> bool:
    return not children(puzzle, path)


def leaf_values(puzzle: Puzzle, path: Path) -> List[int]:
    if is_leaf(puzzle, path) and path:
        return [path[-1]]
    out: List[int] = []
    for c in children(puzzle, path):
        out.extend(leaf_values(puzzle, c))
    return out


def describe(puzzle: Puzzle, path: Path) -> str:
    """Human-readable description of a candidate path."""
    if not path:
        return "start"
    d = len(path)
    if puzzle.kind == "factor":
        if d == 1:
            primes = primes_upto(puzzle.params[1])[path[0] * 5:(path[0] + 1) * 5]
            return "trial primes " + ", ".join(map(str, primes))
        return f"trial prime {path[1]}"
    if d == 1:
        lo = path[0] * 10
        return f"x in {lo}..{lo + 9}"
    if d == 2:
        lo = path[0] * 10 + path[1] * 5
        return f"x in {lo}..{lo + 4}"
    return f"x = {path[2]}"


def leads_to_solution(puzzle: Puzzle, path: Path) -> bool:
    """True if a real solution lies on this path (what the simulated oracle knows)."""
    sols = set(real_solutions(puzzle))
    if not path:
        return bool(sols)
    return bool(sols & set(leaf_values(puzzle, path)))


@dataclass
class ToolResult:
    tool: str
    cost: int                      # simulated tokens
    outcome: str                   # "expanded", "solution" or "dead_end"
    solution: Optional[int] = None
    detail: str = ""
    promises: Optional[Dict[Path, float]] = None   # noisy promise score per child


def step_cost(puzzle: Puzzle, path: Path) -> int:
    """Simulated token cost of digging one level deeper from this path."""
    d = len(path)
    if d == 0:
        return 20
    if puzzle.kind == "factor":
        return 30 if d == 1 else 40
    return {1: 30, 2: 25, 3: 35}[d]


def tool_name(puzzle: Puzzle, path: Path) -> str:
    d = len(path)
    if d == 0:
        return "planner"
    if puzzle.kind == "factor":
        return "prime_sieve" if d == 1 else "trial_division"
    return {1: "band_scan", 2: "group_scan", 3: "equation_checker"}[d]


def use_tool(puzzle: Puzzle, path: Path, rng: random.Random) -> ToolResult:
    """Run the simulated tool that digs one level deeper from 'path'."""
    tool = tool_name(puzzle, path)
    cost = step_cost(puzzle, path)
    if is_leaf(puzzle, path) and path:
        value = path[-1]
        if puzzle.kind == "factor":
            n = puzzle.params[0]
            ok = n % value == 0
            detail = f"{n} % {value} = {n % value}"
        else:
            ok = equation_holds(puzzle, value)
            detail = f"plug in x = {value}: {'holds' if ok else 'does not hold'}"
        if ok:
            return ToolResult(tool, cost, "solution", solution=value, detail=detail)
        return ToolResult(tool, cost, "dead_end", detail=detail)
    kids = children(puzzle, path)
    promises = {k: round(rng.random(), 4) for k in kids}
    return ToolResult(tool, cost, "expanded", detail=f"opened {len(kids)} options", promises=promises)


def verify_solution(puzzle: Puzzle, value: int) -> bool:
    """Independently verify a claimed solution."""
    return value in real_solutions(puzzle)
