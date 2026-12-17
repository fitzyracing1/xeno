"""Compare approval-gated search with ungated greedy search."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .approvers import OracleApprover
from .core import RunResult, run_search
from .puzzles import Puzzle


def default_seeds() -> List[int]:
    return list(range(10))


def compare(puzzles: Sequence[Puzzle], seeds: Sequence[int], budget: int = 5000,
            mistakes: Sequence[int] = ()) -> List[dict]:
    rows = []
    for p in puzzles:
        for s in seeds:
            g = run_search(p, OracleApprover(mistakes=mistakes), budget=budget, seed=s)
            u = run_search(p, None, budget=budget, seed=s, gated=False)
            rows.append({"puzzle": p, "seed": s, "gated": g, "ungated": u})
    return rows


def _avg(vals: List[Optional[int]]) -> Optional[float]:
    got = [v for v in vals if v is not None]
    return round(sum(got) / len(got), 1) if got else None


def summarize(rows: List[dict]) -> Dict[str, object]:
    out: Dict[str, object] = {"runs": len(rows)}
    for mode in ("gated", "ungated"):
        rs: List[RunResult] = [r[mode] for r in rows]
        out[mode] = {
            "solved": sum(1 for r in rs if r.solutions),
            "tokens_spent": sum(r.tokens_spent for r in rs),
            "tokens_on_dead_ends": sum(r.tokens_on_dead_ends for r in rs),
            "avg_tokens_to_first_solution": _avg([r.tokens_to_first_solution for r in rs]),
            "questions": sum(r.questions_asked for r in rs),
        }
    def ttf(r: RunResult) -> float:
        return float("inf") if r.tokens_to_first_solution is None else r.tokens_to_first_solution
    out["gated_not_worse_runs"] = sum(1 for r in rows if ttf(r["gated"]) <= ttf(r["ungated"]))
    out["invariants_ok"] = all(r["gated"].invariant_ok and r["ungated"].invariant_ok for r in rows)
    return out


def _fmt(v) -> str:
    return "-" if v is None else str(v)


def format_table(rows: List[dict]) -> str:
    head = (f"   {'puzzle':<10} {'seed':>4} | {'gated tok':>9} {'dead':>5} {'to sol':>6} {'asks':>4} | "
            f"{'ungated tok':>11} {'dead':>5} {'to sol':>6}")
    lines = [head, "   " + "-" * (len(head) - 3)]
    for r in rows:
        g, u = r["gated"], r["ungated"]
        lines.append(f"   {r['puzzle'].kind:<10} {r['seed']:>4} | {g.tokens_spent:>9} {g.tokens_on_dead_ends:>5} "
                     f"{_fmt(g.tokens_to_first_solution):>6} {g.questions_asked:>4} | {u.tokens_spent:>11} "
                     f"{u.tokens_on_dead_ends:>5} {_fmt(u.tokens_to_first_solution):>6}")
    return "\n".join(lines)
