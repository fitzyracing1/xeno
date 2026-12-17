"""Approver interface and implementations: the human (or stand-in) who answers yes/no."""
from __future__ import annotations

import select
import sys
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, TextIO

from . import puzzles
from .puzzles import Puzzle


@dataclass
class Question:
    number: int
    puzzle: Puzzle
    path: tuple
    description: str
    depth: int
    weight: float
    step_cost: int
    tokens_left: int
    tool: str


class Approver:
    name = "approver"

    def ask(self, q: Question) -> Optional[bool]:
        """Return True (yes), False (no) or None (no answer / timed out)."""
        raise NotImplementedError


class OracleApprover(Approver):
    """A simulated human who knows which paths lead to a real solution.

    Says yes exactly when the path can still reach a real solution.
    'mistakes' optionally flips specific question numbers (1-based) to model a
    human who is sometimes wrong.
    """
    name = "oracle"

    def __init__(self, mistakes: Sequence[int] = ()):
        self.mistakes = set(mistakes)
        self.asked: List[Question] = []

    def ask(self, q: Question) -> Optional[bool]:
        self.asked.append(q)
        ans = puzzles.leads_to_solution(q.puzzle, q.path)
        if q.number in self.mistakes:
            ans = not ans
        return ans


class ScriptedApprover(Approver):
    """Replays a fixed list of answers such as ["y", "n", "yes"]. Runs out -> None."""
    name = "scripted"

    def __init__(self, answers: Sequence):
        self.answers = [parse_answer(a) if not isinstance(a, bool) else a for a in answers]
        self.i = 0

    def ask(self, q: Question) -> Optional[bool]:
        if self.i >= len(self.answers):
            return None
        a = self.answers[self.i]
        self.i += 1
        return a


def parse_answer(text) -> Optional[bool]:
    if text is None:
        return None
    t = str(text).strip().lower()
    if t in ("y", "yes"):
        return True
    if t in ("n", "no"):
        return False
    return None


class CLIApprover(Approver):
    """Interactive y/n prompt. Invalid input is asked again; end of input counts as no answer.

    With timeout > 0, waiting longer than that many seconds counts as no answer
    (which the gate treats as "no").
    """
    name = "cli"

    def __init__(self, timeout: float = 0.0, stdin: Optional[TextIO] = None,
                 stdout: Optional[TextIO] = None):
        self.timeout = timeout
        self.stdin = stdin or sys.stdin
        self.stdout = stdout or sys.stdout

    def _readline(self) -> Optional[str]:
        if self.timeout and self.timeout > 0:
            try:
                ready, _, _ = select.select([self.stdin], [], [], self.timeout)
            except (OSError, ValueError):
                ready = [self.stdin]
            if not ready:
                self.stdout.write("\n(timed out, counted as no)\n")
                return None
        line = self.stdin.readline()
        if line == "":
            return None
        return line

    def ask(self, q: Question) -> Optional[bool]:
        out = self.stdout
        out.write(
            f"\nQuestion {q.number}: dig deeper on \"{q.description}\" "
            f"(weight {q.weight:.3f}, depth {q.depth}, next step uses tool '{q.tool}' "
            f"and costs {q.step_cost} tokens, {q.tokens_left} left)?\n"
        )
        while True:
            out.write("  approve this path? [y/n] ")
            out.flush()
            line = self._readline()
            if line is None:
                return None
            ans = parse_answer(line)
            if ans is not None:
                return ans
            out.write("  please answer y or n\n")


class AlwaysYesApprover(Approver):
    """Only for testing the ungated comparison harness; never used by the gated search."""
    name = "always-yes"

    def ask(self, q: Question) -> Optional[bool]:
        return True
