# weight-approval-system

A small local simulation of an AI that has to ask a human **yes or no before every
step deeper** into a possible solution. Paths the human approves gain weight and
get priority; paths the human rejects are pruned, so no more simulated tokens go
there. It is plain Python 3 (standard library only), with no real AI model, no
network calls, no keys and no real money. "Tokens" are made-up costs attached to
each step.

## The idea, in plain English

An AI looking for a solution explores many candidate paths. Some paths look
promising but lead nowhere, and following them burns tokens. In this system the
AI cannot dig deeper on its own. Before it expands a path, calls a tool or goes
one level deeper, it stops and asks: "dig deeper on this path, yes or no?"

* **Yes**: the path's weight goes up, the step gets a token allowance equal to
  its cost, and the AI runs the tool for that one step.
* **No**: the path is pruned and its weight drops, so it is never asked about
  again and never spends tokens.

The next question is always about the open path with the highest weight. Because
a human who recognises real solutions says yes to them, real solutions get
priority early and dead ends are cut off before they cost anything.

## How a search works

1. The search starts with one path, "start", at weight 0.5.
2. The open paths (the *frontier*) are ranked by weight. The top one is picked.
3. The approval gate asks the approver about that path.
4. On yes the tool for that path runs and costs simulated tokens. A middle-level
   tool opens new, deeper options. A leaf tool checks one candidate answer and
   reports either a solution or a dead end. Any claimed solution is checked
   again independently.
5. Repeat until a solution is found, nothing is left open, or the budget runs out.

### Weight rules

| event | rule |
| --- | --- |
| yes | weight = min(1.0, weight + 0.5 * (1 - weight)): halfway toward 1.0 |
| no | path pruned, weight = weight * 0.25 |
| no answer | treated as no (scripted answers ran out, input ended, or the question timed out) |
| new option opened by an approved step | weight = 0.5 * parent weight after the yes + 0.5 * promise, where promise is the tool's own noisy 0..1 score |

The promise score is deliberately unrelated to the truth. It stands in for an AI
whose first guess about where the answer is can be wrong, which is why the
ungated search wastes tokens.

Ranking: highest weight first. Ties go to the shallower path, then to the path
created earlier.

### The approval gate

Every token spend in a gated run must carry the id of a recorded **yes** for the
same path, and one yes releases tokens for exactly one step. The ledger refuses
anything else while the search runs, and afterwards `check_invariants` re-reads
the audit log to confirm that:

* every spend refers to an approval that was recorded earlier and answered yes;
* no approval released more tokens than it allowed;
* nothing was spent on a rejected path or below it;
* the running total matches and never goes over the budget.

### Approvers

* **Interactive** (`CLIApprover`): asks `[y/n]` on the terminal and asks again
  after invalid input. With `--timeout SECONDS`, an unanswered question counts
  as no.
* **Scripted** (`ScriptedApprover`): replays a list such as `y,n,y`. When the
  list runs out, later questions count as no answer, which means no.
* **Oracle** (`OracleApprover`): a stand-in human for demos and tests that knows
  which paths lead to a real solution and answers yes only for those. It can be
  told to get specific questions wrong.

Policy: when the remaining budget is smaller than the next step's cost, the gate
auto-rejects without asking and the search stops.

### Puzzles and simulated tools

* **factor**: find the smallest prime factor of 2021 (43). Tools: `planner`,
  `prime_sieve` (opens groups of trial primes), `trial_division` (checks one prime).
* **linear**: solve 3*x + 4 = 67 (x = 21).
* **quadratic**: find x with x*x - 27*x + 170 = 0 (x = 10 or 17).

For the equation puzzles the tools are `planner`, `band_scan` (bands of 10
values), `group_scan` (groups of 5) and `equation_checker` (plugs in one x).

Step costs: start 20, then 30 / 40 for factor levels, and 30 / 25 / 35 for the
equation levels.

### Audit log

Every run records a numbered list of events: start, each question (path,
answer, weight before and after, status after, tokens released), each auto-reject,
each spend (tool, tokens, approval id, outcome), each solution (value and whether
it verified) and the end (stop reason and totals). `run --audit` prints it as JSON.

## Usage

```
python -m weight_approval demo                     # scripted demo with PASS/FAIL checks
python -m weight_approval run                      # you answer y/n for every step
python -m weight_approval run --puzzle factor --timeout 30
python -m weight_approval run --answers y,n,y,y    # scripted answers
python -m weight_approval run --oracle --audit     # oracle answers, print audit log
python -m weight_approval compare                  # gated vs ungated table
```

Tests:

```
python -m pytest -q
```

## Demo result

Over 3 puzzles x 10 seeds (budget 5000 per run):

| | solved | tokens spent | tokens on dead ends | avg tokens to first solution | questions |
| --- | --- | --- | --- | --- | --- |
| approval-gated (oracle answers) | 30/30 | 3100 | 0 | 103.3 | 215 |
| ungated greedy | 30/30 | 19105 | 15955 | 636.8 | 0 |

## Limits

* The oracle is a perfect stand-in human. If the human says no to a path that
  holds the solution, that solution is lost; the demo shows that a wrong no on
  the very first question loses it in every run.
* The puzzles are tiny and the tools are simulated. Token costs are fixed
  made-up numbers, not measurements of a real model.
* The human's own time spent answering is not counted as a cost. The gated
  search asked 215 questions across the 30 runs.
* The comparison uses one baseline: greedy by the tool's noisy promise score.
* No network, no real model, no parallel search.

## License

MIT, Copyright (c) 2026 Joshua Almeida.
