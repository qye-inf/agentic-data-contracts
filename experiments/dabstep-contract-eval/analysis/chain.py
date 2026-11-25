"""Experiment 8, the chain in one sweep: predictions (60) to (72Q).

Three sweeps on DABStep, three repeats each, every arm of a sweep run
together in each repeat:

- A, gpt-6-luna, twelve arms on the 401 golded tasks: every step of the
  chain in one sweep, the two notes as a two-by-two design, and a note that
  states nothing new.
- B, gpt-6-sol, five arms on the 332 hard tasks: the reworded contract by
  two routes, and the emptied contract with and without the rule it keeps.
- C, qwen3.8-27b, four arms at 40 tool calls and the same four at the
  higher cap, on the 401 tasks.

Registered, as fixed in the run commit (FINDINGS, "The chain in one sweep"):

- directional, Holm within a sweep: A (60) (61) (63) (64) (66); C (71Q)
  (72Q). One holds when its estimate has the predicted sign and its
  Holm-adjusted two-sided shape-level p is below 0.05;
- criteria in exact run counts on the hard tasks: A (62), (65);
- bounds, the upper end of the 90% interval below +5 points: A (67), (68);
  B (69S);
- B (70S): the share of hard-task runs answering "Not Applicable" falls
  from the emptied contract to the one without its rule (the engine on that
  indicator, p below 0.05) and at least halves.

The end-to-end view decides every verdict; the official view is printed
beside. A run that errors, overflows or gives no answer is wrong and stays
in the denominator. The script prints nothing about a sweep whose grid of
rows is not complete: every task once per arm in each of three repeats, 199
rule-matching tasks in 25 shapes, 133 other hard tasks in 13.

Run:  uv run python analysis/chain.py [--sweep A B C] [--pilot FILE]
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dce import inference as inf  # noqa: E402
from dce.benchmarks.dabstep import CAP_ARMS, CAP_BASES, CAP_SUFFIX  # noqa: E402
from exact_match import VIEWS, scores_from  # noqa: E402
from hard_split import abstained  # noqa: E402

RUNS = 3
#: (tasks, shapes) the two parts of the hard tasks must have.
EXPECT_RATED = (199, 25)
EXPECT_OTHER = (133, 13)
#: Below this share of hard-task runs abstaining under the emptied contract,
#: the earlier figure (42%) was not reproduced and (70S) is not graded.
ABSTENTION_FLOOR = Fraction(1, 5)

Score = Mapping[str, Mapping[str, int]]


@dataclass(frozen=True)
class Sweep:
    """One model's arms, run together: a file per repeat."""

    model: str
    pattern: str
    arms: tuple[str, ...]
    tasks: int


SWEEPS: dict[str, Sweep] = {
    "A": Sweep(
        "gpt-6-luna",
        "exp8-luna-r{}.jsonl",
        (
            "schema_only",
            "contract_hollow",
            "contract_hollow_norule",
            "manual_prompt",
            "manual_resolved",
            "manual_sum_only",
            "manual_neutral",
            "manual_summed",
            "contract",
            "contract_text",
            "contract_plain_text",
            "contract_plain",
        ),
        401,
    ),
    "B": Sweep(
        "gpt-6-sol",
        "exp8-sol-r{}.jsonl",
        (
            "schema_only",
            "contract_hollow",
            "contract_hollow_norule",
            "contract_plain_text",
            "contract_plain",
        ),
        332,
    ),
    "C": Sweep("qwen3.8-27b", "exp8-qwen-r{}.jsonl", (*CAP_BASES, *CAP_ARMS), 401),
}

#: sweep -> label -> (a, b, part): a beats b on that part.
DIRECTIONAL: dict[str, dict[str, tuple[str, str, str]]] = {
    "A": {
        "60": ("contract", "manual_prompt", "hard"),
        "61": ("contract", "contract_hollow", "hard"),
        "63": ("manual_resolved", "manual_prompt", "other hard"),
        "64": ("manual_summed", "manual_resolved", "rule-matching"),
        "66": ("contract_plain_text", "contract_text", "rule-matching"),
    },
    "C": {
        "71Q": (
            f"manual_summed{CAP_SUFFIX}",
            f"manual_resolved{CAP_SUFFIX}",
            "rule-matching",
        ),
        "72Q": (f"contract{CAP_SUFFIX}", f"manual_prompt{CAP_SUFFIX}", "hard"),
    },
}

#: sweep -> label -> (a, b, part): a does not lead b by 5 points or more.
BOUNDS: dict[str, dict[str, tuple[str, str, str]]] = {
    "A": {
        "67": ("contract_plain", "contract_plain_text", "rule-matching"),
        "68": ("manual_neutral", "manual_prompt", "hard"),
    },
    "B": {"69S": ("contract_plain", "contract_plain_text", "rule-matching")},
}

#: label -> (numerator, denominator), each (a, b) as run counts of a minus b
#: on the hard tasks. (62) holds below one half, (65) above it.
CRITERIA: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {
    "62": (("contract_hollow", "schema_only"), ("contract", "schema_only")),
    "65": (("manual_summed", "manual_prompt"), ("contract", "manual_prompt")),
}


# ── The roster ──────────────────────────────────────────────────────────────


def roster_problems(
    repeats: list[list[dict]],
    *,
    arms: tuple[str, ...],
    rated: set[str],
    shapes: Mapping[str, str],
    tasks: int,
    expect_rated: tuple[int, int] = EXPECT_RATED,
    expect_other: tuple[int, int] = EXPECT_OTHER,
) -> list[str]:
    """What keeps the rows from being the planned grid; empty when it is
    complete. Three repeats; every task once in each arm of each repeat;
    `tasks` tasks in all, of which the hard ones are the expected
    rule-matching and other hard tasks in the expected numbers of shapes."""
    if len(repeats) != RUNS:
        return [f"{len(repeats)} repeats, expected {RUNS}"]
    seen = [
        Counter((str(r["task_id"]), r["arm"]) for r in rows if r["arm"] in arms)
        for rows in repeats
    ]
    ran = {t for count in seen for t, _ in count}
    hard = {
        str(r["task_id"])
        for rows in repeats
        for r in rows
        if r["arm"] in arms and r.get("level") == "hard"
    }
    out = []
    if len(ran) != tasks:
        out.append(f"{len(ran)} tasks, expected {tasks}")
    for i, count in enumerate(seen, start=1):
        for arm in arms:
            missing = sum((t, arm) not in count for t in ran)
            twice = sum(n > 1 for (_, a), n in count.items() if a == arm)
            if missing or twice:
                out.append(
                    f"repeat {i}, {arm}: {missing} tasks missing, "
                    f"{twice} more than once"
                )
    easy = tasks - expect_rated[0] - expect_other[0]
    if len(ran - hard) != easy:
        out.append(f"{len(ran - hard)} tasks that are not hard, expected {easy}")
    for name, among, (n_tasks, n_shapes) in (
        ("rule-matching", hard & rated, expect_rated),
        ("other hard", hard - rated, expect_other),
    ):
        unshaped = sum(t not in shapes for t in among)
        kinds = len({shapes[t] for t in among if t in shapes})
        if len(among) != n_tasks or unshaped or kinds != n_shapes:
            out.append(
                f"{name}: {len(among)} tasks in {kinds} shapes "
                f"({unshaped} without a shape), expected {n_tasks} in {n_shapes}"
            )
    return out


# ── Scores ──────────────────────────────────────────────────────────────────


def scores(
    repeats: Iterable[list[dict]], arms: tuple[str, ...], view: str
) -> dict[str, Counter[str]]:
    """Per arm, per task: the repeats `view` counts as right. A row with any
    other verdict (an error, an overflow, no answer) counts as wrong."""
    return scores_from(repeats, arms, VIEWS[view])


def right(score: Mapping[str, int], among: Iterable[str]) -> int:
    return sum(score.get(t, 0) for t in among)


def accuracy(score: Mapping[str, int], among: Iterable[str], runs: int = RUNS) -> float:
    among = list(among)
    return right(score, among) / (runs * len(among))


def differences(
    score: Score, a: str, b: str, tasks: Iterable[str], runs: int = RUNS
) -> dict[str, float]:
    """Task differences of a minus b, in fractions of the repeats."""
    return inf.task_differences(score[a], score[b], sorted(tasks), runs=runs)


# ── Directional predictions ─────────────────────────────────────────────────


def directional(
    score: Score, sweep: str, sets: Mapping[str, set[str]], shapes: Mapping[str, str]
) -> dict[str, dict]:
    """The sweep's directional predictions: per label the contrast, its
    two-sided shape-level p, the Holm-adjusted p over the sweep's family, and
    the verdict. A miss reads "not detectable over shapes" when the estimate
    is not negative and "reversed" when it is."""
    family = DIRECTIONAL[sweep]
    results = {
        label: inf.contrast(differences(score, a, b, sets[part]), shapes)
        for label, (a, b, part) in family.items()
    }
    adjusted = inf.holm({label: c.p for label, c in results.items()})
    out = {}
    for label, c in results.items():
        holds = bool(c.estimate > 0 and adjusted[label] < 0.05)
        if holds:
            reading = "holds"
        elif c.estimate < 0:
            reading = "reversed"
        else:
            reading = "not detectable over shapes"
        out[label] = {
            "result": c,
            "p": c.p,
            "holm": adjusted[label],
            "holds": holds,
            "reading": reading,
        }
    return out


# ── Criteria ────────────────────────────────────────────────────────────────


def criterion(
    score: Score, num: tuple[str, str], den: tuple[str, str], tasks: Iterable[str]
) -> Fraction | None:
    """The run-count difference of `num` over that of `den`, exactly; None
    unless the denominator is positive."""
    tasks = list(tasks)
    below = right(score[den[0]], tasks) - right(score[den[1]], tasks)
    if below <= 0:
        return None
    above = right(score[num[0]], tasks) - right(score[num[1]], tasks)
    return Fraction(above, below)


def criteria(
    score: Score, sets: Mapping[str, set[str]], verdicts: Mapping[str, dict]
) -> dict[str, dict]:
    """(62) and (65) on the hard tasks. (62) is graded when the contract is
    above the bare schema and holds when the emptied contract's step is less
    than half of the contract's. (65) is graded when (60) holds and holds
    when both notes recover more than half of the lead."""
    hard = sorted(sets["hard"])
    half = Fraction(1, 2)
    out = {}
    for label, (num, den) in CRITERIA.items():
        share = criterion(score, num, den, hard)
        graded = share is not None
        if label == "65":
            graded = graded and bool(verdicts["60"]["holds"])
        if not graded or share is None:
            holds = None
        elif label == "62":
            holds = share < half
        else:
            holds = share > half
        out[label] = {"share": share, "graded": graded, "holds": holds}
    return out


# ── Bounds ──────────────────────────────────────────────────────────────────


def below_bound(upper: float) -> bool:
    """The upper end of a 90% interval is below the 5-point bound. The engine
    locates an end to `inf.TOLERANCE`, so an end that close to the bound is
    not counted as below it."""
    return bool(upper < inf.BOUND - inf.TOLERANCE)


def bound(
    score: Score, a: str, b: str, tasks: Iterable[str], shapes: Mapping[str, str]
) -> dict:
    """a does not lead b by 5 points or more. A failure reads "above the
    margin" when the whole 90% interval is at or above it, else "too wide to
    tell"."""
    c = inf.contrast(differences(score, a, b, tasks), shapes)
    holds = below_bound(c.ci90[1])
    if holds:
        reading = "holds"
    elif c.ci90[0] >= inf.BOUND:
        reading = "above the margin"
    else:
        reading = "too wide to tell"
    return {"result": c, "holds": holds, "reading": reading}


# ── The kept rule and abstention ────────────────────────────────────────────


def abstention(
    repeats: list[list[dict]],
    tasks: Iterable[str],
    shapes: Mapping[str, str],
    *,
    hollow: str = "contract_hollow",
    norule: str = "contract_hollow_norule",
) -> dict:
    """(70S). The share of runs on `tasks` answering "Not Applicable" in each
    arm, and the engine's contrast on that indicator, `norule` minus
    `hollow`. Not graded (`holds` None) when the emptied contract abstains on
    under a fifth of the runs: the earlier figure was not reproduced. Else it
    holds when the share falls with p below 0.05 and at least halves."""
    tasks = sorted(tasks)
    count = scores_from(repeats, (hollow, norule), abstained)
    total = len(repeats) * len(tasks)
    n_hollow, n_norule = right(count[hollow], tasks), right(count[norule], tasks)
    c = inf.contrast(
        inf.task_differences(count[norule], count[hollow], tasks, runs=len(repeats)),
        shapes,
    )
    reproduced = Fraction(n_hollow, total) >= ABSTENTION_FLOOR
    holds = None
    if reproduced:
        holds = bool(c.estimate < 0 and c.p < 0.05 and 2 * n_norule <= n_hollow)
    return {
        "hollow": Fraction(n_hollow, total),
        "norule": Fraction(n_norule, total),
        "result": c,
        "reproduced": reproduced,
        "holds": holds,
    }
