"""Experiment 8's analysis (`analysis/chain.py`), on synthetic rows."""

import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

import chain as ch  # noqa: E402
from dce import inference as inf  # noqa: E402
from dce.benchmarks.dabstep import CAP_ARMS, CAP_BASES, HIGH_CAP  # noqa: E402


def _row(
    task: str,
    arm: str,
    *,
    correct: bool = False,
    verdict: str | None = None,
    answer: str | None = None,
    forced: bool = False,
    level: str = "hard",
) -> dict:
    return {
        "task_id": task,
        "arm": arm,
        "model": "m",
        "level": level,
        "verdict": verdict or ("correct" if correct else "incorrect"),
        "answer": answer if answer is not None else ("1" if correct else "2"),
        "gold": "1",
        "forced_answer": forced,
    }


def _parts(shapes_per_part: int) -> tuple[dict[str, set[str]], dict[str, str]]:
    """Rule-matching tasks r0.. and other hard tasks o0.., one task a shape."""
    rm = {f"r{i}" for i in range(shapes_per_part)}
    other = {f"o{i}" for i in range(shapes_per_part)}
    sets = {"rule-matching": rm, "other hard": other, "hard": rm | other}
    return sets, {t: t for t in rm | other}


def _every_step_holds(sets: dict[str, set[str]]) -> dict[str, dict[str, int]]:
    """Scores (correct runs of 3) in which each of sweep A's five directional
    contrasts is a clean sweep on its part."""
    rm, other, hard = sets["rule-matching"], sets["other hard"], sets["hard"]
    zero = dict.fromkeys(hard, 0)
    return {
        "schema_only": dict(zero),
        "contract_hollow": dict(zero),
        "manual_prompt": dict(zero),
        "manual_resolved": {**zero, **dict.fromkeys(other, 3)},
        "manual_summed": dict.fromkeys(hard, 3),
        "contract": dict.fromkeys(hard, 3),
        "contract_text": {**zero, **dict.fromkeys(other, 3)},
        "contract_plain_text": dict.fromkeys(hard, 3),
        "contract_plain": dict.fromkeys(hard, 3),
        "manual_neutral": dict(zero),
        "manual_sum_only": {**zero, **dict.fromkeys(rm, 3)},
        "contract_hollow_norule": dict(zero),
    }


# ── what is registered ───────────────────────────────────────────────────────


def test_the_registered_contrasts_are_the_specs():
    cap = f"_cap{HIGH_CAP}"
    assert ch.DIRECTIONAL["A"] == {
        "60": ("contract", "manual_prompt", "hard"),
        "61": ("contract", "contract_hollow", "hard"),
        "63": ("manual_resolved", "manual_prompt", "other hard"),
        "64": ("manual_summed", "manual_resolved", "rule-matching"),
        "66": ("contract_plain_text", "contract_text", "rule-matching"),
    }
    assert ch.DIRECTIONAL["C"] == {
        "71Q": (f"manual_summed{cap}", f"manual_resolved{cap}", "rule-matching"),
        "72Q": (f"contract{cap}", f"manual_prompt{cap}", "hard"),
    }
    assert "B" not in ch.DIRECTIONAL
    assert ch.BOUNDS == {
        "A": {
            "67": ("contract_plain", "contract_plain_text", "rule-matching"),
            "68": ("manual_neutral", "manual_prompt", "hard"),
        },
        "B": {"69S": ("contract_plain", "contract_plain_text", "rule-matching")},
    }


def test_the_sweeps_are_the_specs():
    a, b, c = ch.SWEEPS["A"], ch.SWEEPS["B"], ch.SWEEPS["C"]
    assert (a.model, a.pattern, a.tasks) == ("gpt-6-luna", "exp8-luna-r{}.jsonl", 401)
    assert set(a.arms) == {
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
    }
    assert (b.model, b.pattern, b.tasks) == ("gpt-6-sol", "exp8-sol-r{}.jsonl", 332)
    assert set(b.arms) == {
        "schema_only",
        "contract_hollow",
        "contract_hollow_norule",
        "contract_plain_text",
        "contract_plain",
    }
    assert (c.model, c.pattern, c.tasks) == ("qwen3.8-27b", "exp8-qwen-r{}.jsonl", 401)
    assert c.arms == (*CAP_BASES, *CAP_ARMS)


# ── the roster ───────────────────────────────────────────────────────────────


def _grid(tasks, arms, repeats=3, level=None):
    level = level or {}
    return [
        [
            _row(t, a, correct=True, level=level.get(t, "hard"))
            for t in tasks
            for a in arms
        ]
        for _ in range(repeats)
    ]


def _roster(repeats, *, tasks, n_rated=2, n_other=2):
    return ch.roster_problems(
        repeats,
        arms=("x", "y"),
        rated={"r0", "r1"},
        shapes={"r0": "s0", "r1": "s1", "o0": "s2", "o1": "s3"},
        tasks=tasks,
        expect_rated=(n_rated, 2),
        expect_other=(n_other, 2),
    )


def test_a_complete_grid_has_no_roster_problem_and_a_missing_row_is_named():
    tasks = ("r0", "r1", "o0", "o1", "e0")
    grid = _grid(tasks, ("x", "y"), level={"e0": "easy"})
    assert _roster(grid, tasks=5) == []
    grid[1] = [r for r in grid[1] if not (r["task_id"] == "o1" and r["arm"] == "y")]
    assert _roster(grid, tasks=5) == ["repeat 2, y: 1 tasks missing, 0 more than once"]


def test_a_repeated_row_is_a_roster_problem():
    grid = _grid(("r0", "r1", "o0", "o1"), ("x", "y"))
    grid[0].append(_row("r0", "x"))
    assert _roster(grid, tasks=4) == ["repeat 1, x: 0 tasks missing, 1 more than once"]


def test_a_sweep_with_two_repeats_is_a_roster_problem():
    grid = _grid(("r0", "r1", "o0", "o1"), ("x", "y"), repeats=2)
    assert _roster(grid, tasks=4) == ["2 repeats, expected 3"]


def test_a_sweep_on_the_hard_tasks_names_an_easy_one():
    tasks = ("r0", "r1", "o0", "o1", "e0")
    grid = _grid(tasks, ("x", "y"), level={"e0": "easy"})
    problems = _roster(grid, tasks=4)
    assert "5 tasks, expected 4" in problems
    assert "1 tasks that are not hard, expected 0" in problems


def test_a_wrong_count_of_shapes_is_a_roster_problem():
    grid = _grid(("r0", "r1", "o0", "o1"), ("x", "y"))
    problems = ch.roster_problems(
        grid,
        arms=("x", "y"),
        rated={"r0", "r1"},
        shapes={"r0": "s0", "r1": "s0", "o0": "s2"},
        tasks=4,
        expect_rated=(2, 2),
        expect_other=(2, 2),
    )
    assert problems == [
        "rule-matching: 2 tasks in 1 shapes (0 without a shape), expected 2 in 2",
        "other hard: 2 tasks in 1 shapes (1 without a shape), expected 2 in 2",
    ]


# ── scores ───────────────────────────────────────────────────────────────────


def test_an_overflow_row_counts_as_wrong_and_stays_in_the_denominator():
    repeats = [
        [_row("r0", "x", correct=True), _row("r1", "x", correct=True)],
        [_row("r0", "x", verdict="overflow"), _row("r1", "x", correct=True)],
        [_row("r0", "x", verdict="error"), _row("r1", "x", correct=True)],
    ]
    score = ch.scores(repeats, ("x",), "end-to-end")
    assert ch.right(score["x"], {"r0", "r1"}) == 4
    assert ch.accuracy(score["x"], {"r0", "r1"}) == pytest.approx(4 / 6)


# ── directional predictions ──────────────────────────────────────────────────


def test_every_directional_prediction_holds_on_a_clean_sweep():
    sets, shapes = _parts(8)
    out = ch.directional(_every_step_holds(sets), "A", sets, shapes)
    assert list(out) == ["60", "61", "63", "64", "66"]
    for verdict in out.values():
        assert verdict["holds"] is True
        assert verdict["reading"] == "holds"
        assert verdict["holm"] < 0.05


def test_a_directional_prediction_holds_only_under_holm():
    """Six shapes in a part give an unadjusted p of 2/64; three such tests in
    a family of five do not survive Holm, and the two on twelve shapes do."""
    sets, shapes = _parts(6)
    out = ch.directional(_every_step_holds(sets), "A", sets, shapes)
    for label in ("63", "64", "66"):
        assert out[label]["p"] == pytest.approx(2 / 64)
        assert out[label]["holm"] == pytest.approx(3 * 2 / 64)
        assert out[label]["holds"] is False
        assert out[label]["reading"] == "not detectable over shapes"
    assert out["60"]["holds"] is True and out["61"]["holds"] is True


def test_a_directional_miss_reads_reversed_when_the_sign_is_against_it():
    sets, shapes = _parts(8)
    score = _every_step_holds(sets)
    score["manual_summed"], score["manual_resolved"] = (
        dict.fromkeys(sets["hard"], 0),
        dict.fromkeys(sets["hard"], 3),
    )
    out = ch.directional(score, "A", sets, shapes)
    assert out["64"]["holds"] is False
    assert out["64"]["reading"] == "reversed"


# ── criteria ─────────────────────────────────────────────────────────────────


def test_a_criterion_is_an_exact_fraction_of_run_counts():
    tasks = ["1", "2", "3", "4"]
    score = {
        "schema_only": dict.fromkeys(tasks, 0),
        "contract_hollow": {"1": 3, "2": 0, "3": 0, "4": 0},
        "contract": dict.fromkeys(tasks, 3),
    }
    share = ch.criterion(
        score, ("contract_hollow", "schema_only"), ("contract", "schema_only"), tasks
    )
    assert share == Fraction(1, 4)


def test_a_criterion_without_a_positive_denominator_is_not_graded():
    tasks = ["1", "2"]
    score = {
        "schema_only": dict.fromkeys(tasks, 3),
        "contract_hollow": dict.fromkeys(tasks, 0),
        "contract": dict.fromkeys(tasks, 3),
    }
    share = ch.criterion(
        score, ("contract_hollow", "schema_only"), ("contract", "schema_only"), tasks
    )
    assert share is None


def test_the_criteria_hold_on_a_clean_sweep():
    sets, shapes = _parts(8)
    score = _every_step_holds(sets)
    out = ch.criteria(score, sets, ch.directional(score, "A", sets, shapes))
    assert out["62"] == {"share": Fraction(0), "graded": True, "holds": True}
    assert out["65"] == {"share": Fraction(1), "graded": True, "holds": True}


def test_sixty_two_fails_at_exactly_half_and_sixty_five_too():
    sets, shapes = _parts(8)
    score = _every_step_holds(sets)
    half = sorted(sets["hard"])[: len(sets["hard"]) // 2]
    score["contract_hollow"] = {**score["contract_hollow"], **dict.fromkeys(half, 3)}
    score["manual_summed"] = {
        **dict.fromkeys(sets["hard"], 0),
        **dict.fromkeys(half, 3),
    }
    out = ch.criteria(score, sets, ch.directional(score, "A", sets, shapes))
    assert out["62"]["share"] == Fraction(1, 2) and out["62"]["holds"] is False
    assert out["65"]["share"] == Fraction(1, 2) and out["65"]["holds"] is False


def test_sixty_five_is_not_graded_when_sixty_fails():
    sets, shapes = _parts(8)
    score = _every_step_holds(sets)
    score["contract"] = dict.fromkeys(sets["hard"], 0)
    verdicts = ch.directional(score, "A", sets, shapes)
    assert verdicts["60"]["holds"] is False
    out = ch.criteria(score, sets, verdicts)
    assert out["65"]["graded"] is False and out["65"]["holds"] is None
    assert out["62"]["graded"] is False and out["62"]["holds"] is None


# ── bounds ───────────────────────────────────────────────────────────────────


def test_a_bound_holds_when_the_arms_are_level():
    sets, shapes = _parts(8)
    score = _every_step_holds(sets)
    out = ch.bound(
        score, "contract_plain", "contract_plain_text", sets["rule-matching"], shapes
    )
    assert out["holds"] is True
    assert out["reading"] == "holds"


def test_a_bound_fails_above_the_margin_when_the_lead_is_everywhere():
    sets, shapes = _parts(8)
    score = _every_step_holds(sets)
    score["contract_plain_text"] = dict.fromkeys(sets["hard"], 0)
    out = ch.bound(
        score, "contract_plain", "contract_plain_text", sets["rule-matching"], shapes
    )
    assert out["holds"] is False
    assert out["reading"] == "above the margin"


def test_a_bound_that_straddles_the_margin_is_too_wide_to_tell():
    sets, shapes = _parts(8)
    score = _every_step_holds(sets)
    some = sorted(sets["rule-matching"])[:2]
    score["contract_plain_text"] = {
        **score["contract_plain_text"],
        **dict.fromkeys(some, 0),
    }
    out = ch.bound(
        score, "contract_plain", "contract_plain_text", sets["rule-matching"], shapes
    )
    assert out["holds"] is False
    assert out["reading"] == "too wide to tell"


def test_an_upper_end_within_tolerance_of_the_bound_does_not_hold():
    assert ch.below_bound(0.049) is True
    assert ch.below_bound(inf.BOUND - inf.TOLERANCE / 2) is False
    assert ch.below_bound(inf.BOUND) is False


# ── the kept rule and abstention (70S) ───────────────────────────────────────


def _abstain_grid(tasks, hollow_abstains: int, norule_abstains: int):
    """Three repeats; the first `n` tasks of each arm answer 'Not Applicable'
    in every repeat."""
    tasks = sorted(tasks)
    repeats = []
    for _ in range(3):
        rows = []
        for i, t in enumerate(tasks):
            rows.append(
                _row(
                    t,
                    "contract_hollow",
                    answer="Not Applicable" if i < hollow_abstains else "2",
                )
            )
            rows.append(
                _row(
                    t,
                    "contract_hollow_norule",
                    answer="Not Applicable" if i < norule_abstains else "2",
                )
            )
        repeats.append(rows)
    return repeats


def test_abstention_holds_with_a_fall_a_small_p_and_a_halving():
    sets, shapes = _parts(8)
    out = ch.abstention(_abstain_grid(sets["hard"], 16, 0), sets["hard"], shapes)
    assert out["hollow"] == Fraction(1) and out["norule"] == Fraction(0)
    assert out["reproduced"] is True
    assert out["result"].estimate == pytest.approx(-1.0)
    assert out["holds"] is True


def test_abstention_that_falls_without_halving_does_not_hold():
    sets, shapes = _parts(8)
    out = ch.abstention(_abstain_grid(sets["hard"], 16, 9), sets["hard"], shapes)
    assert out["result"].estimate < 0 and out["result"].p < 0.05
    assert out["holds"] is False


def test_abstention_under_twenty_percent_in_the_hollow_arm_is_not_reproduced():
    sets, shapes = _parts(8)
    low = ch.abstention(_abstain_grid(sets["hard"], 3, 0), sets["hard"], shapes)
    assert low["hollow"] == Fraction(3, 16)
    assert low["reproduced"] is False and low["holds"] is None
    none = ch.abstention(_abstain_grid(sets["hard"], 0, 0), sets["hard"], shapes)
    assert none["reproduced"] is False and none["holds"] is None
