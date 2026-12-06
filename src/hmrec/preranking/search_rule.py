"""The rule of v2-s3-m1's search, in its two forms (docs/proposal.md §5.8).

configs/selection_rule.yaml, unchanged, on Recall@300 pooled by query over F1-F4 at the depth
of 1,500. With pooled(a) the pooled value of a and week_w(a) its value in week w:

    a beats b  <=>  pooled(a) - pooled(b) >= margin(b)  and  week_w(a) > week_w(b) in at least
                    min_folds_better (3) of the 4 weeks
    margin(b)  =  max(min_relative_improvement x pooled(b), spread)

The spread is 0, except where a COLD-MLP run is compared with another training or another arm:
then it is the COLD-MLP's seed spread (configs/v2/preranking_search.yaml). A week is "better"
only if strictly higher, as in v2's other searches (hmrec.recall_search.select.beats).

    cost_ordered   values in order of cost: the cheapest value that no costlier value beats
    incumbent      the incumbent stays unless an option beats it; of the options that do, those
                   whose pooled value is less than the margin below the best one are about
                   equal, and the first of them in the given order wins (v1's rule for several
                   candidates, docs/v1/decisions.md 2026-11-17)
    edge steps     a grid's lowest (highest) value that beats its inner neighbour calls for the
                   next step outward, at most as many as the grid lists

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from hmrec.config import SelectionRule


@dataclass(frozen=True)
class Value:
    """The selection's measure of one run at one point (a number of trees or an epoch).

    Attributes:
        name: The run and point, e.g. "L1-lr0.1@300".
        pooled: Recall@300 pooled by query over the four targets.
        weeks: The same per target week, in the targets' order (F1-F4).
    """

    name: str
    pooled: float
    weeks: tuple[float, ...]


@dataclass(frozen=True)
class Check:
    """One comparison of the rule, for the report."""

    candidate: str
    reference: str
    difference: float
    margin: float
    weeks_better: int
    beats: bool


def margin(reference: Value, rule: SelectionRule, spread: float) -> float:
    """max(min_relative_improvement x pooled(reference), spread)."""
    return max(rule.min_relative_improvement * reference.pooled, spread)


def weeks_better(candidate: Value, reference: Value) -> int:
    """The weeks in which the candidate is strictly higher.

    Raises:
        ValueError: If the two are not measured on the same number of weeks.
    """
    if len(candidate.weeks) != len(reference.weeks):
        raise ValueError(f"{candidate.name} and {reference.name} have different weeks")
    return sum(c > r for c, r in zip(candidate.weeks, reference.weeks, strict=True))


def check(candidate: Value, reference: Value, rule: SelectionRule, spread: float = 0.0) -> Check:
    """Whether the candidate beats the reference (see the module docstring)."""
    needed = margin(reference, rule, spread)
    better = weeks_better(candidate, reference)
    difference = candidate.pooled - reference.pooled
    passes = difference >= needed and better >= rule.min_folds_better
    return Check(candidate.name, reference.name, difference, needed, better, passes)


def beats(candidate: Value, reference: Value, rule: SelectionRule, spread: float = 0.0) -> bool:
    """Whether the candidate beats the reference."""
    return check(candidate, reference, rule, spread).beats


def cost_ordered(
    values: Sequence[Value], rule: SelectionRule, spread: float = 0.0
) -> tuple[Value, list[Check]]:
    """The cheapest value that no costlier value beats.

    Args:
        values: The values in order of cost, the cheapest first.
        rule: configs/selection_rule.yaml.
        spread: The extra margin (0 within one training).

    Returns:
        The chosen value and every check made, for the report.
    """
    return cost_ordered_by(values, rule, lambda candidate, reference: spread)


def cost_ordered_by(
    values: Sequence[Value], rule: SelectionRule, spread_of: Callable[[Value, Value], float]
) -> tuple[Value, list[Check]]:
    """cost_ordered with a spread that depends on the pair (candidate, reference).

    Raises:
        ValueError: If there is no value.
    """
    if not values:
        raise ValueError("no value to choose from")
    checks: list[Check] = []
    for position, value in enumerate(values):
        costlier = [
            check(other, value, rule, spread_of(other, value)) for other in values[position + 1 :]
        ]
        checks += costlier
        if not any(item.beats for item in costlier):
            return value, checks
    raise AssertionError("the costliest value is never beaten by a costlier one")


def incumbent_choice(
    incumbent: Value, options: Sequence[Value], rule: SelectionRule, spread: float = 0.0
) -> tuple[Value, list[Check]]:
    """The incumbent, or the first about-equal best of the options that beat it.

    Args:
        incumbent: The incumbent's value.
        options: The other values, in the order that breaks ties.
        rule: configs/selection_rule.yaml.
        spread: The extra margin.

    Returns:
        The chosen value and the options' checks against the incumbent.
    """
    checks = [check(option, incumbent, rule, spread) for option in options]
    passing = [option for option, item in zip(options, checks, strict=True) if item.beats]
    if not passing:
        return incumbent, checks
    best = max(option.pooled for option in passing)
    best_value = next(option for option in passing if option.pooled == best)
    about_equal = [
        option for option in passing if best - option.pooled < margin(best_value, rule, spread)
    ]
    return about_equal[0], checks


@dataclass(frozen=True)
class EdgeState:
    """Where the edge steps of a grid stand.

    Attributes:
        needed: The values to run next (one per side at most; empty if none is needed now).
        values: Every value run so far, low to high.
        fired: The steps called for, e.g. ("down 15", "up 255"), for the report.
    """

    needed: tuple[float, ...]
    values: tuple[float, ...]
    fired: tuple[str, ...]


def edge_side(
    known: Callable[[float], Value | None],
    start: tuple[float, float],
    steps: Sequence[float],
    beat: Callable[[Value, Value], bool],
) -> tuple[float | None, list[float], list[str]]:
    """One side of the edge rule: walk outward while the edge beats its inner neighbour.

    Args:
        known: Value -> its measured value, or None if it was not run yet.
        start: (the edge value, its inner neighbour).
        steps: The side's steps outward, in order.
        beat: Whether the first value beats the second.

    Returns:
        (the next value to run or None, the step values that were run, the steps called for).
    """
    edge, inner = start
    run, fired = [], []
    for step in steps:
        edge_value, inner_value = known(edge), known(inner)
        if edge_value is None or inner_value is None or not beat(edge_value, inner_value):
            return None, run, fired
        fired.append(f"{step:g}")
        if known(step) is None:
            return step, run, fired
        run.append(step)
        edge, inner = step, edge
    return None, run, fired


def edge_state(
    grid: Sequence[float],
    known: Callable[[float], Value | None],
    edges: tuple[Sequence[float], Sequence[float]],
    beat: Callable[[Value, Value], bool],
) -> EdgeState:
    """The edge rule on a grid whose every value is measured (see edge_side).

    Args:
        grid: The grid's values, the incumbent's included (at least two).
        known: Value -> its measured value, or None.
        edges: (the steps down, the steps up).
        beat: Whether the first value beats the second (the stage's margin).
    """
    ordered = sorted(grid)
    down_needed, down_run, down_fired = edge_side(known, (ordered[0], ordered[1]), edges[0], beat)
    up_needed, up_run, up_fired = edge_side(known, (ordered[-1], ordered[-2]), edges[1], beat)
    needed = tuple(value for value in (down_needed, up_needed) if value is not None)
    fired = tuple(f"down {v}" for v in down_fired) + tuple(f"up {v}" for v in up_fired)
    return EdgeState(needed, tuple(sorted([*ordered, *down_run, *up_run])), fired)
