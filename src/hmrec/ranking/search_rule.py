"""The rule of v2-s4-m1's search (docs/proposal.md §5.11; configs/v2/ranking_search.yaml).

configs/selection_rule.yaml, unchanged, with the margin of the user's rule D1. With pooled(a)
the pooled MAP@12 of a at its k* and week_w(a) its value in week w:

    a beats b  <=>  pooled(a) - pooled(b) >= margin x pooled(b)  and
                    week_w(a) > week_w(b) in at least min_folds_better (3) of the 4 weeks
    margin     =  max(min_relative_improvement, s)
    s          =  (max - min of S0's three pooled values, each at its own k*) / seed 42's pooled

hmrec.preranking.search_rule.check computes the first line with an absolute extra margin; here
that extra margin is s x pooled(b), so the needed difference is max(0.01, s) x pooled(b).

Two rules of v1 are written again here, because hmrec.ranking may not import hmrec.hpo (a
module that selects); tests/unit/test_ranker_ranking_search.py compares them with
hmrec.hpo.selection on cases:

    choose_trees    v1's choose_num_trees: k* = the smallest reading point k with
                    (max P - P(k)) / max P < tolerance
    stage_choice    v1's choose_winner: of the candidates that beat the incumbent, those whose
                    pooled value is less than `about_equal` (relative) below the best passing one
                    are about equal, and the first of them in the listed order wins

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hmrec.config import SelectionRule
from hmrec.preranking.search_rule import Check, Value, check, weeks_better


@dataclass(frozen=True)
class TreesChoice:
    """The trees of one run, read from its curve by v1's rule.

    Attributes:
        trees: k*.
        value: The run's value at k*.
        best_trees: The smallest reading point with the highest pooled value.
        last: True if k* is the last reading point (the curve may still rise).
    """

    trees: int
    value: Value
    best_trees: int
    last: bool


def choose_trees(curve: Mapping[int, Value], tolerance: float) -> TreesChoice:
    """k* of a curve (see the module docstring).

    Args:
        curve: Reading point -> the run's value with that many trees.
        tolerance: The relative tolerance (0.01: within one training the margin is 1%).

    Raises:
        ValueError: If the curve is empty or the tolerance is not positive.
    """
    if not curve:
        raise ValueError("the curve is empty: there is no number of trees to choose from")
    if tolerance <= 0:
        raise ValueError(f"the tolerance must be > 0, got {tolerance}")
    points = sorted(curve)
    best = max(curve[point].pooled for point in points)
    best_trees = next(point for point in points if curve[point].pooled == best)
    # (best - P(k)) / best < tolerance: a point whose value is EXACTLY tolerance below the best
    # is not about equal (v1's rule, hmrec.hpo.selection.relative_change).
    about_equal = [point for point in points if (best - curve[point].pooled) / best < tolerance]
    chosen = about_equal[0]
    return TreesChoice(chosen, curve[chosen], best_trees, chosen == points[-1])


def relative_spread(seeds: Sequence[Value], reference: Value) -> float:
    """(the largest - the smallest pooled value of the seeds) / the reference's pooled value.

    Raises:
        ValueError: With fewer than two seeds, or a reference that is not positive.
    """
    if len(seeds) < 2:
        raise ValueError("the seed spread needs at least two seeds")
    if reference.pooled <= 0:
        raise ValueError(f"the reference's pooled value must be positive: {reference.pooled}")
    pooled = [value.pooled for value in seeds]
    return (max(pooled) - min(pooled)) / reference.pooled


def compare(candidate: Value, reference: Value, rule: SelectionRule, spread: float) -> Check:
    """Whether the candidate beats the reference with the margin max(1%, spread) (D1)."""
    return check(candidate, reference, rule, spread * reference.pooled)


def stage_choice(
    incumbent: Value,
    candidates: Sequence[Value],
    rule: SelectionRule,
    margins: tuple[float, float],
) -> tuple[Value, list[Check]]:
    """The stage's winner: the incumbent, or the first about-equal best passing candidate.

    Args:
        incumbent: The incumbent's value.
        candidates: The candidates' values, in the listed order.
        rule: configs/selection_rule.yaml.
        margins: (S0's relative seed spread, the relative band of "about equal").

    Returns:
        The winner (the incumbent itself if no candidate passes: rule D2) and every check.
    """
    spread, about_equal = margins
    checks = [compare(value, incumbent, rule, spread) for value in candidates]
    passing = [value for value, item in zip(candidates, checks, strict=True) if item.beats]
    if not passing:
        return incumbent, checks
    best = max(value.pooled for value in passing)
    close = [value for value in passing if (best - value.pooled) / best < about_equal]
    return close[0], checks


def weeks_above(candidate: Value, reference: Value) -> int:
    """The weeks in which the candidate is strictly higher (rule D4's condition)."""
    return weeks_better(candidate, reference)
