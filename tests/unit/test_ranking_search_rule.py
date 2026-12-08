"""Tests for hmrec.ranking.search_rule: v1's rules written again, and rule D1's margin.

v1's choose_num_trees and choose_winner (hmrec.hpo.selection) are compared with the rewritten
rules on random cases; hmrec.ranking may not import hmrec.hpo, the tests may.
"""

import numpy as np
import pytest

from hmrec.config import load_selection_rule
from hmrec.hpo.selection import TrialScores, choose_num_trees, choose_winner
from hmrec.paths import get_paths
from hmrec.preranking.search_rule import Value
from hmrec.ranking.search_rule import (
    choose_trees,
    compare,
    relative_spread,
    stage_choice,
    weeks_above,
)

RULE = load_selection_rule(get_paths().selection_rule_file)
WEEKS = ("V1", "V2", "V3", "V4")


def value(name: str, pooled: float, weeks: tuple[float, ...]) -> Value:
    return Value(name, pooled, weeks)


def test_choose_trees_equals_v1s_rule_on_random_curves() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        points = list(range(100, 1100, 100))
        pooled = np.cumsum(rng.normal(0.001, 0.002, len(points))) + 0.03
        pairs = list(zip(points, map(float, pooled), strict=True))
        curve = {p: value(f"r@{p}", v, (v,) * 4) for p, v in pairs}
        mine = choose_trees(curve, 0.01)
        v1 = choose_num_trees(dict(pairs), 0.01)
        assert (mine.trees, mine.best_trees, mine.last) == (
            v1.num_trees,
            v1.best_num_trees,
            v1.uses_all_trees,
        )
        assert mine.value.pooled == v1.score


def test_a_point_exactly_the_tolerance_below_the_best_is_not_about_equal() -> None:
    # Binary fractions, so the relative gap is exact: the best is 1.0 at 300, 200 is exactly
    # 2^-7 below it, and the tolerance is 2^-7: 200 is not about equal, k* is 300 (v1's rule).
    tolerance = 2.0**-7
    pooled = {100: 0.5, 200: 1.0 - tolerance, 300: 1.0}
    curve = {p: value(str(p), v, (v,) * 4) for p, v in pooled.items()}
    choice = choose_trees(curve, tolerance)
    assert choice.trees == 300 and choice.last
    assert choose_num_trees(pooled, tolerance).num_trees == 300


def test_stage_choice_equals_v1s_rule_for_several_candidates() -> None:
    rng = np.random.default_rng(1)
    for _ in range(300):
        base = rng.uniform(0.02, 0.04, 4)
        incumbent = value("inc", float(base.mean()), tuple(map(float, base)))
        candidates = []
        for index in range(4):
            weeks = base * rng.uniform(0.97, 1.05, 4)
            candidates.append(value(f"c{index}", float(weeks.mean()), tuple(map(float, weeks))))
        mine, checks = stage_choice(incumbent, candidates, RULE, (0.0, 0.01))
        v1 = choose_winner(
            TrialScores("inc", dict(zip(WEEKS, incumbent.weeks, strict=True)), incumbent.pooled),
            [TrialScores(c.name, dict(zip(WEEKS, c.weeks, strict=True)), c.pooled)
             for c in candidates],
            RULE,
        )  # fmt: skip
        assert mine.name == v1.winner_trial_id
        assert [item.beats for item in checks] == [item.passes for item in v1.checks]


def test_the_margin_is_the_larger_of_one_percent_and_the_seed_spread() -> None:
    incumbent = value("inc", 0.030, (0.030,) * 4)
    candidate = value("cand", 0.0306, (0.0306,) * 4)  # +2%
    assert compare(candidate, incumbent, RULE, 0.0).beats
    assert compare(candidate, incumbent, RULE, 0.019).beats
    assert not compare(candidate, incumbent, RULE, 0.021).beats
    assert compare(candidate, incumbent, RULE, 0.03).margin == pytest.approx(0.03 * 0.030)


def test_the_relative_spread_and_the_weeks_above() -> None:
    seeds = [value("a", 0.0300, ()), value("b", 0.0306, ()), value("c", 0.0303, ())]
    assert relative_spread(seeds, seeds[0]) == pytest.approx(0.0006 / 0.0300)
    with pytest.raises(ValueError, match="two seeds"):
        relative_spread(seeds[:1], seeds[0])
    above = value("x", 0.0, (2.0, 1.0, 2.0, 2.0))
    assert weeks_above(above, value("y", 0.0, (1.0, 1.0, 1.0, 1.0))) == 3
