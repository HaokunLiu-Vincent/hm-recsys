"""hmrec.preranking.search_rule: the two forms of the rule, the margin and the edge steps.

Values are made up; a "week" value is per target. The rule is configs/selection_rule.yaml:
a candidate beats a reference if it is at least 1% higher pooled (or the spread, if larger)
and strictly higher in at least 3 of the 4 weeks.
"""

from pathlib import Path

from hmrec.config import load_selection_rule
from hmrec.preranking.search_rule import (
    Value,
    beats,
    check,
    cost_ordered,
    edge_state,
    incumbent_choice,
)

RULE = load_selection_rule(Path(__file__).resolve().parents[2] / "configs" / "selection_rule.yaml")


def v(name: str, pooled: float, weeks: tuple[float, ...] | None = None) -> Value:
    return Value(name, pooled, weeks or (pooled,) * 4)


def test_one_percent_and_three_weeks() -> None:
    base = v("base", 0.300)
    assert beats(v("a", 0.3031), base, RULE)  # 1.03% higher, every week higher
    assert not beats(v("b", 0.3029), base, RULE)  # just below 1%
    two_weeks = v("c", 0.310, (0.32, 0.32, 0.30, 0.30))
    assert not beats(two_weeks, base, RULE)  # higher in 2 weeks only (equal is not higher)
    item = check(v("d", 0.306), base, RULE, spread=0.009)
    assert not item.beats and item.margin == 0.009  # the spread is larger than 1%


def test_cost_ordered_takes_the_cheapest_value_no_costlier_one_beats() -> None:
    values = [v("25", 0.30), v("50", 0.302), v("75", 0.304), v("100", 0.3031)]
    chosen, _ = cost_ordered(values, RULE)
    assert chosen.name == "50"  # 75 beats 25 (+1.3%); nothing beats 50 by 1%
    assert cost_ordered([v("only", 0.1)], RULE)[0].name == "only"


def test_incumbent_form_and_its_ties() -> None:
    incumbent = v("inc", 0.30)
    options = [v("x", 0.305), v("y", 0.3051), v("z", 0.29)]
    chosen, checks = incumbent_choice(incumbent, options, RULE)
    # x and y both beat the incumbent; y is the best, x is within 1% of it: x (listed first).
    assert chosen.name == "x" and [c.beats for c in checks] == [True, True, False]
    assert incumbent_choice(incumbent, [v("w", 0.302)], RULE)[0].name == "inc"


def test_edge_steps_walk_outward_while_the_edge_beats_its_neighbour() -> None:
    measured = {31.0: v("31", 0.30), 63.0: v("63", 0.30), 127.0: v("127", 0.31)}

    def beat(a: Value, b: Value) -> bool:
        return beats(a, b, RULE)

    state = edge_state([63.0, 31.0, 127.0], measured.get, ((15.0, 7.0), (255.0, 511.0)), beat)
    assert state.needed == (255.0,) and state.fired == ("up 255",)
    measured[255.0] = v("255", 0.32)  # beats 127: the second step
    state = edge_state([63.0, 31.0, 127.0], measured.get, ((15.0, 7.0), (255.0, 511.0)), beat)
    assert state.needed == (511.0,)
    measured[511.0] = v("511", 0.33)
    state = edge_state([63.0, 31.0, 127.0], measured.get, ((15.0, 7.0), (255.0, 511.0)), beat)
    assert state.needed == () and state.values == (31.0, 63.0, 127.0, 255.0, 511.0)
