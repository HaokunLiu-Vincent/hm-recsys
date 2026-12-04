"""Leave one out, inclusion and add one in on the hand-computed week (v2-s2-m3).

The week of tests/unit/test_union_search_allocate.py: channel a is "v1" (reported, never
dropped), b and c are decided, c's slice is the customers without history. One week, so the
rule asks for 1% and 1 week here. By hand:

    budget 3: with all three, recall 1 (step 4). Without a: b, b, c, c -> recall 1 (a adds
        nothing, but a is never dropped); without b: a, c, c -> 0.75; without c: a, b, b ->
        0.75. b and c are +33%: both stay.
    budget 2: with all three, recall 0.25 (step 1, b band 1). Without c: a, b -> 0.25 (+0%:
        c fails, also on its slice, where both are 0); without b: a, c, c at 2.0 candidates ->
        0.75 (b is -67%: fails). The proposed union holds a alone: recall 0.
    add one in at 3: a alone (recall 0), then b (0.75; c ties at 0.75 and b is earlier), then
        c (1.0).
"""

from dataclasses import replace

import pytest
from test_union_search_allocate import BANDS, hand_week

from hmrec.paths import get_paths
from hmrec.union_search.allocate import PathPoint, band_index, build_union_data, run_allocation
from hmrec.union_search.inclusion import Allocations, add_one_in, include, proposed, verdict
from hmrec.union_search.settings import ChannelFile, load_union_settings

SETTINGS = replace(
    load_union_settings(get_paths().union_search_config_file),
    channels=(
        ChannelFile("a", "step", "a", 2, True),
        ChannelFile("b", "search", "b", 4, False),
        ChannelFile("c", "search", "c", 4, False),
    ),
    step=2,
    budgets=(2, 3),
    min_relative=0.01,
    min_weeks=1,
    inclusion_candidates=("b", "c"),
    slice_channels={"c": "no_history"},
    add_one_in_base=("a",),
)


def allocations() -> tuple[Allocations, dict[int, PathPoint]]:
    """The allocations of the hand week, and the curve's points at the budgets."""
    data = build_union_data([hand_week()], BANDS)
    index = band_index(data)
    curve = run_allocation(data, index, ("a", "b", "c"), budgets=[2, 3])
    return Allocations(data, index, [2, 3]), dict(curve.at_budgets)


def test_inclusion_at_budget_3_keeps_both() -> None:
    cache, main = allocations()
    rows = {row.channel: row for row in include(SETTINGS, cache, main[3], 3)}
    assert rows["a"].decided is False and rows["a"].stays
    assert rows["a"].by_rule is not None and rows["a"].by_rule.relative == 0.0
    for channel in ("b", "c"):
        rule = rows[channel].by_rule
        assert rule is not None and rule.relative == pytest.approx(1 / 3) and rows[channel].stays
    assert rows["c"].by_slice is not None and rows["c"].by_slice.measure == "no_history"
    assert proposed(SETTINGS, cache, list(rows.values()), 3) == ((), None)


def test_inclusion_at_budget_2_drops_both_and_proposes_a_alone() -> None:
    cache, main = allocations()
    rows = include(SETTINGS, cache, main[2], 2)
    by_channel = {row.channel: row for row in rows}
    assert not by_channel["b"].stays and not by_channel["c"].stays
    slice_verdict = by_channel["c"].by_slice
    assert slice_verdict is not None and not slice_verdict.passes
    dropped, point = proposed(SETTINGS, cache, rows, 2)
    assert dropped == ("b", "c")
    assert point is not None and point.quotas == {"a": 2} and point.values is not None
    assert point.values.recall == 0.0


def test_add_one_in_adds_the_best_channel_each_time() -> None:
    cache, _ = allocations()
    steps = add_one_in(SETTINGS, cache, 3)
    added = [(channel, point.values.recall if point.values else None) for channel, point in steps]
    assert added == [("", 0.0), ("b", 0.75), ("c", 1.0)]
    # Each set ran once: a; a+b; a+c; a+b+c.
    assert len(cache.runs) == 4


def test_a_verdict_needs_the_share_and_the_weeks() -> None:
    cache, main = allocations()
    with_all, without = main[3].values, cache.at(("a", "b"), 3)
    assert with_all is not None and without is not None and without.values is not None
    assert verdict(with_all, without.values, "recall", (0.5, 1)).passes is False
    assert verdict(with_all, without.values, "recall", (0.3, 2)).passes is False
    assert verdict(with_all, without.values, "recall", (0.3, 1)).passes is True
