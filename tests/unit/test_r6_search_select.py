"""The stored week sums and the rules of the search of R6 (hmrec.r6_search.select; v2-s2-m1).

Week fixture (the one of test_recall_search_select.py): two queries, q10 with labels (10,1)
and (10,2), q11 with (11,3); the base holds (10,1); (10,2) is a new article; q11 has no
history. The file ranks the labels 1, 3 and not at all.
"""

import math

import numpy as np
import pytest
from test_recall_search_select import _week

from hmrec.r6_search.select import (
    best_epoch,
    choose,
    compare,
    highest,
    margin_of,
    pooled_values,
    qualifies,
    row_sums,
    sums_fields,
)
from hmrec.r6_search.settings import ChooseRule
from hmrec.r6_search.stages import r6_model_entry
from hmrec.recall_search.select import (
    ConfigurationValues,
    add_week,
    configuration_values,
    empty_sums,
)
from hmrec.recall_search.settings import Configuration

LADDER = (1, 2, 3)


def _row(fold: str, option: str, week_scale: float = 1.0) -> dict[str, str]:
    """The measure row of the fixture week for `option` (the sums of one week as text)."""
    measures = _week()
    sums = empty_sums(len(LADDER))
    add_week(sums, measures, "r7_coldstart.x", LADDER, measures.base_hit)
    fields = sums_fields(sums)
    if week_scale != 1.0:
        fields["statistic"] = repr(float(fields["statistic"]) * week_scale)
    return {"fold": fold, "source": "base", "option": option, "epoch": "1", **fields}


def test_a_week_row_pools_exactly_like_the_statistic_of_v2_s2_m0() -> None:
    measures = _week()
    configuration = Configuration("r7_coldstart.x", "r7_coldstart", "grid", (), "")
    direct = configuration_values(configuration, [measures, measures], LADDER, False)
    rows = {("D1", "base", "x", 1): _row("D1", "x"), ("D2", "base", "x", 1): _row("D2", "x")}
    stored = pooled_values(rows, [("D1", "base", "x", 1), ("D2", "base", "x", 1)], 3, "x@1")
    assert stored is not None
    # Through text and back, every value is the same float (repr keeps every digit).
    for field in ("pooled", "weekly", "alone", "added", "new_article", "no_history"):
        assert getattr(stored, field) == getattr(direct, field), field
    assert (stored.rows_per_query, stored.unique_per_query) == (
        direct.rows_per_query,
        direct.unique_per_query,
    )
    # By hand: q10 adds (10,2) at quota 3 only -> v(q10) = (0 + 0 + 1/2) / 3 = 1/6; q11 adds
    # nothing; the statistic is (1/6 + 0) / 2 = 1/12 in each week.
    assert stored.pooled == pytest.approx(1 / 12)
    # A missing week gives None; a row of another ladder is refused.
    assert pooled_values(rows, [("D3", "base", "x", 1)], 3, "x@1") is None
    with pytest.raises(ValueError, match="quotas"):
        row_sums(rows[("D1", "base", "x", 1)], 4)


def _values(weekly: tuple[float, ...], pooled: float) -> ConfigurationValues:
    return ConfigurationValues("x", "r6", "r6", weekly, pooled, 0.0, 0.0, 0.0, 0.0, (), ())


def test_the_margin_and_the_comparison() -> None:
    assert margin_of([0.100, 0.103, 0.101]) == pytest.approx(0.003)
    reference = _values((0.10, 0.10, 0.10, 0.10), 0.10)
    # Higher by 0.004 > margin 0.003, by 4% >= 1%, in 3 weeks: passes.
    candidate = _values((0.11, 0.11, 0.11, 0.09), 0.104)
    passing = compare(candidate, reference, 0.003, 0.01, 3)
    assert passing.passes and passing.weeks_higher == 3
    assert passing.relative == pytest.approx(0.04)
    # Exactly the margin is not more than the margin.
    assert not compare(_values((0.2,) * 4, 0.103), reference, 0.003, 0.01, 3).passes
    # More than the margin but below 1%: fails the relative rule, not the qualification.
    small = _values((0.2,) * 4, 0.1005)
    assert not compare(small, reference, 0.0001, 0.01, 3).passes
    assert compare(small, reference, 0.0001, -math.inf, 3).passes
    # Two weeks only: fails a 3-week rule.
    assert not compare(_values((0.2, 0.2, 0.0, 0.0), 0.2), reference, 0.0, 0.0, 3).passes


def test_best_epoch_highest_and_choose() -> None:
    by_epoch = {1: _values((0.1,), 0.10), 2: _values((0.12,), 0.12), 3: _values((0.12,), 0.12)}
    # A tie goes to the earlier epoch.
    assert best_epoch(by_epoch) == 2
    candidates = {
        ("baseline", 4): _values((0.10, 0.10, 0.10, 0.10), 0.10),
        ("a", 2): _values((0.12, 0.12, 0.12, 0.08), 0.11),
        ("b", 5): _values((0.12, 0.12, 0.12, 0.12), 0.11),
    }
    # A tie of the statistic: the first in the given order.
    assert highest(candidates) == ("a", 2)
    rule = ChooseRule(0.01, 3)
    chosen, top, comparison = choose(candidates, ("baseline", 4), 0.005, rule)
    assert (chosen, top, comparison.passes) == (("a", 2), ("a", 2), True)
    # A margin of 0.02: the highest does not pass, the reference stays.
    chosen, top, comparison = choose(candidates, ("baseline", 4), 0.02, rule)
    assert (chosen, top, comparison.passes) == (("baseline", 4), ("a", 2), False)
    epoch, qualification = qualifies(by_epoch, _values((0.1,), 0.10), 0.01, 1)
    assert (epoch, qualification.passes) == (2, True)
    with pytest.raises(ValueError, match="no epoch"):
        best_epoch({})
    assert np.isfinite(comparison.relative)


def test_the_model_entry_names_the_base_the_update_and_the_files_only_if_v2_replaces() -> None:
    base = [{"chosen": "history_50@2"}]
    update = [{"chosen": "lr3e-4_e2"}]
    assert r6_model_entry(base, update, [{"chosen": "v1_chain"}]) is None
    entry = r6_model_entry(base, update, [{"chosen": "v2_chain"}])
    assert entry is not None
    assert (entry["base"], entry["update"]) == ("history_50@2", "lr3e-4_e2")
    # Where the stage-2 state holds v2's R6, its models and R7 generated again (part D).
    assert entry["files"] == "search/{fold}/r6_twotower.v2.parquet of the stage-2 state"
    assert "r6v2_model/" in entry["model_files"] and "r6v2_vectors/" in entry["model_files"]
    assert entry["r7_files"].endswith(".r6v2.parquet of the stage-2 state")
