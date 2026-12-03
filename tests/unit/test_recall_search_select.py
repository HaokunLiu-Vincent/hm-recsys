"""The statistic of a configuration and the search rule (hmrec.recall_search.select).

Every number is computed by hand in the comments.
"""

from pathlib import Path

import numpy as np
import pytest

from hmrec.config import load_selection_rule
from hmrec.recall_search.measure import FileMeasures, WeekLabels, WeekMeasures
from hmrec.recall_search.select import (
    KEPT,
    REPLACED,
    USER_CHOSE,
    USER_DECIDES,
    ConfigurationValues,
    apply_user_choices,
    beats,
    configuration_values,
    select_channel,
    selected_document,
)
from hmrec.recall_search.settings import Configuration, load_search_settings, search_configurations

REPO = Path(__file__).resolve().parents[2]
# configs/selection_rule.yaml: at least 1% higher and higher in at least 3 of 4 weeks.
RULE = load_selection_rule(REPO / "configs" / "selection_rule.yaml")


def _week() -> WeekMeasures:
    """Two queries: q10 with labels (10,1) and (10,2), q11 with (11,3).

    The base holds (10,1); (10,2) is a new article; q11's customer has no history. The
    file ranks the labels 1, 3 and not at all; it has 3 and 2 rows, 1 and 2 outside the base.
    """
    labels = WeekLabels(
        query_ids=np.array([10, 11], dtype=np.int32),
        label_query=np.array([10, 10, 11], dtype=np.int32),
        label_keys=np.array([(10 << 32) | 1, (10 << 32) | 2, (11 << 32) | 3], dtype=np.int64),
        label_rows=np.array([0, 0, 1], dtype=np.int64),
        new_article=np.array([False, True, False]),
        no_history=np.array([False, True]),
    )
    file = FileMeasures(
        label_rank=np.array([1, 3, 0], dtype=np.int32),
        rows_per_query=np.array([3, 2], dtype=np.int32),
        unique_per_query=np.array([1, 2], dtype=np.int32),
    )
    base = np.array([True, False, False])
    return WeekMeasures(labels, base, base, {"r7_coldstart.x": file})


def test_the_statistic_and_the_reported_values_by_hand() -> None:
    configuration = Configuration("r7_coldstart.x", "r7_coldstart", "grid", (), "")
    values = configuration_values(configuration, [_week()], (2, 4), False)
    # Quota 2: no label outside the base has rank <= 2 -> added 0 for both queries.
    # Quota 4: q10's (10,2) (rank 3) is added -> 1/2; q11 has none -> 0.
    # v(q10) = (0 + 0.5) / 2 = 0.25, v(q11) = 0: the statistic is 0.125.
    assert values.pooled == pytest.approx(0.125) and values.weekly == pytest.approx((0.125,))
    assert values.added == pytest.approx((0.0, 0.25))
    # Alone: quota 2 -> q10 1/2, q11 0 -> 0.25; quota 4 -> q10 2/2 -> 0.5.
    assert values.alone == pytest.approx((0.25, 0.5))
    # The one new-article label is added at quota 4 only: (0 + 1) / 2 = 0.5.
    assert values.new_article == pytest.approx(0.5)
    # The one query without history adds nothing.
    assert values.no_history == 0.0
    assert (values.rows_per_query, values.unique_per_query) == (2.5, 1.5)


def _values(
    name: str, role: str, weekly: tuple[float, ...], new_article: float
) -> ConfigurationValues:
    return ConfigurationValues(
        name=name,
        channel="r7_coldstart",
        role=role,
        weekly=weekly,
        pooled=sum(weekly) / len(weekly),
        new_article=new_article,
        no_history=0.0,
        rows_per_query=0.0,
        unique_per_query=0.0,
        alone=(),
        added=(),
    )


DEFAULT = _values("r7.default", "default", (0.10, 0.10, 0.10, 0.10), 0.20)
# +1.25% and higher in 3 weeks: qualifies.
A = _values("r7.a", "grid", (0.102, 0.102, 0.102, 0.099), 0.10)
# +2.5% but higher in only 2 weeks: does not qualify.
B = _values("r7.b", "grid", (0.11, 0.11, 0.09, 0.09), 0.30)
# Higher in every week but only +0.9%: does not qualify.
C = _values("r7.c", "grid", (0.1009, 0.1009, 0.1009, 0.1009), 0.15)
ABLATION = _values("r7.text_only", "ablation", (0.5, 0.5, 0.5, 0.5), 0.9)


def test_the_rule_needs_one_percent_and_three_weeks() -> None:
    assert beats(A, DEFAULT, RULE)
    assert not beats(B, DEFAULT, RULE)
    assert not beats(C, DEFAULT, RULE)
    # A default of 0 is beaten by any positive statistic that is higher in 3 weeks.
    zero = _values("r7.zero", "default", (0.0, 0.0, 0.0, 0.0), 0.0)
    assert beats(C, zero, RULE)


def test_the_highest_qualifier_wins_and_ablations_select_nothing() -> None:
    selection = select_channel([DEFAULT, A, B, C, ABLATION], RULE, "")
    assert (selection.selected, selection.status, selection.qualifiers) == (
        "r7.a",
        REPLACED,
        ("r7.a",),
    )
    kept = select_channel([DEFAULT, B, C, ABLATION], RULE, "")
    assert (kept.selected, kept.status, kept.rule_choice) == ("r7.default", KEPT, "r7.default")


def test_a_choice_that_is_not_the_best_on_the_slice_goes_to_the_user() -> None:
    # On new articles B (0.30) is the best grid configuration, not the rule's A (0.10);
    # the ablation (0.9) does not count.
    selection = select_channel([DEFAULT, A, B, C, ABLATION], RULE, "new_article")
    assert (selection.selected, selection.status) == ("", USER_DECIDES)
    assert (selection.rule_choice, selection.best_on_slice) == ("r7.a", "r7.b")
    assert selection.best_on_new_article == "r7.b"
    # Without B, the default (0.20) is the best on the slice and the rule's A is not.
    assert select_channel([DEFAULT, A, C], RULE, "new_article").status == USER_DECIDES
    # When the rule's choice is also the best on the slice, it is selected.
    best = _values("r7.best", "grid", (0.2, 0.2, 0.2, 0.2), 0.95)
    chosen = select_channel([DEFAULT, A, best], RULE, "new_article")
    assert (chosen.selected, chosen.status) == ("r7.best", REPLACED)


def test_one_default_is_required() -> None:
    with pytest.raises(ValueError, match="defaults"):
        select_channel([A, B], RULE, "")


def test_the_selected_document_lists_every_field_or_waits_for_the_user() -> None:
    configurations = search_configurations(
        load_search_settings(REPO / "configs" / "v2" / "recall_search.yaml")
    )
    rows = [
        {"channel": "r10_transition", "status": REPLACED, "selected": "r10_transition.swing.d90",
         "default": "r10_transition.directed.d90"},
        {"channel": "r7_coldstart", "status": USER_DECIDES, "selected": "",
         "default": "r7_coldstart.content.fresh28"},
        {"channel": "r6_twotower", "status": KEPT, "selected": "r6_twotower.active",
         "default": "r6_twotower.active"},
    ]  # fmt: skip
    channels = selected_document(configurations, rows)["channels"]
    assert isinstance(channels, dict)
    assert channels["r10_transition"]["config"]["kind"] == "swing"
    assert channels["r10_transition"]["config"]["quota"] == 300
    assert channels["r7_coldstart"] == {
        "status": USER_DECIDES, "selected": None,
        "default": "r7_coldstart.content.fresh28", "config": None,
    }  # fmt: skip
    assert channels["r6_twotower"]["config"] == {"pool": "active"}
    with pytest.raises(ValueError, match="not a configuration"):
        selected_document(configurations, [{**rows[0], "selected": "r10_transition.x"}])


def test_a_tie_with_the_best_on_the_slice_counts_as_the_best_and_both_slices_are_reported() -> None:
    # A and an equal-valued D tie at the top of the new-article slice (0.30): A, the rule's
    # choice, counts as the best, so it is selected.
    tied_a = _values("r7.a", "grid", (0.102, 0.102, 0.102, 0.099), 0.30)
    tied_d = _values("r7.d", "grid", (0.1, 0.1, 0.1, 0.1), 0.30)
    selection = select_channel([DEFAULT, tied_d, tied_a], RULE, "new_article")
    assert (selection.selected, selection.status, selection.best_on_slice) == (
        "r7.a",
        REPLACED,
        "r7.a",
    )
    # Both slices are reported for every channel; no_history is 0.0 everywhere here, a tie
    # of all, so the rule's choice is named.
    assert selection.best_on_new_article == "r7.a"
    assert selection.best_on_no_history == "r7.a"
    # An empty slice (NaN) is the lowest value, never the best.
    empty = ConfigurationValues(**{**vars(tied_d), "name": "r7.e", "no_history": float("nan")})
    assert select_channel([DEFAULT, empty], RULE, "no_history").best_on_slice == "r7.default"


def test_a_user_choice_applies_only_to_a_channel_left_to_the_user() -> None:
    rows = [
        {"channel": "r11_trending", "status": USER_DECIDES, "selected": "",
         "default": "r11.default", "rule_choice": "r11.default", "best_on_slice": "r11.global"},
        {"channel": "r8_category_pop", "status": REPLACED, "selected": "r8.b",
         "default": "r8.a", "rule_choice": "r8.b", "best_on_slice": ""},
    ]  # fmt: skip
    chosen = apply_user_choices(rows, {"r11_trending": "r11.global"})
    assert (chosen[0]["selected"], chosen[0]["status"]) == ("r11.global", USER_CHOSE)
    assert chosen[1] == rows[1]
    # The input rows are not changed.
    assert (rows[0]["selected"], rows[0]["status"]) == ("", USER_DECIDES)
    # The rule's own choice may be chosen too; nothing else may.
    assert apply_user_choices(rows, {"r11_trending": "r11.default"})[0]["selected"] == "r11.default"
    with pytest.raises(ValueError, match="is not one of"):
        apply_user_choices(rows, {"r11_trending": "r11.other"})
    with pytest.raises(ValueError, match="the rule decided"):
        apply_user_choices(rows, {"r8_category_pop": "r8.a"})
    with pytest.raises(ValueError, match="no selection row"):
        apply_user_choices(rows, {"r9_content_active": "r9.a"})
