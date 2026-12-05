"""The greedy allocation on a week computed by hand (hmrec.union_search.allocate; v2-s2-m3).

Three channels: A whole (max 2), B and C in steps of 2 up to 4, so a band is ceil(rank / 2).
One week, two queries. The pairs (query, article: ranks A, B, C -> bands):

    q0  1: 1, -, 3 -> (1, 0, 2)    2: -, 1, - -> (0, 1, 0)    3: -, 3, 1 -> (0, 2, 1)
        4: -, -, 2 -> (0, 0, 1)
    q1  5: -, 2, - -> (0, 1, 0)    6: -, 4, 4 -> (0, 2, 2)

Labels: q0 {2, 4} (weight 1/2 each), q1 {6} (weight 1); article 6 is new; q1 has no history.

    start   A whole: pair 1                     candidates 1/2 = 0.5, recall 0
    step 1  B band 1: pairs 2, 5, label 2       gain 0.5 / 2 = 0.25; C band 1 the same
            (pairs 3, 4, label 4): the tie goes to B, the earlier channel
                                                candidates 1.5, recall (1/2 + 0) / 2 = 0.25
    step 2  B band 2: pairs 3, 6, label 6       gain 1 / 2 = 0.5 (C band 1: 0.25)
                                                candidates 2.5, recall (1/2 + 1) / 2 = 0.75
    step 3  C band 1: pair 4 (3 is held), label 4   candidates 3, recall 1
    step 4  C band 2: pairs 1 and 6 are held: no pair, a free step   candidates 3
"""

import numpy as np
import pytest

from hmrec.union_search.allocate import (
    Bands,
    band_index,
    build_union_data,
    pack_bands,
    quota_values,
    rank_bands,
    run_allocation,
    unpack_bands,
)
from hmrec.union_search.pairs import WeekPairs

CHANNELS = ("a", "b", "c")
BANDS = Bands(
    channels=CHANNELS,
    step=2,
    max_bands=np.array([1, 2, 2]),
    whole=np.array([True, False, False]),
    max_cutoffs=np.array([2, 4, 4]),
)


def hand_week(fold: str = "D1") -> WeekPairs:
    """The week of the module docstring."""
    ranks = np.array(
        [[1, 0, 3], [0, 1, 0], [0, 3, 1], [0, 0, 2], [0, 2, 0], [0, 4, 4]], dtype=np.int16
    )
    return WeekPairs(
        fold=fold,
        channels=CHANNELS,
        query_ids=np.array([10, 11], dtype=np.int32),
        offsets=np.array([0, 4, 6]),
        articles=np.array([1, 2, 3, 4, 5, 6], dtype=np.int32),
        ranks=ranks,
        is_label=np.array([False, True, False, True, False, True]),
        n_labels=np.array([2, 1]),
        label_pair=np.array([1, 3, 5]),
        label_query=np.array([0, 0, 1]),
        new_article=np.array([False, False, True]),
        no_history=np.array([False, True]),
    )


def test_bands_and_their_keys() -> None:
    bands = rank_bands(hand_week().ranks, BANDS)
    assert bands.tolist() == [[1, 0, 2], [0, 1, 0], [0, 2, 1], [0, 0, 1], [0, 1, 0], [0, 2, 2]]
    assert np.array_equal(unpack_bands(pack_bands(bands, BANDS), BANDS), bands)


def test_the_path_computed_by_hand() -> None:
    data = build_union_data([hand_week()], BANDS)
    path = run_allocation(data, band_index(data), CHANNELS)
    steps = [(point.step, point.channel, point.quotas) for point in path.points]
    assert steps == [
        (0, "", {"a": 2, "b": 0, "c": 0}),
        (1, "b", {"a": 2, "b": 2, "c": 0}),
        (2, "b", {"a": 2, "b": 4, "c": 0}),
        (3, "c", {"a": 2, "b": 4, "c": 2}),
        (4, "c", {"a": 2, "b": 4, "c": 4}),
    ]
    assert [point.candidates for point in path.points] == [0.5, 1.5, 2.5, 3.0, 3.0]
    values = [point.values for point in path.points]
    assert all(value is not None for value in values)
    assert [value.recall for value in values if value] == [0.0, 0.25, 0.75, 1.0, 1.0]
    assert [value.zero_hit for value in values if value] == [1.0, 0.5, 0.0, 0.0, 0.0]
    assert [value.new_article for value in values if value] == [0.0, 0.0, 1.0, 1.0, 1.0]
    assert [value.no_history for value in values if value] == [0.0, 0.0, 1.0, 1.0, 1.0]
    assert values[0] is not None and values[0].candidates_weekly == (0.5,)


def test_budgets_are_read_at_the_last_step_not_above_them() -> None:
    data = build_union_data([hand_week()], BANDS)
    path = run_allocation(data, band_index(data), CHANNELS, budgets=[1, 2, 3])
    assert {budget: point.step for budget, point in path.at_budgets.items()} == {1: 0, 2: 1, 3: 4}
    # Only the points read at a budget carry values in this mode.
    assert all((point.values is None) == (point.step not in (0, 1, 4)) for point in path.points)
    without_c = run_allocation(data, band_index(data), ("a", "b"), budgets=[3])
    point = without_c.at_budgets[3]
    assert point.quotas == {"a": 2, "b": 4} and point.values is not None
    assert point.values.recall == 0.75


def test_weeks_are_pooled_by_query() -> None:
    # The same week twice: every pooled value is the week's value.
    data = build_union_data([hand_week("D1"), hand_week("D2")], BANDS)
    values = quota_values(data, band_index(data), {"a": 2, "b": 2, "c": 0})
    assert values.recall == pytest.approx(0.25) and values.recall_weekly == (0.25, 0.25)
    assert values.candidates == 1.5 and values.zero_hit == 0.5


def test_channels_that_are_not_in_the_union_are_refused() -> None:
    data = build_union_data([hand_week()], BANDS)
    with pytest.raises(ValueError, match="unknown channels"):
        run_allocation(data, band_index(data), ("a", "z"))


def test_each_step_has_its_gain_and_the_path_can_stop() -> None:
    # The second run of part A: a step's gain is its label weight over its pairs (by hand:
    # 0.5 / 2, 1 / 2, 0.5 / 1; the free step has none), and with stop_above the path ends at
    # its first point above it.
    data = build_union_data([hand_week()], BANDS)
    index = band_index(data)
    path = run_allocation(data, index, CHANNELS)
    assert [point.gain for point in path.points] == [None, 0.25, 0.5, 0.5, None]
    short = run_allocation(data, index, CHANNELS, stop_above=1.0)
    assert [point.candidates for point in short.points] == [0.5, 1.5]
    middle = run_allocation(data, index, CHANNELS, [2], stop_above=2.5)
    assert [point.step for point in middle.points] == [0, 1, 2, 3]
    assert middle.at_budgets[2].step == 1


def test_the_band_index_skips_band_0_and_keeps_the_rows() -> None:
    # Band 0 is never read: empty. Every other band lists the same rows as a direct search, as
    # int32, so every allocation and every value is unchanged.
    data = build_union_data([hand_week()], BANDS)
    index = band_index(data)
    for column, max_band in enumerate(BANDS.max_bands):
        assert index.signatures[column][0].size == 0 and index.labels[column][0].size == 0
        for band in range(1, int(max_band) + 1):
            rows = index.signatures[column][band]
            assert rows.dtype == np.int32
            assert rows.tolist() == np.flatnonzero(data.sig_bands[:, column] == band).tolist()
            labels = index.labels[column][band].tolist()
            assert labels == np.flatnonzero(data.label_bands[:, column] == band).tolist()
