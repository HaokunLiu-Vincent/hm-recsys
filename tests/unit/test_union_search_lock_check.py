"""Part B's check of the lock and the channels outside it (hmrec.union_search.lock_check).

A hand chunk of 3 queries (ids 1, 2, 3): query 1 has labels {10, 11}, query 2 {12}, query 3
{13}; article 12 is new; query 3's customer has no history. The lock holds R2 (quota 2) and R6
(quota 3) with two depths, {R2 1, R6 2} and {R2 2, R6 3}; R4 is outside it.

    R2  query 1: 10@1, 20@2;  query 3: 13@1
    R6  query 1: 21@1, 10@2, 11@3;  query 2: 22@1, 23@2, 25@3;  query 3: 24@1
    R4  query 1: 11@1, 30@2;  query 2: 12@1, 23@2;  query 3: 31@1

By hand:
    shallow  query 1 {10, 21}: 1/2;  query 2 {22, 23}: 0;  query 3 {13, 24}: 1
             -> 6 pairs, hits 1.5, zero-hit 1, new hits 0, no-history hits 1
    deep     query 1 {10, 20, 21, 11}: 1;  query 2 {22, 23, 25}: 0;  query 3 {13, 24}: 1
             -> 9 pairs, hits 2, zero-hit 1, new hits 0, no-history hits 1
    RRF@300  every pair of a union is in its top 300, so its hits are the union's: 1.5 and 2
    R6 2->3  (R2 at 2) 7 pairs, hits 1.5 -> 9 pairs, hits 2: added 2/3 per query, gain 1/6,
             per 100 = 100 * (1/6) / (2/3) = 25; R6's rows 5 -> 7, so 2/3 per query
    R4 @1    adds (2, 12) and (3, 31): 2/3 per query, gain 1/3 (label 12), per 100 = 50,
             new-article gain 1/1, no-history gain 0; R4's rows 3, so 1 per query
    R4 @2    also (1, 30): 1 per query, gain 1/3, per 100 = 100/3; R4's rows 5/3 per query
"""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from hmrec.frozen_candidates.lock import LockDepth, RecallLock
from hmrec.paths import get_paths
from hmrec.recall_search.measure import WeekLabels, pair_keys
from hmrec.union_search.ceiling_context import CeilingRun
from hmrec.union_search.lock_check import (
    DIFFERS,
    OK,
    LockCheckSettings,
    add_lock_chunk,
    add_outside_chunk,
    chunk_totals,
    compared,
    load_lock_check_settings,
    new_week_sums,
    outside_rows,
    quota_rows,
    values_of,
)
from hmrec.union_search.pairs import ChannelRows, WeekPairs, pairs_from_rows

R2, R4, R6 = "r2_repurchase", "r4_itemcf", "r6_twotower"
SETTINGS = LockCheckSettings(relative_tolerance=1e-9, outside_k=(1, 2), r6_steps=(2, 3))
LOCK = RecallLock(
    budget=9, quotas={R2: 2, R6: 3}, configs={}, chains={}, stage2_state="states/s",
    entries={}, depths=(LockDepth(6, {R2: 1, R6: 2}), LockDepth(9, {R2: 2, R6: 3})),
)  # fmt: skip


def hand_labels() -> WeekLabels:
    """The hand chunk's labels (see the module docstring)."""
    label_query = np.array([1, 1, 2, 3], dtype=np.int32)
    articles = np.array([10, 11, 12, 13], dtype=np.int32)
    return WeekLabels(
        query_ids=np.array([1, 2, 3], dtype=np.int32), label_query=label_query,
        label_keys=pair_keys(label_query, articles),
        label_rows=np.array([0, 0, 1, 2], dtype=np.int64),
        new_article=np.array([False, False, True, False]),
        no_history=np.array([False, False, True]),
    )  # fmt: skip


def rows_of(triples: list[tuple[int, int, int]]) -> ChannelRows:
    """A channel's rows from (query, article, rank), sorted by query then rank."""
    query, article, rank = zip(*sorted(triples, key=lambda item: (item[0], item[2])), strict=True)
    return ChannelRows(
        np.array(query, dtype=np.int32), np.array(article, dtype=np.int32),
        np.array(rank, dtype=np.int16),
    )  # fmt: skip


def hand_rows() -> dict[str, ChannelRows]:
    """The three channels' rows (see the module docstring)."""
    return {
        R2: rows_of([(1, 10, 1), (1, 20, 2), (3, 13, 1)]),
        R4: rows_of([(1, 11, 1), (1, 30, 2), (2, 12, 1), (2, 23, 2), (3, 31, 1)]),
        R6: rows_of([(1, 21, 1), (1, 10, 2), (1, 11, 3), (2, 22, 1), (2, 23, 2), (2, 25, 3),
                     (3, 24, 1)]),
    }  # fmt: skip


def hand_pairs() -> tuple[WeekPairs, WeekPairs]:
    """(the lock's channels' pairs, every channel's pairs) of the hand chunk."""
    rows, labels = hand_rows(), hand_labels()
    lock_pairs = pairs_from_rows("D1", {R2: rows[R2], R6: rows[R6]}, labels, 3)
    return lock_pairs, pairs_from_rows("D1", rows, labels, 3)


def test_the_depths_the_rrf_and_r6s_step_by_hand() -> None:
    lock_pairs, every = hand_pairs()
    sums = new_week_sums(2, 1, SETTINGS)
    sums.totals += chunk_totals(lock_pairs)
    add_lock_chunk(sums, lock_pairs, LOCK, SETTINGS, (60, 300))
    add_outside_chunk(sums, every, LOCK, [R4], SETTINGS)
    assert sums.totals.tolist() == [3.0, 1.0, 1.0]
    assert sums.depths[0].tolist() == pytest.approx([6, 1.5, 1, 0, 1])
    assert sums.depths[1].tolist() == pytest.approx([9, 2, 1, 0, 1])
    assert sums.rrf.tolist() == pytest.approx([1.5, 2.0])
    assert sums.base.tolist() == pytest.approx(sums.depths[1].tolist())
    assert sums.r6[0, :5].tolist() == pytest.approx([7, 1.5, 1, 0, 1])
    assert sums.r6[1, :5].tolist() == pytest.approx([9, 2, 1, 0, 1])
    assert sums.r6[:, 5].tolist() == [5.0, 7.0]
    deep = values_of(sums.depths[1], sums.totals, float(sums.rrf[1]))
    assert deep == pytest.approx({
        "candidates": 3.0, "recall": 2 / 3, "zero_hit": 1 / 3, "rrf_recall": 2 / 3,
        "new_article": 0.0, "no_history": 1.0,
    })  # fmt: skip
    table_rows = outside_rows(fake_run(), LOCK, {"D1": sums}, SETTINGS)
    by_key = {(row["kind"], row["k"], row["scope"]): row for row in table_rows}
    assert {row["scope"] for row in table_rows} == {"pooled", "D1"}
    step = by_key[("r6_step", "3", "pooled")]
    assert step["k_from"] == "2" and float(step["rows_per_query"]) == pytest.approx(2 / 3)
    assert float(step["added_per_query"]) == pytest.approx(2 / 3)
    assert float(step["recall_gain"]) == pytest.approx(1 / 6)
    assert float(step["gain_per_100"]) == pytest.approx(25.0)
    one = by_key[("outside", "1", "D1")]
    assert one["channel"] == R4 and float(one["rows_per_query"]) == pytest.approx(1.0)
    assert float(one["added_per_query"]) == pytest.approx(2 / 3)
    assert float(one["recall_gain"]) == pytest.approx(1 / 3)
    assert float(one["gain_per_100"]) == pytest.approx(50.0)
    assert float(one["new_article_gain"]) == pytest.approx(1.0)
    assert float(one["no_history_gain"]) == pytest.approx(0.0)
    two = by_key[("outside", "2", "pooled")]
    assert float(two["added_per_query"]) == pytest.approx(1.0)
    assert float(two["gain_per_100"]) == pytest.approx(100 / 3)
    assert float(two["rows_per_query"]) == pytest.approx(5 / 3)


def fake_run() -> CeilingRun:
    """The part of a CeilingRun outside_rows reads: the channels' order."""
    ceiling = SimpleNamespace(channel_names=(R2, R4, R6))
    return cast(CeilingRun, SimpleNamespace(ceiling=ceiling))


def test_a_value_or_a_quota_that_differs_is_flagged() -> None:
    assert compared(800, "recall", "pooled", (0.5, 0.5 + 1e-12), 1e-9)["status"] == OK
    row = compared(800, "recall", "D1", (0.5, 0.51), 1e-9)
    assert row["status"] == DIFFERS and float(row["relative_difference"]) == pytest.approx(0.02)
    table = {6: {"q_r2_repurchase": "1", "q_r4_itemcf": "0", "q_r6_twotower": "2"},
             9: {"q_r2_repurchase": "2", "q_r4_itemcf": "0", "q_r6_twotower": "4"}}  # fmt: skip
    rows = quota_rows(LOCK, (R2, R4, R6), table)
    assert [row["status"] for row in rows] == [OK, OK, OK, OK, OK, DIFFERS]


def test_the_committed_settings_and_a_bad_grid(tmp_path: Path) -> None:
    settings = load_lock_check_settings(get_paths().lock_check_config_file)
    assert settings.outside_k == (50, 100, 200, 500)
    assert settings.r6_steps[-1] == 1350 and settings.relative_tolerance == 1e-9
    bad = tmp_path / "lock_check.yaml"
    bad.write_text("relative_tolerance: 1.0e-9\noutside_k: [100, 50]\nr6_steps: [1300, 1350]\n")
    with pytest.raises(ValueError):
        load_lock_check_settings(bad)
