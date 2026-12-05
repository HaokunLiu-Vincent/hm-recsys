"""Each channel alone and Table 1 (hmrec.union_search.ceiling_measure, .channel_table; v2-s2-m3).

A hand week: 3 queries (ids 1, 2, 3); query 1 has labels {10, 11}, query 2 {12}, query 3 {13}
(query 3 without history, article 12 new). The channel returns 10 at rank 2 and 11 at rank 4
for query 1 (4 rows), 12 at rank 1 for query 2 (1 row), and nothing for query 3. By hand:

    recall@1 = (0 + 1 + 0) / 3 = 1/3;  recall@2 = (1/2 + 1 + 0) / 3 = 1/2;
    recall@4 = (1 + 1 + 0) / 3 = 2/3;  rows@2 = (2 + 1 + 0) / 3 = 1;  fill@2 = 1/3;
    hit share@1 = 1/3, @2 = 2/3;  new-article recall@1 = 1;  no-history recall = 0;
    AP@2: query 1 (1/2) / min(2, 2) = 1/4; query 2 1/1 = 1; query 3 0 -> sum 1.25,
    equal to hmrec.eval.metrics.average_precision_at_k.

Exhaustion (channel_table): a week whose longest list is 4 is exhausted from the K after 4.
"""

import math

import numpy as np
import polars as pl
import pytest

from hmrec.eval.metrics import average_precision_at_k
from hmrec.recall_search.measure import WeekLabels, pair_keys
from hmrec.union_search import channel_table
from hmrec.union_search.ceiling_measure import (
    add_chunk,
    ap_sum,
    new_channel_week,
    once_row,
    sums_rows,
)
from hmrec.union_search.material import SignatureCounter, merge_counts
from hmrec.union_search.pairs import ChannelRows

K_GRID = (1, 2, 4, 6)


def hand_labels() -> WeekLabels:
    """The hand week's labels (see the module docstring)."""
    label_query = np.array([1, 1, 2, 3], dtype=np.int32)
    articles = np.array([10, 11, 12, 13], dtype=np.int32)
    return WeekLabels(
        query_ids=np.array([1, 2, 3], dtype=np.int32), label_query=label_query,
        label_keys=pair_keys(label_query, articles),
        label_rows=np.array([0, 0, 1, 2], dtype=np.int64),
        new_article=np.array([False, False, True, False]),
        no_history=np.array([False, False, True]),
    )  # fmt: skip


def hand_rows() -> ChannelRows:
    """The channel's rows (query, article, rank)."""
    return ChannelRows(
        np.array([1, 1, 1, 1, 2], dtype=np.int32),
        np.array([20, 10, 21, 11, 12], dtype=np.int32),
        np.array([1, 2, 3, 4, 1], dtype=np.int16),
    )


def measured() -> tuple:  # noqa: ANN401 - (ChannelWeek, WeekLabels)
    """The hand week added in two chunks (query rows 0..1, then 2)."""
    labels = hand_labels()
    week = new_channel_week(labels)
    rows = hand_rows()
    add_chunk(week, rows, labels, (0, 2))
    empty = ChannelRows(*(np.zeros(0, dtype=dtype) for dtype in (np.int32, np.int32, np.int16)))
    add_chunk(week, empty, labels, (2, 3))
    return week, labels


def test_the_sums_by_hand() -> None:
    week, labels = measured()
    assert week.n_rows.tolist() == [4, 1, 0] and week.label_rank.tolist() == [2, 4, 1, 0]
    rows = {int(row["k"]): row for row in sums_rows("D1", "toy", week, labels, K_GRID)}
    assert float(rows[1]["recall_sum"]) == pytest.approx(1.0)
    assert float(rows[2]["recall_sum"]) == pytest.approx(1.5)
    assert float(rows[4]["recall_sum"]) == pytest.approx(2.0)
    assert rows[2]["rows_sum"] == "3" and rows[2]["filled"] == "1"
    assert rows[1]["hit_queries"] == "1" and rows[2]["hit_queries"] == "2"
    assert rows[1]["new_hits"] == "1" and rows[1]["new_labels"] == "1"
    assert rows[6]["no_history_recall_sum"] == "0.0" and rows[6]["no_history_queries"] == "1"
    once = once_row("D1", "toy", week, labels, 2)
    assert once["covered"] == "2" and float(once["ap_sum"]) == pytest.approx(1.25)


def test_ap_equals_the_metric() -> None:
    week, labels = measured()
    rows = hand_rows()
    predictions = pl.DataFrame({
        "query_id": rows.query_ids, "article_idx": rows.articles,
        "rank": rows.ranks.astype(np.int32),
    })  # fmt: skip
    answers = pl.DataFrame({
        "query_id": labels.label_query, "article_idx": [10, 11, 12, 13],
        "fold": ["D1"] * 4,
    })  # fmt: skip
    for k in (1, 2, 4, 12):
        expected = average_precision_at_k(predictions, answers, k)["value"].sum()
        assert ap_sum(week, labels, k) == pytest.approx(expected, rel=1e-12)


def week_table(fold: str, max_rows: int, recall: float) -> list[dict[str, str]]:
    """A week's sums table of one channel: 10 queries, the same recall at every K."""
    return [
        {"channel": "toy", "k": str(k), "queries": "10", "recall_sum": repr(recall * 10),
         "rows_sum": str(min(k, max_rows) * 10), "filled": "10" if k <= max_rows else "0",
         "hit_queries": "5", "new_hits": "1", "new_labels": "2",
         "no_history_recall_sum": "0.5", "no_history_queries": "2", "max_rows": str(max_rows)}
        for k in K_GRID
    ]  # fmt: skip


def test_exhaustion_and_pooling() -> None:
    # D1's longest list is 2: exhausted at 4 and 6; D2's is 6: never exhausted.
    weekly = channel_table.read_week_sums({"D1": week_table("D1", 2, 0.2),
                                           "D2": week_table("D2", 6, 0.4)})  # fmt: skip
    rows = channel_table.recall_rows("toy", K_GRID, weekly["toy"])
    cell = {(int(row["k"]), row["scope"]): row for row in rows}
    assert cell[(2, "D1")]["recall"] == "0.2" and cell[(4, "D1")]["recall"] == ""
    # Pooled over every query, D1 at its last value: (0.2 x 10 + 0.4 x 10) / 20.
    assert float(cell[(4, "pooled")]["recall"]) == pytest.approx(0.3)
    assert cell[(4, "pooled")]["exhausted_weeks"] == "D1"
    assert cell[(2, "pooled")]["exhausted_weeks"] == ""
    assert float(cell[(2, "pooled")]["new_article_recall"]) == pytest.approx(0.5)
    # Both weeks exhausted: the pooled cell is empty.
    both = channel_table.read_week_sums({"D1": week_table("D1", 2, 0.2),
                                         "D2": week_table("D2", 2, 0.4)})  # fmt: skip
    rows = channel_table.recall_rows("toy", K_GRID, both["toy"])
    assert {row["recall"] for row in rows if row["k"] == "6"} == {""}


def test_checks_and_the_whole_gain() -> None:
    weekly = channel_table.read_week_sums({"D1": week_table("D1", 6, 0.2)})
    rows = channel_table.recall_rows("toy", K_GRID, weekly["toy"])
    checks = channel_table.check_rows(rows, {"toy": (2, 0.2)})
    assert checks[0]["equal"] == "yes" and checks[0]["measured_rounded"] == "0.2000"
    gain = channel_table.whole_gain_rows(rows, {"toy": 2}, K_GRID, 0.001)
    assert gain[0]["gain"] == "0.0" and gain[0]["flagged"] == "no"
    assert gain[0]["exhausted_at_k"] == "6"
    assert channel_table.ratio(1.0, 0.0) != channel_table.ratio(1.0, 0.0)  # NaN
    assert math.isnan(channel_table.cell_values({name: 0.0 for name in channel_table.SUM_FIELDS})[
        "recall"])  # fmt: skip


def test_the_signature_counter_equals_one_count() -> None:
    rng = np.random.default_rng(0)
    chunks = [rng.integers(0, 50, 200) for _ in range(7)]
    counter = SignatureCounter(merge_keys=60)
    for keys in chunks:
        unique, counts = np.unique(keys, return_counts=True)
        counter.add(unique.astype(np.int64), counts.astype(np.int64))
    keys, counts = counter.result()
    expected_keys, expected_counts = np.unique(np.concatenate(chunks), return_counts=True)
    assert np.array_equal(keys, expected_keys) and np.array_equal(counts, expected_counts)
    merged = merge_counts([np.array([3, 1]), np.array([1])], [np.array([2, 5]), np.array([4])])
    assert merged[0].tolist() == [1, 3] and merged[1].tolist() == [9, 2]


def test_the_refit_table_and_the_gates() -> None:
    # R5 old against new: D1 0.20 -> 0.21 and D2 0.30 -> 0.30 at depth 100 (10 queries each):
    # pooled 0.25 -> 0.255, +2.0% (not below 2%: stops); depth 400 +1% (goes on).
    weeks = {
        "D1": [{"fold": "D1", "channel": "r5_wals", "depth": "100", "queries": "10",
                "old_recall_sum": "2.0", "new_recall_sum": "2.1"},
               {"fold": "D1", "channel": "r5_wals", "depth": "400", "queries": "10",
                "old_recall_sum": "4.0", "new_recall_sum": "4.04"}],
        "D2": [{"fold": "D2", "channel": "r5_wals", "depth": "100", "queries": "10",
                "old_recall_sum": "3.0", "new_recall_sum": "3.0"},
               {"fold": "D2", "channel": "r5_wals", "depth": "400", "queries": "10",
                "old_recall_sum": "4.0", "new_recall_sum": "4.04"}],
    }  # fmt: skip
    refits = channel_table.refit_rows(weeks, 0.02)
    pooled = {row["depth"]: row for row in refits if row["scope"] == "pooled"}
    assert float(pooled["100"]["relative"]) == pytest.approx(0.02)
    assert pooled["100"]["passes"] == "no" and pooled["400"]["passes"] == "yes"
    assert {row["scope"] for row in refits} == {"pooled", "D1", "D2"}
    checks = [
        {"channel": "r1_popularity", "k": "300", "expected": "0.1652",
         "measured_rounded": "0.1653", "equal": "no"},
        {"channel": "r6_twotower", "k": "1000", "expected": "0.4797",
         "measured_rounded": "0.4796", "equal": "no"},
    ]  # fmt: skip
    failures = channel_table.gate_failures(checks, ("r5_wals", "r6_twotower"), refits)
    assert len(failures) == 2 and failures[0].startswith("check value of r1_popularity")
    assert "r5_wals fitted again" in failures[1]
    assert channel_table.gate_failures(checks[1:], ("r6_twotower",), refits[1:2]) == []
