"""hmrec.preranking.measure: the baselines' sums, by hand (v2-s3-m0; AGENTS.md §7 metrics).

One query (query 7) with three labels: article 10 (a new article), 14, and 99, which the union
does not hold, so |L(q)| = 3 and each hit weighs 1/3. The union is the hand union of
test_preranking_pairs (articles 10-15 at depths 1000, 800, 800, 1000, 1500, 1500).

    depth 800   rows 11, 12; no label
    depth 1000  rows 10-13, RRF with R1 <= 1 and R6 <= 3: 10 (1/61, best 1), 11 (1/61, best
                1), 12 (1/62), 13 (1/63); the tie 10 / 11 goes to the smaller article
    depth 1500  RRF: 10 and 11 tie at 1/61 + 1/62, then 15 (1/61), 12, 13, 14
                R6 order (tt_dot): 15 0.9, 11 0.5, 12 0.4, 13 0.3, 14 0.2, 10 0.1
"""

import numpy as np
import polars as pl
import pytest
from test_preranking_pairs import DEPTHS, hand_union

from hmrec.preranking.measure import (
    add_chunk,
    miss_rows,
    query_table,
    ranked,
    start_sums,
    sum_rows,
    with_flags,
)
from hmrec.recall_search.measure import WeekLabels

KEY = 1 << 32
LABELS = WeekLabels(
    query_ids=np.array([7], np.int32), label_query=np.array([7, 7, 7], np.int32),
    label_keys=np.array([7 * KEY + 10, 7 * KEY + 14, 7 * KEY + 99], np.int64),
    label_rows=np.array([0, 0, 0], np.int64), new_article=np.array([True, False, False]),
    no_history=np.array([True]),
)  # fmt: skip
DOTS = [0.1, 0.5, 0.4, 0.3, 0.2, 0.9]


def flagged() -> pl.DataFrame:
    """The hand union with tt_dot and the label flags."""
    rows = hand_union().with_columns(pl.Series("tt_dot", DOTS, dtype=pl.Float32))
    return with_flags(rows, LABELS, query_table(LABELS))


def test_the_orders_by_hand() -> None:
    rows = flagged()
    assert ranked(rows, "rrf", DEPTHS[1], 60)["article_idx"].to_list() == [10, 11, 12, 13]
    assert ranked(rows, "rrf", DEPTHS[2], 60)["article_idx"].to_list() == [10, 11, 15, 12, 13, 14]
    assert ranked(rows, "r6", DEPTHS[2], 60)["article_idx"].to_list() == [15, 11, 12, 13, 14, 10]


def test_the_sums_by_hand() -> None:
    sums = start_sums(LABELS)
    add_chunk(sums, flagged(), DEPTHS, (1, 2, 5, 6), 60)
    third = 1 / 3
    assert sums.union[800].tolist() == [0.0, 0.0, 0.0]
    assert sums.union[1000].tolist() == pytest.approx([third, 1, third])
    assert sums.union[1500].tolist() == pytest.approx([2 * third, 1, 2 * third])
    assert sums.top[("rrf", 1000, 1)].tolist() == pytest.approx([third, 1, third])
    assert sums.top[("rrf", 1500, 2)].tolist() == pytest.approx([third, 1, third])
    assert sums.top[("r6", 1500, 2)].tolist() == [0.0, 0.0, 0.0]
    assert sums.top[("r6", 1500, 5)].tolist() == pytest.approx([third, 0, third])
    assert sums.top[("r6", 1500, 6)].tolist() == pytest.approx([2 * third, 1, 2 * third])
    row = next(
        r for r in sum_rows("D1", sums) if (r["order"], r["depth"], r["k"]) == ("rrf", "1500", "6")
    )
    assert (row["queries"], row["labels"], row["new_labels"], row["nohist_queries"]) == (
        "1",
        "3",
        "1",
        "1",
    )


def test_the_misses_are_the_labels_the_union_does_not_return() -> None:
    sums = start_sums(LABELS)
    add_chunk(sums, flagged(), DEPTHS, (1,), 60)
    classes = pl.DataFrame({
        "query_id": [7, 7, 7], "article_idx": [10, 14, 99],
        "article_slice": ["new_article", "established_article", "zero_prior_sale"],
        "pool_class": ["active_pool", "active_pool", "not_sold_in_window"],
        "history_relation": ["neither", "neither", "neither"],
        "user_slice": ["no_history"] * 3,
    }, schema_overrides={"query_id": pl.Int32, "article_idx": pl.Int32})  # fmt: skip
    rows = {(r["dimension"], r["category"]): r for r in miss_rows("D1", classes, sums)}
    assert rows[("article_slice", "zero_prior_sale")]["n_missed"] == "1"
    assert rows[("pool_class", "active_pool")]["n_missed"] == "0"
    assert (
        rows[("history_relation", "neither")]["n_labels"],
        rows[("history_relation", "neither")]["n_missed"],
    ) == ("3", "1")
