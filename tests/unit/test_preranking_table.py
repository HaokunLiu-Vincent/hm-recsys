"""hmrec.preranking.table: one chunk from the channels' parts to the table, samples and sums.

v2-s3-m0; the small integration test of AGENTS.md §7.

The week is the tiny fold of feature_example (queries 1, 2, 3 of customers 0, 1, 2; articles
0-3). The six locked channels return (query: article rank score):

    R1   1: 0 1 0.9, 2 2 0.8;  3: 0 1 0.9          R2   1: 0 1 1.0
    R3   nothing                                    R5   2: 1 1 0.3
    R6   1: 1 1 0.6, 3 2 0.1;  2: 2 1 0.5;  3: 3 1 0.2
    R7   3: 1 1 0.4

The vectors are one-dimensional, so every dot is a product: R6 customers 0, 1, 2 -> 1, 1, 2 and
articles 0-3 -> 0.7, 0.6, 0.5, 0.1 (the R6 scores above are these dots); R5 customer 1 -> 1,
article 1 -> 0.3; R12 has customer 0 only (customer 0 -> 1, articles -> 1, 2, 3, 4). R4: query 1
has seed 0 (weight 1), and seed 0 keeps neighbour 1 with similarity 0.5.
"""

import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from feature_example import CONFIG, LINES, QUERIES, make_fold
from scipy import sparse

from hmrec.features.categories import build_category_codes
from hmrec.frozen_candidates.lock import load_recall_lock
from hmrec.preranking.columns import check_frame, load_table_columns
from hmrec.preranking.lookups import article_values, r11_config, week_lookups
from hmrec.preranking.measure import add_chunk, query_table, start_sums, with_flags
from hmrec.preranking.pairs import base_columns, score_column, union_rows
from hmrec.preranking.samples import label_flags, sample_rows
from hmrec.preranking.table import WeekSources, dot_check, table_rows, with_r6_dot
from hmrec.recall_search.measure import WeekLabels
from hmrec.vectors import UserItemVectors

REPO = Path(__file__).resolve().parents[2]
LOCK = load_recall_lock(REPO / "configs" / "v2" / "recall.lock.yaml")
COLUMNS = load_table_columns(REPO / "configs" / "v2" / "preranking_columns.yaml")
PARTS = {
    "r1_popularity": [(1, 0, 1, 0.9), (1, 2, 2, 0.8), (3, 0, 1, 0.9)],
    "r2_repurchase": [(1, 0, 1, 1.0)],
    "r3_sibling": [],
    "r5_wals": [(2, 1, 1, 0.3)],
    "r6_twotower": [(1, 1, 1, 0.6), (1, 3, 2, 0.1), (2, 2, 1, 0.5), (3, 3, 1, 0.2)],
    "r7_coldstart": [(3, 1, 1, 0.4)],
}


def channel_frame(channel: str, rows: list[tuple[int, int, int, float]]) -> pl.DataFrame:
    """A channel's part as hmrec.preranking.pairs.channel_rows gives it."""
    rank, score = score_column(channel).replace("score", "rank"), score_column(channel)
    return pl.DataFrame(
        {"query_id": [r[0] for r in rows], "article_idx": [r[1] for r in rows],
         rank: [float(r[2]) for r in rows], score: [r[3] for r in rows]},
        schema={"query_id": pl.Int32, "article_idx": pl.Int32, rank: pl.Float32,
                score: pl.Float32},
    )  # fmt: skip


def vectors(users: dict[int, float], items: dict[int, float]) -> UserItemVectors:
    """One-dimensional vectors."""
    user_ids, item_ids = sorted(users), sorted(items)
    return UserItemVectors(
        np.array(user_ids, np.int32),
        np.array([[users[u]] for u in user_ids], np.float32),
        np.array(item_ids, np.int32),
        np.array([[items[i]] for i in item_ids], np.float32),
    )


def sources() -> WeekSources:
    """The example week's sources."""
    fold = make_fold(LINES)
    codes = build_category_codes(fold.articles, fold.customers)
    lookups = week_lookups(fold, CONFIG, codes, r11_config(LOCK.not_candidates or {}))
    similarity = sparse.csr_array(([0.5], ([0], [1])), shape=(4, 4))
    seeds = pl.DataFrame({"query_id": [1], "article_idx": [0], "seed_weight": [1.0]},
                         schema={"query_id": pl.Int32, "article_idx": pl.Int32,
                                 "seed_weight": pl.Float64})  # fmt: skip
    return WeekSources(
        queries=QUERIES, lookups=lookups, values=article_values(fold.articles),
        r6=vectors({0: 1.0, 1: 1.0, 2: 2.0}, {0: 0.7, 1: 0.6, 2: 0.5, 3: 0.1}),
        r5=vectors({1: 1.0}, {1: 0.3}), r12=vectors({0: 1.0}, {0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0}),
        r4_seeds=seeds, r4_similarity=similarity, n_articles=4,
    )  # fmt: skip


def week_pairs() -> pl.DataFrame:
    """The chunk's base rows."""
    parts = {channel: channel_frame(channel, rows) for channel, rows in PARTS.items()}
    return base_columns(union_rows(parts), list(LOCK.quotas), LOCK.depths, 60)


def test_the_table_has_the_committed_columns_and_one_row_per_pair() -> None:
    table = table_rows(week_pairs(), sources(), COLUMNS, 2)
    assert table.columns == list(COLUMNS.names)
    keys = list(zip(table["query_id"].to_list(), table["article_idx"].to_list(), strict=True))
    assert keys == [(1, 0), (1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (3, 0), (3, 1), (3, 3)]


def test_the_dots_g3_and_g4_by_hand() -> None:
    table = table_rows(week_pairs(), sources(), COLUMNS, 2).to_dicts()
    row = {(r["query_id"], r["article_idx"]): r for r in table}
    assert row[(1, 1)]["tt_dot"] == pytest.approx(0.6) and row[(3, 3)]["tt_dot"] == pytest.approx(
        0.2
    )
    assert row[(2, 1)]["wals_dot"] == pytest.approx(0.3) and math.isnan(row[(1, 0)]["wals_dot"])
    assert row[(1, 3)]["seq_dot"] == 4.0 and math.isnan(row[(2, 2)]["seq_dot"])
    assert row[(1, 1)]["icf_pair_score"] == 0.5
    assert all(math.isnan(r["icf_pair_score"]) for k, r in row.items() if k != (1, 1))
    assert dot_check(pl.DataFrame(table), "r6_twotower", "tt_dot").max_difference == 0.0


def test_samples_and_sums_of_the_chunk() -> None:
    table = table_rows(week_pairs(), sources(), COLUMNS, 2)
    key = 1 << 32
    labels = WeekLabels(
        query_ids=np.array([1, 2, 3], np.int32), label_query=np.array([1, 2, 3], np.int32),
        label_keys=np.array([key + 1, 2 * key + 9, 3 * key + 2], np.int64),
        label_rows=np.array([0, 1, 2], np.int64), new_article=np.array([False, False, True]),
        no_history=np.array([False, False, True]),
    )  # fmt: skip
    flags = label_flags(table["query_id"].to_numpy(), table["article_idx"].to_numpy(), labels)
    sample = sample_rows(table, flags, 42, 160)
    check_frame(sample, COLUMNS.sample_schema(), "the example's samples")
    # Query 1 has its positive (article 1) and three negatives; the labels of query 2
    # (article 9) and query 3 (article 2) are not in the union, so they give no row.
    assert sample["query_id"].to_list() == [1, 1, 1, 1] and sample["label"].to_list()[0] == 1
    sums = start_sums(labels)
    add_chunk(sums, with_flags(table, labels, query_table(labels)), LOCK.depths, (1, 300), 60)
    assert sums.union[1500].tolist() == pytest.approx([1.0, 0.0, 0.0])


def test_a_d_chunk_measures_every_pair_with_the_r6_dot() -> None:
    # A D week computes the columns of its sampled rows only; its sums need tt_dot on every
    # pair, and it must equal the table's tt_dot.
    pairs = week_pairs()
    measured = with_r6_dot(pairs, sources(), 2)
    table = table_rows(pairs, sources(), COLUMNS, 2)
    assert measured["tt_dot"].to_list() == table["tt_dot"].to_list()
    key = 1 << 32
    labels = WeekLabels(
        query_ids=np.array([1, 2, 3], np.int32), label_query=np.array([1, 2, 3], np.int32),
        label_keys=np.array([key + 0, 2 * key + 1, 3 * key + 0], np.int64),
        label_rows=np.array([0, 1, 2], np.int64), new_article=np.array([False, False, True]),
        no_history=np.array([False, False, True]),
    )  # fmt: skip
    sums = start_sums(labels)
    add_chunk(sums, with_flags(measured, labels, query_table(labels)), LOCK.depths, (1,), 60)
    # R6 order at 1,500, top 1 (the dots are products, see the module docstring): query 1
    # (customer 0) -> article 0 (0.7); query 2 (customer 1) -> article 1 (0.6); query 3
    # (customer 2, vector 2) -> article 0 (1.4). Each is the query's label: every query hits.
    assert sums.top[("r6", 1500, 1)].tolist() == pytest.approx([3.0, 1.0, 1.0])
