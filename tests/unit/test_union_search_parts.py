"""One part per chunk of queries (hmrec.union_search.parts; v2-s2-m3, the second run).

A week of 5 queries (ids 10, 11, 12, 14, 20) in chunks of 2: chunk 0 = {10, 11}, chunk 1 =
{12, 14}, chunk 2 = {20}. Batches of whole queries arrive in ascending query_id, cut anywhere:
each part must hold exactly its chunk's rows, a chunk without rows an empty part, and a batch
out of order or with a query outside the week is refused.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hmrec.recall.base import OutputSpec
from hmrec.recall_search.measure import WeekLabels, pair_keys
from hmrec.union_search.pairs import chunk_labels
from hmrec.union_search.parts import (
    AlignedPartWriter,
    chunk_count,
    chunk_rows,
    part_files,
    prefix_differences,
    read_part_rows,
)

SPEC = OutputSpec(channel="toy")
WEEK = np.array([10, 11, 12, 14, 20], dtype=np.int32)


def candidates(rows: list[tuple[int, int, int]]) -> pl.DataFrame:
    """(query_id, article_idx, rank) rows with scores that fall with the rank."""
    return pl.DataFrame(
        {
            "query_id": [q for q, _, _ in rows], "article_idx": [a for _, a, _ in rows],
            "channel": ["toy"] * len(rows), "rank": [r for _, _, r in rows],
            "score": [10.0 - r for _, _, r in rows],
        },
        schema=SPEC.schema,
    )  # fmt: skip


def test_the_chunks() -> None:
    assert chunk_count(5, 2) == 3 and chunk_count(0, 2) == 1 and chunk_count(4, 2) == 2
    assert [chunk_rows(5, 2, c) for c in range(3)] == [(0, 2), (2, 4), (4, 5)]
    with pytest.raises(ValueError):
        chunk_count(5, 0)


def test_batches_cut_anywhere_become_one_part_per_chunk(tmp_path: Path) -> None:
    writer = AlignedPartWriter(WEEK, 2, tmp_path / "toy", SPEC, 3)
    # Query 11 has no row; the first batch ends inside chunk 1, the second holds 14 and 20.
    writer.add(candidates([(10, 5, 1), (10, 3, 2), (12, 1, 1)]))
    writer.add(candidates([(14, 2, 1), (14, 4, 2), (14, 6, 3), (20, 7, 1)]))
    stats = writer.close()
    parts = part_files(tmp_path / "toy")
    assert [part.name for part in parts] == [f"part-0000{c}.parquet" for c in range(3)]
    assert [pl.read_parquet(part)["query_id"].to_list() for part in parts] == [
        [10, 10], [12, 14, 14, 14], [20],
    ]  # fmt: skip
    assert stats.rows == [2, 4, 1] and stats.queries_with_rows == [1, 2, 1]
    assert stats.max_rows == 3 and stats.total_rows == 7
    rows = read_part_rows(tmp_path / "toy", 1, 2, WEEK[2:4])
    assert rows.query_ids.tolist() == [12, 14, 14] and rows.ranks.tolist() == [1, 1, 2]


def test_empty_chunks_get_empty_parts(tmp_path: Path) -> None:
    writer = AlignedPartWriter(WEEK, 2, tmp_path / "toy", SPEC, 3)
    writer.add(candidates([(20, 1, 1)]))
    stats = writer.close()
    assert stats.rows == [0, 0, 1]
    assert pl.read_parquet(part_files(tmp_path / "toy")[0]).schema == SPEC.schema


def test_refusals(tmp_path: Path) -> None:
    writer = AlignedPartWriter(WEEK, 2, tmp_path / "a", SPEC, 3)
    writer.add(candidates([(12, 1, 1)]))
    with pytest.raises(ValueError, match="ascending"):
        writer.add(candidates([(11, 1, 1)]))
    other = AlignedPartWriter(WEEK, 2, tmp_path / "b", SPEC, 3)
    with pytest.raises(ValueError, match="outside the week"):
        other.add(candidates([(13, 1, 1)]))
    deep = AlignedPartWriter(WEEK, 2, tmp_path / "c", SPEC, 1)
    deep.add(candidates([(10, 1, 1), (10, 2, 2)]))
    with pytest.raises(ValueError):
        deep.close()  # 2 rows for a quota of 1: the part fails its validation
    with pytest.raises(FileExistsError):
        AlignedPartWriter(WEEK, 2, tmp_path / "a", SPEC, 3)


def test_the_prefix_check(tmp_path: Path) -> None:
    # The old file holds queries 10 and 12 at depth 2; the new part differs in query 12's rank 2.
    old = tmp_path / "old.parquet"
    candidates([(10, 5, 1), (10, 3, 2), (12, 1, 1), (12, 9, 2), (14, 2, 1)]).write_parquet(old)
    new = tmp_path / "new.parquet"
    candidates([(10, 5, 1), (10, 3, 2), (10, 4, 3), (12, 1, 1), (12, 8, 2)]).write_parquet(new)
    # Chunk {10, 12}: query 12 differs by one row in each file; query 14 is outside the range.
    # Of the old file's 4 rows within depth 2, (12, 9) is not in the new file's first 2: kept 3,
    # query 10 keeps 2 of 2, query 12 1 of 2 (share sum 1.5 over 2 queries).
    check = prefix_differences(new, old, 2, (10, 12))
    assert (check.queries_differing, check.rows_differing) == (1, 2)
    assert (check.old_rows, check.old_rows_kept) == (4, 3)
    assert (check.query_share_sum, check.queries_with_old) == (1.5, 2)
    top = prefix_differences(new, old, 1, (10, 12))
    assert (top.queries_differing, top.rows_differing, top.old_rows_kept) == (0, 0, 2)
    assert (check + top).old_rows == 6


def test_chunk_labels() -> None:
    queries = WEEK
    label_query = np.array([10, 10, 12, 20], dtype=np.int32)
    articles = np.array([1, 2, 3, 4], dtype=np.int32)
    labels = WeekLabels(
        query_ids=queries, label_query=label_query, label_keys=pair_keys(label_query, articles),
        label_rows=np.array([0, 0, 2, 4], dtype=np.int64),
        new_article=np.array([True, False, False, True]),
        no_history=np.array([False, True, False, False, True]),
    )  # fmt: skip
    middle = chunk_labels(labels, 2, 4)
    assert middle.query_ids.tolist() == [12, 14] and middle.label_rows.tolist() == [0]
    assert middle.label_query.tolist() == [12] and middle.no_history.tolist() == [False, False]
    assert middle.labels_per_query.tolist() == [1, 0]
    last = chunk_labels(labels, 4, 5)
    assert last.new_article.tolist() == [True] and last.label_rows.tolist() == [0]
