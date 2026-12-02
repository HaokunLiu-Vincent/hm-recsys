"""Hand-computed measurements of one week (hmrec.recall_diagnosis.measure).

Three queries, labels and channel lists (rank in brackets):

    query 10  labels {1, 2}    r1: 1[1] 7[2] 8[3]   r2: 2[1]   r4: 7[1] 2[2]   r6: 8[1]
    query 11  labels {3, 10}   r1: 7[1] 3[2]        r3: 3[1]                    r6: 9[1]
    query 12  labels {4, 5}    r1: 9[1]             r4: 4[1] 9[2]   r5: 5[1]    r6: 6[1]

Label 10 of query 11 is returned by no channel.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hmrec.locks import ALL_CHANNELS
from hmrec.recall_diagnosis.measure import Scenario, WeekInputs, measure_week

LISTS: dict[str, dict[int, list[int]]] = {
    "r1_popularity": {10: [1, 7, 8], 11: [7, 3], 12: [9]},
    "r2_repurchase": {10: [2]},
    "r3_sibling": {11: [3]},
    "r4_itemcf": {10: [7, 2], 12: [4, 9]},
    "r5_wals": {12: [5]},
    "r6_twotower": {10: [8], 11: [9], 12: [6]},
}
MAXIMA = {
    "r1_popularity": 3,
    "r2_repurchase": 1,
    "r3_sibling": 1,
    "r4_itemcf": 2,
    "r5_wals": 1,
    "r6_twotower": 1,
}
LABELS = [(10, 1), (10, 2), (11, 3), (11, 10), (12, 4), (12, 5)]


def write_lists(folder: Path, lists: dict[str, dict[int, list[int]]]) -> dict[str, Path]:
    """One candidate file per channel, sorted by (query_id, rank)."""
    files = {}
    for channel in ALL_CHANNELS:
        rows = [
            (query, article, rank)
            for query, articles in sorted(lists[channel].items())
            for rank, article in enumerate(articles, start=1)
        ]
        table = pl.DataFrame(
            rows,
            schema={"query_id": pl.Int32, "article_idx": pl.Int32, "rank": pl.Int32},
            orient="row",
        )
        files[channel] = folder / f"{channel}.parquet"
        table.write_parquet(files[channel])
    return files


def week_inputs(tmp_path: Path) -> WeekInputs:
    labels = np.array(LABELS, dtype=np.int32)
    return WeekInputs(
        fold="D1",
        query_ids=np.array([10, 11, 12], dtype=np.int32),
        label_query_ids=labels[:, 0],
        label_articles=labels[:, 1],
        candidate_files=write_lists(tmp_path, LISTS),
        max_cutoffs=MAXIMA,
    )


SCENARIOS = [
    Scenario("r1 at 1", {"r1_popularity": 1}),
    Scenario("all", dict(MAXIMA), rrf=True),
]


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 50])
def test_counts_of_a_single_channel_and_of_the_union(tmp_path: Path, chunk_size: int) -> None:
    measures = measure_week(week_inputs(tmp_path), SCENARIOS, (60, 2), chunk_size)
    assert measures.n_labels.tolist() == [2, 2, 2]
    # R1 at 1 keeps 1, 7, 9: only article 1 of query 10 is a label.
    assert measures.query_hits["r1 at 1"].tolist() == [1, 0, 0]
    assert measures.query_candidates["r1 at 1"].tolist() == [1, 1, 1]
    # The union: query 10 {1, 7, 8, 2}, query 11 {7, 3, 9}, query 12 {9, 4, 5, 6}.
    assert measures.query_hits["all"].tolist() == [2, 1, 2]
    assert measures.query_candidates["all"].tolist() == [4, 3, 4]
    assert measures.label_hit["all"].tolist() == [True, True, True, False, True, True]
    assert measures.label_hit["r1 at 1"].tolist() == [True, False, False, False, False, False]


def test_the_rrf_order_breaks_ties_by_best_rank_then_article(tmp_path: Path) -> None:
    # Query 10, k = 60: article 7 = 1/62 (r1) + 1/61 (r4); article 2 = 1/61 (r2) + 1/62 (r4):
    # equal, both with best rank 1, so article 2 comes first. Then 8 = 1/63 + 1/61, then
    # 1 = 1/61. Top 2 = {2, 7}: one of the two labels. Query 11: 3 = 1/62 + 1/61 first,
    # then 7 and 9 (1/61 each): top 2 = {3, 7}. Query 12: 9 = 1/61 + 1/62 first, then
    # 4, 5, 6 (1/61 each, by article): top 2 = {9, 4}.
    measures = measure_week(week_inputs(tmp_path), SCENARIOS, (60, 2), 2)
    assert measures.rrf_hits["all"].tolist() == [1, 1, 1]
    deeper = measure_week(week_inputs(tmp_path), SCENARIOS, (60, 3), 2)
    assert deeper.rrf_hits["all"].tolist() == [1, 1, 2]


def test_overlap_at_the_maximum_cutoffs(tmp_path: Path) -> None:
    overlap = measure_week(week_inputs(tmp_path), SCENARIOS, (60, 2), 2).overlap
    # Pairs only one channel returns: r1 {10: 1, 11: 7}, r4 {12: 4}, r5 {12: 5},
    # r6 {11: 9, 12: 6}. Of these, labels: 1 (r1), 4 (r4), 5 (r5).
    assert overlap.unique_candidates["r1_popularity"].tolist() == [1, 1, 0]
    assert overlap.unique_candidates["r6_twotower"].tolist() == [0, 1, 1]
    assert overlap.unique_candidates["r2_repurchase"].tolist() == [0, 0, 0]
    assert overlap.unique_hits["r1_popularity"].tolist() == [1, 0, 0]
    assert overlap.unique_hits["r4_itemcf"].tolist() == [0, 0, 1]
    assert overlap.unique_hits["r5_wals"].tolist() == [0, 0, 1]
    assert overlap.unique_hits["r6_twotower"].tolist() == [0, 0, 0]
    # R1's 6 pairs are returned by 1+2+2 (query 10), 1+2 (query 11), 2 (query 12) channels.
    assert (
        overlap.channel_pairs["r1_popularity"],
        overlap.channel_pair_channels["r1_popularity"],
    ) == (6, 10)
    assert (overlap.union_pairs, overlap.union_pair_channels) == (11, 16)


def test_a_candidate_of_another_week_or_a_missing_channel_is_refused(tmp_path: Path) -> None:
    inputs = week_inputs(tmp_path)
    stray = dict(LISTS, r5_wals={12: [5], 99: [1]})
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="not queries of the week"):
        measure_week(
            WeekInputs(**{**inputs.__dict__, "candidate_files": write_lists(other, stray)}),
            SCENARIOS,
            (60, 2),
            2,
        )
    files = dict(inputs.candidate_files)
    files.pop("r6_twotower")
    with pytest.raises(ValueError, match="candidate file of each"):
        measure_week(
            WeekInputs(**{**inputs.__dict__, "candidate_files": files}), SCENARIOS, (60, 2), 2
        )
    unsorted = inputs.query_ids[::-1].copy()
    with pytest.raises(ValueError, match="sorted and unique"):
        measure_week(
            WeekInputs(**{**inputs.__dict__, "query_ids": unsorted}), SCENARIOS, (60, 2), 2
        )
