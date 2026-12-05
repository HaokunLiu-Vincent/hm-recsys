"""hmrec.preranking.pairs: the union of a chunk, its depth and its base columns (v2-s3-m0).

- The table's pairs of a week are the lock applied to the frozen candidates: every pair some
  channel returns within its quota, once, and nothing else.
- The depth column agrees with the nested quotas: the rows of depth <= d are exactly the pairs
  some channel returns within its quota at depth d, for every depth d.
- n_channels, best_rank and rrf_score are v1's definitions (hand example).
"""

import math

import numpy as np
import polars as pl
import pytest

from hmrec.frozen_candidates.lock import LockDepth, check_nested
from hmrec.preranking.pairs import (
    base_columns,
    rank_column,
    rrf_expression,
    union_rows,
)

CHANNELS = ("r1_popularity", "r6_twotower", "r7_coldstart")
DEPTHS = (
    LockDepth(800, {"r6_twotower": 2}),
    LockDepth(1000, {"r1_popularity": 1, "r6_twotower": 3}),
    LockDepth(1500, {"r1_popularity": 2, "r6_twotower": 4, "r7_coldstart": 2}),
)


def rows_of(channel: str, rows: list[tuple[int, int, int, float]]) -> pl.DataFrame:
    """A channel's rows (query, article, rank, score) as channel_rows gives them."""
    return pl.DataFrame(
        {
            "query_id": [r[0] for r in rows], "article_idx": [r[1] for r in rows],
            f"{rank_column(channel)}": [float(r[2]) for r in rows],
            f"{rank_column(channel).replace('rank', 'score')}": [r[3] for r in rows],
        },
        schema={"query_id": pl.Int32, "article_idx": pl.Int32,
                rank_column(channel): pl.Float32,
                rank_column(channel).replace("rank", "score"): pl.Float32},
    )  # fmt: skip


def hand_union() -> pl.DataFrame:
    """Query 7: R1 returns 10, 11; R6 returns 11, 12, 13, 14; R7 returns 15, 10."""
    parts = {
        "r1_popularity": rows_of("r1_popularity", [(7, 10, 1, 0.9), (7, 11, 2, 0.8)]),
        "r6_twotower": rows_of(
            "r6_twotower", [(7, 11, 1, 0.5), (7, 12, 2, 0.4), (7, 13, 3, 0.3), (7, 14, 4, 0.2)]
        ),
        "r7_coldstart": rows_of("r7_coldstart", [(7, 15, 1, 0.7), (7, 10, 2, 0.6)]),
    }
    return base_columns(union_rows(parts), CHANNELS, DEPTHS, 60)


def test_the_union_holds_each_returned_pair_once() -> None:
    union = hand_union()
    assert union["article_idx"].to_list() == [10, 11, 12, 13, 14, 15]
    assert not union.select("query_id", "article_idx").is_duplicated().any()


def test_depth_is_the_shallowest_depth_whose_quotas_hold_the_pair() -> None:
    # 10: R1 rank 1 (quota 1 at 1000) -> 1000. 11: R6 rank 1 (quota 2 at 800) -> 800.
    # 12: R6 rank 2 -> 800. 13: R6 rank 3 (quota 3 at 1000) -> 1000. 14: R6 rank 4 -> 1500.
    # 15: only R7 (in the union at 1500 only) -> 1500.
    assert hand_union()["depth"].to_list() == [1000, 800, 800, 1000, 1500, 1500]


def test_n_channels_best_rank_and_rrf_by_hand() -> None:
    union = hand_union().to_dicts()
    by_article = {row["article_idx"]: row for row in union}
    assert by_article[10]["n_channels"] == 2.0 and by_article[10]["best_rank"] == 1.0
    assert by_article[10]["rrf_score"] == pytest.approx(1 / 61 + 1 / 62, rel=1e-6)
    assert by_article[11]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61, rel=1e-6)
    assert by_article[15]["n_channels"] == 1.0
    assert math.isnan(by_article[15]["tt_rank"]) and math.isnan(by_article[15]["tt_score"])


def test_a_pair_above_every_quota_fails() -> None:
    parts = {"r6_twotower": rows_of("r6_twotower", [(1, 5, 9, 0.1)])}
    with pytest.raises(ValueError, match="deepest quotas"):
        base_columns(
            union_rows(parts), ("r6_twotower",), (LockDepth(1500, {"r6_twotower": 4}),), 60
        )


def test_rrf_sums_the_channels_in_order_in_float64() -> None:
    frame = pl.DataFrame({rank_column(c): [1.0, None] for c in CHANNELS})
    values = frame.select(rrf_expression(CHANNELS, 60)).to_series().to_list()
    assert values[0] == pytest.approx(np.float32(3 / 61)) and values[1] == 0.0


def test_random_weeks_equal_the_lock_applied_to_the_files() -> None:
    check_nested(DEPTHS)
    generator = np.random.default_rng(3)
    for _ in range(20):
        parts, expected = {}, {}
        for channel in CHANNELS:
            quota = DEPTHS[-1].quotas[channel]
            rows = []
            for query in (1, 2, 3):
                articles = generator.choice(12, size=quota, replace=False)
                rows += [
                    (query, int(a), rank + 1, 1.0 / (rank + 1)) for rank, a in enumerate(articles)
                ]
            parts[channel] = rows_of(channel, rows)
            for query, article, rank, _ in rows:
                expected.setdefault((query, article), {})[channel] = rank
        union = base_columns(union_rows(parts), CHANNELS, DEPTHS, 60)
        keys = list(zip(union["query_id"].to_list(), union["article_idx"].to_list(), strict=True))
        assert sorted(keys) == sorted(expected)
        for (query, article), depth in zip(keys, union["depth"].to_list(), strict=True):
            ranks = expected[(query, article)]
            held = [d.budget for d in DEPTHS
                    if any(ranks.get(c, 99) <= q for c, q in d.quotas.items())]  # fmt: skip
            assert depth == min(held)
