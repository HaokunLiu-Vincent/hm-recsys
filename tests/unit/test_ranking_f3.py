"""F3 (hmrec.ranking.f3): R8's and R10's own scores of given pairs, against the channels.

The fixtures are the channels' own tests' (tests/unit/test_recall_v2_r8.py, anchor day 200,
A(a) = {0, 1, 2, 3}, departments [1, 2, 1, 2, 1]; tests/unit/test_recall_v2_r10.py, anchor day
100). On every (query, article) pair of a grid:

    R8    where the channel returns the pair, the pair score is its score exactly; article 4 is
          outside A(a): NaN; customer 1 has no line in the 180-day window: NaN (0 / 0, the
          user's answer 2 of 2026-12-08); customer 0 bought only in department 1, so the
          articles of department 2 (1 and 3) score 0
    R10   where the channel returns the pair, the pair score is its score exactly; every other
          pair is NaN (S is not positive)

Poison lines on and after the anchor day change nothing (AGENTS.md §7).
"""

from dataclasses import replace

import numpy as np
import polars as pl
from test_recall_v2_r8 import CONFIG as R8_BASE
from test_recall_v2_r8 import LINES as R8_LINES
from test_recall_v2_r8 import POISON as R8_POISON
from test_recall_v2_r8 import QUERIES as R8_QUERIES
from test_recall_v2_r8 import _inputs as r8_inputs
from test_recall_v2_r10 import CONFIG as R10_BASE
from test_recall_v2_r10 import DIRECTED
from test_recall_v2_r10 import QUERIES as R10_QUERIES
from test_recall_v2_r10 import _inputs as r10_inputs

from hmrec.ranking.f3 import (
    channel_agreement,
    prepare_r8,
    prepare_r10,
    r8_pair_scores,
    r10_pair_scores,
)
from hmrec.recall_v2.r8_category_pop import R8CategoryPopChannel
from hmrec.recall_v2.r10_transition import TransitionChannel

R8_CONFIG = replace(R8_BASE, taxonomy="department", quota=4)
R10_CONFIG = replace(R10_BASE, kind="channel_directed")
R10_ACTIVE = list(range(10))


def grid(queries: pl.DataFrame, articles: range) -> pl.DataFrame:
    """Every (query, article) pair, with the query's customer."""
    return (
        queries.select("query_id", "customer_idx")
        .join(
            pl.DataFrame({"article_idx": list(articles)}, schema={"article_idx": pl.Int32}),
            how="cross",
        )
        .sort("query_id", "article_idx")
    )


def r8_scores(lines: list) -> tuple[pl.DataFrame, np.ndarray]:
    pairs = grid(R8_QUERIES, range(5))
    week = prepare_r8(R8_QUERIES, r8_inputs(lines), R8_CONFIG)
    return pairs, r8_pair_scores(week, pairs["customer_idx"].to_numpy(),
                                 pairs["article_idx"].to_numpy())  # fmt: skip


def test_r8_pair_scores_are_the_channels_and_follow_the_nan_rule() -> None:
    pairs, values = r8_scores(R8_LINES)
    own = R8CategoryPopChannel(R8_CONFIG, 2, 40).generate(R8_QUERIES, r8_inputs(R8_LINES))
    returned, differs = channel_agreement(pairs, values, own)
    assert returned == own.height > 0 and differs == 0
    frame = pairs.with_columns(pl.Series("v", values))
    first = frame.filter(pl.col("query_id") == 3).sort("article_idx")["v"].to_list()
    assert first[1] == 0.0 and first[3] == 0.0 and np.isnan(first[4])
    assert first[0] > 0 and first[2] > 0
    no_lines = frame.filter(pl.col("query_id") == 7)["v"].to_numpy()
    assert np.isnan(no_lines).all()


def test_r8_poison_lines_change_nothing() -> None:
    _, clean = r8_scores(R8_LINES)
    _, poisoned = r8_scores(R8_LINES + R8_POISON)
    np.testing.assert_array_equal(clean, poisoned)


def r10_scores(lines: list) -> tuple[pl.DataFrame, np.ndarray, pl.DataFrame]:
    channel = TransitionChannel(R10_CONFIG, 1, 1, 500)
    inputs = r10_inputs(lines, R10_ACTIVE)
    pairs = grid(R10_QUERIES, range(10))
    week = prepare_r10(R10_QUERIES, inputs, channel)
    return pairs, r10_pair_scores(week, pairs), channel.generate(R10_QUERIES, inputs)


def test_r10_pair_scores_are_the_channels_and_nan_elsewhere() -> None:
    pairs, values, own = r10_scores(DIRECTED)
    returned, differs = channel_agreement(pairs, values, own)
    assert returned == own.height > 0 and differs == 0
    assert int(np.count_nonzero(~np.isnan(values))) == own.height


def test_r10_poison_lines_change_nothing() -> None:
    poison = [(0, 1, 100, 1), (1, 3, 101, 2), (3, 0, 100, 1), (0, 4, 102, 2)] * 3
    _, clean, _ = r10_scores(DIRECTED)
    _, poisoned, _ = r10_scores(DIRECTED + poison)
    np.testing.assert_array_equal(clean, poisoned)
