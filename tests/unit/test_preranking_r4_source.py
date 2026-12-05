"""hmrec.preranking.r4_source: R4 scores any pair of the week (v2-s3-m0, G3).

On the example of test_r4_itemcf: the week's seeds and kept neighbours score every
(query, article) pair; where R4 itself returns the pair the score is R4's score, and every
other pair is NaN. Poison lines on and after the anchor change neither table.
"""

import math

import numpy as np
import polars as pl
from test_r4_itemcf import QUERIES, ROWS, _channel, _config, _inputs

from hmrec.preranking.r4_source import pair_scores, r4_tables, week_similarity

ARTICLES = (0, 1, 2, 3, 4)


def every_pair() -> pl.DataFrame:
    """Every (query, article) of the example, sorted."""
    query_ids = [q for q in QUERIES["query_id"].to_list() for _ in ARTICLES]
    return pl.DataFrame({"query_id": query_ids, "article_idx": list(ARTICLES) * QUERIES.height},
                        schema={"query_id": pl.Int32, "article_idx": pl.Int32})  # fmt: skip


def test_pair_scores_are_r4s_scores_and_nan_elsewhere() -> None:
    channel = _channel(_config())
    seeds, neighbors, n_articles = r4_tables(channel, QUERIES, _inputs())
    pairs = every_pair()
    scores = pair_scores(pairs, seeds, week_similarity(neighbors, n_articles), n_articles)
    candidates = channel.generate(QUERIES, _inputs())
    returned = {
        (q, a): s for q, a, s in candidates.select("query_id", "article_idx", "score").iter_rows()
    }
    for (query, article), score in zip(pairs.iter_rows(), scores.tolist(), strict=True):
        if (query, article) in returned:
            assert score == np.float32(returned[(query, article)])
        else:
            assert math.isnan(score), (query, article)
    assert len(returned) > 0


def test_poison_on_and_after_the_anchor_changes_nothing() -> None:
    poison = [(4, 3, 400)] * 5 + [(9, 1, 400), (1, 4, 401), (3, 1, 450)]
    channel = _channel(_config())
    clean = r4_tables(channel, QUERIES, _inputs())
    poisoned = r4_tables(channel, QUERIES, _inputs(ROWS + poison))
    assert clean[0].equals(poisoned[0]) and clean[1].equals(poisoned[1])
