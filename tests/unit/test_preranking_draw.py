"""hmrec.preranking.draw: a draw with more negatives keeps m0's draw as its prefix (v2-s3-m1).

m0 kept the first 160 x P(q) of each query's seeded permutation; the new draw takes the first
320 x P(q) of the same permutation, so its rows filtered to 160 per positive are m0's rows, in
the same order. A changed row is caught.
"""

import numpy as np
import polars as pl
import pytest

from hmrec.preranking.draw import check_prefix
from hmrec.preranking.samples import nested_mask, sample_rows


def pairs_and_labels() -> tuple[pl.DataFrame, np.ndarray]:
    """Three queries of 2,000 candidates; 1, 2 and 9 positives (9 x 320 > the candidates)."""
    query_ids = np.repeat(np.array([5, 6, 7], np.int32), 2000)
    articles = np.tile(np.arange(2000, dtype=np.int32), 3)
    score = np.random.default_rng(0).normal(size=6000).astype(np.float32)
    pairs = pl.DataFrame({"query_id": query_ids, "article_idx": articles, "x": score})
    is_label = np.zeros(6000, dtype=bool)
    is_label[[10, 2000 + 3, 2000 + 50] + [4000 + i for i in range(0, 900, 100)]] = True
    return pairs, is_label


def test_the_stored_draw_is_the_prefix_of_the_larger_one() -> None:
    pairs, is_label = pairs_and_labels()
    stored = sample_rows(pairs, is_label, 42, 160)
    larger = sample_rows(pairs, is_label, 42, 320)
    assert larger.height > stored.height
    check_prefix(larger, stored, 160, "test")
    assert larger.filter(nested_mask(160)).equals(stored)


def test_a_changed_row_is_caught() -> None:
    pairs, is_label = pairs_and_labels()
    stored = sample_rows(pairs, is_label, 42, 160)
    larger = sample_rows(pairs, is_label, 43, 320)  # another seed: another permutation
    with pytest.raises(ValueError, match="not m0's stored samples"):
        check_prefix(larger, stored, 160, "test")
