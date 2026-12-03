"""R9 active content: decayed cosines over A(a), no rows without history, poison rows.

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
tests/unit/test_r9_content_active.py) for the grid of 2026-12-03 (weights 0.5/0.5 and
0.7/0.3, decay 7 and 30 days, A(a) only), plus the two ablations (text only, image only).
The fixture: anchor day 40; A(a) (at least 3 lines in [12, 40)) = {2, 3, 4}; article 3 has
no image.
"""

import math
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from conftest import make_queries, make_recall_inputs
from hmrec.config import ActivePoolConfig
from hmrec.data.catalog import build_active_pool
from hmrec.recall.base import validate_candidates
from hmrec.recall_v2.content import ContentEmbeddings
from hmrec.recall_v2.r9_content_active import R9ContentActiveChannel
from hmrec.recall_v2.settings import R9Config

DEFAULT = R9Config(
    image_weight=0.5, text_weight=0.5, decay_tau_days=30.0, history_length=20, quota=200
)
GRID = (
    DEFAULT,
    replace(DEFAULT, image_weight=0.7, text_weight=0.3),
    replace(DEFAULT, decay_tau_days=7.0),
    replace(DEFAULT, image_weight=0.7, text_weight=0.3, decay_tau_days=7.0),
    replace(DEFAULT, image_weight=0.0, text_weight=1.0),  # ablation: text only
    replace(DEFAULT, image_weight=1.0, text_weight=0.0),  # ablation: image only
)
QUERIES = make_queries([(12, 2), (11, 1), (10, 0)])
LINES = [
    (0, 0, 39),
    (0, 1, 9),
    (1, 3, 37),
    (3, 2, 3),
    (3, 2, 13),
    (3, 2, 14),
    (3, 2, 15),
    (3, 3, 16),
    (3, 3, 17),
    (3, 4, 12),
    (3, 4, 13),
    (3, 4, 14),
    (3, 5, 12),
    (3, 6, 11),
]
# On and after the anchor: they would give the cold customer a history and add article 7.
POISON = [(2, 7, 40), (2, 7, 41), (0, 7, 42)]
TEXT = np.asarray(
    [[0, 1], [1, 0], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.float32
)
IMAGE = np.asarray(
    [[1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [1, 0], [1, 0], [0, 1]], dtype=np.float32
)
EMBEDDINGS = ContentEmbeddings(
    IMAGE, TEXT, np.asarray([True, True, True, False, True, True, True, True])
)


def _run(
    config: R9Config, lines: list[tuple[int, int, int]], queries: pl.DataFrame = QUERIES
) -> pl.DataFrame:
    inputs = make_recall_inputs(lines, 40)
    active = build_active_pool(
        inputs.transactions, inputs.anchor, inputs.day_zero, ActivePoolConfig(28, 3)
    )
    channel = R9ContentActiveChannel(config, EMBEDDINGS, 3, "cpu")
    candidates = channel.generate(queries, replace(inputs, active_pool=active))
    validate_candidates(candidates, channel.output_spec, config.quota)
    return candidates


@pytest.mark.parametrize("config", GRID)
def test_poison_rows_change_nothing(config: R9Config) -> None:
    assert_frame_equal(_run(config, LINES), _run(config, LINES + POISON), check_exact=True)


@pytest.mark.parametrize("config", GRID)
def test_the_pool_the_decayed_cosines_and_no_rows_without_history(config: R9Config) -> None:
    table = _run(config, LINES)
    assert set(table["query_id"]) == {10, 11}
    score = dict(table.filter(pl.col("query_id") == 10).select("article_idx", "score").iter_rows())
    assert score.keys() == {2, 3, 4}
    # The recent purchase (article 0, 1 day ago) gives e1 for the image and e2 for the
    # text; the older one (article 1, 31 days ago) adds exp(-30/tau) on the other axis.
    weight = math.exp(-30 / config.decay_tau_days)
    norm = math.sqrt(1 + weight**2)
    expected = (config.image_weight + config.text_weight * weight) / norm
    assert score[2] == score[4] == pytest.approx(expected)
    assert score[3] == pytest.approx(1 / norm)  # article 3 has no image: text cosine
    # Customer 1 bought only article 3 (no image): every pair is the text cosine.
    second = dict(table.filter(pl.col("query_id") == 11).select("article_idx", "score").iter_rows())
    assert (second[2], second[3], second[4]) == (0.0, 1.0, 0.0)


def test_ties_at_the_cutoff_an_empty_pool_and_empty_queries() -> None:
    table = _run(replace(DEFAULT, quota=2), LINES)
    assert table.filter(pl.col("query_id") == 10)["article_idx"].to_list() == [3, 2]
    assert _run(DEFAULT, []).is_empty()
    assert _run(DEFAULT, LINES, queries=QUERIES.head(0)).is_empty()
    assert _run(DEFAULT, LINES, queries=make_queries([(12, 2)])).is_empty()
