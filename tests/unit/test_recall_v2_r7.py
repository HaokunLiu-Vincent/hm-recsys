"""R7 cold-start: pools, decayed cosines, the velocity of cold customers, the hybrid.

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
tests/unit/test_r7_coldstart.py) without the unsold-sibling pools and the MPS test. The
fixture: anchor day 40; customers 0 and 2 are bucket A, 1 is B, 3 is C. Lines are
(customer, article, day); articles 0..7 with 2-dimensional vectors, article 1 without an
image.
"""

import math
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from conftest import make_queries, make_recall_inputs
from hmrec.recall.base import validate_candidates
from hmrec.recall_v2.content import ContentEmbeddings
from hmrec.recall_v2.r7_coldstart import R7ColdStartChannel, article_pool
from hmrec.recall_v2.settings import R7Config
from hmrec.vectors import UserItemVectors

CONFIG = R7Config(
    pool="fresh",
    w_new_days=28,
    relaxed_window_days=28,
    scorer="content",
    history_length=20,
    decay_tau_days=30.0,
    image_weight=0.5,
    text_weight=0.5,
    no_history_window_days=7,
    no_history_tau_days=3.0,
    quota=3,
)
CUSTOMERS = {0: "A", 1: "B", 2: "A", 3: "C"}
STYLES = {article: article for article in range(8)}
LINES = [(0, 0, 5), (0, 0, 39), (1, 1, 12), (0, 2, 11), (1, 3, 39), (1, 6, 1)]
# Lines on and after the anchor day (40): they would change histories, pools and velocity.
POISON = [(2, 4, 40), (0, 5, 45), (2, 7, 41), (0, 0, 40)]
QUERIES = make_queries([(30, 3), (10, 0), (20, 2), (11, 1)])


def _embeddings() -> ContentEmbeddings:
    text = np.array(
        [[1, 0], [1, 0], [0, 1], [0, 1], [1, 1], [0, 1], [1, 0], [1, 0]], dtype=np.float32
    )
    image = np.array(
        [[0, 1], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [1, 0], [1, 0]], dtype=np.float32
    )
    mask = np.ones(len(image), dtype=np.bool_)
    mask[1] = False
    return ContentEmbeddings(image, text, mask)


def _vectors() -> UserItemVectors:
    return UserItemVectors(
        np.arange(4, dtype=np.int32),
        np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.float32),
        np.arange(8, dtype=np.int32),
        np.array(
            [[1, 0], [0, 1], [0.1, 0.9], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0]], dtype=np.float32
        ),
    )


def _channel(config: R7Config = CONFIG) -> R7ColdStartChannel:
    return R7ColdStartChannel(config, _embeddings(), _vectors(), 3, "cpu", pair_chunk_size=7)


def _run(config: R7Config, lines: list[tuple[int, int, int]]) -> pl.DataFrame:
    inputs = make_recall_inputs(lines, 40, CUSTOMERS, STYLES)
    channel = _channel(config)
    candidates = channel.generate(QUERIES, inputs)
    validate_candidates(candidates, channel.output_spec, config.quota)
    return candidates


def _scores(candidates: pl.DataFrame, query_id: int) -> dict[int, float]:
    rows = candidates.filter(pl.col("query_id") == query_id).select("article_idx", "score")
    return dict(rows.iter_rows())


def test_pool_boundaries() -> None:
    inputs = make_recall_inputs(LINES, 40, CUSTOMERS, STYLES)
    # Day 12 (40 - 28) is in the window, day 11 is not. Buying the old article 0 again
    # does not make it a launch. A 14-day window keeps only article 3 (first sale day 39).
    assert article_pool(inputs, CONFIG)["article_idx"].to_list() == [1, 3]
    assert article_pool(inputs, replace(CONFIG, w_new_days=14))["article_idx"].to_list() == [3]
    # At least one sale in [12, 40): articles 0 (day 39), 1 (day 12) and 3 (day 39).
    assert article_pool(inputs, replace(CONFIG, pool="relaxed"))["article_idx"].to_list() == [
        0,
        1,
        3,
    ]


@pytest.mark.parametrize("pool", ["fresh", "relaxed"])
@pytest.mark.parametrize("scorer", ["content", "tt_new", "hybrid"])
def test_poison_rows_change_nothing_for_each_pool_and_scorer(pool: str, scorer: str) -> None:
    config = replace(CONFIG, pool=pool, scorer=scorer)
    assert_frame_equal(_run(config, LINES), _run(config, LINES + POISON), check_exact=True)


def test_weighted_cosines_and_the_missing_image_fallback() -> None:
    # Query 10 bought articles 0 and 2, 1 and 31 days ago: with the relative weight
    # exp(-30/30), its text vector is normalize([1, exp(-1)]). Article 1 has no image, so
    # it gets the text cosine alone.
    lines = [(0, 0, 39), (0, 2, 9), (1, 1, 38), (1, 3, 39)]
    scores = _scores(_run(CONFIG, lines), 10)
    norm = math.sqrt(1 + math.exp(-2))
    assert scores[1] == pytest.approx(1 / norm)
    # Article 3 has image [0,1] and text [0,1]: the blend of both cosines.
    assert scores[3] == pytest.approx((1 + math.exp(-1)) / (2 * norm))


def test_a_customer_whose_purchases_have_no_image_gets_the_text_cosine() -> None:
    lines = [(0, 1, 5), (1, 0, 39), (1, 3, 39)]
    assert _scores(_run(CONFIG, lines), 10) == {0: 1.0, 3: 0.0}


def test_cold_customers_get_their_bucket_velocity_then_the_global_one() -> None:
    # q20 has no history (bucket A); only article 1 was sold to A, exactly 7 days ago.
    # q30's bucket C bought nothing: its ranking is the raw global velocity.
    lines = [(0, 1, 33), (1, 3, 39), (1, 3, 39), (1, 0, 32)]
    table = _run(CONFIG, lines)
    local, overall = _scores(table, 20), _scores(table, 30)
    assert list(local) == [1, 3, 0]
    assert local[1] == pytest.approx(math.exp(-7 / 3))
    assert list(overall) == [3, 1, 0]
    assert overall[3] == pytest.approx(2 * math.exp(-1 / 3))
    assert overall[0] == 0


def test_cold_content_stays_on_fresh_articles_while_tt_scores_the_whole_pool() -> None:
    config = replace(CONFIG, pool="relaxed")
    content = _run(config, LINES)
    assert _scores(content, 10).keys() == {0, 1, 3}  # a customer with history
    assert _scores(content, 20).keys() == {1, 3}  # bucket velocity, fresh articles only
    assert _scores(content, 30).keys() == {1, 3}  # global velocity, fresh articles only
    tt = _scores(_run(replace(config, scorer="tt_new"), LINES), 20)
    hybrid = _scores(_run(replace(config, scorer="hybrid"), LINES), 20)
    assert tt.keys() == hybrid.keys() == {0, 1, 3}
    # For a cold customer, an article outside the fresh set has only the R6 z-score.
    values = np.array(list(tt.values()))
    expected = (tt[0] - values.mean()) / values.std() if values.std() else 0.0
    assert hybrid[0] == pytest.approx(expected)


def test_tt_new_scores_cold_customers_with_r6_and_breaks_ties_by_article() -> None:
    config = replace(CONFIG, scorer="tt_new", pool="relaxed", quota=1)
    # q20 has no history but the R6 user vector [1,0]: articles 0 and 3 tie at 1.0.
    assert _scores(_run(config, LINES), 20) == {0: 1.0}
    assert _scores(_run(config, LINES), 30) == {1: 1.0}


def test_hybrid_standardizes_both_scores_per_query_before_cutting() -> None:
    config = replace(CONFIG, pool="relaxed", quota=3)
    content = _scores(_run(config, LINES), 10)
    tt = _scores(_run(replace(config, scorer="tt_new"), LINES), 10)
    ids = sorted(tt)
    a = np.array([content[i] for i in ids])
    b = np.array([tt[i] for i in ids])
    expected = ((a - a.mean()) / a.std() + (b - b.mean()) / b.std()) / 2
    result = _scores(_run(replace(config, scorer="hybrid", quota=1), LINES), 10)
    assert result == {ids[expected.argmax()]: pytest.approx(expected.max(), abs=1e-6)}


def test_batches_hold_whole_queries_and_give_the_same_table() -> None:
    inputs = make_recall_inputs(LINES, 40, CUSTOMERS, STYLES)
    channel = replace(_channel(), query_chunk_size=2, pair_chunk_size=None)
    batches = list(channel.generate_batches(QUERIES, inputs))
    assert [batch["query_id"].unique().sort().to_list() for batch in batches] == [
        [10, 11],
        [20, 30],
    ]
    assert_frame_equal(pl.concat(batches), _run(CONFIG, LINES), check_exact=True)
    # L = 20 slots of width 2: a cap of 40 elements fits one query per batch.
    capped = replace(_channel(), query_chunk_size=4, pair_chunk_size=40)
    assert all(
        batch["query_id"].n_unique() == 1 for batch in capped.generate_batches(QUERIES, inputs)
    )


def test_an_empty_pool_and_missing_r6_vectors() -> None:
    assert _run(CONFIG, []).is_empty()
    incomplete = replace(
        _vectors(),
        item_article_idx=np.array([0], dtype=np.int32),
        item_vectors=_vectors().item_vectors[:1],
    )
    channel = replace(_channel(replace(CONFIG, scorer="tt_new")), twotower=incomplete)
    with pytest.raises(ValueError, match="every query customer and pool article"):
        channel.generate(QUERIES, make_recall_inputs(LINES, 40, CUSTOMERS, STYLES))
    with pytest.raises(ValueError, match="need the article vectors"):
        R7ColdStartChannel(CONFIG, None, _vectors(), 3, "cpu")
