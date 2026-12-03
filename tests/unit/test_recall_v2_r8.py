"""R8 category popularity: affinity x within-group popularity, the price kernel, windows.

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
tests/unit/test_r8_category_pop.py); the reference's mode "hierarchical_price" is the
taxonomy "hierarchical" with price_kernel true, and the hierarchical taxonomy without the
kernel is new. The fixture: anchor day 200; A(a) = {0, 1, 2, 3}; five articles with
product types [10, 10, 20, 20, 10], departments [1, 2, 1, 2, 1], index groups
[5, 6, 5, 6, 5]. Lines are (customer, article, day, price).
"""

import math
from dataclasses import replace

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from conftest import make_queries, make_recall_inputs
from hmrec.recall.base import RecallInputs, validate_candidates
from hmrec.recall_v2.r8_category_pop import R8CategoryPopChannel
from hmrec.recall_v2.settings import R8Config

CONFIG = R8Config(
    taxonomy="product_type",
    price_kernel=False,
    history_days=180,
    history_tau_days=60.0,
    pop_days=7,
    pop_tau_days=3.0,
    index_group_weight=0.5,
    price_log_sigma=0.5,
    quota=4,
)
ARMS = (
    ("product_type", False),
    ("department", False),
    ("hierarchical", True),
    ("hierarchical", False),
)
QUERIES = make_queries([(3, 0), (7, 1), (8, 2)])
# Customer 0 bought the inactive article 4 on the first day of the 180-day window.
LINES = [
    (0, 4, 20, 10.0),
    (2, 4, 20, None),
    (5, 0, 199, 10.0),
    (5, 0, 199, 10.0),
    (5, 1, 199, 20.0),
    (5, 2, 199, 10.0),
    (5, 3, 199, 10.0),
    (5, 4, 199, 10.0),
]
# Lines on and after the anchor day: they would change prices, affinities and popularity.
POISON = [(0, 3, 200, 100.0), (1, 1, 201, 0.01), (5, 2, 201, 1.0)] * 4


def _inputs(rows: list) -> RecallInputs:
    inputs = make_recall_inputs([], 200, active_pool=[0, 1, 2, 3])
    catalog = pl.DataFrame(
        {
            "article_idx": range(5),
            "product_type_no": [10, 10, 20, 20, 10],
            "department_no": [1, 2, 1, 2, 1],
            "index_group_no": [5, 6, 5, 6, 5],
        },
        schema_overrides={"article_idx": pl.Int32},
    )
    lines = pl.DataFrame(
        rows,
        schema={
            "customer_idx": pl.Int32,
            "article_idx": pl.Int32,
            "t_dat_day": pl.Int16,
            "price": pl.Float32,
        },
        orient="row",
    )
    return replace(inputs, articles=catalog, transactions=lines.lazy())


def _channel(taxonomy: str, price_kernel: bool = False, quota: int = 4) -> R8CategoryPopChannel:
    config = replace(CONFIG, taxonomy=taxonomy, price_kernel=price_kernel, quota=quota)
    return R8CategoryPopChannel(config, 2, 4)


@pytest.mark.parametrize(("taxonomy", "price_kernel"), ARMS)
def test_poison_rows_and_chunks_change_nothing_and_no_history_has_no_rows(
    taxonomy: str, price_kernel: bool
) -> None:
    channel = _channel(taxonomy, price_kernel)
    clean = channel.generate(QUERIES, _inputs(LINES))
    assert_frame_equal(clean, channel.generate(QUERIES, _inputs(LINES + POISON)), check_exact=True)
    wider = replace(channel, query_chunk_size=20, pair_chunk_size=40)
    assert_frame_equal(clean, wider.generate(QUERIES, _inputs(LINES)), check_exact=True)
    assert clean.filter(pl.col("query_id") == 7).is_empty()
    validate_candidates(clean, channel.output_spec, channel.config.quota)


@pytest.mark.parametrize(
    ("taxonomy", "expected"), [("product_type", [0, 1]), ("department", [0, 2])]
)
def test_group_affinity_and_popularity_within_the_group(taxonomy: str, expected: list[int]) -> None:
    # In each of these groups article 0 has two sales and the other article one, all
    # yesterday: the decay cancels and the shares are 2/3 and 1/3.
    rows = _channel(taxonomy).generate(QUERIES, _inputs(LINES)).filter(pl.col("query_id") == 3)
    assert rows["article_idx"].to_list() == expected
    assert rows["score"].to_list() == pytest.approx([2 / 3, 1 / 3], rel=1e-6)


def test_hierarchical_with_the_price_kernel_and_a_neutral_missing_price() -> None:
    rows = _channel("hierarchical", price_kernel=True).generate(QUERIES, _inputs(LINES))
    priced = rows.filter(pl.col("query_id") == 3)
    # Index group 5 and type 10 each give article 0 the weight 2/3; only one level
    # covers each other article (1/6). Article 1 costs twice the customer's median.
    assert priced["article_idx"].to_list() == [0, 2, 1]
    gaussian = math.exp(-0.5 * (math.log(2) / CONFIG.price_log_sigma) ** 2)
    assert priced["score"].to_list() == pytest.approx([2 / 3, 1 / 6, gaussian / 6], rel=1e-6)
    unpriced = rows.filter(pl.col("query_id") == 8)
    assert unpriced["article_idx"].to_list() == [0, 1, 2]
    assert unpriced["score"].to_list() == pytest.approx([2 / 3, 1 / 6, 1 / 6], rel=1e-6)


def test_hierarchical_without_the_price_kernel_weights_the_two_levels_only() -> None:
    rows = _channel("hierarchical").generate(QUERIES, _inputs(LINES))
    # The same levels as with the kernel, without the factor of article 1's price:
    # articles 1 and 2 tie at 1/6 and the lower article_idx comes first.
    first = rows.filter(pl.col("query_id") == 3)
    assert first["article_idx"].to_list() == [0, 1, 2]
    assert first["score"].to_list() == pytest.approx([2 / 3, 1 / 6, 1 / 6], rel=1e-6)


def test_the_window_and_decay_of_the_affinity_and_of_the_popularity() -> None:
    # Customer 0 has two types in the 180-day window. Article 3's only sale counted in
    # the popularity is exactly 7 days old; one day earlier, it is left out.
    lines = [
        (0, 4, 20, 2.0),
        (0, 2, 140, 2.0),
        (5, 0, 199, 1.0),
        (5, 2, 199, 1.0),
        (5, 3, 193, 1.0),
    ]
    rows = _channel("product_type").generate(QUERIES, _inputs(lines))
    scores = dict(rows.filter(pl.col("query_id") == 3).select("article_idx", "score").rows())
    affinity = math.exp(-60 / 60) / (math.exp(-180 / 60) + math.exp(-60 / 60))
    recent = math.exp(-1 / 3) / (math.exp(-1 / 3) + math.exp(-7 / 3))
    assert scores == pytest.approx(
        {0: 1 - affinity, 2: affinity * recent, 3: affinity * (1 - recent)}, rel=1e-6
    )
    outside = _channel("product_type").generate(QUERIES, _inputs([*lines[:-1], (5, 3, 192, 1.0)]))
    assert 3 not in outside["article_idx"].to_list()
    # A 90-day window (tau 30) no longer sees the purchase of day 20 (age 180).
    short = R8CategoryPopChannel(replace(CONFIG, history_days=90, history_tau_days=30.0), 2, 4)
    short_rows = short.generate(QUERIES, _inputs(lines)).filter(pl.col("query_id") == 3)
    assert set(short_rows["article_idx"].to_list()) == {2, 3}


def test_empty_history_and_empty_query_list() -> None:
    assert _channel("product_type").generate(QUERIES, _inputs([])).is_empty()
    assert _channel("department").generate(QUERIES.head(0), _inputs(LINES)).is_empty()
