"""R11 trending: exact windows, the tiers of each personalisation, price contrasts.

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
tests/unit/test_r11_trending.py); "signal" is the reference's "mode", and the
personalisations "age_global" and "global" are new. The fixture: anchor day 50; customers
0 and 10 are bucket A, 1 and 11 bucket B, 2 bucket C; articles 0..4 in index groups
[10, 10, 11, 11, 12]. Lines are (customer, article, day, price).
"""

import math
from dataclasses import replace

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from conftest import make_queries, make_recall_inputs
from hmrec.recall.base import RecallInputs, validate_candidates
from hmrec.recall_v2.r11_trending import R11TrendingChannel
from hmrec.recall_v2.settings import R11_PERSONALISATIONS, R11_SIGNALS, R11Config

CONFIG = R11Config(
    signal="momentum_3d",
    personalisation="index_age_global",
    window_days=28,
    momentum_days=3,
    acceleration_days=7,
    smooth=1.0,
    quota=4,
)
QUERIES = make_queries([(0, 0), (1, 1), (2, 2)])
# Customer 0 last bought group 10 long before the pool's window. Customer 1 has no
# history but shares bucket B with customer 11. Bucket C (customer 2) bought nothing.
LINES = [
    (0, 0, 10, 5.0),
    (10, 0, 49, 5.0),
    (10, 0, 30, 10.0),
    (11, 1, 46, 10.0),
    (11, 1, 24, 10.0),
    (11, 2, 49, 4.0),
    (11, 2, 49, 4.0),
    (11, 2, 49, 4.0),
    (11, 2, 22, 8.0),
    (11, 3, 22, 9.0),
    (11, 4, 21, 3.0),
]
# On and after the anchor: they would change counts, prices and dominant groups.
POISON = [(0, 4, 50, 100.0), (1, 4, 50, 0.1), (11, 3, 51, 0.05)] * 5


def _inputs(rows: list) -> RecallInputs:
    inputs = make_recall_inputs([], 50, customers={0: "A", 1: "B", 2: "C", 10: "A", 11: "B"})
    catalog = pl.DataFrame(
        {"article_idx": range(5), "index_group_no": [10, 10, 11, 11, 12]},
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


def _channel(
    signal: str, quota: int = 4, personalisation: str = "index_age_global"
) -> R11TrendingChannel:
    config = replace(CONFIG, signal=signal, quota=quota, personalisation=personalisation)
    return R11TrendingChannel(config, 1)


def _rate(n: int, days: int, baseline: int) -> float:
    return (n / days) / (baseline / 28 + 1) * math.log1p(n)


@pytest.mark.parametrize("personalisation", R11_PERSONALISATIONS)
@pytest.mark.parametrize("signal", R11_SIGNALS)
def test_poison_rows_and_query_chunks_change_nothing(signal: str, personalisation: str) -> None:
    channel = _channel(signal, personalisation=personalisation)
    clean = channel.generate(QUERIES, _inputs(LINES))
    assert_frame_equal(clean, channel.generate(QUERIES, _inputs(LINES + POISON)), check_exact=True)
    wider = replace(channel, query_chunk_size=10)
    assert_frame_equal(clean, wider.generate(QUERIES, _inputs(LINES)), check_exact=True)
    validate_candidates(clean, channel.output_spec, channel.config.quota)
    assert set(clean["article_idx"]) == {0, 1, 2, 3}


def test_the_three_day_momentum_and_the_fallback_tiers() -> None:
    result = _channel("momentum_3d").generate(QUERIES, _inputs(LINES))
    group = result.filter(pl.col("query_id") == 0)
    # Group 10 gives article 0. The global article 2 has a higher rate but fills below the
    # group's smallest score; zero scores are ordered by article_idx.
    assert group["article_idx"].to_list() == [0, 2, 1, 3]
    x = _rate(1, 3, 2)
    assert group["score"].to_list() == pytest.approx([x, x / 2, 0, 0], rel=1e-6)
    bucket = result.filter(pl.col("query_id") == 1)
    assert bucket["article_idx"].to_list() == [2, 0, 1, 3]
    assert bucket["score"].to_list()[:2] == pytest.approx(
        [_rate(3, 3, 4), _rate(3, 3, 4) / 2], rel=1e-6
    )
    global_only = result.filter(pl.col("query_id") == 2)
    assert global_only["score"].to_list()[:2] == pytest.approx([_rate(3, 3, 4), x], rel=1e-6)


def test_age_then_global_and_global_only() -> None:
    # Without the index group, customer 0 (bucket A, which bought article 0 once in the
    # three days) starts from bucket A's chart, then the global chart.
    by_age = _channel("momentum_3d", personalisation="age_global").generate(QUERIES, _inputs(LINES))
    assert by_age.filter(pl.col("query_id") == 0)["article_idx"].to_list() == [0, 2, 1, 3]
    # The global chart alone: article 2 (3 lines in 3 days) before article 0 (1 line),
    # the same list for every customer.
    overall = _channel("momentum_3d", personalisation="global").generate(QUERIES, _inputs(LINES))
    lists = [
        overall.filter(pl.col("query_id") == query)["article_idx"].to_list() for query in (0, 1, 2)
    ]
    assert lists == [[2, 0, 1, 3]] * 3
    first = overall.filter(pl.col("query_id") == 0)["score"].to_list()
    assert first[:2] == pytest.approx([_rate(3, 3, 4), _rate(1, 3, 2)], rel=1e-6)


def test_the_seven_day_acceleration_ties_and_the_cutoff() -> None:
    result = _channel("accel_7d").generate(QUERIES, _inputs(LINES))
    group = result.filter(pl.col("query_id") == 0)
    assert group["article_idx"].to_list() == [0, 1, 2, 3]
    x = _rate(1, 7, 2)
    assert group["score"].to_list() == pytest.approx([x, x, x / 2, 0], rel=1e-6)
    one = _channel("accel_7d", 1).generate(QUERIES, _inputs(LINES))
    assert one.filter(pl.col("query_id") == 0)["article_idx"].to_list() == [0]


def test_the_price_drop_windows_do_not_overlap_and_the_trend_fills_in() -> None:
    result = _channel("price_drop").generate(QUERIES, _inputs(LINES))
    group = result.filter(pl.col("query_id") == 0)
    # Article 0 costs 5 against 10 before; article 2 costs 4 against 8. Article 1 has
    # no drop and comes in with the 7-day trend.
    x = 0.5 * math.log(2)
    assert group["article_idx"].to_list() == [0, 2, 1, 3]
    assert group["score"].to_list() == pytest.approx([x, x / 2, x / 4, 0], rel=1e-6)
    global_only = result.filter(pl.col("query_id") == 2)
    assert global_only["score"].to_list()[:2] == pytest.approx([0.5 * math.log(4), x], rel=1e-6)
    # Anchor day 50: the earlier prices are [15, 43), the recent ones [43, 50).
    boundary = [
        (10, 0, 14, 200.0),
        (10, 0, 15, 12.0),
        (10, 0, 42, 8.0),
        (10, 0, 43, 5.0),
        (10, 0, 49, 3.0),
    ]
    scored = _channel("price_drop").generate(QUERIES, _inputs(boundary))
    assert scored.filter(pl.col("query_id") == 2)["score"][0] == pytest.approx(
        0.6 * math.log(3), rel=1e-6
    )


def test_empty_lines_and_an_empty_query_list() -> None:
    assert _channel("price_drop").generate(QUERIES, _inputs([])).is_empty()
    assert _channel("momentum_3d").generate(QUERIES.head(0), _inputs(LINES)).is_empty()
