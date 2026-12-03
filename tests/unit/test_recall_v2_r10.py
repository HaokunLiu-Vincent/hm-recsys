"""R10 transitions: hand-counted edges, Swing intersections, windows and poison rows.

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
tests/unit/test_r10_transition.py); the reference's "mode" is "kind" here, and the window
is a grid (60, 90, 180 days). The fixture: anchor day 100; lines are
(customer, article, day, sales channel).
"""

import math
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from conftest import make_queries, make_recall_inputs
from hmrec.recall.base import RecallInputs, validate_candidates
from hmrec.recall_v2.r10_transition import R10_SPEC, TransitionChannel
from hmrec.recall_v2.settings import R10_KINDS, R10Config, parse_channel_config

CONFIG = R10Config(
    kind="directed_next_week",
    lookback_days=90,
    max_gap_days=7,
    decay_tau_days=30.0,
    neighbors_per_seed=250,
    same_channel_boost=1.5,
    swing_alpha=1.0,
    swing_max_users=32,
    swing_max_items=64,
    quota=300,
)
ANCHOR = 100
type Line = tuple[int, int, int, int]
DIRECTED: list[Line] = [
    (0, 0, 90, 1),
    (0, 2, 92, 1),
    (0, 3, 97, 2),
    (0, 4, 98, 1),
    (0, 5, 90, 1),
    (0, 6, 94, 2),
    (1, 0, 94, 2),
    (1, 2, 95, 2),
    (2, 0, 10, 1),
    (2, 8, 13, 1),
    (2, 9, 9, 1),
    (3, 0, 99, 1),
    (4, 0, 99, 2),
    (6, 7, 99, 1),
]
SWING: list[Line] = [
    (0, 0, 84, 1),
    (0, 1, 85, 1),
    (0, 2, 86, 1),
    (0, 2, 87, 1),
    (0, 3, 88, 1),
    (1, 0, 84, 2),
    (1, 1, 85, 2),
    (1, 2, 86, 2),
    (1, 2, 87, 2),
    (1, 4, 89, 2),
    (2, 0, 90, 2),
    (2, 1, 91, 2),
    (2, 3, 91, 2),
    (3, 0, 99, 1),
    (6, 7, 99, 2),
]
QUERIES = make_queries([(10, 3), (11, 4), (12, 5), (13, 6)])


def _inputs(lines: list[Line], active: list[int]) -> RecallInputs:
    inputs = make_recall_inputs(
        [(user, article, day) for user, article, day, _ in lines],
        ANCHOR,
        product_codes={i: i for i in range(10)},
        active_pool=active,
    )
    channels = pl.Series("sales_channel_id", [row[3] for row in lines], dtype=pl.Int8)
    return replace(inputs, transactions=inputs.transactions.with_columns(channels))


def _run(
    config: R10Config, lines: list[Line], active: list[int], *, chunk: int = 1
) -> pl.DataFrame:
    channel = TransitionChannel(config, chunk, chunk, 500)
    output = channel.generate(QUERIES, _inputs(lines, active))
    validate_candidates(output, R10_SPEC, config.quota)
    return output


def _scores(table: pl.DataFrame, query_id: int) -> dict[int, float]:
    rows = table.filter(pl.col("query_id") == query_id).select("article_idx", "score")
    return dict(rows.iter_rows())


@pytest.mark.parametrize("kind", ["directed_next_week", "channel_directed"])
def test_the_forward_window_the_weights_and_the_seed_channel(kind: str) -> None:
    output = _run(replace(CONFIG, kind=kind), DIRECTED, [2, 3, 4, 5, 8])
    # From seed 0: customer 0 buys 2 at +2 days and 3 at +7; customer 1 buys 2 at +1;
    # customer 2 buys 8 at +3. Article 4 is at +8, 5 on the same day, 6 outside A(a).
    # Seed 0 has five purchase lines.
    first = math.exp(-8 / 30) / math.log2(2 + 6)
    second = math.exp(-5 / 30) / math.log2(2 + 2)
    third = math.exp(-87 / 30) / math.log2(2 + 2)
    cross_channel = math.exp(-3 / 30) / math.log2(2 + 6)
    for query, channel in [(10, 1), (11, 2)]:
        boost1 = 1.5 if kind == "channel_directed" and channel == 1 else 1.0
        boost2 = 1.5 if kind == "channel_directed" and channel == 2 else 1.0
        expected = {
            2: (boost1 * first + boost2 * second) / 5,
            3: cross_channel / 5,
            8: boost1 * third / 5,
        }
        assert _scores(output, query) == pytest.approx(expected, rel=2e-7)
    assert not _scores(output, 12) and not _scores(output, 13)


def test_repeated_lines_count_each_pair_and_each_seed_line() -> None:
    lines = [(1, 0, 92, 1)] * 2 + [(1, 2, 93, 1)] * 2 + [(3, 0, 99, 1)]
    # Four line pairs, three seed lines, one eligible target.
    score = 4 * math.exp(-7 / 30) / (math.log2(2 + 2) * 3)
    assert _scores(_run(CONFIG, lines, [2]), 10) == pytest.approx({2: score}, rel=1e-7)


def test_swing_uses_unordered_buyer_pairs_and_full_intersections() -> None:
    output = _run(replace(CONFIG, kind="swing"), SWING, [1, 2, 4])
    # I0 & I1 = {0,1,2}, I0 & I2 = {0,1,3}, I1 & I2 = {0,1}; a repeated purchase of 2
    # by customers 0 and 1 is one basket item.
    assert _scores(output, 10) == pytest.approx({1: 1 / 4 + 1 / 4 + 1 / 3, 2: 1 / 4})
    assert output["article_idx"].to_list() == [1, 2]
    assert output["query_id"].unique().to_list() == [10]


def test_distinct_seeds_add_up_across_their_last_channels() -> None:
    lines = [
        (0, 0, 97, 1),
        (0, 1, 97, 2),
        (0, 2, 98, 1),
        (3, 0, 99, 2),
        (3, 0, 99, 1),
        (3, 1, 99, 2),
    ]
    # Seed 0's last day has both channels: channel 1 is taken, which boosts customer 0's
    # edge by 1.5. Seed 1 is in channel 2: its edge to 2 crosses channels.
    output = _run(replace(CONFIG, kind="channel_directed"), lines, [2])
    expected = math.exp(-2 / 30) / math.log2(5) * (1.5 / 3 + 1 / 2)
    assert _scores(output, 10) == pytest.approx({2: expected}, rel=1e-7)


def test_swing_caps_and_the_tie_order_at_the_cutoff() -> None:
    config = replace(CONFIG, kind="swing", swing_max_users=2, neighbors_per_seed=1)
    # Customers 0 and 1 are the two most active buyers; 1 and 2 tie and 1 wins.
    assert _scores(_run(config, SWING, [1, 2, 4]), 10) == {1: 0.25}
    # One target per buyer picks article 2 by line count; the denominator still holds
    # their three shared basket items.
    assert _scores(_run(replace(config, swing_max_items=1), SWING, [1, 2, 4]), 10) == {2: 0.25}


def test_a_shorter_window_drops_the_older_seed_and_its_edges() -> None:
    # A 60-day window starts at day 40: customer 2's lines of days 9-13 leave the graph.
    output = _run(replace(CONFIG, lookback_days=60), DIRECTED, [2, 3, 4, 5, 8])
    assert 8 not in _scores(output, 10)


@pytest.mark.parametrize("kind", R10_KINDS)
def test_poison_rows_and_chunk_sizes_change_nothing(kind: str) -> None:
    config = replace(CONFIG, kind=kind)
    lines = SWING if kind == "swing" else DIRECTED
    active = [1, 2, 3, 4, 5, 8]
    expected = _run(config, lines, active)
    assert expected.height > 0
    # Lines on and after the anchor (day 100): future targets for two buyers and a new
    # seed and channel for the query customers.
    poison = [(0, 5, 100, 1), (1, 5, 100, 2), (3, 4, 101, 2), (4, 4, 102, 1)]
    actual = _run(config, list(reversed(lines + poison)), active, chunk=32)
    assert_frame_equal(actual, expected, check_exact=True)
    np.testing.assert_array_equal(
        actual["score"].to_numpy().view(np.uint32), expected["score"].to_numpy().view(np.uint32)
    )


@pytest.mark.parametrize("kind", R10_KINDS)
def test_empty_history_and_an_empty_active_pool(kind: str) -> None:
    config = replace(CONFIG, kind=kind)
    assert _run(config, [], [2]).schema == R10_SPEC.schema
    assert _run(config, DIRECTED, []).is_empty()


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("kind", "extra", "kind"),
        ("max_gap_days", 90, "max_gap_days"),
        ("swing_max_users", 1, "swing_max_users"),
        ("swing_alpha", 0, "swing_alpha"),
        ("same_channel_boost", 0.8, "same_channel_boost"),
        ("lookback_days", False, "lookback_days"),
        ("decay_tau_days", float("nan"), "decay_tau_days"),
    ],
)
def test_the_settings_refuse_invalid_graph_values(key: str, value: object, message: str) -> None:
    raw = {field: getattr(CONFIG, field) for field in CONFIG.__dataclass_fields__}
    with pytest.raises(ValueError, match=message):
        parse_channel_config("r10_transition", {**raw, key: value}, "r10")
