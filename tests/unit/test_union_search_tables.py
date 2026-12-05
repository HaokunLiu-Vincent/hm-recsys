"""The overlap table's rows are plain numbers (v2-s2-m3).

The curve job of part A wrote rows_per_query and unique_rows_per_query of
union_overlap_channels.csv as "np.float64(...)": repr of a numpy scalar. The values were right,
the text was not a number. By hand, for two channels over 4 queries: a returns 6 pairs, 2 of
them alone; b returns 4, none alone; the union holds 8 pairs and 10 channel-pairs:

    rows_per_query 1.5 and 1.0, unique_rows_per_query 0.5 and 0.0,
    union_pairs_per_query 2.0, channels_per_pair 1.25.
"""

import numpy as np

from hmrec.union_search.tables import OVERLAP_CHANNEL_COLUMNS, WeekOverlap, overlap_channel_rows


def test_overlap_rows_are_plain_numbers() -> None:
    overlap = WeekOverlap(
        rows=np.array([6, 4], dtype=np.int64),
        unique_rows=np.array([2, 0], dtype=np.int64),
        hits=np.array([1.0, 0.5], dtype=np.float64),
        unique_hits=np.array([0.5, 0.0], dtype=np.float64),
        shared=np.zeros((2, 2), dtype=np.int64),
        union_pairs=8,
        channel_sum=10,
    )
    rows = overlap_channel_rows(800, {"a": 50, "b": 50}, overlap, 4, ("a", "b"))
    for row in rows:
        assert tuple(row) == OVERLAP_CHANNEL_COLUMNS
        for column in OVERLAP_CHANNEL_COLUMNS[1:]:
            if column != "channel":
                float(row[column])  # raises on "np.float64(...)"
    assert [row["rows_per_query"] for row in rows] == ["1.5", "1.0"]
    assert [row["unique_rows_per_query"] for row in rows] == ["0.5", "0.0"]
    assert rows[0]["union_pairs_per_query"] == "2.0"
    assert rows[0]["channels_per_pair"] == "1.25"


def test_the_second_runs_rows() -> None:
    # ceiling_reach.csv: R6 reaches its ceiling of 4 at step 2 (gain 0.003 -> 0.3 per 100);
    # R1 never does. An RRF value that was not measured is written empty.
    from hmrec.union_search.allocate import PathPoint  # noqa: PLC0415
    from hmrec.union_search.ceiling_tables import RrfTable, channel_rows, reach_rows  # noqa: PLC0415

    points = [
        PathPoint(0, "", {"r1_popularity": 0, "r6_twotower": 0}, 1.0, None),
        PathPoint(1, "r6_twotower", {"r1_popularity": 0, "r6_twotower": 2}, 2.0, None, 0.01),
        PathPoint(2, "r6_twotower", {"r1_popularity": 0, "r6_twotower": 4}, 3.0, None, 0.003),
    ]
    rows = reach_rows(points, ("r1_popularity", "r6_twotower"), {"r1_popularity": 4,
                                                                 "r6_twotower": 4})  # fmt: skip
    assert rows[0]["reached"] == "no" and rows[0]["step"] == ""
    assert rows[1]["step"] == "2" and float(rows[1]["gain_per_100"]) == 0.3
    assert RrfTable()[(1, 2)] is None
    # ceiling_channels.csv: channel 0 has 6 rows, 3 shared with R6 (channel 1): share 0.5.
    overlap = WeekOverlap(
        rows=np.array([6, 4], dtype=np.int64), unique_rows=np.array([3, 1], dtype=np.int64),
        hits=np.array([1.0, 0.5]), unique_hits=np.array([0.5, 0.0]),
        shared=np.array([[6, 3], [3, 4]], dtype=np.int64), union_pairs=7, channel_sum=10,
    )  # fmt: skip
    table = channel_rows((800, "curve"), {"r1_popularity": 6}, overlap, 2,
                         ("r1_popularity", "r6_twotower"))  # fmt: skip
    assert table[0]["shared_with_r6_share"] == "0.5" and table[1]["shared_with_r6_share"] == "1.0"
    assert table[0]["rows_per_query"] == "3.0" and table[0]["quota"] == "6"
