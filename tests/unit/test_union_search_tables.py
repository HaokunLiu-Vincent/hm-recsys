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
