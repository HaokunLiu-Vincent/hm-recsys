"""Hand-computed equivalence measures and the device rule (v2-s1-m2).

Two queries; labels: query 1 bought articles 1 and 2, query 2 bought article 3.

    reference  query 1: 1 [rank 1], 5 [2], 2 [3]     query 2: 4 [1], 3 [2]
    arm        query 1: the same                     query 2: 3 [1], 4 [2]

Recall of the reference: at 1, query 1 has 1 of 2 and query 2 has 0 of 1: (0.5 + 0) / 2
= 0.25; at 2, (0.5 + 1) / 2 = 0.75; at 3, (1 + 1) / 2 = 1.0. The arm finds article 3
at rank 1: at 1, (0.5 + 1) / 2 = 0.75. Their lists differ for query 2 only: 1 of 2.
"""

import math

import numpy as np
import polars as pl
import pytest

from hmrec.gpu_compute.equivalence import (
    EQUIVALENCE_COLUMNS,
    all_inside,
    equivalence_rows,
    lists_differ_share,
    recall_at_cutoffs,
    relative_difference,
)
from hmrec.gpu_compute.rule import CPU, GPU, decide_device, step_cost_usd
from hmrec.gpu_compute.settings import DeviceRule

LABELS = pl.DataFrame(
    {"query_id": [1, 1, 2], "article_idx": [1, 2, 3]},
    schema={"query_id": pl.Int32, "article_idx": pl.Int32},
)
QUERIES = np.array([1, 2], dtype=np.int32)
RULE = DeviceRule(
    max_relative_difference=0.01, half_time_ratio=0.5, max_cost_ratio_at_half_time=1.5
)


def lists(rows: list[tuple[int, int, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema={"query_id": pl.Int32, "article_idx": pl.Int32, "rank": pl.Int32}, orient="row"
    )


REFERENCE = lists([(1, 1, 1), (1, 5, 2), (1, 2, 3), (2, 4, 1), (2, 3, 2)])
ARM = lists([(1, 1, 1), (1, 5, 2), (1, 2, 3), (2, 3, 1), (2, 4, 2)])


def test_the_pooled_recall_at_each_cutoff_counts_every_query() -> None:
    assert recall_at_cutoffs(REFERENCE, LABELS, QUERIES, [1, 2, 3]) == {1: 0.25, 2: 0.75, 3: 1.0}
    assert recall_at_cutoffs(ARM, LABELS, QUERIES, [1, 2]) == {1: 0.75, 2: 0.75}
    # A query without candidates counts 0: only query 1's list -> (0.5 + 0) / 2 at 1.
    only_first = REFERENCE.filter(pl.col("query_id") == 1)
    assert recall_at_cutoffs(only_first, LABELS, QUERIES, [1]) == {1: 0.25}
    with pytest.raises(ValueError, match="every query"):
        recall_at_cutoffs(REFERENCE, LABELS, np.array([1, 2, 9], dtype=np.int32), [1])
    with pytest.raises(ValueError, match="distinct"):
        recall_at_cutoffs(REFERENCE, pl.concat([LABELS, LABELS]), QUERIES, [1])


def test_lists_that_differ_and_the_rows_of_a_comparison() -> None:
    assert lists_differ_share(ARM, REFERENCE, 2) == 0.5
    assert lists_differ_share(REFERENCE, REFERENCE, 3) == 0.0
    # A query only one side has counts as different.
    assert lists_differ_share(REFERENCE.filter(pl.col("query_id") == 1), REFERENCE, 3) == 0.5
    names = {
        "benchmark": "scoring",
        "fold": "D1",
        "channel": "r5_wals",
        "arm": "torch-cuda",
        "reference": "numpy-cpu",
    }
    rows = equivalence_rows(names, {1: 0.75, 2: 0.75}, {1: 0.25, 2: 0.75}, 0.01, 0.5)
    assert [tuple(row) for row in rows] == [EQUIVALENCE_COLUMNS] * 2
    assert [(row["cutoff"], row["inside"]) for row in rows] == [("1", "False"), ("2", "True")]
    assert float(rows[0]["relative_difference"]) == 2.0 and rows[0]["lists_differ_share"] == "0.5"
    assert not all_inside(rows) and all_inside(rows[1:])
    assert relative_difference(0.0, 0.0) == 0.0 and math.isinf(relative_difference(0.1, 0.0))


def test_the_device_rule() -> None:
    # Prices of the two profiles: c4-highcpu-16 0.7824784, n1-standard-8 + T4 0.8394977.
    cpu, gpu = 0.7824784, 0.8394977
    assert step_cost_usd(3600, cpu) == pytest.approx(0.7824784)
    # 100 s on the CPU against 50 s on the GPU: cost ratio 50 x 0.8395 / (100 x 0.7825) =
    # 0.536 <= 1: the GPU.
    assert decide_device(RULE, True, 100, 50, cpu, gpu).device == GPU
    # 100 s against 95 s: cost ratio 1.019, time ratio 0.95: the CPU.
    slow = decide_device(RULE, True, 100, 95, cpu, gpu)
    assert (slow.device, round(slow.cost_ratio, 3)) == (CPU, 1.019)
    # Half the time at 1.4 times the cost (a dearer GPU): the GPU; at 1.6 times: the CPU.
    assert decide_device(RULE, True, 100, 50, 1.0, 2.8).device == GPU
    assert decide_device(RULE, True, 100, 50, 1.0, 3.2).device == CPU
    # Not equivalent: the CPU, whatever the cost.
    assert decide_device(RULE, False, 100, 10, cpu, gpu).device == CPU
    with pytest.raises(ValueError, match="positive"):
        decide_device(RULE, True, 0, 10, cpu, gpu)
