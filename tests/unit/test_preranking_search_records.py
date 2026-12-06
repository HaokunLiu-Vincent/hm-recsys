"""hmrec.preranking.search_records: a run's values from its sums, m0's baselines, the costs.

Two targets' sums by hand: recall_sum 30 over 100 queries and 50 over 100 give weeks 0.3 and
0.5, pooled (30 + 50) / 200 = 0.4.
"""

from pathlib import Path

import pytest

from hmrec.csv_records import append_row
from hmrec.preranking.measure import SUM_COLUMNS
from hmrec.preranking.search_records import (
    RUN_COLUMNS,
    SEARCH_SUM_COLUMNS,
    TIMING_COLUMNS,
    arm_costs,
    cost_of,
    load_finished,
    m0_baselines,
    run_result,
)

TARGETS = ("F1", "F2")


def sums_row(run: str, week: str, point: int, recall_sum: float) -> dict[str, str]:
    row = {name: "0" for name in SEARCH_SUM_COLUMNS}
    row |= {"run": run, "point": str(point), "week": week, "order": "lightgbm", "depth": "1500",
            "k": "300", "queries": "100", "recall_sum": repr(recall_sum)}  # fmt: skip
    return row


def test_a_runs_values_are_pooled_by_query() -> None:
    rows = [sums_row("L1", "F1", 50, 30.0), sums_row("L1", "F2", 50, 50.0)]
    value = run_result("L1", rows, TARGETS).at(50, 1500, 300)
    assert value.pooled == pytest.approx(0.4) and value.weeks == pytest.approx((0.3, 0.5))
    with pytest.raises(ValueError, match="do not cover"):
        run_result("L1", rows[:1], TARGETS)


def test_only_runs_with_a_record_row_are_finished(tmp_path: Path) -> None:
    for row in (sums_row("a", "F1", 1, 1.0), sums_row("a", "F2", 1, 2.0)):
        append_row(tmp_path / "search_sums_a.csv", SEARCH_SUM_COLUMNS, row)
        append_row(tmp_path / "search_sums_b.csv", SEARCH_SUM_COLUMNS, row)
    append_row(tmp_path / "search_runs_a.csv", RUN_COLUMNS, {c: "x" for c in RUN_COLUMNS})
    values, done = load_finished(tmp_path, TARGETS)
    assert done == {"a"} and list(values) == ["a"]


def test_m0s_baselines_at_each_depth(tmp_path: Path) -> None:
    for week, recall_sum in (("F1", 20.0), ("F2", 40.0)):
        for order in ("rrf", "r6"):
            row = {name: "0" for name in SUM_COLUMNS}
            row |= {"week": week, "order": order, "depth": "800", "k": "300", "queries": "100",
                    "recall_sum": repr(recall_sum)}  # fmt: skip
            append_row(tmp_path / f"baseline_sums_{week}.csv", SUM_COLUMNS, row)
    baselines = m0_baselines(tmp_path, TARGETS, (800,), 300)
    assert baselines["rrf"][800].pooled == pytest.approx(0.3)
    with pytest.raises(ValueError, match="lack"):
        m0_baselines(tmp_path, TARGETS, (1500,), 300)


def timing_row(run: str, arm: str, point: int, seconds: float) -> dict[str, str]:
    row = {name: "0" for name in TIMING_COLUMNS}
    row |= {"run": run, "arm": arm, "point": str(point), "train_seconds": repr(seconds),
            "usd_per_hour": "3.6"}  # fmt: skip
    return row


def test_costs_are_the_timed_seconds_at_the_price(tmp_path: Path) -> None:
    assert cost_of(timing_row("r", "lightgbm", 1, 100.0)) == pytest.approx(0.1)  # 100 s x 3.6/h
    for target_seconds in (100.0, 300.0):
        append_row(tmp_path / "search_timing_L7.csv", TIMING_COLUMNS,
                   timing_row("L7", "lightgbm", 300, target_seconds))  # fmt: skip
        append_row(tmp_path / "search_timing_L7.csv", TIMING_COLUMNS,
                   timing_row("L7", "lightgbm", 600, 10 * target_seconds))  # fmt: skip
    append_row(tmp_path / "search_timing_final-lightgbm.csv", TIMING_COLUMNS,
               timing_row("final-lightgbm", "rrf", 0, 10.0))  # fmt: skip
    costs = arm_costs(tmp_path, {"lightgbm": ("L7", 300)}, "final-lightgbm")
    assert costs["lightgbm"] == pytest.approx(0.2) and costs["rrf"] == pytest.approx(0.01)
