"""The comparisons of m2's acceptance (v2-s6-m2; docs/mlops_v2.md §14.2; tick_v2.compare_full).

The MAP@12 rule is the advisor's correction of 2026-12-19 (configs/v2/tick.yaml,
acceptance_m2.map_relative): where every T4 buyer's Top-12 of an order is identical to stage 5
m0's, the order's AP@12 sum must be within 1e-5 relative of final_eval_t.csv; where some differ,
the 99% rule alone judges, and the sum's difference is reported with the buyers that differ.

The made-up T4 week has 200 buyers (customers 0 ... 199), each with a Top-2 (c mod 50, 50 + c mod
50). m0's files number the buyers from 5,000,000, the K tick's buyers' view from 9,000,000: the
lists are matched by customer, not by query id. By hand, per order (the relative difference is
|mine - theirs| / |theirs|):

    order     buyers that differ  share   sum: mine against theirs (relative)  verdict
    blend     0                   1       10.0 against 10.00005 (4.99998e-6)  yes (within 1e-5)
    lightgbm  0                   1       10.0 against 10.002   (1.99960e-4)  no  (not within)
    dcnv2     1 (customer 7)      0.995   9.9 against 10.0      (1.0e-2)      yes (the 99% rule)
    prerank   3 (0, 1, 2)         0.985   10.0 against 10.0     (0)           no  (the 99% rule)
    rrf       0                   1       10.0 against 10.0     (0)           yes
"""

from pathlib import Path

import polars as pl
import pytest
from tick_v2_example import (
    PIPELINE,
    PROJECT,
    SETTINGS,
    K,
    commit,
    pipeline_state,
    state_paths,
    tick_and_publish,
    top_frame,
    write_queries,
)

from hmrec.ranking.records import write_once
from hmrec.tick_v2.compare import NO, YES, Attempt
from hmrec.tick_v2.compare_full import (
    equal_rows_share,
    identical_lists,
    load_m2,
    map_rows,
    release_rows,
    share_outcome,
)
from hmrec.tick_v2.pointer import PREVIOUS, Who, rollback
from hmrec.tick_v2.publish import record_checks
from hmrec.tick_v2.recall_sums import VALUE_COLUMNS, value_row
from hmrec.tick_v2.release import Check

ACCEPTANCE = load_m2(PROJECT.tick_config_file)
BUYERS = range(200)
M0_BASE, CLOSE_BASE = 5_000_000, 9_000_000
CLOSE_WORK = "s6m2-pipeline-20200923-a1"
SUMS = {"blend": (10.0, 10.00005), "lightgbm": (10.0, 10.002), "dcnv2": (9.9, 10.0),
        "prerank": (10.0, 10.0), "rrf": (10.0, 10.0)}  # (mine, theirs)  # fmt: skip
DIFFERING = {"dcnv2": (7,), "prerank": (0, 1, 2)}


def lists(order: str = "", mine: bool = False) -> dict[int, tuple[int, int]]:
    """Every buyer's Top-2; in "mine", the differing buyers of the order have it reversed."""
    every = {c: (c % 50, 50 + c % 50) for c in BUYERS}
    if mine:
        for c in DIFFERING.get(order, ()):
            first, second = every[c]
            every[c] = (second, first)
    return every


def frame(rows: list[tuple[int, int, int]]) -> pl.DataFrame:
    """(customer_idx, article_idx, rank) rows."""
    return pl.DataFrame({"customer_idx": [row[0] for row in rows],
                         "article_idx": [row[1] for row in rows],
                         "rank": [row[2] for row in rows]})  # fmt: skip


def values(week: str, which: int) -> list[dict[str, str]]:
    """c2-evaluate's (or the evaluation's) rows: each order's sum on "all", and one other slice."""
    rows = []
    for order, sums in SUMS.items():
        total = sums[which]
        rows.append(value_row(week, ("order", order, "all"), (200.0, total, total / 200)))
        rows.append(value_row(week, ("order", order, "new"), (10.0, 1.0, 0.1)))
    return rows


def t4_records(tmp_path: Path) -> Attempt:
    """m0's T4, the one evaluation and the K tick's buyers' view (see the module docstring)."""
    m0, close = state_paths(tmp_path, "s5m0-test"), state_paths(tmp_path, CLOSE_WORK)
    write_queries(m0, "T4", list(BUYERS), M0_BASE)
    write_queries(close, "T4", list(BUYERS), CLOSE_BASE)
    for order in SUMS:
        commit(m0.final_test_dir(f"top12-{order}", "T4"),
               {"part-00000.parquet": top_frame(lists(), M0_BASE)}, {"week": "T4"})  # fmt: skip
        commit(close.final_test_dir(f"top12-{order}", "T4"),
               {"part-00000.parquet": top_frame(lists(order, mine=True), CLOSE_BASE)},
               {"week": "T4"})  # fmt: skip
    evaluation = state_paths(tmp_path, "s5m1-eval").state_root / "results" / "final_eval_t.csv"
    write_once(evaluation, VALUE_COLUMNS, values("T4", 1))
    write_once(close.state_root / "results" / "tick_values.csv", VALUE_COLUMNS, values("T4", 0))
    return Attempt(K, 1, close.state_root)


def test_identical_lists_are_compared_by_customer_in_rank_order() -> None:
    theirs = frame([(1, 10, 1), (1, 11, 2), (2, 20, 1), (2, 21, 2), (3, 30, 1), (3, 31, 2)])
    # Customer 1 identical (rows in another order), 2 reversed, 3 missing from mine.
    mine = frame([(1, 11, 2), (1, 10, 1), (2, 21, 1), (2, 20, 2), (4, 40, 1), (4, 41, 2)])
    assert identical_lists(mine, theirs) == (1, 3)
    assert identical_lists(theirs, theirs) == (3, 3)


def test_the_share_of_identical_lists_against_its_minimum() -> None:
    passed = share_outcome(199, 200, 0.99)
    assert passed.passed and passed.measured == "199 of 200 identical (0.995); 1 differ"
    assert not share_outcome(197, 200, 0.99).passed
    assert share_outcome(99, 100, 0.99).passed  # 0.99 itself passes
    assert not share_outcome(0, 0, 0.99).passed  # nothing compared is not a pass


def test_equal_rows_are_found_by_every_column_and_missing_values_match() -> None:
    theirs = pl.DataFrame({"query_id": [1, 2, 3], "score": [0.5, None, 0.25]})
    mine = pl.DataFrame({"query_id": [2, 3, 4], "score": [None, 0.75, 0.5]})
    assert equal_rows_share(mine, theirs) == (1, 3)  # only (2, missing) is in both
    assert equal_rows_share(theirs, theirs) == (3, 3)
    other = mine.with_columns(pl.col("query_id").cast(pl.Int64))
    assert equal_rows_share(other, theirs.with_columns(pl.col("query_id").cast(pl.Int32))) == (
        0, 3)  # fmt: skip


def test_the_map_rule_by_identical_lists_or_the_99_percent_rule(tmp_path: Path) -> None:
    close = t4_records(tmp_path)
    state = pipeline_state(tmp_path, PIPELINE)
    rows = map_rows(state, ACCEPTANCE, close, state_paths(tmp_path, PIPELINE))
    by_order = {row["compared"].removeprefix("order:"): row for row in rows}
    assert list(by_order) == list(ACCEPTANCE.names("orders"))
    assert {order: row["passed"] for order, row in by_order.items()} == {
        "blend": YES, "lightgbm": NO, "dcnv2": YES, "prerank": NO, "rrf": YES}  # fmt: skip
    for order in ("blend", "lightgbm", "rrf"):
        assert by_order[order]["rule"] == "sum within 1e-05 relative"
        assert by_order[order]["measured"].startswith("every buyer's Top-12 identical")
    for order in ("dcnv2", "prerank"):
        assert by_order[order]["rule"].startswith("the 99% rule (at least 0.99 identical)")
    assert by_order["dcnv2"]["measured"].startswith("199 of 200 identical (0.995); 1 differ")
    gap = float(by_order["dcnv2"]["measured"].rsplit(" ", 1)[1])
    assert gap == pytest.approx(0.01, rel=1e-9)  # |9.9 - 10.0| / 10.0, reported
    assert by_order["prerank"]["measured"].startswith("197 of 200 identical (0.985); 3 differ")
    blend_gap = float(by_order["blend"]["measured"].rsplit(" ", 1)[1])
    assert blend_gap == pytest.approx(0.00005 / 10.00005, rel=1e-9)


def test_release_rows_each_releases_checks_its_load_and_the_pointer(tmp_path: Path) -> None:
    first = tick_and_publish(tmp_path, SETTINGS, PIPELINE)
    second = tick_and_publish(tmp_path, SETTINGS, PIPELINE)
    state = pipeline_state(tmp_path, PIPELINE)
    record_checks(state, first.release, [Check("one_tick", True, "x"), Check("r5", True, "x")])
    record_checks(state, second.release, [Check("one_tick", True, "x"), Check("r5", False, "x")])
    rows = release_rows(state, allow_rehearsal=False)
    verdicts = [(row["row"], row["compared"], row["passed"]) for row in rows]
    assert verdicts == [
        ("checks", "2020-09-16-a1", YES), ("loads", "2020-09-16-a1", YES),
        ("checks", "2020-09-23-a1", NO), ("loads", "2020-09-23-a1", YES),
        ("pointer", "2020-09-23-a1", YES),
    ]  # fmt: skip
    assert "failed ['r5']" in rows[2]["measured"]
    rollback(state, PREVIOUS, Who("job-1", "b" * 40, allow_rehearsal=False))
    pointer = release_rows(state, allow_rehearsal=False)[-1]
    verdict = (pointer["compared"], pointer["against"], pointer["passed"])
    assert verdict == (first.release, second.release, NO)
