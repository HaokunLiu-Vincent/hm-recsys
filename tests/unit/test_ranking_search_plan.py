"""Tests for hmrec.ranking.search_plan: the walk of v2-s4-m1's search on hand-made books.

A run's curve is written into an in-memory Book: 1,000 queries per target week, so a week's
value is ap_sum / 1,000 and the pooled value is the mean of the four weeks. Every run gets the
same cost row, so the decision table can be written.
"""

from collections.abc import Callable, Sequence
from dataclasses import replace

import pytest

from hmrec.config import load_selection_rule
from hmrec.paths import get_paths
from hmrec.ranking.search_plan import FINAL, SearchStatus, resolve
from hmrec.ranking.search_records import ALL, Book
from hmrec.ranking.search_settings import RunConfig, load_search_settings

PROJECT = get_paths()
SETTINGS = load_search_settings(PROJECT.ranking_search_file)
RULE = load_selection_rule(PROJECT.selection_rule_file)
TARGETS = tuple(SETTINGS.targets)
FLAT = (0.0, 0.0, 0.0, 0.0)


def add_run(
    book: Book, name: str, config: RunConfig, curve: Callable[[int], float],
    shifts: Sequence[float] = FLAT,
) -> None:  # fmt: skip
    """The run's sums at every point: week i's value is curve(point) + shifts[i]."""
    for index, target in enumerate(TARGETS):
        for point in config.points():
            book.sums[(name, target, point, ALL)] = (1000, (curve(point) + shifts[index]) * 1000)
            book.timing[(name, target, point)] = {"cost_usd": "0.1"}


def rising(top: float, peak: int) -> Callable[[int], float]:
    """A curve that rises to `top` at `peak` trees and stays flat."""
    return lambda point: top * min(point, peak) / peak


def walk(book: Book) -> SearchStatus:
    return resolve(SETTINGS, RULE, book)


def runnable(status: SearchStatus) -> list[str]:
    return [part.name for part in status.runnable]


REFERENCE = SETTINGS.lightgbm.reference


def with_s0(book: Book, peak: int = 500, tops: Sequence[float] = (0.030, 0.0303, 0.0301)) -> None:
    """S0's three seeds, each four targets, and the four parts finished."""
    for seed, top in zip(SETTINGS.seeds, tops, strict=True):
        add_run(book, f"S0-seed{seed}", replace(REFERENCE, seed=seed), rising(top, peak))
    book.parts |= {f"S0-{target}" for target in TARGETS}


def test_an_empty_book_runs_s0_one_part_per_target_with_three_seeds() -> None:
    status = walk(Book())
    assert runnable(status) == ["S0-V1", "S0-V2", "S0-V3", "S0-V4"]
    assert [spec.name for spec in status.runnable[0].runs] == ["S0-seed42", "S0-seed43",
                                                               "S0-seed44"]  # fmt: skip
    assert status.runnable[0].targets == ("V1",)
    assert status.runnable[0].runs[1].config.seed == 43


def test_s0_gives_the_spread_and_s1_runs_next() -> None:
    book = Book()
    with_s0(book)
    status = walk(book)
    assert status.spread == pytest.approx(0.0003 / 0.030)
    assert status.reference is not None and status.reference.trees.trees == 500
    assert runnable(status) == ["S1-lr0p1", "S1-lr0p2"]
    configs = {spec.name: spec.config for part in status.runnable for spec in part.runs}
    assert (configs["S1-lr0p1"].learning_rate, configs["S1-lr0p1"].max_trees) == (0.1, 500)


def test_the_reference_at_its_last_point_is_extended_and_a_second_last_point_stops() -> None:
    book = Book()
    with_s0(book, peak=1000)
    status = walk(book)
    assert runnable(status) == ["S0-seed42-x"]
    assert status.runnable[0].runs[0].config.max_trees == 1500
    extension = SETTINGS.extension(REFERENCE)
    add_run(book, "S0-seed42-x", extension, rising(0.031, 1200))
    status = walk(book)
    assert status.reference is not None and status.reference.label == "S0-seed42-x@1200"
    # The candidates of later stages at 0.05 train to 1,500 (reading 5).
    book2 = Book()
    with_s0(book2, peak=1000)
    add_run(book2, "S0-seed42-x", extension, rising(0.031, 1500))
    stopped = walk(book2)
    assert stopped.stop is not None and "still the last" in stopped.stop
    with pytest.raises(ValueError, match="stopped"):
        stopped.runnable_part("S1-lr0p1")


def s1_done(book: Book, lr01: float = 0.0300, lr02: float = 0.0299) -> None:
    with_s0(book)
    for item in SETTINGS.stages["S1"].candidates:
        top = lr01 if item.name == "S1-lr0p1" else lr02
        config = item.applied(REFERENCE)
        add_run(book, item.name, config, rising(top, config.max_trees // 2))


def test_s1_keeps_0p05_so_its_edge_step_0p025_runs() -> None:
    book = Book()
    s1_done(book)
    status = walk(book)
    assert runnable(status) == ["S1-lr0p025"]
    config = status.runnable[0].runs[0].config
    assert (config.learning_rate, config.max_trees, config.read_every) == (0.025, 2000, 200)


def test_s1_choosing_0p2_calls_for_0p4_and_0p1_calls_for_nothing() -> None:
    book = Book()
    s1_done(book, lr02=0.0320)  # 0.2 passes: +6.7% in every week
    status = walk(book)
    assert runnable(status) == ["S1-lr0p4"]
    book = Book()
    s1_done(book, lr01=0.0320)
    status = walk(book)
    assert runnable(status) == ["S2-f1", "S2-f2", "S2-f3", "S2-f123"]
    assert status.runnable[0].runs[0].config.learning_rate == 0.1


def through_s1(book: Book) -> RunConfig:
    """S0, S1 and its edge step done; 0.05 stays. Returns the incumbent's configuration."""
    s1_done(book)
    edge = SETTINGS.stages["S1"].edges["low"].applied(REFERENCE)
    add_run(book, "S1-lr0p025", edge, rising(0.0299, 1000))
    return REFERENCE


def test_s2_adopts_a_passing_group_and_s2b_runs_on_it() -> None:
    book = Book()
    incumbent = through_s1(book)
    tops = {"S2-f1": 0.0302, "S2-f2": 0.0320, "S2-f3": 0.0299, "S2-f123": 0.0321}
    for item in SETTINGS.stages["S2"].candidates:
        add_run(book, item.name, item.applied(incumbent), rising(tops[item.name], 500))
    status = walk(book)
    # F2 and all three pass; all three is within 1% of F2, and F2 is listed first.
    assert runnable(status) == ["S2b-zscore"]
    config = status.runnable[0].runs[0].config
    assert config.groups == ("f0", "f2") and config.zscore
    s2 = next(report for report in status.reports if report.stage == "S2")
    assert [row["outcome"] for row in s2.rows] == ["not adopted", "adopted", "not adopted",
                                                   "not adopted"]  # fmt: skip


def complete(book: Book) -> None:
    """Every stage after S1 run: nothing passes, F1 is above F0 in 3 weeks (a D4 value)."""
    incumbent = through_s1(book)
    above = (0.0002, 0.0002, 0.0002, -0.0003)  # +0.17% pooled, higher in 3 weeks
    for name in ("S2", "S2b", "S3", "S4"):
        for item in SETTINGS.stages[name].candidates:
            shifts = above if item.name == "S2-f1" else FLAT
            add_run(book, item.name, item.applied(incumbent), rising(0.0299, 500), shifts)


def test_the_combined_run_takes_the_values_above_their_incumbent_in_three_weeks() -> None:
    book = Book()
    complete(book)
    status = walk(book)
    assert runnable(status) == ["S5-combined"]
    config = status.runnable[0].runs[0].config
    assert config.groups == ("f0", "f1") and config.learning_rate == 0.05
    # The incumbent stays (0.0300 at 500 trees) unless the combined run passes.
    add_run(book, "S5-combined", config, rising(0.0300, 500))
    status = walk(book)
    assert runnable(status) == [FINAL]
    assert status.final is not None and status.final.spec.name == "S0-seed42"
    book.parts.add(FINAL)
    finished = walk(book)
    assert finished.finished and finished.runnable == []
    stages = [row["stage"] for row in finished.decision_rows()]
    assert stages[:2] == ["S0", "S0"] and stages[-1] == "S5"


def test_without_any_value_s5_is_not_run() -> None:
    book = Book()
    incumbent = through_s1(book)
    for name in ("S2", "S2b", "S3", "S4"):
        for item in SETTINGS.stages[name].candidates:
            add_run(book, item.name, item.applied(incumbent), rising(0.0290, 500))
    status = walk(book)
    assert runnable(status) == [FINAL]
    assert any("S5 is not run" in report.outcome for report in status.reports)
