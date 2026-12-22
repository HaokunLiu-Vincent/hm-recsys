"""The control of R12's repeats: lists with ties, the sums, the stop (v2-s6-m3, part C3).

Buyer 1's label is article 11, buyer 2's is 21. In the record's order by either arm (12, 11, 10 and
21, 20) article 11 stands second and 21 first: AP@12 = 1/2 and 1, the sum 1.5 over 2 buyers. By the
pre-ranker and by RRF (10, 11, 12 and 20, 21) both labels stand second: 1/2 + 1/2 = 1.0.
"""

from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
from r12_repeats_example import SCORES, SETTINGS, record_view, repeat_run, write_path

from hmrec.csv_records import append_rows, read_rows
from hmrec.kept_weeks import repeats_compare
from hmrec.kept_weeks.repeats_compare import CONTROL_COLUMNS, list_outcome, recorded_sums, sum_rows
from hmrec.kept_weeks.repeats_context import RepeatRun

LIST = {"query_id": pl.Int32, "article_idx": pl.Int32, "rank": pl.Int64}
SCORED = {"query_id": pl.Int32, "article_idx": pl.Int32, "score": pl.Float64}
RECORD = pl.DataFrame([(1, 10, 1), (1, 11, 2), (1, 12, 3)], schema=LIST, orient="row")
LABELS = pl.DataFrame({"query_id": [1, 2], "fold": ["V4", "V4"], "article_idx": [11, 21]},
                      schema_overrides={"query_id": pl.Int32, "article_idx": pl.Int32})  # fmt: skip
SUMS = {"blend": 1.5, "lightgbm": 1.5, "dcnv2": 1.5, "prerank": 1.0, "rrf": 1.0}


def lists(*rows: tuple[int, int, int]) -> pl.DataFrame:
    """A Top-12 frame."""
    return pl.DataFrame(rows, schema=LIST, orient="row")


def scores(*rows: tuple[int, int, float]) -> pl.DataFrame:
    """The record's scores."""
    return pl.DataFrame(rows, schema=SCORED, orient="row")


# ---------------------------------------------------------------- the lists


def test_equal_lists_pass_without_a_score() -> None:
    outcome = list_outcome(RECORD, RECORD, scores(), 1.0e-6)
    assert outcome.passed and outcome.measured == "3 positions, every article equal"


def test_two_articles_may_change_places_only_if_they_tie() -> None:
    swapped = lists((1, 11, 1), (1, 10, 2), (1, 12, 3))
    # 2.0 and 2.0 + 1e-6: the gap over max(1, 2) is 5e-7, a tie at 1e-6.
    tie = scores((1, 10, 2.000001), (1, 11, 2.0), (1, 12, 1.0))
    assert list_outcome(swapped, RECORD, tie, 1.0e-6).passed
    # 0.5 apart is no tie at both of the positions.
    apart = scores((1, 10, 2.5), (1, 11, 2.0), (1, 12, 1.0))
    outcome = list_outcome(swapped, RECORD, apart, 1.0e-6)
    assert not outcome.passed
    assert "2 of 3 positions hold another article, 2 of them no tie" in outcome.measured


def test_an_article_outside_the_records_panel_or_a_shorter_list_never_passes() -> None:
    known = scores((1, 10, 2.0), (1, 11, 2.0), (1, 12, 2.0))
    outside = lists((1, 10, 1), (1, 11, 2), (1, 99, 3))
    assert not list_outcome(outside, RECORD, known, 1.0e-6).passed
    shorter = lists((1, 10, 1), (1, 11, 2))
    assert not list_outcome(shorter, RECORD, known, 1.0e-6).passed


# ---------------------------------------------------------------- the sums


def test_the_records_sums_are_v4s_five_orders(tmp_path: Path) -> None:
    sums = recorded_sums(repeat_run(tmp_path))
    assert sums["blend"] == (2743.5467476194635, 72035)
    assert set(sums) == set(SUMS) and all(count == 72035 for _, count in sums.values())


def test_a_sum_passes_within_its_tolerance_and_for_the_same_buyers() -> None:
    record = {"blend": (1000.0, 2)}
    close = sum_rows({"blend": (1000.0 + 1.0e-7, 2)}, record, 1.0e-9)
    far = sum_rows({"blend": (1000.0 + 1.0e-5, 2)}, record, 1.0e-9)
    fewer = sum_rows({"blend": (1000.0, 1)}, record, 1.0e-9)
    assert [rows[0]["passed"] for rows in (close, far, fewer)] == ["yes", "no", "no"]


# ---------------------------------------------------------------- the part


@pytest.fixture
def checked_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RepeatRun:
    """The made-up V4 with its record, its recorded sums and its labels."""
    run = repeat_run(tmp_path)
    write_path(record_view(run))
    monkeypatch.setattr(repeats_compare, "recorded_sums",
                        lambda _: {order: (total, 2) for order, total in SUMS.items()})  # fmt: skip
    monkeypatch.setattr(repeats_compare, "repeats_answers", lambda *_: SimpleNamespace())
    monkeypatch.setattr(repeats_compare, "slice_labels", lambda *_: LABELS)
    return run


def table(run: RepeatRun) -> dict[str, str]:
    """Compared item -> passed."""
    rows = read_rows(run.table_file("control"), CONTROL_COLUMNS)
    return {row["compared"]: row["passed"] for row in rows}


def test_the_control_passes_when_the_path_gives_the_record(checked_run: RepeatRun) -> None:
    write_path(checked_run.views[SETTINGS.control])
    repeats_compare.run_control_check(checked_run, SETTINGS.control)
    found = table(checked_run)
    judged = [name for name, passed in found.items() if passed == "yes"]
    assert judged == [f"top12-{order}" for order in SUMS] + [f"ap_sum:{order}" for order in SUMS]
    # The path's folders are reported in the path's order.
    assert list(found)[:6] == [
        "prerank/V4/r12_vectors", "prerank/V4/table", "prerank_search/m0-panels/V4",
        "ranking/V4/wide", "final_test/lgb_scores/V4", "final_test/dcn_scores/V4",
    ]  # fmt: skip


def test_a_control_that_differs_stops_after_its_table(checked_run: RepeatRun) -> None:
    # LightGBM's scores of buyer 1's 11 and 12 change places: 11 is first, the sum is 2.0.
    write_path(checked_run.views[SETTINGS.control], lightgbm=(1.0, 3.0, 2.0, *SCORES[3:]))
    with pytest.raises(ValueError, match="v2-s6-m3 stops"):
        repeats_compare.run_control_check(checked_run, SETTINGS.control)
    found = table(checked_run)
    assert found["top12-lightgbm"] == found["ap_sum:lightgbm"] == "no"
    assert found["top12-dcnv2"] == found["ap_sum:prerank"] == "yes"
    # The reported rows name the first folder that differs: the arm's scores.
    rows = read_rows(checked_run.table_file("control"), CONTROL_COLUMNS)
    outside = [row["compared"] for row in rows if row["measured"].startswith("NOT within")]
    assert outside == ["final_test/lgb_scores/V4"]


def test_the_control_table_is_written_once(checked_run: RepeatRun) -> None:
    write_path(checked_run.views[SETTINGS.control])
    row: dict[str, str] = {}
    row.update((column, "x") for column in CONTROL_COLUMNS)
    append_rows(checked_run.table_file("control"), CONTROL_COLUMNS, [row])
    with pytest.raises(FileExistsError):
        repeats_compare.run_control_check(checked_run, SETTINGS.control)
