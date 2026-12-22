"""The history of the score sources' signals over three made-up weeks (v2-s6-m3, part D).

The tables, one query per part, depth 2 (configs: Recall@1, two bins). Every row's four scores are
equal, so one column tells what every column gives:

    F3 (the reference week)   scores 1, 2, 3, 4 at depth 1-2, and 9 at depth 3: the median of the
                              four that count is 2.5, the one inner edge
    F2                        scores 1, 1, 2, 4: 3 below, 1 above
    F1                        scores 3, 4, 5, NaN: 0 below, 3 above, 1 missing

    F2 against F1 (0, 1) -> (0.75, 0.25); F3 against F2 (0.75, 0.25) -> (0.5, 0.5)
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from kept_weeks_example import history_run, write_table
from test_tick_v2_recall_sums import LABELS
from test_tick_v2_score_sources import AFTER, BEFORE, vectors_folder
from tick_v2_example import commit

from hmrec.csv_records import read_rows
from hmrec.data.metadata import build_processed_metadata, write_processed_metadata
from hmrec.kept_weeks import history
from hmrec.kept_weeks.history_context import VALUE_TABLE_COLUMNS, HistoryRun
from hmrec.tick_v2.recall_sums import VALUE_COLUMNS
from hmrec.tick_v2.score_signals import HISTOGRAM_COLUMNS

NAN = float("nan")
COLUMNS = ("tt_dot", "seq_dot", "wals_dot", "icf_pair_score")


def values_of(run: HistoryRun, name: str) -> dict[tuple[str, str], float]:
    """(week, signal) -> value of one of the history's tables."""
    rows = read_rows(run.table_file(name), VALUE_TABLE_COLUMNS)
    return {(row["week"], row["name"]): float(row["value"]) for row in rows}


# ---------------------------------------------------------------- the tables


def write_weeks(run: HistoryRun) -> None:
    """The three weeks' tables (query_id, article_idx, depth, score)."""
    write_table(run, "F1", [[(1, 10, 1, 4.0), (1, 12, 2, 5.0)], [(2, 20, 1, 3.0), (2, 21, 2, NAN)]])
    write_table(run, "F2", [[(1, 10, 1, 4.0), (1, 12, 2, 2.0)], [(2, 20, 1, 1.0), (2, 21, 2, 1.0)]])
    write_table(run, "F3", [[(1, 10, 1, 1.0), (1, 12, 2, 2.0), (1, 13, 3, 9.0)],
                            [(2, 20, 1, 3.0), (2, 21, 2, 4.0)]])  # fmt: skip


def test_the_tables_give_the_bins_the_psi_and_the_strengths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = history_run(tmp_path)
    write_weeks(run)
    read: list[str] = []

    def answers(own: object, week: str) -> SimpleNamespace:
        read.append(week)
        return SimpleNamespace(labels=LABELS)

    monkeypatch.setattr(history, "history_answers", answers)
    history.run_tables(run)
    # Only the strength weeks' labels are read; F3's never are.
    assert read == ["F1", "F2"]

    bins = read_rows(run.table_file("bins"), HISTOGRAM_COLUMNS)
    counts = {(row["week"], row["column"], row["upper_edge"]): int(row["count"]) for row in bins}
    for column in COLUMNS:
        assert [counts[("F3", column, end)] for end in ("2.5", "inf", "missing")] == [2, 2, 0]
        assert [counts[("F2", column, end)] for end in ("2.5", "inf", "missing")] == [3, 1, 0]
        assert [counts[("F1", column, end)] for end in ("2.5", "inf", "missing")] == [0, 3, 1]

    psi = values_of(run, "psi")
    assert set(psi) == {(week, f"psi:{column}") for week in ("F2", "F3") for column in COLUMNS}
    second = 0.25 * math.log(2.0) - 0.25 * math.log(0.5 / 0.75)
    assert psi[("F3", "psi:seq_dot")] == pytest.approx(second)
    # An empty bin counts as the floor, 1e-4.
    first = (0.75 - 1e-4) * math.log(0.75 / 1e-4) + (0.25 - 1.0) * math.log(0.25)
    assert psi[("F2", "psi:tt_dot")] == pytest.approx(first)

    strengths = {(row["week"], row["name"]): float(row["value"])
                 for row in read_rows(run.table_file("strength"), VALUE_COLUMNS)
                 if row["slice"] == "all"}  # fmt: skip
    # Labels: 10 and 11 of query 1, 20 of query 2, 30 of query 3 (no candidate). F1's first of
    # query 1 is 12, of query 2 it is 20: 1 / 3. F2's are 10 and, a tie, 20: (1/2 + 1) / 3.
    assert strengths[("F1", "seq_dot")] == pytest.approx(1 / 3)
    assert strengths[("F2", "seq_dot")] == pytest.approx(0.5)


def test_a_table_that_is_not_the_recorded_one_stops_the_step(tmp_path: Path) -> None:
    run = history_run(tmp_path)
    write_weeks(run)
    part = run.folder(run.settings.table_folder("F3")) / "part-00000.parquet"
    pl.read_parquet(part).with_columns(pl.col("seq_dot") * 2).write_parquet(part)
    with pytest.raises(ValueError, match="differs from the record"):
        history.run_tables(run)
    assert not run.table_file("bins").exists()


# ---------------------------------------------------------------- the vectors


def write_transactions(run: HistoryRun) -> None:
    """Purchases of the articles 1, 2, 3, 5 in the 28 days before F2; none before F3 but F2's own.

    F2's anchor is day n of the processed data; a poison row on F3's anchor day must change nothing.
    """
    paths, preprocess = run.own.paths, run.own.preprocess
    write_processed_metadata(paths.processed_metadata_file,
                             build_processed_metadata(preprocess, {}))  # fmt: skip
    anchors = {week: (run.own.manifest.get(week).anchor - preprocess.day_zero).days
               for week in ("F2", "F3")}  # fmt: skip
    lines = [(article, anchors["F2"] - 1) for article in (1, 2, 3, 5)]
    lines += [(99, anchors["F3"])] * 5
    frame = pl.DataFrame(lines, schema={"article_idx": pl.Int32, "t_dat_day": pl.Int16},
                         orient="row")  # fmt: skip
    frame.write_parquet(paths.transactions_file)


def write_sources(run: HistoryRun, week: str, angles: tuple[float, ...]) -> None:
    """The four sources of a week: R12 at these angles, R6 and R5 the same every week."""
    schema = {"seed_idx": pl.Int32, "neighbor_idx": pl.Int32, "similarity": pl.Float32}
    folders = run.vectors(week)
    vectors_folder(folders["r6"], BEFORE, 1.0, 1.0)
    vectors_folder(folders["r12"], angles, 1.0, 1.0)
    vectors_folder(folders["r5"], BEFORE, 2.0, 5.0)
    neighbours = pl.DataFrame([(1, 2, 0.9), (2, 1, 0.9)], schema=schema, orient="row")
    folders["r4"].parent.mkdir(parents=True, exist_ok=True)
    commit(folders["r4"], {"neighbors.parquet": neighbours}, {})


def test_each_week_is_compared_with_the_week_before_it(tmp_path: Path) -> None:
    run = history_run(tmp_path)
    write_transactions(run)
    for week, angles in (("F1", BEFORE), ("F2", AFTER), ("F3", AFTER)):
        write_sources(run, week, angles)
    history.run_vectors(run)
    values = values_of(run, "vectors")
    # F2 against F1: one of four articles turned by 80 degrees. F3 against F2: nothing moved.
    turned = math.cos(math.radians(80.0))
    assert values[("F2", "item_cosine:r12")] == pytest.approx((3 + turned) / 4, abs=1e-6)
    assert values[("F3", "item_cosine:r12")] == pytest.approx(1.0)
    assert values[("F2", "item_cosine:r6")] == pytest.approx(1.0)
    assert values[("F3", "item_norm:r5")] == pytest.approx(2.0)
    rows = read_rows(run.table_file("vectors"), VALUE_TABLE_COLUMNS)
    assert {(row["week"], row["week_before"]) for row in rows} == {("F2", "F1"), ("F3", "F2")}
    assert len(rows) == 2 * 9 and not any(np.isnan(value) for value in values.values())
    # A table is written once.
    with pytest.raises(FileExistsError, match="written once"):
        history.run_vectors(run)
