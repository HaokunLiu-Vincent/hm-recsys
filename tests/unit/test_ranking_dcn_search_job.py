"""Tests for phase B's jobs on the tiny fake m0 state (v2-s4-m2; torch side).

hmrec.ranking.dcn_search_job, dcn_search_blends, dcn_search_context, dcn_search_records and
dcn_search_report, on ranking_dcn_search_fake's run: phase A's parts run first (the incumbent);
then the walk is followed part by part until phase B is finished, every part on the CPU with a
small model. The decisions follow from the fake's made-up labels, so the test checks what holds
whatever they are: the walk's order, the records of every candidate that ran, the ID's and the
histories' tables and checks, the vocabulary from the training rows only, the blends and the
decisions table. Nothing reads a real label.
"""

from pathlib import Path

import pytest
from ranking_dcn_search_fake import fake_search_dcn_run

from hmrec.csv_records import read_rows
from hmrec.preranking.search_job import local_copies
from hmrec.r6_search.records import output_record
from hmrec.ranking import dcn_search_blends, dcn_search_job
from hmrec.ranking.dcn_ids import build_vocabulary, training_articles
from hmrec.ranking.dcn_inputs import local_index
from hmrec.ranking.dcn_search_context import DcnSearchRun, search_book, search_status
from hmrec.ranking.dcn_search_plan import candidate_config, resolve
from hmrec.ranking.dcn_search_records import (
    CHECK_COLUMNS,
    DECISION_COLUMNS,
    HISTORY_COLUMNS,
    IDS_COLUMNS,
    table_file,
    training_run,
)
from hmrec.ranking.dcn_search_report import (
    blend_rows,
    cost_row,
    highest_blend,
    mean_row,
    overlap_mean,
    ran_candidates,
)
from hmrec.ranking.dcn_search_settings import BLENDS

TARGETS = ("V1", "V2", "V3", "V4")


def run_part(run: DcnSearchRun, name: str) -> None:
    """One part, as the job script runs it."""
    if name == BLENDS:
        dcn_search_blends.run_blends(run)
    else:
        dcn_search_job.run_search_part(run, name)


def walk_to_the_end(run: DcnSearchRun) -> list[str]:
    """Run every part the walk names until phase B is finished; return the groups in order."""
    groups = []
    for _ in range(10):
        status = search_status(run)
        if status.is_finished:
            return groups
        groups.append(status.group)
        for name in status.runnable:
            run_part(run, name)
    raise AssertionError("the walk did not finish")


def test_phase_b_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, _ = fake_search_dcn_run(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="not runnable"):
        dcn_search_job.run_search_part(run, "b2-a1-a2-V1")
    groups = walk_to_the_end(run)
    assert groups[:4] == ["b1", "middle", "a3-unit", "a3"] and groups[-1] == "blends"
    with pytest.raises(ValueError, match="not runnable"):
        dcn_search_job.run_search_part(run, "b1-V1")  # a finished part is not run again
    book = search_book(run)
    status = resolve(run.settings, book, run.rule)
    decisions = status.decisions
    assert decisions.final is not None
    # Every candidate that ran has every epoch of every seed measured on every target.
    ran = ran_candidates(run.settings, book, decisions)
    names = [item.name for item in ran]
    assert names[:7] == ["ref", "B1-e1", "B1-e3", "B2-lr0p0005", "A1-deep", "A2-id",
                         "A3-attention"]  # fmt: skip
    for item in ran[1:]:
        for run_name in item.runs:
            for target in TARGETS:
                assert book.points(run_name, target) == list(range(1, item.config.epochs + 1))
    assert candidate_config(run.settings, decisions, "B1-e3").epochs == 3
    # a3-unit trained A3's V1 seed 42, a3-V1 its seed 43.
    unit = output_record(run.paths.ranking_dcn_search_dir(training_run("A3-attention", 42), "V1"))
    assert "vocabulary.parquet" in unit["files"] and unit["config"]["attention"] is True
    # The ID: one row per candidate with the ID and target; A3's vocabulary is A2's.
    ids = read_rows(table_file(run.results, "dcn_search_ids", "b2-a1-a2-V1"), IDS_COLUMNS)
    assert [row["candidate"] for row in ids] == ["A2-id"]
    a3_ids = read_rows(table_file(run.results, "dcn_search_ids", "a3-V2"), IDS_COLUMNS)
    a2_v2 = book.ids[("A2-id", "V2")]
    assert a3_ids[0]["vocabulary_sha256"] == a2_v2["vocabulary_sha256"]
    for row in (*ids, *a3_ids):
        assert 0 <= float(row["unknown_panel_share"]) <= 1
        assert int(row["panel_positives"]) >= int(row["unknown_positives"])
    # The vocabulary comes from the training rows only (the four weeks before V1).
    with local_copies() as copies:
        index = local_index(run.dcn.m0, run.settings.phase_a.targets["V1"], 40, copies)
        expected = build_vocabulary(training_articles(index), run.settings.item_id.min_rows)
    assert book.ids[("A2-id", "V1")]["vocabulary_sha256"] == expected.sha256()
    # The histories: four training weeks and the target, each before its own anchor; customers
    # 1 and 11 never buy.
    history = read_rows(table_file(run.results, "dcn_search_history", "a3-V1"), HISTORY_COLUMNS)
    assert [row["week"] for row in history] == ["F1", "F2", "F3", "F4", "V1"]
    assert all(row["without_history"] == "2" for row in history)
    checks = read_rows(table_file(run.results, "dcn_search_checks", "a3-V3"), CHECK_COLUMNS)
    assert {"vocabulary", "histories", "prerank", "all_queries"} <= {row["check"] for row in checks}
    # The blends and the decisions.
    decisions_rows = read_rows(table_file(run.results, "dcn_search_decisions", BLENDS),
                               DECISION_COLUMNS)  # fmt: skip
    assert decisions_rows[-1]["stage"] == "selected"
    assert decisions_rows[-1]["candidate"] == decisions.final.name
    slices = run.dcn.slices
    for item in ran:
        assert mean_row(book, item, TARGETS, slices).pooled > 0
        assert len(blend_rows(book, item, TARGETS, slices)) == 3  # two seeds and their mean
        shared, identical = overlap_mean(book, item, run.settings)
        assert 0 <= shared <= 12 and 0 <= identical <= 1
        cost, parameters, seconds = cost_row(book, item, run.settings)
        assert cost > 0 and parameters > 0 and seconds > 0
    assert highest_blend(book, ran, TARGETS) is not None
    a2_parameters = int(book.timing[(training_run("A2-id", 42), "V1", 1)]["parameters"])
    b2_parameters = int(book.timing[(training_run("B2-lr0p0005", 42), "V1", 1)]["parameters"])
    vocabulary = int(book.ids[("A2-id", "V1")]["vocabulary_size"])
    assert a2_parameters > b2_parameters and vocabulary > 0
