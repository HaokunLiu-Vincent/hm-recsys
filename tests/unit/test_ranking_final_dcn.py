"""Tests for v2-s4-m3's DCNv2 parts, arms, lock-dcn and lock-blend on the fake states (torch side).

hmrec.ranking.final_dcn, final_arms, final_lock_blend, final_context and final_records. Phase B
runs to its end on ranking_dcn_search_fake's states first (m2's state); then m3's run
(ranking_final_fake: C stands in as phase B's B1-e3) trains the two added runs through phase B's
code into m3's state, the arms part writes the added runs' blends and every Top-12 overlap, and
the lock's DCNv2 and blend checks re-score and re-blend from the kept models. The LightGBM side is
made by copies of lgb600's kept scores (m1's final scores and lock-lgb's output). The decisions
follow the fake's made-up labels, so the walk's status is given here where a part needs it.
Nothing reads a real label.
"""

from pathlib import Path

import pytest
from ranking_dcn_search_fake import fake_search_dcn_run
from ranking_final_fake import fake_final_run

from hmrec.csv_records import read_rows
from hmrec.r6_search.records import commit_folder, output_record
from hmrec.ranking import dcn_search_blends, dcn_search_job, final_arms, final_dcn, final_lock_blend
from hmrec.ranking.dcn_records import lgb_run_name
from hmrec.ranking.dcn_search_context import DcnSearchRun, search_status
from hmrec.ranking.final_context import FinalRun
from hmrec.ranking.final_plan import FinalStatus
from hmrec.ranking.final_records import OVERLAP_COLUMNS, SUM_COLUMNS, table_file
from hmrec.ranking.final_settings import ARMS, LOCK_BLEND, LOCK_LGB
from hmrec.union_search.parts import part_files

TARGETS = ("V1", "V2", "V3", "V4")


def phase_b_to_the_end(run: DcnSearchRun) -> None:
    """Every part of phase B, as the walk names them."""
    for _ in range(10):
        status = search_status(run)
        if status.is_finished:
            return
        for name in status.runnable:
            if name == "blends":
                dcn_search_blends.run_blends(run)
            else:
                dcn_search_job.run_search_part(run, name)
    raise AssertionError("phase B did not finish")


def copy_kept(source: Path, target: Path, staging: Path, fields: dict) -> None:
    """Commit a copy of a kept scores' folder elsewhere (the parts only)."""
    staging.mkdir(parents=True)
    for path in part_files(source):
        (staging / path.name).write_bytes(path.read_bytes())
    commit_folder(staging, target, fields)


def runnable(name: str) -> FinalStatus:
    """A status that names one part as runnable (the fake's decisions are made-up)."""
    return FinalStatus((), (name,), False)


def lgb600_folder(run: FinalRun, target: str) -> Path:
    """lgb600's kept scores of the target in m2's (fake) state."""
    arm = run.phase_b.phase_a.lightgbm_arm
    return run.m2_paths.ranking_dcn_dir(lgb_run_name(arm.run, arm.trees), target)


def test_the_dcnv2_parts_arms_and_the_locks_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    search, answers = fake_search_dcn_run(tmp_path, monkeypatch)
    phase_b_to_the_end(search)
    run = fake_final_run(search.dcn, search.settings)
    for module in (final_dcn, final_arms, final_lock_blend):
        monkeypatch.setattr(module, "final_answers", lambda job, part, target: answers[target])
    # The added runs, through phase B's code, into m3's state; their vocabulary is phase B's A2's.
    for name in run.settings.parts_of("dcnv2"):
        final_dcn.run_dcnv2_part(run, name)
    ids = read_rows(table_file(run.results, "dcn_search_ids", "catt-V3"), ("candidate", "target",
                    "vocabulary_size", "vocabulary_sha256", "min_rows", "train_rows",
                    "rare_train_rows", "rare_train_share", "panel_rows", "unknown_panel_rows",
                    "unknown_panel_share", "panel_positives", "unknown_positives",
                    "unknown_positive_share"))  # fmt: skip
    a2 = output_record(search.paths.ranking_dcn_search_dir("A2-id-seed42", "V3"))
    assert ids[0]["vocabulary_sha256"] == a2["ids"][0]["vocabulary_sha256"]
    unit = output_record(run.paths.ranking_dcn_search_dir("C-attention-seed42", "V1"))
    assert unit["config"] == {"epochs": 3, "learning_rate": 0.001, "cross_layers": 2,
                              "item_id": True, "attention": True}  # fmt: skip
    # The arms part, with m1's final scores and the LightGBM parts made up.
    for target in TARGETS:
        for name in ("final-reference", "final-final"):
            copy_kept(lgb600_folder(run, target), run.m1_paths.ranking_search_dir(name, target),
                      tmp_path / "copies" / name / target, {"run": name})  # fmt: skip
    monkeypatch.setattr(final_arms, "final_status", lambda job: runnable(ARMS))
    final_arms.run_arms(run)
    overlap = read_rows(table_file(run.results, "final_overlap", ARMS), OVERLAP_COLUMNS)
    orders = {row["order"] for row in overlap}
    assert {"prerank", "rrf", "m1-reference-500", "S2-f1-400", "B1-e1-seed42",
            "blend-B1-e3-seed43", "C-id-seed42", "blend-C-attention-seed43"} <= orders  # fmt: skip
    for row in overlap:
        assert 0 <= int(row["overlap_sum"]) <= 12 * int(row["queries"])
        if row["order"] == "S2-f1-400":  # a copy of lgb600's scores: the same lists everywhere
            assert row["identical_queries"] == row["queries"]
    blends = read_rows(table_file(run.results, "final_sums", ARMS), SUM_COLUMNS)
    assert {row["run"] for row in blends} == {"blend-C-id-seed42", "blend-C-id-seed43",
                                              "blend-C-attention-seed42",
                                              "blend-C-attention-seed43"}  # fmt: skip
    # lock-dcn: C's stand-in re-scored from its kept models equals its record (the CPU: exactly).
    lock = {"serve": "blend", "blend": {"weights": [0.5, 0.5]},
            "check": {"dcn_sum_tolerance": 1e-5}, "dcnv2": {"seed": 42, "models": {}}}  # fmt: skip
    for target in TARGETS:
        folder = run.m2_paths.ranking_dcn_search_dir("B1-e3-seed42", target)
        lock["dcnv2"]["models"][target] = {
            "key": f"key/{target}",
            "sha256": output_record(folder)["files"]["model.pt"],
        }
        final_dcn.lock_dcn_target(run, target, lock)
        record = output_record(run.paths.ranking_final_dir("lock-dcn", target))
        details = {row["check"]: row["detail"] for row in record["checks"]}
        assert details["record"].startswith("within 0 of B1-e3-seed42")
        assert details["scores"].endswith(" 0")
    # lock-blend: from lock-lgb's output (lgb600's scores) and lock-dcn's, the blend equals phase
    # B's record of blend-B1-e3-seed42, and the served Top-12 is written once.
    lgb_rows = read_rows(table_file(run.m2_paths.state_root / "results", "dcn_sums", "lgb600"),
                         SUM_COLUMNS)  # fmt: skip
    for target in TARGETS:
        copy_kept(lgb600_folder(run, target), run.paths.ranking_final_dir(LOCK_LGB, target),
                  tmp_path / "copies" / "lock-lgb" / target,
                  {"sums": [row for row in lgb_rows if row["target"] == target]})  # fmt: skip
        final_lock_blend.blend_target_lock(run, target, lock)
    top = output_record(run.paths.ranking_final_dir(LOCK_BLEND, "V2"))
    assert top["serve"] == "blend" and [row["check"] for row in top["checks"]] == [
        "blend", "lightgbm", "served"]  # fmt: skip
