"""The judge of m5's smoke (hmrec.drills.judge_smoke), on a smoke that went as it should.

Its states are m3's committed records under m5's names, with what m5's code adds: the count of the
tensors that an update changed, and the week that each file names in the release check `chains`. The
cloud comparison's table holds the real rows of hmrec.tick_v2.compare_smoke, made on the small
states of its own tests (five customers), so its counts are theirs.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from drill_example import (
    M5,
    PATHS,
    PREVIOUS,
    RELEASE,
    SETTINGS,
    SMOKE_RECORDS,
    Play,
    change_rows,
    copy_records,
    under_m5s_names,
)
from test_tick_v2_compare_smoke import ON, ORDERS, OWN, made
from tick_v2_example import MANIFEST, pipeline_state

from hmrec.csv_records import append_rows
from hmrec.drills.case import K_WORK, T4_WORK, read_record, read_table
from hmrec.drills.judge import judged_rows
from hmrec.drills.judge_smoke import (
    CHAINS,
    CLOUD_TABLE,
    LISTS,
    M3S_REPEAT,
    OWN_WEEK,
    SCORES,
    TENSORS,
    weeks_closed,
)
from hmrec.structured_logs import ALERT_NOTE_VARIABLE
from hmrec.tick_v2 import compare_smoke
from hmrec.tick_v2.alerts import SCORE_SOURCE_FLAG, emit_tick_alert
from hmrec.tick_v2.chain_weeks import says_week
from hmrec.tick_v2.compare import write_acceptance
from hmrec.tick_v2.settings import file_sha256
from hmrec.tick_v2.view import tick_manifest, window_of

RULES = ("runs", "releases", "own_weeks", "tensors", "label_reads")


@dataclass
class Smoke(Play):
    """The smoke, played: it has no copy, no doctored file and no note."""

    def verdicts(self) -> dict[str, str]:
        """Row -> yes, no or reported."""
        return {row["row"]: row["passed"] for row in judged_rows(self.case)}

    def failed(self) -> list[str]:
        """The rows that did not pass."""
        return [name for name, word in self.verdicts().items() if word == "no"]

    def said(self, name: str) -> str:
        """What one row's judge says."""
        (row,) = [row for row in judged_rows(self.case) if row["row"] == name]
        return row["measured"]


def as_m5_writes_it(state: Path, work: Path) -> None:
    """What m5's code writes beside m3's: the check's text, and the count of changed tensors."""

    def named(row: dict[str, str]) -> dict[str, str]:
        if row["check"] != "chains":
            return row
        week = "T3" if row["release"] == PREVIOUS else "T4"
        said = "; ".join(says_week(chain, week, week) for chain in ("r6", "r12"))
        return {**row, "detail": f"{said}; {row['detail']}"}

    change_rows(state / "results" / "release_checks.csv", named)
    for chain, tensors in (("r12", 18), ("r6", 19)):
        record = work / f"chains/{chain}/T4.json"
        counts = {"differing": tensors, "total": tensors}
        record.write_text(json.dumps({**read_record(record), "changed_tensors": counts}))


def smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str],
          monkeypatch: pytest.MonkeyPatch) -> Smoke:  # fmt: skip
    """m5's smoke as it should end, with its tables."""
    monkeypatch.delenv(ALERT_NOTE_VARIABLE, raising=False)
    one = Smoke("smoke", tmp_path, capsys, settings=M5.for_drill("smoke"))
    theirs = SETTINGS.control
    for old, suffix in ((theirs.pipeline, ""), (theirs.t4_work, T4_WORK),
                        (theirs.k_work, K_WORK)):  # fmt: skip
        under_m5s_names(SMOKE_RECORDS / old, one.root(suffix))
    one.root("-boot").mkdir(parents=True)
    as_m5_writes_it(one.root(), one.root(K_WORK))
    # The pointer names the manifest by its sha256, which the new names changed.
    manifest = one.state.manifest_file(RELEASE)
    pointer = read_record(one.state.pointer_file)
    one.state.pointer_file.write_text(
        json.dumps({**pointer, "manifest_sha256": file_sha256(manifest)}), encoding="utf-8"
    )
    made(tmp_path / "cloud")
    write_acceptance(one.state, compare_smoke.PART, compare_smoke.smoke_rows(
        ON, MANIFEST, pipeline_state(tmp_path / "cloud", OWN), ORDERS))  # fmt: skip
    for run_name in ("t4", "k"):
        one.run(run_name, "SUCCEEDED", [("guard", "SUCCEEDED", "open: opened attempt 1"),
                                        ("o8-publish", "SUCCEEDED", "")])  # fmt: skip
    emit_tick_alert(SCORE_SOURCE_FLAG, "flag: above 0.1", {
        "anchor": "2020-09-23", "signal": "psi:icf_pair_score", "value": 0.2053})  # fmt: skip
    one.write_lines("2002")
    one.write_alerts()
    return one


def test_the_names_of_the_cloud_rows_are_the_comparisons_own() -> None:
    assert f"acceptance_{compare_smoke.PART}.csv" == CLOUD_TABLE
    assert (OWN_WEEK, M3S_REPEAT) == (compare_smoke.OWN_WEEK, compare_smoke.M3S_REPEAT)


def test_a_tick_closes_the_last_week_of_its_window(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = Smoke("smoke", tmp_path, capsys, settings=M5.for_drill("smoke")).case
    for week, closed in weeks_closed(case).items():
        assert window_of(tick_manifest(case.tick, MANIFEST, week), week)[-1] == closed


def test_a_smoke_that_computes_what_m3s_did_passes_every_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = smoke(tmp_path, capsys, monkeypatch)
    rows = {row["row"]: row for row in judged_rows(one.case)}
    assert {name for name, row in rows.items() if row["passed"] == "yes"} == set(RULES)
    assert {row["passed"] for name, row in rows.items() if name not in RULES} == {"reported"}
    said = {name: row["measured"] for name, row in rows.items()}
    assert said["runs"] == "t4: SUCCEEDED, failed tasks: []; k: SUCCEEDED, failed tasks: []"
    assert "2020-09-16-a1: rehearsal, 14 checks of m3's 14, failed: []" in said["releases"]
    assert "r12's file names T3, expected T3" in said["releases"]
    assert said["label_reads"] == (
        "rows of the K attempt: c2-evaluate 2, c3-samples 1, chain_r12 1, chain_r6 1; problems: []"
    )
    repeat = "m3's repeat of K: 2 of 2 folders equal"
    assert said["models"].count("2 of 2 folders equal") == 3 and said["models"].endswith(repeat)
    # The T4 attempt has 116 folders. A GPU made 18 (two checkpoints, C, three kinds for each of the
    # five shards), and 7 have rows of their own (two models, five LightGBM lists). The K attempt
    # has 133: the same 25, and the two GPU orders that c3-samples moved for T4.
    assert "T4: 91 of 91 folders equal" in said["cpu_folders"]
    assert "K: 106 of 106 folders equal" in said["cpu_folders"]
    assert "kinds that no list names: []" in said["cpu_folders"]
    assert said["trained"] == (
        "r12: 18 of 18 tensors differ from the parent's; r6: 19 of 19 tensors differ from the "
        "parent's"
    )
    assert said["inputs"].count("equal to m3's: True") == 2
    assert said["values"] == "67 of 67 values equal; in one of the two only: 0"
    assert (
        "score_source_flag psi:icf_pair_score 0.2053 at 2020-09-23, incident opened"
        in (said["lines"])
    )
    for text in (TENSORS, SCORES):
        assert said["dcnv2"].count(f"{text}: ") == 3
    assert said["blend_lists"].count(LISTS.format(order="blend")) == 3


def test_a_failed_task_a_check_that_names_no_week_and_another_pointer_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = smoke(tmp_path, capsys, monkeypatch)
    runs = one.folder / "tables" / "runs.csv"
    before = runs.read_bytes()
    change_rows(runs, lambda row: {**row, "status": "FAILED"} if row["task"] == "guard" else row)
    assert one.failed() == ["runs"]
    runs.write_bytes(before)
    checks = one.state.results / "release_checks.csv"
    kept = checks.read_bytes()
    # What m3's images said of the same release: a check that passed and names no week.
    change_rows(checks, lambda row: {**row, "detail": row["detail"].replace("names T4", "names T3")}
                if row["release"] == RELEASE else row)  # fmt: skip
    assert one.failed() == ["releases"]
    checks.write_bytes(kept)
    change_rows(checks, lambda row: None if row["check"] == "trace" else row)
    assert one.failed() == ["releases"]
    checks.write_bytes(kept)
    pointer = read_record(one.state.pointer_file)
    one.state.pointer_file.write_text(json.dumps({**pointer, "release": PREVIOUS}))
    assert one.failed() == ["releases"]


def test_a_cloud_row_that_failed_or_is_missing_fails_its_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = smoke(tmp_path, capsys, monkeypatch)
    table = one.state.results / CLOUD_TABLE
    kept = table.read_bytes()
    for name, rule in ((OWN_WEEK, "own_weeks"), ("r12", "tensors"), ("r6", "tensors")):
        change_rows(table, lambda row, n=name: {**row, "passed": "no"} if row["row"] == n else row)
        assert one.failed() == [rule]
        table.write_bytes(kept)
    first = read_table(table)[0]
    assert first["row"] in CHAINS
    change_rows(table, lambda row: None if row == first else row)
    assert one.failed() == ["tensors"]


def test_the_label_reads_are_m3s_and_a_failed_try_may_have_left_its_first_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = smoke(tmp_path, capsys, monkeypatch)
    results = one.root(K_WORK) / "results"
    table = results / "label_access_c2-evaluate.csv"
    kept, rows = table.read_bytes(), read_table(table)
    # A first try stopped after its first read, hours before the one that finished.
    earlier = {**rows[0], "run_id": "c2-evaluate-20201223T010000Z",
               "recorded_at": "2020-12-23T01:00:00"}  # fmt: skip
    table.unlink()
    append_rows(table, tuple(rows[0]), [earlier, *rows])
    assert one.failed() == []
    table.write_bytes(kept)
    # A read more than m3's, a read recorded after the task ended, and one of another purpose.
    for change in ({"run_id": rows[0]["run_id"]}, {"recorded_at": "2030-01-01T00:00:00"},
                   {"purpose": "something else"}):  # fmt: skip
        if "run_id" in change:
            append_rows(table, tuple(rows[0]), [rows[0]])
        else:
            change_rows(table, lambda row, c=change: {**row, **c})
        assert one.failed() == ["label_reads"], change
        table.write_bytes(kept)
    # A table in another state of the smoke: the T4 tick may read no label.
    copy_records(results, one.root(T4_WORK) / "results", lambda key: key == table.name)
    assert one.failed() == ["label_reads"]
    (one.root(T4_WORK) / "results" / table.name).unlink()
    (one.root("-boot")).rmdir()  # a state that was not downloaded says nothing
    with pytest.raises(FileNotFoundError, match="no downloaded records"):
        one.failed()


def test_what_differs_is_named_and_judged_by_no_reported_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = smoke(tmp_path, capsys, monkeypatch)
    record = one.root(K_WORK) / "search" / "K" / "r5_factors.json"
    content = read_record(record)
    files = {name: "0" * 64 for name in content["files"]}
    record.write_text(json.dumps({**content, "files": files}), encoding="utf-8")
    values = one.root(K_WORK) / "results" / "tick_values.csv"
    first = read_table(values)[0]
    change_rows(values, lambda row: {**row, "value": repr(1.25 * float(row["value"]))}
                if row == first else row)  # fmt: skip
    assert one.failed() == []
    assert "different: search/K/r5_factors; m3's repeat of K: " in one.said("cpu_folders")
    assert "66 of 67 values equal" in one.said("values")
    assert "the largest relative difference 0.25" in one.said("values")


def test_the_control_is_m3s_committed_smoke(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = Smoke("smoke", tmp_path, capsys, settings=M5.for_drill("smoke")).case
    assert case.results_root == PATHS.results_root
    assert case.control("", case.settings.control.k_work).is_dir()
