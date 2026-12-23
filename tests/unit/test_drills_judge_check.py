"""The judge of drill 10 (hmrec.drills.judge_check): the parent's file under the update's name.

The drill is played on a copy of m5's smoke after its close half (m3's records under m5's names,
tests/unit/drill_example.py). The two checkpoints are real files of the chains' own savers: R6's
names T4, and in the place of R12's update stands one that names T3. The run's chain task and the
shard's task ask them through the tick's own check, so the failed records are the tick's.
"""

import json
from pathlib import Path

import pytest
from drill_example import (
    CLOSE_HALF,
    K_WORK,
    M5,
    PATHS,
    PREVIOUS,
    RELEASE,
    SHARDS,
    TICK,
    Play,
    change_rows,
    play,
)
from tick_v2_example import checkpoint_bytes

from hmrec.cloud_costs import V2_JOB_COLUMNS
from hmrec.data.folds import load_fold_manifest
from hmrec.drills.case import POINTER, read_record
from hmrec.drills.judge import judged_rows
from hmrec.drills.judge_check import CHAIN_TASK, SHARD_UNIT, refusal_of
from hmrec.drills.written import Originals, record_bytes, updates_parent
from hmrec.tick_v2.chain_weeks import checkpoint_file, require_checkpoint, require_finished
from hmrec.tick_v2.pointer import move_pointer
from hmrec.tick_v2.records import write_new_json

MANIFEST = load_fold_manifest(PATHS.fold_manifest_file)
CHAINS = {"c4-chain-r12": "r12", "c4-chain-r6": "r6"}
# The tasks of the run, in the order they started; the two after them are of other runs below.
STARTED = ("c1-ingest", "c3-samples", "c4-chain-r6", "c2-evaluate")


def copied(one: Play) -> None:
    """The drill's copies, with the parent's file in the update's place."""
    work = one.results_root / M5.control.records / M5.control.k_work
    for chain in ("r6", "r12"):  # the smoke's own files, which name T4
        file = checkpoint_file(work, chain, "T4")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(checkpoint_bytes(chain, "T4"))
    originals = Originals((one.results_root / M5.control.records,), one.folder / "fetched")
    chosen = updates_parent(one.drill, M5.for_drill("10"), originals)
    one.copy(chosen, placed=checkpoint_bytes("r12", "T3"))


def ask(one: Play, unit: str) -> None:
    """What a finished chain task asks before it is skipped; nothing for every other task."""
    if unit in CHAINS:
        require_finished(TICK, MANIFEST, (one.root(K_WORK), "K"), CHAINS[unit])


def stopped_run(one: Play, checked: bool = True) -> None:
    """run-1: guard, the finished close half, and the chain's task that asks its file.

    Args:
        one: The drill, copied.
        checked: False for images without the check (m3's): the chain's task is skipped.
    """
    chain = "FAILED" if checked else "SUCCEEDED"
    tasks = [("guard", "SUCCEEDED", "open: continues attempt 1"),
             *((task, "SUCCEEDED", "") for task in STARTED), (CHAIN_TASK, chain, "")]  # fmt: skip
    run = one.run("run-1", "FAILED" if checked else "SUCCEEDED", tasks)
    plan = one.guard(run)
    for number, unit in enumerate((*STARTED, CHAIN_TASK), start=1):
        status = one.unit(plan, unit, run, number,
                          recheck=(lambda u=unit: ask(one, u)) if checked else None)  # fmt: skip
        assert status == ("failed" if unit == CHAIN_TASK and checked else "skipped"), unit
    one.write_lines("1005")


def lone_shard(one: Play) -> None:
    """The o5-shard task as a job of its own: its first statement asks both files."""

    def shard() -> None:
        for chain in ("r6", "r12"):
            require_checkpoint(chain, checkpoint_file(one.root(K_WORK), chain, "T4"), "T4")
        raise AssertionError("the stale file was not refused")

    assert one.unit(one.plan("hand"), SHARD_UNIT, "hand", 90, shard) == "failed"
    one.write_lines("5001")


def job(number: str, cost: str) -> dict[str, str]:
    """One row of jobs.csv: a custom job, or a run's fee under the run's id in the records."""
    return {**dict.fromkeys(V2_JOB_COLUMNS, ""), "job_id": number, "cost_usd": cost}


def drill_10(tmp_path: Path, capsys: pytest.CaptureFixture[str],
             monkeypatch: pytest.MonkeyPatch) -> Play:  # fmt: skip
    """The drill as it should go, with its tables."""
    one = play(tmp_path, "10", capsys, monkeypatch)
    copied(one)
    stopped_run(one)
    lone_shard(one)
    one.table("jobs.csv", V2_JOB_COLUMNS, [
        *(job(f"1{number:03d}", "0.002") for number in range(6)), job("5001", "0.01"),
        job("9001", "0.03")])  # fmt: skip
    one.listings_after()
    one.write_alerts()
    return one


def failed(one: Play) -> list[str]:
    """The rows that did not pass."""
    return [row["row"] for row in judged_rows(one.case) if row["passed"] == "no"]


def said(one: Play, name: str) -> str:
    """What one row's judge says."""
    (row,) = [row for row in judged_rows(one.case) if row["row"] == name]
    return row["measured"]


def test_the_stale_file_stops_the_tick_and_every_row_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = drill_10(tmp_path, capsys, monkeypatch)
    rows = {row["row"]: row for row in judged_rows(one.case)}
    assert [name for name, row in rows.items() if row["passed"] == "no"] == []
    assert {name for name, row in rows.items() if row["passed"] == "reported"} == {
        "guard_after", "cost"}  # fmt: skip
    message = ("r12's checkpoint chains/r12/T4/T4.pt names the week T3, and the tick expects T4: "
               "nothing is computed from it")  # fmt: skip
    assert message in rows["stopped"]["measured"] and message in rows["shard_alone"]["measured"]
    assert refusal_of(M5.scan.checkpoints[0]) in message
    computed = rows["nothing_computed"]["measured"]
    assert "of the open half: []" in computed and "others: []" in computed
    # Four skipped tasks and two failed ones left rows; the failed tries a record each. A skipped
    # task writes no start record, and the shard's try is the only one that started its work.
    assert "6 rows of tries, 1 start records, 2 failed records" in computed
    assert rows["incidents"]["measured"].endswith(
        "['c4-chain-r12: opened', 'o5-shard-s01: opened']"
    )
    assert "continues attempt 1" in rows["guard_after"]["measured"]
    # Guard and five tasks at 0.002, and the fee: the shard's job is not the run's.
    assert rows["cost"]["measured"].endswith("6 jobs, 0.0420 USD with the run's fee")


def test_a_tick_without_the_check_fails_the_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # What m3's images did in drill 9b: the task was skipped, the open half ran and published.
    one = play(tmp_path, "10", capsys, monkeypatch)
    copied(one)
    stopped_run(one, checked=False)
    plan = one.plan("run")
    for number, unit in enumerate(("o1-base", "o5-shard-s01", "o8-publish"), start=20):
        assert one.unit(plan, unit, "run", number) == "done"
    tables = one.folder / "tables" / "runs.csv"
    change_rows(tables, lambda row: {**row, "task": "o8-publish"}
                if row["task"] == CHAIN_TASK else row)  # fmt: skip
    folder = one.root(K_WORK) / "prerank" / "S01"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "table.json").write_text("{}", encoding="utf-8")
    write_new_json(one.state.manifest_file(RELEASE), {"release": RELEASE, "state": "rehearsal"})
    move_pointer(one.state, RELEASE, "rehearsal", "run")
    one.table("jobs.csv", V2_JOB_COLUMNS, [job("9001", "0.03")])
    one.listings_after()
    one.write_alerts()
    assert failed(one) == ["stopped", "nothing_published", "nothing_computed", "shard_alone",
                           "untouched", "lines", "incidents"]  # fmt: skip
    assert "prerank/S01/table.json" in said(one, "nothing_computed")
    assert "names 2020-09-23-a1" in said(one, "nothing_published")


def test_a_run_that_stopped_for_another_reason_does_not_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = drill_10(tmp_path, capsys, monkeypatch)
    (record,) = one.root().glob("weeks/*/a1/.failed/c4-chain-r12.*.json")
    content = read_record(record)
    record.write_text(json.dumps({**content, "error": "the mount did not answer"}))
    assert failed(one) == ["stopped"]
    record.write_text(json.dumps(content), encoding="utf-8")
    # Two failed tries are not the one that the drill provokes.
    record.with_name("c4-chain-r12.again.json").write_text(json.dumps(content), encoding="utf-8")
    assert failed(one) == ["stopped"]


def test_a_step_failed_line_that_joined_an_open_incident_fails_the_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = drill_10(tmp_path, capsys, monkeypatch)
    table = one.folder / "tables" / f"alerts_{one.name}.csv"
    kept = table.read_bytes()
    change_rows(table, lambda row: {**row, "incident": "joined"}
                if row["unit"] == CHAIN_TASK else row)  # fmt: skip
    # The shard's line opened one, but the run's did not: the row asks for the run's.
    assert failed(one) == ["incidents"]
    table.write_bytes(kept)
    change_rows(table, lambda row: {**row, "note": ""} if row["unit"] == SHARD_UNIT else row)
    assert failed(one) == ["lines"]


def test_an_open_half_task_with_a_job_or_a_new_object_of_another_kind_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = drill_10(tmp_path, capsys, monkeypatch)
    listing = one.folder / "tables" / f"listing_{one.name}.after.csv"
    kept = listing.read_bytes()
    listing.unlink()
    extra = one.root() / "something.json"
    extra.write_text("{}", encoding="utf-8")
    one.listing("after")
    assert failed(one) == ["nothing_computed"]
    listing.write_bytes(kept)
    runs = one.folder / "tables" / "runs.csv"
    change_rows(runs, lambda row: {**row, "task": "o1-base"} if row["task"] == "c1-ingest" else row)
    assert failed(one) == ["nothing_computed"]
    # A task that was not triggered has no job, and counts as one that did not run.
    change_rows(runs, lambda row: {**row, "job_id": "", "status": "NOT_TRIGGERED"}
                if row["task"] == "o1-base" else row)  # fmt: skip
    assert failed(one) == []


def test_the_files_of_the_drill_name_the_parent_everywhere(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path, "10", capsys, monkeypatch)
    copied(one)
    parent = M5.scan.checkpoints[0]
    assert (parent.predicts, parent.after) == ("T4", "T3")
    record = read_record(one.root(K_WORK) / "chains/r12/T4.json")
    # The record of the update stays the update's own, but for the file it names.
    assert record["files"] == {"T4.pt": parent.sha256} == {"T4.pt": record["parent_sha256"]}
    task = read_record(one.root() / f"weeks/2020-09-23/a1/{CHAIN_TASK}/task.json")
    (named,) = [entry for entry in task["files"] if entry["key"].endswith("/T4.pt")]
    assert (named["sha256"], named["bytes"]) == (parent.sha256, 35286837)
    assert read_record(one.root() / POINTER)["release"] == PREVIOUS
    # guard finds the whole close half finished, whatever the file says: only the tasks ask it.
    plan = one.plan("before the run")
    assert plan.decision() == "open: continues attempt 1" and plan.shards == SHARDS
    assert plan.anchor is not None
    for unit in CLOSE_HALF:
        assert one.state.task_file(plan.anchor, 1, unit).exists(), unit


def test_a_config_that_names_another_parent_is_refused(tmp_path: Path) -> None:
    drill, settings = M5.drill("10"), M5.for_drill("10")
    record = tmp_path / settings.control.k_work / "chains/r12/T4.json"
    record.parent.mkdir(parents=True)
    record.write_bytes(record_bytes({"parent_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="the update started from 0000"):
        updates_parent(drill, settings, Originals((tmp_path,), tmp_path / "fetched"))
