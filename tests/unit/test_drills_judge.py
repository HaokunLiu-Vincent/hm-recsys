"""The judges of the drills (hmrec.drills.judge): each drill played well, then with one thing wrong.

The plays are tests/unit/drill_example.py's: the copies, the units, the refusals, the pointer's
moves and the alert lines are made by the tick's own code on the smoke's committed records.
"""

import json
import shutil
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import polars as pl
import pytest
import yaml
from drill_example import (
    CLOSE_HALF,
    FIRST_LINE,
    K_WORK,
    PATHS,
    PIPELINE_RECORDS,
    PREVIOUS,
    RELEASE,
    SETTINGS,
    SHARDS,
    SMOKE_RECORDS,
    TICK,
    Play,
    change_rows,
    copy_records,
    listed,
    play,
    smoke_checks,
)
from tick_v2_example import commit

from hmrec.cloud_costs import V2_JOB_COLUMNS, load_v2_cloud_config
from hmrec.config import load_preprocess_config
from hmrec.csv_records import append_rows
from hmrec.drills.case import POINTER, read_record, read_table
from hmrec.drills.judge import JUDGES, judged_rows
from hmrec.drills.judge_moves import DIGEST_COLUMNS, OPENING_ROWS, digest_row
from hmrec.drills.judge_ticks import GPU_FOLDERS, R12_SIGNALS, signal_rows
from hmrec.drills.scan import SIGNALS, choose, scan_row
from hmrec.drills.watch import NO_RELEASE, NOT_ASKED, OPENING_COLUMNS, WATCH_COLUMNS
from hmrec.drills.written import Chosen
from hmrec.recall_diagnosis.context import V2Process
from hmrec.serving_v2.store import FAILED, ReleaseStore
from hmrec.structured_logs import ALERT_NOTE_VARIABLE, INPUT_CHECK_FAILED, emit_alert
from hmrec.tick_v2.alerts import RELEASE_DEGRADED, SCORE_SOURCE_FLAG, emit_tick_alert
from hmrec.tick_v2.compare import ACCEPTANCE_COLUMNS
from hmrec.tick_v2.inputs import input_check
from hmrec.tick_v2.job import TaskContext
from hmrec.tick_v2.job_signals import record, tick_costs
from hmrec.tick_v2.monitoring import MONITORING_COLUMNS, NOTHING, Signal, write_signals
from hmrec.tick_v2.pointer import Who, withdraw
from hmrec.tick_v2.publish import PublishInputs, move_pointer, record_checks, refuse
from hmrec.tick_v2.records import write_new_json
from hmrec.tick_v2.release import Check
from hmrec.tick_v2.rules import earlier_weeks, emit_quality_alerts, read_rules
from hmrec.tick_v2.rules import judged as judged_signals
from hmrec.tick_v2.score_limits import read_limits
from hmrec.tick_v2.score_sources import read_definitions
from hmrec.tick_v2.task import InjectedFailure, stopped_record, write_start
from hmrec.tick_v2.tries import complete_tries
from hmrec.tick_v2.view import TickView

DAY_ZERO = load_preprocess_config(PATHS.preprocess_config_file).day_zero
SERVICE_COLUMNS = ("position", "kind", "passed", "http_status", "detail")


def judged(one: Play) -> dict[str, str]:
    """Row -> yes, no or reported, after the drill's tables were written."""
    return {row["row"]: row["passed"] for row in judged_rows(one.case)}


def not_passed(one: Play) -> list[str]:
    """The rows that did not pass."""
    return [name for name, word in judged(one).items() if word == "no"]


def measured(one: Play, name: str) -> str:
    """What one row's judge says."""
    (row,) = [row for row in judged_rows(one.case) if row["row"] == name]
    return row["measured"]


def test_every_drill_has_a_judge() -> None:
    assert set(JUDGES) == set(SETTINGS.drills)


# ---------------------------------------------------------------- 3, 4, 9a: a refused publish


def refused_publish(one: Play, check: str) -> None:
    """o8-publish refuses the copied K release by one check, as job.run_task would run it."""
    plan = one.plan("hand")  # a hand job of one task: no guard runs in the cloud
    case, checks = one.case, smoke_checks()

    def publish() -> None:
        found = [Check(row.name, row.name != check, row.detail) for row in checks]
        record_checks(one.state, RELEASE, found)
        failed = [row.name for row in found if not row.passed]
        inputs = PublishInputs(TICK, one.name, one.state, plan, one.identity("hand"), "blend",
                               one.folder, PATHS.project_root)  # fmt: skip
        refuse(inputs, RELEASE, failed)
        row = read_table(SMOKE_RECORDS / "s6m3-smoke/results/monitoring.csv")[-1]
        append_rows(one.state.results / "monitoring.csv", MONITORING_COLUMNS, [row])
        raise RuntimeError("the release was refused")

    assert one.unit(plan, "o8-publish", "hand", 1, publish) == "failed"
    one.write_lines("501")
    one.listings_after()
    assert case.name == one.name


@pytest.mark.parametrize("key", ["4", "9a"])
def test_a_refused_publish_passes_every_row(
    key: str, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path, key, capsys, monkeypatch)
    one.copy()
    refused_publish(one, str(one.case.drill.raw["refused_by"]))
    one.write_alerts()
    assert not_passed(one) == []
    assert "['publish_refused', 'step_failed']" not in measured(one, "lines")
    assert "publish_refused at 2026-12-24T01:01:00; step_failed at" in measured(one, "lines")
    assert "20 s after its entry" in measured(one, "incidents")
    assert "2 open" not in measured(one, "closed") and "attempt 2" in measured(one, "closed")


def test_the_rows_of_a_refused_publish_that_went_wrong(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path, "4", capsys, monkeypatch)
    one.copy()
    refused_publish(one, "trace")  # the wrong check refuses
    changed = one.root(K_WORK) / "final_test" / "top12-blend" / "S01.json"
    changed.write_text("{}", encoding="utf-8")  # an object of the copy was replaced
    move_pointer(one.state, PREVIOUS, "rehearsal", "somebody")  # and the pointer was written
    (one.root("") / "releases" / RELEASE).mkdir()
    (one.root("") / "releases" / RELEASE / "manifest.json").write_text("{}", encoding="utf-8")
    for suffix in ("", K_WORK, "-boot"):
        name = f"listing_{one.name}{suffix}.after.csv"
        (tmp_path / "tables" / name).unlink()
        one.listing("after", suffix)
    one.incidents.clear()
    one.write_alerts()
    assert set(not_passed(one)) == {
        "refused_by", "pointer", "no_release", "closed", "incidents", "untouched"
    }  # fmt: skip


def test_a_line_without_the_note_fails_the_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path, "9a", capsys, monkeypatch)
    one.copy()
    monkeypatch.setenv("HMREC_ALERT_NOTE", "")
    refused_publish(one, "trace")
    one.write_alerts()
    assert not_passed(one) == ["lines"]


# ---------------------------------------------------------------- tick_cost, on made-up tries


def dear_tick(one: Play) -> None:
    """o8-publish adds up every try of the copied K tick by the tick's own code, then publishes."""
    plan = one.plan("hand")
    context = TaskContext(PATHS, cast(V2Process, None), TICK, one.name, one.state, one.folder,
                          one.identity("hand"))  # fmt: skip
    prices = load_v2_cloud_config(PATHS.v2_cloud_config_file)

    def publish() -> None:
        signals = tick_costs(context, cast(TickView, SimpleNamespace(prices=prices)), plan)
        record(context, plan, "full-customer", signals)
        record_checks(one.state, RELEASE, smoke_checks())
        smoke = SMOKE_RECORDS / "s6m3-smoke" / "releases" / RELEASE / "manifest.json"
        write_new_json(one.state.manifest_file(RELEASE), read_record(smoke))
        move_pointer(one.state, RELEASE, "rehearsal", "hand")

    assert one.unit(plan, "o8-publish", "hand", 1, publish) == "done"
    one.write_lines("501")
    one.listings_after()
    one.write_alerts()


def test_the_made_up_tries_raise_tick_cost_and_the_release_is_published(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path / "both", "cost", capsys, monkeypatch)
    one.copy()
    dear_tick(one)
    assert not_passed(one) == []
    # 0.7395 at the smoke's publish, 45 minutes of each machine, and one more run's fee.
    assert measured(one, "cost") == (
        "1.9860 USD with the made-up tries of ['o3-lgb', 'o4-dcn'], the smoke's 0.7395, the worst "
        "case 1.4488; raised: alert tick_cost: above the worst 1.4488 USD"
    )
    assert "14 checks, failed: []" in measured(one, "published")
    # One made-up try alone stays below the worst case; and a release that a check did not pass.
    less = play(tmp_path / "one", "cost", capsys, monkeypatch)
    less.copy()
    (row_file,) = less.path_of_rows_like("*.o4-dcn-2.killed.csv")
    row_file.unlink()
    dear_tick(less)
    checks = less.state.results / "release_checks.csv"
    change_rows(checks, lambda row: {**row, "passed": str(row["check"] != "trace")})
    assert not_passed(less) == ["cost", "lines", "incidents", "published"]


# ---------------------------------------------------------------- 2 and 2b: a degraded release


def degraded_release(one: Play, task: str, unit: str) -> None:
    """The K tick whose DCNv2 task failed: a degraded release, published."""
    run = one.run("run-1", "FAILED", [
        ("guard", "SUCCEEDED", "open: continues attempt 1"), (task, "FAILED", ""),
        ("o6-dcn", "NOT_TRIGGERED", ""), ("o7-decide", "SUCCEEDED", "lightgbm"),
        ("o8-publish", "SUCCEEDED", ""),
    ][: 5 if task != "o6-dcn" else None])  # fmt: skip
    plan = one.guard(run)
    for number, close in enumerate(CLOSE_HALF):
        assert one.unit(plan, close, run, 10 + number) == "skipped"

    def fail() -> None:
        raise InjectedFailure("on purpose")

    one.unit(plan, unit, run, 20, fail)
    one.write_lines("1001")
    alone = one.root(K_WORK) / "final_test" / "top12-lightgbm-alone"
    if task == "o4-dcn":  # the run makes every shard; in the second form only S03's o6-dcn runs
        smoke = SMOKE_RECORDS / f"s6m3-smoke{K_WORK}" / "final_test" / "top12-lightgbm-alone"
        alone.mkdir(parents=True, exist_ok=True)
        for shard in SHARDS:
            shutil.copyfile(smoke / f"{shard}.json", alone / f"{shard}.json")
    assert {path.stem for path in alone.glob("S*.json")} == set(SHARDS)
    checks = [Check(row.name, True, "served lightgbm; the lock: blend, alternative lightgbm")
              if row.name == "ranker" else row for row in smoke_checks()]  # fmt: skip
    record_checks(one.state, RELEASE, checks)
    manifest = read_record(SMOKE_RECORDS / "s6m3-smoke" / "releases" / RELEASE / "manifest.json")
    shards = [{**shard, "served_top12_record_sha256": shard["lightgbm_alone_record_sha256"]}
              for shard in manifest["shards"]]  # fmt: skip
    changed = {"state": "degraded", "ranker_served": "lightgbm", "shards": shards}
    write_new_json(one.state.manifest_file(RELEASE), {**manifest, **changed})
    move_pointer(one.state, RELEASE, "degraded", run)
    emit_tick_alert(RELEASE_DEGRADED, "published without DCNv2", {"release": RELEASE, "run": run})
    one.write_lines("1002")
    rows = [{"position": str(number), "kind": "known", "passed": "True", "http_status": "200",
             "detail": "as expected"} for number in range(3)]  # fmt: skip
    one.table(f"service_check_{one.name}.csv", SERVICE_COLUMNS, rows)
    one.listings_after()
    one.write_alerts()


@pytest.mark.parametrize(("key", "number", "task", "unit"), [
    ("2", 1, "o4-dcn", "o4-dcn"), ("2b", 3, "o6-dcn", "o6-dcn-s03"),
])  # fmt: skip
def test_a_degraded_release_passes_every_row(
    key: str, number: int, task: str, unit: str, tmp_path: Path,
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    one = play(tmp_path, key, capsys, monkeypatch, number)
    one.copy()
    degraded_release(one, task, unit)
    assert not_passed(one) == []
    assert "5 folders, 15 files" in measured(one, "lists")


def test_a_tick_that_stopped_before_its_publish_fails_every_row_of_a_release(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # What the second form's first try did (state s6m4-drill-2-r2): its copy had left out S03's
    # LightGBM order, so o7-decide answered "stop" and the publish was not triggered.
    one = play(tmp_path, "2b", capsys, monkeypatch, 2)
    one.copy()
    alone = one.root(K_WORK) / "final_test" / "top12-lightgbm-alone"
    assert {path.stem for path in alone.glob("S*.json")} == set(SHARDS) - {"S03"}
    run = one.run("run-1", "FAILED", [
        ("guard", "SUCCEEDED", "open: continues attempt 1"), ("o6-dcn", "FAILED", ""),
        ("o7-decide", "SUCCEEDED", "stop"), ("o8-publish", "NOT_TRIGGERED", ""),
    ])  # fmt: skip
    plan = one.guard(run)
    for number, close in enumerate(CLOSE_HALF):
        assert one.unit(plan, close, run, 10 + number) == "skipped"

    def fail() -> None:
        raise InjectedFailure("on purpose")

    one.unit(plan, "o6-dcn-s03", run, 20, fail)
    one.write_lines("1001")
    one.listings_after()
    one.write_alerts()
    assert not_passed(one) == ["failed_run", "decided", "released", "checks", "lists", "lines",
                               "incidents", "service"]  # fmt: skip
    assert "the pointer still names 2020-09-16-a1" in measured(one, "released")
    assert "no manifest" in measured(one, "failed_run")


def test_the_rows_of_a_degraded_release_that_went_wrong(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path, "2", capsys, monkeypatch)
    one.copy()
    degraded_release(one, "o4-dcn", "o4-dcn")
    # Another list in one shard: its record is not the smoke's, nor the one the manifest names.
    record = one.root(K_WORK) / "final_test" / "top12-lightgbm-alone" / "S02.json"
    content = read_record(record)
    record.unlink()
    files = {**content["files"], next(iter(content["files"])): "0" * 64}
    write_new_json(record, {**content, "files": files})
    # A finished task of the copy ran again, and an answer of the service was another list's.
    (row_file,) = one.path_of_rows("c3-samples", "skipped")
    change_rows(row_file, lambda row: {**row, "status": "done"})
    change_rows(tmp_path / "tables" / f"service_check_{one.name}.csv",
                lambda row: {**row, "passed": "False", "detail": "articles"})  # fmt: skip
    assert not_passed(one) == ["lists", "close_kept", "service"]


# ---------------------------------------------------------------- 1: the input check stops a tick


def small_transactions(last_day: int) -> pl.LazyFrame:
    """Two purchase lines a day over the five weeks before T4's anchor, up to `last_day`."""
    anchor = (date(2020, 9, 16) - DAY_ZERO).days
    days = [day for day in range(anchor - 35, anchor) if day <= last_day for _ in range(2)]
    return pl.LazyFrame({"t_dat_day": pl.Series(days, dtype=pl.Int16)})


def failing_tick(one: Play, monkeypatch: pytest.MonkeyPatch) -> None:
    """Drill 1: c1-ingest stops on the cut file; the resume reads the real one, then is stopped."""
    for suffix in ("", "-20200916-a1"):
        one.root(suffix).mkdir(parents=True)
    run = one.run("run-1", "FAILED", [("guard", "SUCCEEDED", "open: opened attempt 1"),
                                      ("c1-ingest", "FAILED", ""),
                                      ("o1-base", "NOT_TRIGGERED", "")])  # fmt: skip
    plan = one.guard(run)

    def check(last: date) -> None:
        found = input_check(small_transactions((last - DAY_ZERO).days), date(2020, 9, 16),
                            DAY_ZERO, (0.5, 2.0))  # fmt: skip
        if not found.passed:
            detail = f"c1-ingest's input check failed: {found.detail}"
            emit_alert(INPUT_CHECK_FAILED, detail, {"anchor": "2020-09-16", "attempt": 1})
            raise ValueError(detail)

    assert one.unit(plan, "c1-ingest", run, 1, lambda: check(date(2020, 9, 10))) == "failed"
    one.write_lines("1001")
    one.listing("run-1")
    one.listing("run-1", "-20200916-a1")
    run = one.run("run-2", "CANCELLED", [("guard", "SUCCEEDED", "open: continues attempt 1"),
                                         ("c1-ingest", "SUCCEEDED", ""),
                                         ("o1-base", "CANCELLED", "")])  # fmt: skip
    plan = one.guard(run)
    assert one.unit(plan, "c1-ingest", run, 2, lambda: check(date(2020, 9, 15))) == "done"
    record = "inputs/inputs.json"
    copy_records(SMOKE_RECORDS / "s6m3-smoke-20200916-a1", one.root("-20200916-a1"),
                 lambda key: key == record)  # fmt: skip
    # The platform asks o1-base to stop: its line is written after the resume began.
    write_start(one.context(plan, "o1-base", run, 3))
    stopped_record(one.context(plan, "o1-base", run, 3), 5.0)
    one.write_lines("2002")
    one.write_alerts()


def test_drill_1_as_it_should_go_and_with_a_kept_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path, "1", capsys, monkeypatch)
    failing_tick(one, monkeypatch)
    assert not_passed(one) == []
    assert "the new week holds 4 lines, 0.286 of the 4 weeks' mean 14.0" in measured(one, "check")
    assert "['step_failed']" in measured(one, "cancelled")
    # An output of the refused file was kept, and the resume opened a second attempt.
    listing = tmp_path / "tables" / f"listing_{one.name}-20200916-a1.run-1.csv"
    listing.unlink()
    one.listing("run-1", "-20200916-a1")
    again = "open: opened attempt 1"
    change_rows(one.state.results / "ticks.csv", lambda row: {**row, "decision": again})
    assert not_passed(one) == ["nothing_kept", "resumed"]


# ---------------------------------------------------------------- 6: a quality alert


def evaluated_again(one: Play) -> None:
    """c2-evaluate judges the smoke's committed values against the made-up history."""
    plan = one.plan("hand")
    rows = [row for row in read_table(SMOKE_RECORDS / "s6m3-smoke/results/monitoring.csv")
            if (row["anchor"], row["mode"]) == ("2020-09-23", "buyers")]  # fmt: skip
    raw = yaml.safe_load(PATHS.tick_monitoring_config_file.read_text(encoding="utf-8"))

    def judge() -> None:
        signals = [Signal(row["layer"], row["signal"], float(row["value"]), (), NOTHING)
                   for row in rows]  # fmt: skip
        past = earlier_weeks(one.state.results, "buyers", date(2020, 9, 23))
        found = judged_signals(signals, past, read_rules(raw, 0.1))
        tick = {"anchor": "2020-09-23", "week": "K", "mode": "buyers"}
        write_signals(one.state.results, tick, found, "2026-12-24T01:00:00+00:00")
        emit_quality_alerts(found, {"anchor": "2020-09-23", "attempt": 1, "run": "hand"})

    assert one.unit(plan, "c2-evaluate", "hand", 1, judge) == "done"
    one.write_lines("501")
    one.listings_after()
    one.write_alerts()


def test_drill_6_as_it_should_go_and_when_a_label_is_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path, "6", capsys, monkeypatch)
    one.copy()
    evaluated_again(one)
    assert not_passed(one) == []
    assert "20 values, 20 of the smoke" in measured(one, "same_values")
    # A read of a label set leaves a row in a label-access table.
    table = one.root(K_WORK) / "results" / "label_access_c2-evaluate.csv"
    table.write_text(table.read_text(encoding="utf-8") + "again\n", encoding="utf-8")
    (tmp_path / "tables" / f"listing_{one.name}{K_WORK}.after.csv").unlink()
    one.listing("after", K_WORK)
    assert not_passed(one) == ["no_label"]


# ---------------------------------------------------------------- 5: rollback and roll forward


SERVICE = "a-service"  # the drill service's name never reaches a table


def started_late(one: Play, waits: bool = True) -> None:
    """Drill 5's start: the service's own store on the copy, which holds no pointer yet.

    Args:
        one: The drill, copied.
        waits: False for a service that answers the first question with 200 all the same.
    """
    assert not one.state.pointer_file.exists()
    store = ReleaseStore(one.root())
    assert store.refresh() == FAILED and store.refresh() == FAILED  # one line for both polls
    one.service_lines(SERVICE)
    written = FIRST_LINE + timedelta(minutes=30)
    answers = [("503", NO_RELEASE, 30 * number - 120) for number in range(4 if waits else 0)]
    answers += [("503", NO_RELEASE, 12), ("503", NO_RELEASE, 41), ("200", RELEASE, 55),
                ("200", RELEASE, 56)]  # fmt: skip
    routes = ("/v2/health", "/v2/recommendations/")
    asked = [{"position": str(number), "route": routes[number % 2], "http_status": status,
              "asked_at_utc": (written + timedelta(seconds=after)).isoformat(),
              "request_seconds": "0.2", "said": said}
             for number, (status, said, after) in enumerate(answers)]  # fmt: skip
    one.table(f"opening_{one.name}.csv", OPENING_COLUMNS, asked)
    source = (PIPELINE_RECORDS / "s6m2-pipeline" / "pointer" / "current.json").read_bytes()
    one.state.pointer_file.parent.mkdir(parents=True)
    one.state.pointer_file.write_bytes(source)
    moment = {"object": "pointer/current.json", "bytes": str(len(source)),
              "written_at_utc": written.strftime("%Y-%m-%dT%H:%M:%SZ")}  # fmt: skip
    one.table(f"pointer_written_{one.name}.csv", tuple(moment), [moment])


def moved_twice(one: Play, late: int = 0) -> None:
    """Drill 5: the pointer moves back and forward while the service is asked."""
    row = {"decision": "nothing to do", "anchor": "2020-09-30", "attempt": "", "drill": "5",
           "previous_release": RELEASE, "state": one.name}  # fmt: skip
    named, asked = [], []
    for step, release in enumerate((RELEASE, PREVIOUS, RELEASE)):
        if step:
            move_pointer(one.state, release, "published", f"move-{step}", by="rollback")
        moment = datetime(2026, 12, 24, 2, 5 * step, tzinfo=UTC)
        named.append(moment.isoformat())
        asked.extend(
            {"asked_at_utc": (moment + timedelta(seconds=40 + late + 60 * more)).isoformat(),
             "waited_seconds": "0.9", "request_seconds": "0.7", "http_status": "200",
             "release": release, "right": "True", "detail": "as expected"}
            for more in range(3)
        )  # fmt: skip
        one.table("drill_preview.csv", tuple(sorted({*row, "when"})), [{**row, "when": f"{step}"}])
    moves = one.state.results / "pointer_moves.csv"
    times = iter(named[1:])
    change_rows(moves, lambda move: {**move, "moved_at_utc": next(times)}
                if move["by"] == "rollback" else move)  # fmt: skip
    one.table(f"watch_{one.name}.csv", WATCH_COLUMNS,
              [{"position": str(number), **row} for number, row in enumerate(asked)])  # fmt: skip
    live = {"recorded_at_utc": "x", "pointer_sha256": "a" * 64, "health": "ok"}
    readings = [{"when": when, **live} for when in ("before m4", "after m4")]
    one.table("live_service.csv", ("when", *live), readings)
    one.table(f"memory_{one.name}.csv", ("at_utc", "share"), [{"at_utc": "x", "share": "0.61"}])
    one.write_alerts()


def test_drill_5_as_it_should_go_and_when_the_service_follows_late(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path / "well", "5", capsys, monkeypatch)
    one.copy(later=(POINTER,))
    started_late(one)
    moved_twice(one)
    assert not_passed(one) == []
    assert measured(one, "follows") == (
        "seconds from the move to the first answer: [40.0, 40.0]; planned 79.6, the limit 120"
    )
    assert measured(one, "rate").startswith("0.01 questions a second")
    assert measured(one, "load_failed").startswith("1 line(s) at ['2026-12-24T01:01:00'], 1 with")
    assert "4 questions before the write, 4 of them 503" in measured(one, "no_pointer")
    assert measured(one, "first_answer") == "55.0 s from the pointer's write to the first 200"
    live = one.folder / "tables" / "live_service.csv"
    assert measured(one, "live") == "2 readings (['before m4', 'after m4']), all equal"
    change_rows(live, lambda row: {**row, "health": "ok" if row["when"] == "before m4" else "gone"})
    assert not_passed(one) == ["live"]
    assert measured(one, "live").endswith("2 distinct values")
    late = play(tmp_path / "late", "5", capsys, monkeypatch)
    late.copy(later=(POINTER,))
    started_late(late)
    moved_twice(late, late=85)  # 125 s after each move: 120 is the limit
    watch = tmp_path / "late" / "tables" / f"watch_{late.name}.csv"
    change_rows(watch, lambda row: {**row, "http_status": "503", "right": "False", "release": ""}
                if row["position"] == "4" else row)  # fmt: skip
    assert not_passed(late) == ["follows", "no_failure", "right_lists"]


def test_drill_5s_start_without_a_pointer_that_went_wrong_or_was_not_possible(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path / "wrong", "5", capsys, monkeypatch)
    one.copy(later=(POINTER,))
    monkeypatch.setenv(ALERT_NOTE_VARIABLE, "")  # the service was created without the note
    started_late(one, waits=False)  # and nobody asked it before the pointer was written
    one.incidents.clear()
    moved_twice(one)
    alerts = tmp_path / "wrong" / "tables" / f"alerts_{one.name}.csv"
    assert SERVICE not in alerts.read_text(encoding="utf-8")
    assert not_passed(one) == ["load_failed", "load_failed_incident", "no_pointer"]
    # Another 503 than the service's own (Cloud Run's, when no instance starts) is no answer of it.
    monkeypatch.setenv(ALERT_NOTE_VARIABLE, TICK.drills.note)
    other = play(tmp_path / "other", "5", capsys, monkeypatch)
    other.copy(later=(POINTER,))
    started_late(other)
    moved_twice(other)
    opening = tmp_path / "other" / "tables" / f"opening_{other.name}.csv"
    change_rows(opening, lambda row: {**row, "said": ""} if row["position"] == "1" else row)
    assert not_passed(other) == ["no_pointer"]
    # A service that could not be created without a pointer: the pointer first, nothing judged.
    none = {**dict.fromkeys(OPENING_COLUMNS, ""), "route": NOT_ASKED, "said": "it was not ready"}
    change_rows(opening, lambda row: none if row["position"] == "0" else None)
    said = {row["row"]: (row["measured"], row["passed"]) for row in judged_rows(other.case)}
    assert {said[name] for name in OPENING_ROWS} == {("not provoked: it was not ready", "reported")}
    assert not_passed(other) == []


# ---------------------------------------------------------------- 7: a withdrawn release


def made_again(one: Play) -> None:
    """Drill 7: the K release is withdrawn, and the two chains are updated in attempt 2."""
    move_pointer(one.state, PREVIOUS, "rehearsal", "job-1", by="rollback")
    withdraw(one.state, RELEASE, "drill 7", Who("job-1", SETTINGS.images.commit, True))
    run = one.run("chains", "SUCCEEDED", [("guard", "SUCCEEDED", "open: opened attempt 2"),
                                          ("c1-ingest", "SUCCEEDED", ""),
                                          ("c4-chain-r6", "SUCCEEDED", ""),
                                          ("c4-chain-r12", "SUCCEEDED", "")])  # fmt: skip
    plan = one.guard(run)
    work = SMOKE_RECORDS / "s6m3-smoke-20200923-a1"
    for number, unit in enumerate(("c1-ingest", "c4-chain-r6", "c4-chain-r12")):
        assert one.unit(plan, unit, run, number) == "done"
    kept = ("chains/r12/T4.json", "chains/r6/T4.json")
    tables = tuple(f"results/{name}_{chain}.csv" for chain in ("r12", "r6")
                   for name in ("chain", "label_access_chain"))  # fmt: skip
    copy_records(work, one.root("-20200923-a2"), lambda key: key in (*kept, *tables))
    rows = [
        {
            "part": "remade-chains",
            "row": name,
            "compared": name,
            "against": "K01",
            "rule": "exact",
            "measured": "0",
            "passed": word,
            "written_at_utc": "x",
        }
        for name, word in {"lists": "yes", "loss": "reported", "files": "yes"}.items()
    ]
    path = one.state.results / "acceptance_remade-chains.csv"
    append_rows(path, ACCEPTANCE_COLUMNS, rows)
    for when in ("before", "after"):
        state = "states/s6m3-smoke-20200923-a1"
        one.table("state_digests.csv", DIGEST_COLUMNS,
                  [digest_row(state, when, {"a": listed(b"a")}, "x")])  # fmt: skip
    one.write_alerts()


def test_drill_7_as_it_should_go_and_from_another_parent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path, "7", capsys, monkeypatch)
    one.copy()
    made_again(one)
    assert not_passed(one) == []
    record = one.root("-20200923-a2") / "chains" / "r12" / "T4.json"
    content = read_record(record)
    record.write_text(json.dumps({**content, "parent_sha256": "0" * 64}), encoding="utf-8")
    change_rows(one.root("-20200923-a2") / "results" / "label_access_chain_r6.csv",
                lambda row: {**row, "recorded_at": "2026-12-25T00:00:00"})  # fmt: skip
    change_rows(one.state.results / "acceptance_remade-chains.csv",
                lambda row: {**row, "passed": "no"} if row["row"] == "files" else row)  # fmt: skip
    one.table("state_digests.csv", DIGEST_COLUMNS,
              [digest_row("states/s6m3-smoke-20200923-a1", "later", {}, "x")])  # fmt: skip
    assert not_passed(one) == ["parents", "remade", "recorded_first", "untouched"]
    assert measured(one, "untouched").endswith("2 distinct values")


# ---------------------------------------------------------------- 8: a killed task

UNITS = ("c1-ingest", "o1-base", "o2-prerank", "o3-lgb", "o5-shard-t4", "o6-dcn-t4", "o8-publish")


def killed_and_resumed(one: Play, asked_to_stop: bool) -> None:
    """Drill 8: o3-lgb is ended at its limit; the second run finishes the tick."""
    for suffix in ("", "-20200916-a1"):
        one.root(suffix).mkdir(parents=True)
    run = one.run("run-1", "FAILED", [("guard", "SUCCEEDED", "open: opened attempt 1"),
                                      ("o3-lgb", "FAILED", "")])  # fmt: skip
    plan = one.guard(run)
    for number, unit in enumerate(UNITS[:3]):
        assert one.unit(plan, unit, run, number) == "done"
    context = one.context(plan, "o3-lgb", run, 9)
    write_start(context)
    if asked_to_stop:
        stopped_record(context, 180.0)
    one.write_lines("1001")
    row = {name: "" for name in V2_JOB_COLUMNS}
    killed = {**row, "job_id": "1001", "outcome": "cancelled", "wall_seconds": "212.4"}
    one.table("jobs.csv", V2_JOB_COLUMNS, [killed])
    run = one.run("run-2", "SUCCEEDED", [("guard", "SUCCEEDED", "open: continues attempt 1")])
    plan = one.guard(run)
    assert plan.anchor is not None
    complete_tries(one.state, plan.anchor, run)
    for number, unit in enumerate(UNITS):
        assert one.unit(plan, unit, run, 10 + number) == ("skipped" if number < 3 else "done")
    acceptance = one.case.acceptance
    pairs = [*((folder, folder) for folder in acceptance.t4_folders), *acceptance.same_as,
             *((f"{folder}/T4", f"{folder}/T4") for folder in GPU_FOLDERS)]  # fmt: skip
    for ours, theirs in pairs:
        part = {"part-00000.parquet": theirs.encode()}
        commit(one.root("-20200916-a1") / ours, part, {"week": "T4"})
        if not (one.folder / "downloaded" / "s5m0-test" / f"{theirs}.json").exists():
            commit(one.folder / "downloaded" / "s5m0-test" / theirs, part, {"week": "T4"})
    release = "2020-09-16-a1"
    write_new_json(one.state.manifest_file(release), {"release": release, "state": "rehearsal"})
    record_checks(one.state, release, smoke_checks())
    move_pointer(one.state, release, "rehearsal", run)
    one.write_lines("2002")
    one.write_alerts()


@pytest.mark.parametrize("asked_to_stop", [True, False], ids=["it wrote its end", "guard found it"])
def test_drill_8_as_it_should_go(
    asked_to_stop: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    one = play(tmp_path, "8", capsys, monkeypatch)
    killed_and_resumed(one, asked_to_stop)
    assert not_passed(one) == []
    traces = measured(one, "traces")
    assert ("its own failed record: ['killed']" in traces) == asked_to_stop
    assert "the run's ERROR entry: ['2026-12-24T01" in traces
    assert "cancelled after 212 s, the limit 180 s" in measured(one, "killed")


def test_drill_8_when_a_finished_task_ran_again_and_an_output_differs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path, "8", capsys, monkeypatch)
    killed_and_resumed(one, asked_to_stop=False)
    (skipped,) = one.path_of_rows("o1-base", "skipped")
    change_rows(skipped, lambda row: {**row, "status": "done"})
    folder = one.case.acceptance.t4_folders[0]
    record = one.root("-20200916-a1") / f"{folder}.json"
    record.write_text(json.dumps({"files": {"part-00000.parquet": "0" * 64}}), encoding="utf-8")
    assert not_passed(one) == ["resumed", "same_outputs"]
    assert folder in measured(one, "same_outputs")


# ---------------------------------------------------------------- 9b: a stale checkpoint


def scan_table() -> list[dict[str, str]]:
    """The scan's table on made-up values: the second checkpoint is the first far enough out."""
    definitions = read_definitions(PATHS)
    limits = read_limits(PATHS, definitions)
    rows = []
    for position, checkpoint in enumerate(SETTINGS.scan.checkpoints):
        values = {signal: 0.99 for signal in SIGNALS}
        if position:
            values["item_cosine:r12"] = 0.95
        rows.append(scan_row(position + 1, checkpoint, "35286837", 1000, values, limits))
    return choose(rows, SETTINGS.scan)


def stale_release(one: Play, scan: list[dict[str, str]], named: str) -> None:
    """Drill 9b's K tick: published, with the update's signals of the stale checkpoint."""
    run = one.run("run-1", "SUCCEEDED", [("guard", "SUCCEEDED", "open: continues attempt 1")])
    one.guard(run)
    (chosen,) = [row for row in scan if row["chosen"] == "yes"]
    rows = [dict(row) for row in read_table(SMOKE_RECORDS / "s6m3-smoke/results/monitoring.csv")
            if (row["anchor"], row["mode"]) == ("2020-09-23", "full-customer")]  # fmt: skip
    for row in rows:
        if row["signal"] in ("item_cosine:r12", "neighbour_overlap:r12"):
            row["value"] = chosen[row["signal"]]
        if row["signal"] == "item_cosine:r12":
            row["raised"] = "alert score_source_flag: flag: below its limit"
        if SCORE_SOURCE_FLAG in row["raised"]:
            fields = {"anchor": "2020-09-23", "attempt": 1, "run": run, "signal": row["signal"]}
            emit_tick_alert(SCORE_SOURCE_FLAG, row["raised"], fields)
    append_rows(one.state.results / "monitoring.csv", MONITORING_COLUMNS, rows)
    record_checks(one.state, RELEASE, smoke_checks())
    manifest = read_record(SMOKE_RECORDS / "s6m3-smoke" / "releases" / RELEASE / "manifest.json")
    r12 = {**manifest["chains"]["r12"], "sha256": named}
    write_new_json(one.state.manifest_file(RELEASE),
                   {**manifest, "chains": {**manifest["chains"], "r12": r12}})  # fmt: skip
    move_pointer(one.state, RELEASE, "rehearsal", run)
    work = SMOKE_RECORDS / "s6m3-smoke-20200923-a1"
    models = ("prerank_search/m0-models/K.json", "final_test/lgb_model/K.json")
    copy_records(work, one.root(K_WORK), lambda key: key in models)
    one.write_lines("1001")
    one.write_alerts()


def test_an_overlap_that_differs_by_one_neighbour_is_reported_and_a_missed_signal_fails() -> None:
    (chosen,) = [row for row in scan_table() if row["chosen"] == "yes"]
    cosine, overlap = R12_SIGNALS[:2]
    # One neighbour of the 20,000 of the probe: fifty times the tolerance of a float.
    values = {**dict.fromkeys(R12_SIGNALS, "0.5"), cosine: chosen[cosine],
              overlap: repr(float(chosen[overlap]) - 5.0e-5)}  # fmt: skip
    rows = signal_rows(values, chosen, [cosine], [cosine])
    assert rows["scan_values"].passed and rows["flagged"].passed
    assert "the scan 0.99, difference 5e-05 (reported)" in rows["scan_values"].measured
    # The cosine keeps the tolerance of a float.
    near = {**values, cosine: repr(float(chosen[cosine]) + 9.0e-7)}
    far = {**values, cosine: repr(float(chosen[cosine]) + 1.1e-6)}
    assert signal_rows(near, chosen, [cosine], [cosine])["scan_values"].passed
    assert signal_rows(far, chosen, [cosine], [cosine])["scan_values"].passed is False
    # The scan put the cosine far beyond its limit and the tick flagged another signal only.
    missed = signal_rows(values, chosen, [overlap], [cosine])
    assert missed["scan_values"].passed is False and missed["flagged"].passed
    assert missed["scan_values"].measured.endswith(f"not flagged by the tick: ['{cosine}']")
    # Nothing flagged: a fault where the scan said that something must be, else a finding.
    assert signal_rows(values, chosen, [], [cosine])["flagged"].passed is False
    oldest = signal_rows(values, chosen, [], [])
    assert (oldest["flagged"].word, oldest["scan_values"].word) == ("reported", "yes")
    assert "the reach of the monitoring" in oldest["flagged"].measured


def test_drill_9b_as_it_should_go_and_when_the_tick_reads_another_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path, "9b", capsys, monkeypatch)
    scan = scan_table()
    one.table("stale_scan.csv", tuple(scan[0]), scan)
    checkpoint = SETTINGS.scan.checkpoints[1]
    one.copy(Chosen(checkpoint, 35286837))
    stale_release(one, scan, checkpoint.sha256)
    agreement = {"arm": "blend", "changed": "10", "customers": "100", "share": "0.1"}
    one.table("stale_agreement.csv", tuple(agreement), [agreement])
    assert not_passed(one) == []
    assert "item_cosine:r12 0.95 flagged" in measured(one, "flagged")
    assert measured(one, "lists_changed") == "blend: 10 of 100 (10.0000%)"
    # The tick's value is not the scan's, and a model was trained on other rows.
    other = {"0.95": "0.9501"}
    change_rows(one.state.results / "monitoring.csv",
                lambda row: {**row, "value": other.get(row["value"], row["value"])})  # fmt: skip
    record = one.root(K_WORK) / "final_test" / "lgb_model" / "K.json"
    record.write_text(json.dumps({"files": {"model.txt": "0" * 64}}), encoding="utf-8")
    assert not_passed(one) == ["scan_values", "same_models"]


def test_a_judge_must_answer_exactly_the_committed_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path, "4", capsys, monkeypatch)
    one.copy()
    refused_publish(one, "models")
    one.write_alerts()
    drill = one.case.drill
    fewer = {name: rule for name, rule in drill.rows.items() if name != "closed"}
    with pytest.raises(ValueError, match="the judge answers"):
        judged_rows(replace(one.case, drill=replace(drill, rows=fewer)))
