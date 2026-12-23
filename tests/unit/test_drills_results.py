"""The actions of scripts/v2_drill_results.py: from saved answers to the tables of m4 and m5.

The script is loaded from its file and each action is called as its main() calls it. The saved
answers are a played drill's (tests/unit/drill_example.py) or small files written here; the tables
go to the test's folder.
"""

import argparse
import hashlib
import importlib.util
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from drill_example import M5, PATHS, SETTINGS, SMOKE_RECORDS, TICK, WHEN, play, smoke_checks
from test_drills_judge import refused_publish
from test_drills_judge_smoke import smoke
from test_drills_spec import SMOKE
from test_drills_spec import spec as compiled
from test_drills_watch import NEWEST, OLDER, body, form

from hmrec.bucket_listing import read_listing_record
from hmrec.cloud_costs import V2_JOB_COLUMNS
from hmrec.csv_records import append_row, append_rows
from hmrec.drills.case import read_record, read_table
from hmrec.drills.copies import COPY_RECORD_COLUMNS, written_rows
from hmrec.drills.settings import Images
from hmrec.drills.spec import RunNames
from hmrec.drills.watch import NO_RELEASE
from hmrec.tick_v2.service_check import Answer

LISTING = "states/s6m4-drill-1/a.json,3,md5a,crca\nstates/s6m4-drill-1/b/c.csv,5,md5b,crcb\n"


def load_script() -> ModuleType:
    """scripts/v2_drill_results.py as a module."""
    path = PATHS.project_root / "scripts" / "v2_drill_results.py"
    found = importlib.util.spec_from_file_location("v2_drill_results", path)
    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


SCRIPT = load_script()


@pytest.fixture
def act(tmp_path: Path) -> Callable[..., Path]:
    """Call one action with its arguments; it returns the folder of the tables."""
    tables = tmp_path / "tables"

    def call(action: str, downloaded: Path | None = None, **arguments: Any) -> Path:
        settings = replace(SETTINGS, records=str(tables))
        args = argparse.Namespace(action=action, **arguments)
        SCRIPT.ACTIONS[action](SCRIPT.Now(args, PATHS, settings, downloaded or tmp_path))
        return tables

    return call


def saved(folder: Path, name: str, content: object) -> Path:
    """A file with a saved answer: text as it is, anything else as JSON."""
    path = folder / name
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return path


def test_a_listing_is_recorded_once_and_a_state_without_an_object_has_an_empty_one(
    tmp_path: Path, act: Callable[..., Path]
) -> None:
    listing = saved(tmp_path, "listing.csv", LISTING)
    state = "states/s6m4-drill-1"
    tables = act("listing", state=state, when="before", listing=listing)
    recorded = read_listing_record(tables / "listing_s6m4-drill-1.before.csv")
    assert {key: one.size_bytes for key, one in recorded.items()} == {"a.json": 3, "b/c.csv": 5}
    with pytest.raises(FileExistsError):
        act("listing", state=state, when="before", listing=listing)
    act("listing", state=state, when="run-1", listing=saved(tmp_path, "empty.csv", ""))
    assert read_listing_record(tables / "listing_s6m4-drill-1.run-1.csv") == {}
    # An error message that was saved in the place of a listing is no empty state.
    with pytest.raises(ValueError):
        act("listing", state=state, when="after", listing=saved(tmp_path, "bad.csv", "ERROR: x\n"))


def test_a_digest_is_equal_for_equal_listings_and_appends_a_row(
    tmp_path: Path, act: Callable[..., Path]
) -> None:
    lines = LISTING.splitlines(keepends=True)
    for when, text in (("before", "".join(lines)), ("after", "".join(reversed(lines))),
                       ("later", LISTING.replace("md5b", "md5c"))):  # fmt: skip
        tables = act("digest", state="states/s6m4-drill-1", when=when,
                     listing=saved(tmp_path, f"{when}.csv", text))  # fmt: skip
    rows = read_table(tables / "state_digests.csv")
    assert [(row["when"], row["objects"], row["size_bytes"]) for row in rows] == [
        ("before", "2", "8"), ("after", "2", "8"), ("later", "2", "8")]  # fmt: skip
    assert rows[0]["sha256"] == rows[1]["sha256"] != rows[2]["sha256"]


def test_a_runs_spec_is_judged_by_what_the_config_lets_the_run_change(
    tmp_path: Path, act: Callable[..., Path]
) -> None:
    smoke = saved(tmp_path, "smoke.json", compiled(SMOKE))
    note = TICK.drill_note("s6m4-drill-8")
    limited = RunNames("s6m4-drill-8", "v2-s6-m4", note, {"o3-lgb": 3})
    mine = saved(tmp_path, "run-1.json", compiled(limited))
    tables = act("spec", drill="8", number=1, run_name="run-1", mine=mine, smoke=smoke)
    rows = {row["difference"]: row["count"] for row in read_table(tables / "spec_differences.csv")}
    assert rows == {"the names": "6", "the note": "2", "the limit": "1", "the inputs": "0",
                    "NOT KNOWN": "0"}  # fmt: skip
    # The second run has no limit: the same spec would start a run that ends at three minutes.
    with pytest.raises(SystemExit):
        act("spec", drill="8", number=1, run_name="run-2", mine=mine, smoke=smoke)
    inputs = RunNames("s6m4-drill-1", "v2-s6-m4", note, None, "s6m4-drill-1-inputs")
    act("spec", drill="1", number=1, run_name="run-1", smoke=smoke,
        mine=saved(tmp_path, "inputs.json", compiled(inputs)))  # fmt: skip
    assert len(read_table(tables / "spec_differences.csv")) == 15  # five kinds, three comparisons


def test_the_smokes_spec_may_differ_by_its_images_and_carries_no_note(tmp_path: Path) -> None:
    digests = ("sha256:" + "5" * 64, "sha256:" + "6" * 64)
    own = Images("5" * 40, *digests, "sha256:" + "7" * 64)
    settings = replace(M5.for_drill("smoke"), built=own, records=str(tmp_path / "tables"))
    attempt = read_record(SMOKE_RECORDS / "s6m3-smoke/weeks/2020-09-23/a1/attempt.json")
    theirs = RunNames("s6m3-smoke", "v2-s6-m3",
                      images=(attempt["pipeline_digest"], attempt["gpu_digest"]))  # fmt: skip
    mine = RunNames("s6m5-smoke", "v2-s6-m5", images=digests)
    args = argparse.Namespace(
        drill="smoke", number=1, run_name="k", mine=saved(tmp_path, "k.json", compiled(mine)),
        smoke=saved(tmp_path, "smoke.json", compiled(theirs)))  # fmt: skip
    SCRIPT.ACTIONS["spec"](SCRIPT.Now(args, PATHS, settings, tmp_path))
    rows = read_table(tmp_path / "tables" / "spec_differences.csv")
    assert {row["difference"]: row["count"] for row in rows} == {
        "the names": "6", "the images": "2", "the note": "0", "the limit": "0", "the inputs": "0",
        "NOT KNOWN": "0"}  # fmt: skip
    assert {(row["state"], row["compared_with"]) for row in rows} == {
        ("s6m5-smoke", "the K tick of s6m3-smoke")}  # fmt: skip


def test_the_smokes_folders_are_written_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = smoke(tmp_path, capsys, monkeypatch)
    settings = replace(M5.for_drill("smoke"), records=str(tmp_path / "tables"))
    now = SCRIPT.Now(argparse.Namespace(drill="smoke", number=1), PATHS, settings,
                     tmp_path / "downloaded")  # fmt: skip
    SCRIPT.ACTIONS["folders"](now)
    table = tmp_path / "tables" / f"folders_{one.name}.csv"
    rows = read_table(table)
    assert [sum(row["week"] == week for row in rows) for week in ("T4", "K")] == [28, 45]
    assert all(row["folders"] == row["equal_folders"] for row in rows)
    SCRIPT.ACTIONS["folders"](now)  # the same records give the same table
    (one.root("-20200923-a1") / "prerank/T4/table.json").unlink()
    with pytest.raises(ValueError, match="never replaced"):
        SCRIPT.ACTIONS["folders"](now)


def test_a_call_writes_into_the_folder_of_its_milestone() -> None:
    for arguments, milestone in (({"drill": "10"}, "v2-s6-m5"), ({"drill": "smoke"}, "v2-s6-m5"),
                                 ({"drill": "9b"}, "v2-s6-m4"),
                                 ({"state": "states/s6m4-drill-5"}, "v2-s6-m4"),
                                 ({"state": "states/s6m5-smoke"}, "v2-s6-m5"),
                                 ({}, "v2-s6-m5")):  # fmt: skip
        settings = SCRIPT.settings_of(argparse.Namespace(action="x", **arguments), PATHS)
        assert (settings.milestone, settings.records) == (
            milestone, f"results/{milestone.replace('-', '_')}"), arguments  # fmt: skip


def test_the_live_service_is_read_word_for_word(tmp_path: Path, act: Callable[..., Path]) -> None:
    pointer = saved(tmp_path, "current.json", {"release": "r", "manifest_sha256": "m", "by": "x"})
    for when, answer in (("before", {"status": "ok", "release": "r"}),
                         ("after", {"release": "r", "status": "ok"})):  # fmt: skip
        tables = act("live", when=when, pointer=pointer, health=saved(tmp_path, "h.json", answer))
    before, after = read_table(tables / "live_service.csv")
    assert before["pointer_sha256"] == hashlib.sha256(pointer.read_bytes()).hexdigest()
    assert (before["release"], before["manifest_sha256"]) == ("r", "m")
    assert before["health"] == after["health"] == '{"release": "r", "status": "ok"}'
    with pytest.raises(ValueError):  # an error page is no health answer
        act("live", when="x", pointer=pointer, health=saved(tmp_path, "h.json", "[1]"))


def test_the_memory_is_a_share_a_minute_without_the_services_name(
    tmp_path: Path, act: Callable[..., Path]
) -> None:
    points = '2026-12-24T01:00:00Z 0.18991 {"revision": "made-up-7"}\n' * 2
    tables = act("memory", drill="5", number=1, points=saved(tmp_path, "points.txt", points))
    text = (tables / "memory_s6m4-drill-5.csv").read_text(encoding="utf-8")
    assert text == "at_utc,share\n" + "2026-12-24T01:00:00Z,0.1899\n" * 2


def test_the_watch_writes_a_row_a_question_and_no_customer_id(
    tmp_path: Path, act: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    newest, older = (form(tmp_path / "forms", release, top) for release, top in
                     (("2020-09-23-a1", NEWEST), ("2020-09-16-a1", OLDER)))  # fmt: skip
    served = iter([newest, older, newest])

    class Session:
        """The drill service: another release at each question."""

        def __init__(self, command: tuple[str, ...]) -> None:
            assert command == ("bash", "infra/operate.sh", "v2-ask", "drill")

        def __enter__(self) -> "Session":
            return self

        def __exit__(self, *_: object) -> None: ...

        def ask(self, path: str) -> Answer:
            return Answer(200, 0.8, 1.0, body(next(served), path))

    monkeypatch.setattr(SCRIPT, "ServiceSession", Session)
    rules = replace(SETTINGS.watch, customers=3, after_switch_seconds=0)
    monkeypatch.setitem(globals(), "SETTINGS", replace(SETTINGS, watch=rules))
    # v2-download-serving puts a form into <folder>/<release>/serving.
    folders = {}
    for name, one in (("newest", newest), ("older", older)):
        (tmp_path / "down" / one.release).mkdir(parents=True)
        folders[name] = tmp_path / "down" / one.release / "serving"
        folders[name].symlink_to(tmp_path / "forms" / one.release)
    tables = act("watch", drill="5", number=1, **folders)
    table = tables / "watch_s6m4-drill-5.csv"
    rows = read_table(table)
    assert [row["release"] for row in rows] == ["2020-09-23-a1", "2020-09-16-a1", "2020-09-23-a1"]
    assert {row["right"] for row in rows} == {"True"}
    assert "0a0a" not in table.read_text() and "5b5b" not in table.read_text()
    with pytest.raises(FileExistsError):
        act("watch", drill="5", number=1, **folders)


def test_the_start_of_drill_5_is_recorded_or_why_there_was_none(
    tmp_path: Path, act: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = iter([Answer(503, 0.1, 0.2, json.dumps({"detail": NO_RELEASE})),
                    Answer(200, 0.1, 0.2, json.dumps({"release": {"id": "r"}, "articles": []})),
                    Answer(200, 0.1, 0.2, json.dumps({"release": {"id": "r"}}))])  # fmt: skip

    class Session:
        """The drill service: not ready at the first question."""

        def __init__(self, command: tuple[str, ...]) -> None:
            assert command[-2:] == ("v2-ask", "drill")

        def __enter__(self) -> "Session":
            return self

        def __exit__(self, *_: object) -> None: ...

        def ask(self, path: str) -> Answer:
            assert path in ("/v2/health", "/v2/recommendations/" + "0" * 64)
            return next(answers)

    monkeypatch.setattr(SCRIPT, "ServiceSession", Session)
    tables = act("opening", drill="5", number=1, not_created="")
    rows = read_table(tables / "opening_s6m4-drill-5.csv")
    assert [(row["http_status"], row["said"]) for row in rows] == [
        ("503", NO_RELEASE), ("200", "r"), ("200", "r")
    ]  # fmt: skip
    with pytest.raises(FileExistsError):
        act("opening", drill="5", number=1, not_created="")
    act("opening", drill="5", number=2, not_created="the revision was not ready")
    (row,) = read_table(tables / "opening_s6m4-drill-5-r2.csv")
    assert (row["route"], row["said"]) == ("none", "the revision was not ready")


def test_the_time_of_the_written_pointer_is_read_before_a_move_replaces_it(
    tmp_path: Path, act: Callable[..., Path]
) -> None:
    times = "object,bytes,written_at_utc\n{}pointer/current.json,{},2026-12-24T01:30:00Z\n"
    before = saved(tmp_path, "before.csv", times.format("results/ticks.csv,5,2026-12-19\n", 247))
    tables = tmp_path / "tables"
    tables.mkdir()
    written = written_rows("states/s6m4-drill-5", "this machine",
                           {"pointer/current.json": b"x" * 247})  # fmt: skip
    append_rows(tables / "drill_copy_s6m4-drill-5.csv", COPY_RECORD_COLUMNS, written)
    act("pointer", drill="5", number=1, times=before)
    (row,) = read_table(tables / "pointer_written_s6m4-drill-5.csv")
    assert row == {"object": "pointer/current.json", "bytes": "247",
                   "written_at_utc": "2026-12-24T01:30:00Z"}  # fmt: skip
    # After the rollback the bucket gives the time of the move: another object, another size.
    after = saved(tmp_path, "after.csv", times.format("", 238))
    with pytest.raises(ValueError, match="not the written"):
        act("pointer", drill="5", number=1, times=after)


def test_a_played_drill_goes_from_saved_answers_to_its_acceptance_table(
    tmp_path: Path, act: Callable[..., Path], capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    one = play(tmp_path, "4", capsys, monkeypatch)
    one.copy()
    refused_publish(one, str(one.case.drill.raw["refused_by"]))
    tables = tmp_path / "tables"
    job = dict.fromkeys(V2_JOB_COLUMNS, "") | {"job_id": "501", "state_root": f"states/{one.name}"}
    append_row(tables / "jobs.csv", V2_JOB_COLUMNS, job)
    other = {**job, "job_id": "777", "state_root": "states/s6m4-drill-3"}
    append_row(tables / "jobs.csv", V2_JOB_COLUMNS, other)
    act("alerts", drill="4", number=1, service="", entries=saved(tmp_path, "e.json", one.entries),
        incidents=saved(tmp_path, "i.json", {"alerts": one.incidents}))  # fmt: skip
    lines = read_table(tables / f"alerts_{one.name}.csv")
    assert [row["kind"] for row in lines] == ["publish_refused", "step_failed"]
    assert {row["seconds_between"] for row in lines} == {"20"}
    act("judge", tmp_path / "downloaded", drill="4", number=1)
    rows = read_table(tables / f"acceptance_{one.name}.csv")
    assert [row["row"] for row in rows] == list(SETTINGS.drill("4").rows)
    assert {row["passed"] for row in rows} <= {"yes", "reported"}
    # The same records give the same table again; another result never replaces a recorded one.
    act("judge", tmp_path / "downloaded", drill="4", number=1)
    assert read_table(tables / f"acceptance_{one.name}.csv") == rows
    one.write_lines("501")
    one.root().joinpath("pointer/current.json").write_text('{"release": "x"}', encoding="utf-8")
    with pytest.raises(ValueError, match="never replaced"):
        act("judge", tmp_path / "downloaded", drill="4", number=1)


def test_a_drill_that_did_not_pass_ends_with_an_error_and_keeps_its_table(
    tmp_path: Path, act: Callable[..., Path], capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    one = play(tmp_path, "4", capsys, monkeypatch)
    one.copy()
    wrong = next(check.name for check in smoke_checks() if check.name != "models")
    refused_publish(one, wrong)
    one.write_alerts()
    with pytest.raises(SystemExit):
        act("judge", tmp_path / "downloaded", drill="4", number=1)
    rows = read_table(tmp_path / "tables" / f"acceptance_{one.name}.csv")
    assert [row["row"] for row in rows if row["passed"] == "no"] == ["refused_by"]


def test_a_run_of_another_state_is_refused(tmp_path: Path, act: Callable[..., Path]) -> None:
    description = {"labels": {"state": "s6m3-smoke"}, "createTime": WHEN}
    with pytest.raises(ValueError, match="no run of s6m4-drill-2"):
        act("run", drill="2", number=1, run_name="run-1",
            description=saved(tmp_path, "run.json", description))  # fmt: skip
