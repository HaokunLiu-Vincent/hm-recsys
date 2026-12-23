"""scripts/v2_drill.py for the drills of both milestones.

Tested here: which config a call reads, drill 10's files, the plan of the copies, and the command of
the lone shard's job. m5's smoke has no records in the repository before it ran: its place is taken
by m3's under m5's names (tests/unit/drill_example.py).
"""

import argparse
import csv
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from drill_example import M5, PATHS, RELEASE, SETTINGS, SHARDS, listed, m5_results, play
from test_drills_judge_check import copied
from test_drills_scan import load_script

from hmrec.bucket_listing import read_listing_record, write_listing_record
from hmrec.drills.case import read_table
from hmrec.drills.copies import COPY_PLAN_COLUMNS
from hmrec.drills.written import R12_RECORD, R12_TASK, REWOUND
from hmrec.tick_v2.guard import decode_plan

SCRIPT = load_script("v2_drill")
M5_CONFIG = M5.for_drill("10")


def call(action: str, **arguments: object) -> argparse.Namespace:
    """The arguments of one call."""
    return argparse.Namespace(action=action, **arguments)


def test_a_call_reads_the_config_of_its_drill_its_state_or_its_milestone() -> None:
    for args, milestone in (
        (call("copies", drill="10"), "v2-s6-m5"), (call("make", drill="9b"), "v2-s6-m4"),
        (call("written", state="states/s6m5-drill-10"), "v2-s6-m5"),
        (call("object", state="states/s6m4-drill-9b-20200923-a1"), "v2-s6-m4"),
        (call("inputs"), "v2-s6-m4"), (call("copy-plan", milestone="v2-s6-m5"), "v2-s6-m5"),
        (call("copy-plan", milestone="v2-s6-m4"), "v2-s6-m4"),
    ):  # fmt: skip
        assert SCRIPT.settings_of(args, PATHS).milestone == milestone, args
    # Drill 10 is compared with m5's own smoke, m4's drills with m3's.
    assert SCRIPT.settings_of(call("make", drill="10"), PATHS).control.pipeline == "s6m5-smoke"
    assert SCRIPT.settings_of(call("make", drill="9b"), PATHS).control.pipeline == "s6m3-smoke"


def listed_after_t4(results: Path) -> Path:
    """The listing of m5's smoke between its two ticks, as m3's was at that moment.

    Of the four files that a drill rewinds, one names the state: the table of the release checks.
    Its entry is made here from the table's header and the lines of the T4 release.
    """
    checks = "results/release_checks.csv"
    whole = (results / M5.control.records / M5.control.pipeline / checks).read_bytes()
    header, *lines = whole.splitlines(keepends=True)
    mine = [line for line in lines if line.startswith(M5.control.previous.encode())]
    assert 0 < len(mine) < len(lines)
    objects = read_listing_record(PATHS.results_root / SETTINGS.control.after_t4)
    file = results / M5.control.after_t4
    write_listing_record(file, {**objects, checks: listed(b"".join([header, *mine]))})
    return file


def test_make_10_writes_the_parents_records_and_prints_the_copy_of_its_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = m5_results(tmp_path / "results")
    after_t4 = listed_after_t4(results)
    paths = replace(PATHS, results_root=results)
    args = call("make", drill="10", number=2, out=tmp_path / "out", fetched=None)
    SCRIPT.make_files(args, paths, M5_CONFIG)
    parent = M5.scan.checkpoints[0]
    assert capsys.readouterr().out.split() == [
        "bash", "infra/operate.sh", "v2-drill-object", "states/s5m0-test/chains/r12/T3/T3.pt",
        "states/s6m5-drill-10-r2-20200923-a1", "chains/r12/T4/T4.pt",
    ]  # fmt: skip
    assert parent.file == "states/s5m0-test/chains/r12/T3/T3.pt"
    state, work = tmp_path / "out/s6m5-drill-10-r2", tmp_path / "out/s6m5-drill-10-r2-20200923-a1"
    written = {path.relative_to(state).as_posix() for path in state.rglob("*") if path.is_file()}
    assert written == {*REWOUND, R12_TASK}
    assert json.loads((work / R12_RECORD).read_text())["files"] == {"T4.pt": parent.sha256}
    # Another listing than the smoke's own after its T4 tick (here m3's) is refused.
    shutil.copyfile(PATHS.results_root / SETTINGS.control.after_t4, after_t4)
    with pytest.raises(ValueError, match="not the files of the state after its T4 tick"):
        SCRIPT.make_files(call("make", drill="10", number=3, out=tmp_path / "again", fetched=None),
                          paths, M5_CONFIG)  # fmt: skip


def test_the_plan_of_the_copies_stands_on_m3s_listings_until_m5s_smoke_ran(tmp_path: Path) -> None:
    listings = tmp_path / "listings"
    listings.mkdir()
    keys = {"s6m3-smoke": ("jobs/a.json", "results/ticks.csv"), "s6m3-smoke-boot": ("x/y.parquet",),
            "s6m3-smoke-20200923-a1": ("chains/r12/T4/T4.pt", "chains/r6/T4/T4.pt")}  # fmt: skip
    for state, names in keys.items():
        rows = "".join(f"states/{state}/{name},1073741824,m,c\n" for name in names)
        (listings / f"states_{state}.csv").write_text(rows, encoding="utf-8")
    assert SCRIPT.planned_on(listings, "states/s6m3-smoke", "") == "states/s6m3-smoke"
    with pytest.raises(FileNotFoundError, match="no saved listing of states/s6m5-smoke"):
        SCRIPT.planned_on(listings, "states/s6m5-smoke", "")
    settings = replace(M5_CONFIG, records=str(tmp_path / "tables"))
    args = call("copy-plan", listings=listings, stand_in="s6m5-smoke=s6m3-smoke")
    SCRIPT.plan_copies(args, PATHS, settings)
    rows = read_table(tmp_path / "tables" / "copy_plan.csv")
    assert tuple(rows[0]) == COPY_PLAN_COLUMNS
    names = ("state", "source", "sizes_from")
    assert [tuple(row[name] for name in names) for row in rows] == [
        tuple(f"states/{name}{suffix}" for name in ("s6m5-drill-10", "s6m5-smoke", "s6m3-smoke"))
        for suffix in ("", "-20200923-a1", "-boot")]  # fmt: skip
    # Drill 10 writes R12's file itself, so the copy of the work state takes R6's only.
    assert [row["objects"] for row in rows][1] == "1" and float(rows[1]["gib"]) == 1.0
    with pytest.raises(FileExistsError):
        SCRIPT.plan_copies(args, PATHS, settings)


def test_the_lone_shards_command_is_the_ticks_own(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    one = play(tmp_path, "10", capsys, monkeypatch)
    copied(one)
    project = tmp_path / "project"
    records = project / "artifacts" / "v2_cloud" / "states"
    records.mkdir(parents=True)
    (project / "configs").symlink_to(PATHS.configs_dir)
    (records / one.name).symlink_to(one.root())
    settings = replace(one.settings, records=str(tmp_path / "tables"))
    args = call("preview", drill="10", number=1, when="before the job", task="o5-shard",
                task_id="shard-alone-1", served="", shard="S01")  # fmt: skip
    SCRIPT.preview(args, replace(PATHS, project_root=project), one.drill, settings)
    (row,) = read_table(tmp_path / "tables" / "drill_preview.csv")
    assert (row["decision"], row["shards_to_run"]) == (
        "open: continues attempt 1", " ".join(SHARDS))  # fmt: skip
    # The tick's own script reads the command.
    (line,) = capsys.readouterr().out.splitlines()
    tick = load_script("v2_tick")
    (command,) = list(csv.reader([line], delimiter=" ", quotechar="'"))
    monkeypatch.setattr("sys.argv", command[1:])
    parsed = tick.parse_args()
    assert (parsed.task, parsed.shard, parsed.run, parsed.task_id) == (
        "o5-shard", "S01", "drill-10", "shard-alone-1")  # fmt: skip
    plan = decode_plan(parsed.plan)
    assert plan.work_state == "states/s6m5-drill-10-20200923-a1" and not plan.opened
    assert f"{plan.anchor}-a{plan.attempt}" == RELEASE
    assert parsed.pipeline_digest == one.settings.images.pipeline


def test_the_note_is_the_drills_of_the_state(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for state, milestone in (("states/s6m5-drill-10", "v2-s6-m5"),
                             ("states/s6m4-drill-2-20200923-a1", "v2-s6-m4")):  # fmt: skip
        monkeypatch.setattr("sys.argv", ["v2_drill.py", "note", state])
        SCRIPT.main()
        note = capsys.readouterr().out.strip()
        assert note == f"provoked on purpose - drill of {milestone} - not a real failure"
    monkeypatch.setattr("sys.argv", ["v2_drill.py", "note", "states/s6m5-smoke"])
    with pytest.raises(ValueError, match="no drill state"):
        SCRIPT.main()
