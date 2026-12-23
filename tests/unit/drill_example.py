"""Drills of stage 6 played on the laptop, for the tests of hmrec.drills (not a test).

A played drill is what its runs would leave: the downloaded records of its states, the listings
taken before and after, and the milestone's tables. The drills of v2-s6-m4 are played on m3's
smoke's committed records; m5's (drill 10, and its smoke) on the same records under m5's names,
until m5's smoke has records of its own (m5_results). Built by the real writers wherever one exists:

    a copy                 the drill's rule (its milestone's config) on the smoke's committed
                           records, then the files hmrec.drills.written makes
    guard's plan, ticks    guard.decide, records.append_tick_row
    a unit's records       task.run_unit, task.stopped_record, tries.complete_tries
    a refused publish      publish.record_checks, publish.refuse
    a moved pointer        publish.move_pointer
    alert lines            the lines these write to the standard output, read back from it
    a copy's record        hmrec.drills.copies: copy_record_rows, written_rows
    listings               hmrec.bucket_listing.write_listing_record
    the tables             hmrec.drills.evidence, hmrec.csv_records.append_rows

Made by hand, because their writer is a cloud API or a whole tick: a run's description, the log
entry around a line, an incident, and the manifest of a release the drill publishes (the smoke's,
with the fields the drill changes).
"""

import base64
import csv
import hashlib
import json
import shutil
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from hmrec.bucket_listing import ListedObject, write_listing_record
from hmrec.csv_records import append_rows
from hmrec.drills.case import Case, listing_name, read_table
from hmrec.drills.copies import (
    COPY_RECORD_COLUMNS,
    CopiedState,
    copy_record_rows,
    recorded_sha256,
    split_listing,
    written_rows,
)
from hmrec.drills.evidence import (
    ALERT_COLUMNS,
    BILLING_LABEL,
    RUN_COLUMNS,
    RUN_RESOURCE,
    alert_rows,
    read_incidents,
    read_lines,
    run_rows,
)
from hmrec.drills.settings import (
    STATES,
    Drill,
    DrillsSettings,
    StateCopy,
    drills_config_file,
    load_drills,
)
from hmrec.drills.written import Chosen, Originals, write_out, written_files
from hmrec.paths import get_paths
from hmrec.ranking.records import write_once
from hmrec.structured_logs import ALERT_NOTE_VARIABLE
from hmrec.tick_v2.compare import load_acceptance
from hmrec.tick_v2.guard import RunIdentity, TickPlan, decide
from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.records import append_tick_row
from hmrec.tick_v2.release import Check
from hmrec.tick_v2.settings import load_tick_settings
from hmrec.tick_v2.task import UnitContext, run_unit

PATHS = get_paths()
SETTINGS = load_drills(drills_config_file(PATHS))
# m5's config, with the images that opened the records its plays use.
M5 = replace(load_drills(drills_config_file(PATHS, "v2-s6-m5")), built=SETTINGS.images)
TICK = load_tick_settings(PATHS.tick_config_file)
SMOKE_RECORDS = PATHS.results_root / SETTINGS.control.records
# m2's pipeline state, the source of drill 5's copy; every other source is the smoke's.
PIPELINE_RECORDS = PATHS.results_root / "v2_s6_m2" / "state_records"
RECORDS_OF = {"s6m2-pipeline": PIPELINE_RECORDS}
K_WORK = "-20200923-a1"
RELEASE, PREVIOUS = "2020-09-23-a1", "2020-09-16-a1"
CLOSE_HALF = ("c1-ingest", "c2-evaluate", "c3-samples", "c4-chain-r12", "c4-chain-r6")
SHARDS = ("S01", "S02", "S03", "S04", "S05")
WHEN = "2026-12-24T00:00:00+00:00"
RUNTIME = {"machine_type": "c4-highcpu-16", "threads": "all"}
FIRST_LINE = datetime(2026, 12, 24, 1, 0, tzinfo=UTC)


def copy_records(source: Path, target: Path, takes: Callable[[str], bool]) -> None:
    """Copy the records of a state whose keys `takes` accepts."""
    for path in sorted(source.rglob("*")):
        key = path.relative_to(source).as_posix()
        if path.is_file() and takes(key):
            (target / key).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target / key)


def under_m5s_names(source: Path, target: Path) -> None:
    """Copy records of m3's smoke as if m5's had left them: the names in keys and contents."""
    for path in sorted(source.rglob("*")):
        if path.is_file():
            key = path.relative_to(source).as_posix()
            (target / key).parent.mkdir(parents=True, exist_ok=True)
            content = path.read_bytes().replace(b"s6m3-smoke", b"s6m5-smoke")
            (target / key).write_bytes(content.replace(b"v2-s6-m3", b"v2-s6-m5"))


def m5_results(folder: Path) -> Path:
    """A results/ in which m5's smoke has left its records: m3's, under m5's names."""
    theirs, mine = SETTINGS.control, M5.control
    for old, new in ((theirs.pipeline, mine.pipeline), (theirs.t4_work, mine.t4_work),
                     (theirs.k_work, mine.k_work)):  # fmt: skip
        under_m5s_names(SMOKE_RECORDS / old, folder / mine.records / new)
    return folder


def listed(content: bytes) -> ListedObject:
    """What a bucket's listing says of an object (its crc32c is left empty)."""
    md5 = base64.b64encode(hashlib.md5(content).digest()).decode("ascii")
    return ListedObject(len(content), md5, "")


def smoke_checks() -> list[Check]:
    """The checks of the smoke's K release, all passed."""
    rows = read_table(SMOKE_RECORDS / "s6m3-smoke" / "results" / "release_checks.csv")
    return [Check(row["check"], row["passed"] == "True", row["detail"])
            for row in rows if row["release"] == RELEASE]  # fmt: skip


@dataclass
class Play:
    """One drill being played (see the module docstring).

    Attributes:
        key: The drill.
        folder: The test's folder: downloaded/ (the states' records) and tables/ (the milestone's).
        capsys: Where the alert lines are read back from.
        entries: The log entries so far.
        incidents: The incidents so far.
        sources: Job, run or service -> (drill, state), for hmrec.drills.evidence.
        services: Which of them are services.
        moments: How many moments of the play have passed (a minute each).
        number: Which of the drill's three tries it is.
        settings: The milestone's config, as the drill sees it.
        results_root: The results/ that holds the control's committed records.
    """

    key: str
    folder: Path
    capsys: pytest.CaptureFixture[str]
    entries: list[dict[str, Any]] = field(default_factory=list)
    incidents: list[dict[str, Any]] = field(default_factory=list)
    sources: dict[str, tuple[str, str]] = field(default_factory=dict)
    services: set[str] = field(default_factory=set)
    moments: int = 0
    number: int = 1
    settings: DrillsSettings = SETTINGS
    results_root: Path = PATHS.results_root

    @property
    def drill(self) -> Drill:
        """The drill, with the copies of this try."""
        return self.settings.drill(self.key).on_try(self.number)

    @property
    def case(self) -> Case:
        """What the drill's judge reads."""
        return Case(self.drill, self.name, self.settings, TICK,
                    load_acceptance(PATHS.tick_config_file), self.folder / "downloaded",
                    self.results_root, self.folder / "tables")  # fmt: skip

    @property
    def name(self) -> str:
        """The drill's pipeline state."""
        return self.drill.state(self.number)

    def root(self, suffix: str = "") -> Path:
        """The records of one of the drill's states."""
        return self.folder / "downloaded" / f"{self.name}{suffix}"

    @property
    def state(self) -> PipelineState:
        """The drill's pipeline state, on its records."""
        return PipelineState(self.root())

    def now(self) -> str:
        """The next moment of the play, as an API writes it."""
        self.moments += 1
        return (FIRST_LINE + timedelta(minutes=self.moments)).strftime("%Y-%m-%dT%H:%M:%S.5Z")

    # ---- the states

    def copy(self, chosen: Chosen | None = None, fetched: Path | None = None,
             later: Collection[str] = (), placed: bytes | None = None) -> None:  # fmt: skip
        """Make the drill's copies and its doctored files, then take the first listings.

        Args:
            chosen: The checkpoint of drill 9b or 10.
            fetched: Where the fetched originals are.
            later: Keys that the play writes itself, later (drill 5's pointer).
            placed: The bytes of the one object that the drill takes from another state.
        """
        drill = self.drill
        smoke = self.results_root / self.settings.control.records
        originals = Originals((smoke, PIPELINE_RECORDS), fetched or self.folder / "fetched")
        files = written_files(drill, self.settings, originals, WHEN, chosen)
        for entry in drill.copies:
            source = RECORDS_OF.get(entry.source, smoke) / entry.source
            self.root(entry.suffix).mkdir(parents=True)
            written = files.get(entry.suffix, {})
            if source.is_dir():  # the bootstrap's records are not in the repository
                copy_records(source, self.root(entry.suffix), entry.rule.takes)
                self.copy_record(entry, source, written)
            now = {key: content for key, content in written.items() if key not in later}
            if entry.object_key and placed is not None:
                now[entry.object_key] = placed
            write_out(self.folder / "downloaded", f"{self.name}{entry.suffix}", now)
            self.listing("before", entry.suffix)

    def copy_record(self, entry: StateCopy, source: Path, written: Mapping[str, bytes]) -> None:
        """drill_copy_<state>.csv: what the copy took and left out, and what was written into it."""
        objects = {path.relative_to(source).as_posix(): listed(path.read_bytes())
                   for path in source.rglob("*") if path.is_file()}  # fmt: skip
        target = f"{STATES}/{self.name}{entry.suffix}"
        copied = CopiedState(f"{STATES}/{entry.source}", target,
                             *split_listing(objects, entry.rule),
                             recorded_sha256(source, objects))  # fmt: skip
        rows = [*copy_record_rows(copied), *written_rows(target, "this machine", written)]
        self.table(f"drill_copy_{self.name}{entry.suffix}.csv", COPY_RECORD_COLUMNS, rows)

    def listing(self, when: str, suffix: str = "") -> None:
        """The listing of a state at this point of the drill."""
        root = self.root(suffix)
        objects = {path.relative_to(root).as_posix(): listed(path.read_bytes())
                   for path in root.rglob("*") if path.is_file()}  # fmt: skip
        tables = self.folder / "tables"
        tables.mkdir(exist_ok=True)
        write_listing_record(tables / listing_name(f"{self.name}{suffix}", when), objects)

    def listings_after(self) -> None:
        """The listings after the runs, of every copied state."""
        for entry in self.drill.copies:
            self.listing("after", entry.suffix)

    # ---- the tick's own steps

    def identity(self, run: str) -> RunIdentity:
        """A run of the drill's images."""
        images = self.settings.images
        return RunIdentity(run, images.commit, images.pipeline, images.gpu)

    def plan(self, run: str) -> TickPlan:
        """The decision of guard alone, as the laptop asks it before a hand job of one task."""
        return decide(TICK, self.name, self.state, self.identity(run))

    def guard(self, run: str) -> TickPlan:
        """The decision of guard and its row of ticks.csv, as a pipeline run writes it."""
        plan = self.plan(run)
        anchor = plan.anchor.isoformat() if plan.anchor else ""
        images = self.settings.images
        append_tick_row(self.state.results, {
            "run": run, "anchor": anchor, "week": plan.week, "attempt": str(plan.attempt),
            "kind": plan.kind, "decision": plan.decision(), "work_state": plan.work_state,
            "git_commit": images.commit, "pipeline_digest": images.pipeline,
            "gpu_digest": images.gpu,
        })  # fmt: skip
        return plan

    def context(self, plan: TickPlan, unit: str, run: str, number: int) -> UnitContext:
        """One try of a unit."""
        key = f"{unit}-n{number:06d}"
        return UnitContext(self.state, plan, self.identity(run), unit, key, RUNTIME, "")

    def unit(self, plan: TickPlan, unit: str, run: str, number: int,
             work: Callable[[], Any] = lambda: None,
             recheck: Callable[[], None] | None = None) -> str:  # fmt: skip
        """Run a unit with the tick's run_unit; what `work` raises is the unit's failure.

        `recheck` is what a finished unit asks before it is skipped (v2-s6-m5: a chain's file).
        """

        def done() -> tuple[list[Any], dict[str, Any]]:
            work()
            return [], {}

        try:
            return run_unit(self.context(plan, unit, run, number), done, time.perf_counter,
                            recheck)  # fmt: skip
        except (RuntimeError, ValueError):
            return "failed"

    def path_of_rows(self, unit: str, status: str) -> list[Path]:
        """The files of a unit's rows of one status (results/tasks/), of this drill's own tries."""
        return sorted((self.state.results / "tasks").glob(f"*.{unit}-n0000*.{status}.csv"))

    def path_of_rows_like(self, pattern: str) -> list[Path]:
        """The files of results/tasks/ whose names match a pattern."""
        return sorted((self.state.results / "tasks").glob(pattern))

    # ---- the cloud's answers

    def write_lines(self, job: str, opened: Mapping[str, int] | None = None) -> None:
        """The alert lines written since the last call, as log entries of one custom job.

        Args:
            job: The custom job.
            opened: Alert kind -> the seconds until its incident; every kind after 20 s if None.
        """
        self.sources[job] = (self.key, self.name)
        for text in self.capsys.readouterr().out.splitlines():
            if "hmrec_alert" not in text:
                continue
            line = json.loads(text)
            self.entry(line["hmrec_alert"], {"labels": {"job_id": job}, "type": "ml_job"}, line,
                       opened)  # fmt: skip

    def service_lines(self, service: str) -> None:
        """The alert lines written since the last call, as log entries of a service."""
        self.sources[service] = (self.key, self.name)
        self.services.add(service)
        for text in self.capsys.readouterr().out.splitlines():
            line = json.loads(text)
            if "hmrec_alert" in line:
                self.entry(line["hmrec_alert"], {"labels": {"service_name": service},
                           "type": "cloud_run_revision"}, line, None)  # fmt: skip

    def entry(self, kind: str, resource: Mapping[str, Any], payload: Mapping[str, Any],
              opened: Mapping[str, int] | None) -> None:  # fmt: skip
        """One log entry, and its incident."""
        at = self.now()
        self.entries.append({"timestamp": at, "resource": resource, "jsonPayload": payload})
        seconds = 20 if opened is None else opened.get(kind)
        if seconds is not None:
            moment = datetime.fromisoformat(at[:19] + "+00:00") + timedelta(seconds=seconds)
            self.incidents.append({
                "openTime": moment.strftime("%Y-%m-%dT%H:%M:%SZ"), "resource": resource,
                "policy": {"displayName": self.settings.policies[kind]},
            })  # fmt: skip

    def run(self, run_name: str, status: str, tasks: Sequence[tuple[str, str, str]]) -> str:
        """A pipeline run's description as rows of runs.csv; the run's id in the records.

        Args:
            run_name: The run's name in the config.
            status: "SUCCEEDED", "FAILED" or "CANCELLED".
            tasks: (task, status, decision) in order; a task that was not triggered has no job.
        """
        number = 1 + sum(row["task"] == "(the run)" for row in self.rows("runs.csv"))
        run_id = f"{self.name}-{run_name}"
        details = []
        for position, (task, state, decision) in enumerate(tasks):
            answer = {"metadata": {"output:decision": decision}}
            detail: dict[str, Any] = {"taskName": task, "state": state, "createTime": self.now(),
                                      "execution": answer}  # fmt: skip
            if state != "NOT_TRIGGERED":
                job = f"{number}{position:03d}"
                self.sources[job] = (self.key, self.name)
                detail["executorDetail"] = {"customJobDetail": {"job": f"x/customJobs/{job}"}}
            details.append(detail)
        description = {
            "name": f"x/pipelineJobs/{run_id}", "state": f"PIPELINE_STATE_{status}",
            "labels": {"state": self.name, BILLING_LABEL: f"900{number}"},
            "startTime": self.now(), "endTime": self.now(),
            "jobDetail": {"taskDetails": details},
        }  # fmt: skip
        self.table("runs.csv", RUN_COLUMNS, run_rows(description, self.key, run_name))
        self.sources[run_id] = (self.key, self.name)
        if status == "FAILED":
            resource = {"type": RUN_RESOURCE, "labels": {"pipeline_job_id": run_id}}
            payload = {"state": "PIPELINE_STATE_FAILED", "pipelineJobDisplayName": run_id}
            self.entry("failed_run", resource, payload, None)
        return f"900{number}"

    # ---- the milestone's tables

    def rows(self, name: str) -> list[dict[str, str]]:
        """The rows of one of the milestone's tables so far."""
        path = self.folder / "tables" / name
        return read_table(path) if path.exists() else []

    def table(self, name: str, columns: Sequence[str], rows: Sequence[Mapping[str, str]]) -> None:
        """Append rows to one of the milestone's tables."""
        (self.folder / "tables").mkdir(exist_ok=True)
        ordered = [{column: row[column] for column in columns} for row in rows]
        append_rows(self.folder / "tables" / name, tuple(columns), ordered)

    def write_alerts(self) -> None:
        """alerts_<state>.csv from the entries and incidents of the play."""
        rows = alert_rows(read_lines(self.entries), read_incidents({"alerts": self.incidents}),
                          self.settings.policies, self.sources, self.services)  # fmt: skip
        # A drill without a line has the table all the same, with its header only.
        (self.folder / "tables").mkdir(exist_ok=True)
        write_once(self.folder / "tables" / f"alerts_{self.name}.csv", ALERT_COLUMNS, rows)


def play(tmp_path: Path, key: str, capsys: pytest.CaptureFixture[str],
         monkeypatch: pytest.MonkeyPatch, number: int = 1) -> Play:  # fmt: skip
    """The n-th try of a drill to be played; its process's alert lines carry the drills' note."""
    one = Play(key, tmp_path, capsys, number=number)
    if key in M5.drills:
        results = m5_results(tmp_path / "results")
        one = replace(one, settings=M5.for_drill(key), results_root=results)
    monkeypatch.setenv(ALERT_NOTE_VARIABLE, TICK.drill_note(one.name))
    return one


def change_rows(path: Path, change: Callable[[dict[str, str]], dict[str, str] | None]) -> None:
    """Rewrite a table of a play, row by row; a row for which `change` gives None is dropped."""
    rows = read_table(path)
    changed = [new for new in (change(dict(row)) for row in rows) if new is not None]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(changed)
