"""v2's weekly ticks (stage 6) in the local MLflow view (docs/mlops_v2.md §16.1, m2).

The tick of stage 6 is a Vertex AI pipeline (hmrec.tick_v2). It keeps its records in a PIPELINE
STATE of the v2 bucket (docs/mlops_v2.md §6.1). At the end of a milestone their small records are
downloaded and copied into the repository, one folder per pipeline state:

    results/<milestone>/state_records/<state>/
        weeks/<anchor>/a<n>/attempt.json        the attempt, written once by guard
        weeks/<anchor>/a<n>/superseded.json     written once if a person superseded the attempt
        weeks/<anchor>/a<n>/refused.json        written once if o8-publish refused its release
        releases/<release id>/manifest.json     written once by o8-publish
        releases/<release id>/withdrawn.json    written once if the release was withdrawn
        pointer/current.json                    the release the state serves now
        results/ticks.csv                       guard's decision, one row per pipeline run
        results/tasks/<anchor>-a<n>.<try key>.<status>.csv   one try of a unit: one row
        results/tasks.csv                       the same rows, for attempts 1 and 2 of m1's T4
                                                tick only (before one file per try)
        results/release_checks.csv              the consistency checks of each release

Which pipeline states exist, and which milestone's folder holds each, is configs/v2/tick.yaml
(`state_folder`, `states`); a state whose records were not copied yet has no run.

One run of the view per ATTEMPT of a tick (an attempt can span several pipeline runs: a resumed
run continues it):

    experiment "v2-stage6-ticks (cloud)", record id "v2-tick/<state>/<anchor>-a<n>"
        params    the state, the anchor, the week, the attempt, the kind (open or close-only),
                  the mode
        tags      the commit and the two image digests the attempt was opened with; how it
                  ended (released, refused, superseded, or no release) and why; guard's decision
                  in each pipeline run of the attempt (ticks.csv); every try of every unit; the
                  release's state, served ranker and consistency checks (release_checks.csv)
        metrics   the seconds of every try of a unit, read from its row:
                      task.<unit>.seconds                the try that finished it ("done")
                      task.<unit>.failed.<run>.seconds   a try that failed, in pipeline run <run>
                      task.<unit>.skipped.<run>.seconds  a try that found it finished ("skipped")
                      task.<unit>.killed.<run>.seconds   a try the platform stopped, if it could
                                                         record its seconds (v2-s6-m3)
                  a killed try without its seconds has no metric: the unit's tag names it

A "nothing to do" row of ticks.csv (no anchor) belongs to no attempt and has no run. The release
manifests themselves are mirrored in the registry by hmrec.tracking.v2_releases.

hmrec.tick_v2 is imported only by its script (AGENTS.md §5), so the names of its layout that the
view reads are written here; a test compares them with hmrec.tick_v2's.

As for every record of the view: the downloaded records are the record, MLflow is a view, and
nothing reads it to decide anything. A sync never changes a run that is in the store. An attempt
that was still open when its records were downloaded can gain rows later; `make mlflow-check` then
reports the run as different from its records (check_tick_tags and the metric keys), and the
store is rebuilt (delete artifacts/mlflow/, then `make mlflow-sync`).

Neither torch nor lightgbm, and no MLflow: hmrec.tracking.store writes the runs.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hmrec.paths import ProjectPaths
from hmrec.tracking.records import (
    PIPELINE_RUN,
    MetricSource,
    TrackedMetric,
    TrackedRun,
    as_number,
    check_unique_keys,
    metric_key,
    read_table,
)
from hmrec.tracking.store import LoggedRun

V2_TICKS_EXPERIMENT = "v2-stage6-ticks (cloud)"
V2_TICK_RECORD_PREFIX = "v2-tick"
# results/<milestone>/state_records/<state>/: the copy of a state's small records.
STATE_RECORDS_DIR = "state_records"

# The layout of a pipeline state (docs/mlops_v2.md §6.1; hmrec.tick_v2.layout, .records, .guard,
# .publish; a test compares these names with theirs).
WEEKS_DIR, ATTEMPT_FILE = "weeks", "attempt.json"
SUPERSEDED_FILE, REFUSED_FILE = "superseded.json", "refused.json"
RELEASES_DIR, MANIFEST_FILE, WITHDRAWN_FILE = "releases", "manifest.json", "withdrawn.json"
POINTER_DIR, POINTER_FILE = "pointer", "current.json"
RESULTS_DIR = "results"
TICKS_TABLE = "ticks.csv"
TASK_ROWS_DIR = "tasks"
LEGACY_TASKS_TABLE = "tasks.csv"
RELEASE_CHECKS_TABLE = "release_checks.csv"
DONE, SKIPPED, FAILED, KILLED = "done", "skipped", "failed", "killed"

# How an attempt ended (the tag hmrec.outcome).
RELEASED, REFUSED, SUPERSEDED, NO_RELEASE = "released", "refused", "superseded", "no release"
TRUE_TEXT, FALSE_TEXT = "true", "false"
# The longest free text a tag gets here. MLflow 3 allows 8,000 characters in a run's tag and
# fewer in older versions; a longer text is cut, and the tag says where the whole text is.
MAX_TAG_TEXT = 4000
SECONDS_COLUMN = "seconds"
# The columns that select one try's row: unique in a per-try file and in the old tasks.csv.
TRY_WHERE_COLUMNS = ("anchor", "attempt", "unit", "status", "run")


@dataclass(frozen=True)
class PipelineStateRecords:
    """The downloaded small records of one pipeline state of stage 6.

    Attributes:
        name: The state's name ("s6m1-rehearsal").
        key: Its key below the v2 bucket ("states/s6m1-rehearsal").
        folder: The copy of its records (results/<milestone>/state_records/<name>/).
    """

    name: str
    key: str
    folder: Path

    @property
    def results(self) -> Path:
        """{copy}/results/: the state's tables."""
        return self.folder / RESULTS_DIR

    def release_dir(self, release: str) -> Path:
        """{copy}/releases/<release id>/."""
        return self.folder / RELEASES_DIR / release

    def bucket_key(self, relative: str) -> str:
        """The key below the bucket of a file of the state ("states/<state>/<relative>")."""
        return f"{self.key}/{relative}"


@dataclass(frozen=True)
class AttemptRecords:
    """The records of one attempt of a tick.

    Attributes:
        state: The pipeline state.
        anchor: The tick's anchor (ISO date, the folder's name).
        attempt: The attempt's number (from 1).
        record: attempt.json, written once by guard.
        record_file: Where it lies in the copy.
        superseded: superseded.json, or None if the attempt was not superseded.
        refused: refused.json, or None if its release was not refused.
    """

    state: PipelineStateRecords
    anchor: str
    attempt: int
    record: dict[str, Any]
    record_file: Path
    superseded: dict[str, Any] | None
    refused: dict[str, Any] | None

    @property
    def release(self) -> str:
        """The id its release has, or would have: "<anchor>-a<n>"."""
        return f"{self.anchor}-a{self.attempt}"

    def owns(self, row: Mapping[str, str]) -> bool:
        """True if a table row names this attempt (its anchor and its attempt)."""
        return row.get("anchor") == self.anchor and row.get("attempt") == str(self.attempt)


@dataclass(frozen=True)
class TaskTry:
    """One try of a unit (a task, or a shard's task), as its row recorded it.

    Attributes:
        row: The row (column -> text).
        file: The table it was read from.
    """

    row: dict[str, str]
    file: Path


# ---------------------------------------------------------------- small helpers


def tag_text(text: str) -> str:
    """A free text cut to MAX_TAG_TEXT characters; a cut text says that it was cut."""
    if len(text) <= MAX_TAG_TEXT:
        return text
    note = f" ... (cut: {len(text)} characters; the whole text is in the downloaded records)"
    return text[: MAX_TAG_TEXT - len(note)] + note


def required(record: Mapping[str, Any], key: str, where: str) -> Any:
    """record[key].

    Raises:
        ValueError: If the record has no such key, naming the record.
    """
    if key not in record:
        raise ValueError(f"{where}: the record has no field {key!r}")
    return record[key]


def read_json_object(path: Path) -> dict[str, Any]:
    """One JSON object from a file.

    Raises:
        ValueError: If the file does not hold an object.
    """
    content = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"{path}: not a JSON object")
    return content


def read_optional_json(path: Path) -> dict[str, Any] | None:
    """The JSON object of a file, or None if the file does not exist."""
    return read_json_object(path) if path.is_file() else None


def optional_rows(path: Path) -> list[dict[str, str]]:
    """The rows of a CSV table, or [] if the table does not exist (yet)."""
    return read_table(path) if path.is_file() else []


def repo_relative(repo_root: Path, path: Path) -> str:
    """A path relative to the repository root, with "/".

    Raises:
        ValueError: If the path is not inside the repository (the downloaded records are copied
            into results/; a metric's source is named relative to the repository).
    """
    if not path.is_relative_to(repo_root):
        raise ValueError(f"{path} is not inside the repository {repo_root}")
    return path.relative_to(repo_root).as_posix()


# ---------------------------------------------------------------- the states and their records


def records_folder_name(milestone: str) -> str:
    """The folder of a milestone's records: "v2-s6-m1" -> "v2_s6_m1"."""
    return milestone.replace("-", "_")


def pipeline_states(paths: ProjectPaths) -> list[PipelineStateRecords]:
    """The pipeline states of configs/v2/tick.yaml whose records were copied into the repository.

    Only `state_folder` and each state's `name` and `milestone` are read; hmrec.tick_v2.settings
    reads the rest of the file.

    Returns:
        The states in the order of the file; [] where nothing was copied yet.
    """
    document = yaml.safe_load(paths.tick_config_file.read_text(encoding="utf-8"))
    where = paths.tick_config_file.name
    folder = str(required(document, "state_folder", where))
    states: list[PipelineStateRecords] = []
    for entry in required(document, "states", where).values():
        name = str(required(entry, "name", where))
        milestone = str(required(entry, "milestone", where))
        copy = paths.v2_records_dir(records_folder_name(milestone)) / STATE_RECORDS_DIR / name
        if copy.is_dir():
            states.append(PipelineStateRecords(name=name, key=f"{folder}/{name}", folder=copy))
    return states


def read_attempts(state: PipelineStateRecords) -> list[AttemptRecords]:
    """Every attempt whose record attempt.json was downloaded, in the order (anchor, attempt).

    Raises:
        ValueError: If a record names another anchor or attempt than its folder.
    """
    attempts: list[AttemptRecords] = []
    for record_file in (state.folder / WEEKS_DIR).glob(f"*/a*/{ATTEMPT_FILE}"):
        folder = record_file.parent
        anchor, number = folder.parent.name, folder.name.removeprefix("a")
        record = read_json_object(record_file)
        if (str(record.get("anchor")), str(record.get("attempt"))) != (anchor, number):
            raise ValueError(f"{record_file}: the record names another attempt than its folder")
        attempts.append(
            AttemptRecords(
                state=state,
                anchor=anchor,
                attempt=int(number),
                record=record,
                record_file=record_file,
                superseded=read_optional_json(folder / SUPERSEDED_FILE),
                refused=read_optional_json(folder / REFUSED_FILE),
            )
        )
    return sorted(attempts, key=lambda attempt: (attempt.anchor, attempt.attempt))


def read_task_tries(state: PipelineStateRecords) -> list[TaskTry]:
    """Every try's row: one file per try (results/tasks/), and the old results/tasks.csv.

    Returns:
        The tries in the order they were recorded (time, then file).
    """
    files = sorted((state.results / TASK_ROWS_DIR).glob("*.csv"))
    legacy = state.results / LEGACY_TASKS_TABLE
    if legacy.is_file():
        files.append(legacy)
    tries = [TaskTry(row=row, file=file) for file in files for row in read_table(file)]
    return sorted(tries, key=lambda task_try: (task_try.row["recorded_at_utc"], task_try.file))


def require_known_attempts(
    attempts: Sequence[AttemptRecords], rows: Sequence[Mapping[str, str]], what: str
) -> None:
    """Every row that names an attempt has the attempt's record in the copy.

    A row without an anchor (guard's "nothing to do") names no attempt.

    Raises:
        ValueError: If a row names an attempt whose attempt.json was not downloaded.
    """
    for row in rows:
        if row.get("anchor", "") == "":
            continue
        if not any(attempt.owns(row) for attempt in attempts):
            raise ValueError(
                f"{what}: a row names attempt {row.get('attempt')} at {row.get('anchor')}, "
                f"whose {ATTEMPT_FILE} is not in the downloaded records"
            )


# ---------------------------------------------------------------- one run per attempt


def try_metric(task_try: TaskTry, repo_root: Path) -> TrackedMetric:
    """The seconds of one try of a unit, with the row they were read from.

    Raises:
        ValueError: If the status is not done, failed, skipped or killed, or the seconds are not a
            number.
    """
    row = task_try.row
    unit, status, run = row["unit"], row["status"], row["run"]
    if status == DONE:
        key = f"task.{unit}.{SECONDS_COLUMN}"
    elif status in (FAILED, SKIPPED, KILLED):
        key = f"task.{unit}.{status}.{run}.{SECONDS_COLUMN}"
    else:
        raise ValueError(f"{task_try.file}: unknown status {status!r} of unit {unit}")
    value = as_number(row[SECONDS_COLUMN])
    if value is None:
        raise ValueError(f"{task_try.file}: the seconds of unit {unit} are not a number")
    where = tuple((column, row[column]) for column in TRY_WHERE_COLUMNS)
    source = MetricSource(repo_relative(repo_root, task_try.file), "", where, SECONDS_COLUMN)
    return TrackedMetric(key=metric_key(key), value=value, source=source)


def task_tags(tries: Sequence[TaskTry]) -> dict[str, str]:
    """One tag per unit: every try of it, in the order recorded, with its detail.

    E.g. "failed in run 6095… at 2026-12-18T09:28:38+00:00 (InjectedFailure); done in run …".
    """
    tries_by_unit: dict[str, list[str]] = {}
    for task_try in tries:
        row = task_try.row
        text = f"{row['status']} in run {row['run']} at {row['recorded_at_utc']}"
        if row.get("detail"):
            text += f" ({row['detail']})"
        tries_by_unit.setdefault(row["unit"], []).append(text)
    return {
        f"hmrec.task.{unit}": tag_text("; ".join(texts)) for unit, texts in tries_by_unit.items()
    }


def guard_tags(guard_rows: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """One tag per pipeline run of the attempt: guard's decision in it (ticks.csv)."""
    return {
        f"hmrec.guard.{row['run']}": f"{row['recorded_at_utc']}: {row['decision']}"
        for row in guard_rows
    }


def release_check_tags(check_rows: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """One tag per consistency check of the release: "True: <detail>" (release_checks.csv).

    A check recorded twice (o8-publish tried again) keeps both texts, in the order recorded.
    """
    texts: dict[str, list[str]] = {}
    for row in check_rows:
        texts.setdefault(row["check"], []).append(f"{row['passed']}: {row['detail']}")
    tags = {f"hmrec.release_check.{check}": tag_text(" | ".join(t)) for check, t in texts.items()}
    if check_rows:
        passed = sum(row["passed"] == str(True) for row in check_rows)
        tags["hmrec.release_checks_passed"] = f"{passed} of {len(check_rows)}"
    return tags


def outcome_of(attempt: AttemptRecords, manifest: Mapping[str, Any] | None) -> str:
    """How the attempt ended: superseded, refused, released, or no release (open, close-only)."""
    if attempt.superseded is not None:
        return SUPERSEDED
    if attempt.refused is not None:
        return REFUSED
    return RELEASED if manifest is not None else NO_RELEASE


def ending_tags(attempt: AttemptRecords) -> dict[str, str]:
    """Whether the attempt was superseded or its release refused, and why."""
    tags = {
        "hmrec.superseded": TRUE_TEXT if attempt.superseded is not None else FALSE_TEXT,
        "hmrec.refused": TRUE_TEXT if attempt.refused is not None else FALSE_TEXT,
    }
    if attempt.superseded is not None:
        record, where = attempt.superseded, f"{attempt.release} {SUPERSEDED_FILE}"
        tags["hmrec.superseded_reason"] = tag_text(str(required(record, "reason", where)))
        tags["hmrec.superseded_at_utc"] = str(required(record, "superseded_at_utc", where))
        tags["hmrec.superseded_by_commit"] = str(required(record, "superseded_by_commit", where))
        tags["hmrec.superseded_by_job"] = str(required(record, "superseded_by_job", where))
        finished = required(record, "finished_units", where)
        tags["hmrec.superseded_finished_units"] = ", ".join(str(unit) for unit in finished)
    if attempt.refused is not None:
        record, where = attempt.refused, f"{attempt.release} {REFUSED_FILE}"
        failed = required(record, "failed", where)
        tags["hmrec.refused_checks"] = tag_text(", ".join(str(check) for check in failed))
        tags["hmrec.refused_at_utc"] = str(required(record, "refused_at_utc", where))
    return tags


def release_tags(attempt: AttemptRecords, manifest: Mapping[str, Any] | None) -> dict[str, str]:
    """The attempt's release, if it has one: its id, manifest key, state and served ranker.

    Whether the release was withdrawn later is marked on its model version
    (hmrec.tracking.v2_releases), not here: an attempt's run holds only its own records.
    """
    if manifest is None:
        return {}
    where = f"{attempt.release} {MANIFEST_FILE}"
    relative = f"{RELEASES_DIR}/{attempt.release}/{MANIFEST_FILE}"
    return {
        "hmrec.release": attempt.release,
        "hmrec.release_manifest": attempt.state.bucket_key(relative),
        "hmrec.release_state": str(required(manifest, "state", where)),
        "hmrec.ranker_served": str(required(manifest, "ranker_served", where)),
    }


def attempt_tags(attempt: AttemptRecords, repo_root: Path) -> dict[str, str]:
    """The tags of the attempt's own record: where it lies, its code, who opened it, when."""
    record, where = attempt.record, str(attempt.record_file)
    return {
        "hmrec.state_key": attempt.state.key,
        "hmrec.attempt_record": repo_relative(repo_root, attempt.record_file),
        "hmrec.work_state": str(required(record, "work_state", where)),
        "hmrec.git_commit": str(required(record, "git_commit", where)),
        "hmrec.pipeline_digest": str(required(record, "pipeline_digest", where)),
        "hmrec.gpu_digest": str(required(record, "gpu_digest", where)),
        "hmrec.opened_by_run": str(required(record, "opened_by_run", where)),
        "hmrec.opened_at_utc": str(required(record, "opened_at_utc", where)),
    }


def attempt_run(
    attempt: AttemptRecords,
    tries: Sequence[TaskTry],
    guard_rows: Sequence[Mapping[str, str]],
    check_rows: Sequence[Mapping[str, str]],
    repo_root: Path,
) -> TrackedRun:
    """The run of the view for one attempt of a tick (see the module docstring).

    Args:
        attempt: The attempt's records.
        tries: The rows of its tries (every unit, every pipeline run).
        guard_rows: Its rows of ticks.csv.
        check_rows: Its release's rows of release_checks.csv.
        repo_root: The repository root (sources are relative to it).

    Raises:
        ValueError: If a record lacks a field the view reads, or two tries give one metric key.
    """
    manifest_file = attempt.state.release_dir(attempt.release) / MANIFEST_FILE
    manifest = read_optional_json(manifest_file)
    where = str(attempt.record_file)
    kind = str(required(attempt.record, "kind", where))
    tags = {
        **attempt_tags(attempt, repo_root),
        "hmrec.outcome": outcome_of(attempt, manifest),
        **ending_tags(attempt),
        **release_tags(attempt, manifest),
        **release_check_tags(check_rows),
        **guard_tags(guard_rows),
        **task_tags(tries),
    }
    run = TrackedRun(
        experiment=V2_TICKS_EXPERIMENT,
        record_id=f"{V2_TICK_RECORD_PREFIX}/{attempt.state.name}/{attempt.release}",
        run_name=f"{attempt.state.name} {attempt.release} ({kind})",
        record_kind=PIPELINE_RUN,
        params={
            "state": attempt.state.name,
            "anchor": attempt.anchor,
            "week": str(required(attempt.record, "week", where)),
            "attempt": str(attempt.attempt),
            "kind": kind,
            "mode": str(required(attempt.record, "mode", where)),
        },
        tags=tags,
        # A killed try that guard found has no seconds: the unit's tag holds it, no metric does.
        metrics=tuple(
            try_metric(task_try, repo_root)
            for task_try in tries
            if task_try.row["status"] != KILLED or task_try.row[SECONDS_COLUMN]
        ),  # fmt: skip
    )
    return check_unique_keys(run)


def state_runs(state: PipelineStateRecords, repo_root: Path) -> list[TrackedRun]:
    """The runs of the view for every attempt of one pipeline state.

    Raises:
        ValueError: If a task row or a row of ticks.csv names an attempt whose record was not
            downloaded (a partial copy of the records), or a record is incomplete.
    """
    attempts = read_attempts(state)
    tries = read_task_tries(state)
    guard_rows = optional_rows(state.results / TICKS_TABLE)
    check_rows = optional_rows(state.results / RELEASE_CHECKS_TABLE)
    require_known_attempts(attempts, [task_try.row for task_try in tries], f"{state.name} tasks")
    require_known_attempts(attempts, guard_rows, f"{state.name} {TICKS_TABLE}")
    return [
        attempt_run(
            attempt,
            [task_try for task_try in tries if attempt.owns(task_try.row)],
            [row for row in guard_rows if attempt.owns(row)],
            [row for row in check_rows if row.get("release") == attempt.release],
            repo_root,
        )
        for attempt in attempts
    ]


def v2_tick_runs(paths: ProjectPaths) -> list[TrackedRun]:
    """The runs of v2's ticks: every attempt of every pipeline state whose records were copied.

    Empty where nothing of stage 6 was copied into the repository.
    """
    runs: list[TrackedRun] = []
    for state in pipeline_states(paths):
        runs.extend(state_runs(state, paths.project_root))
    return runs


def check_tick_tags(logged: Sequence[LoggedRun], expected: Sequence[TrackedRun]) -> list[str]:
    """The tags of v2's tick runs in the store that differ from their records.

    hmrec.tracking.check compares the metrics; this compares the tags, which say how an attempt
    ended. A run in the store is never changed by a sync, so a run that was logged while its
    attempt was still open differs from its records once the attempt went on.

    Args:
        logged: The runs read from the store.
        expected: The runs the view should hold.

    Returns:
        One line per tag that differs; a run missing from the store is reported by
        hmrec.tracking.check, not here.
    """
    in_store = {run.record_id: run for run in logged if run.experiment == V2_TICKS_EXPERIMENT}
    problems: list[str] = []
    for run in expected:
        stored = in_store.get(run.record_id)
        if run.experiment != V2_TICKS_EXPERIMENT or stored is None:
            continue
        for key, value in sorted(run.all_tags().items()):
            if stored.tags.get(key) != value:
                problems.append(
                    f"{run.experiment} / {run.record_id}: tag {key} is "
                    f"{stored.tags.get(key)!r} in the store and {value!r} in the records "
                    "(rebuild the store: delete artifacts/mlflow/, then make mlflow-sync)"
                )
    return problems
