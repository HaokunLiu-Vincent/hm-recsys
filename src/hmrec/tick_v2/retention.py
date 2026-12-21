"""Retention of a closed full-customer week (docs/mlops_v2.md §13.1; v2-s6-m2).

After a week W is closed (the next tick's c3-samples has moved W's buyers' rows and built W's
samples, and its c2-evaluate has evaluated W's release), W's shard intermediates are read by
nothing of the pipeline any more. This command LISTS them, with their sizes, and deletes nothing
by default; with `delete` it deletes exactly what it lists. Before its first real deletion the
agent stops and asks the user, with the sizes (AGENTS.md §13: the one exception to "nothing under
states/ is deleted", for this command only).

It is limited to the named folders of a CLOSED week of a STAGE-6 state. It refuses any other
state (a pipeline state of configs/v2/tick.yaml whose name starts with "s6"), a week that is not
closed, a release that is not published or degraded (or, in a state whose releases are all
rehearsals, the smoke, not a rehearsal release: the smoke lists its closed T4 week, as the
rollback may target its rehearsal releases), and any folder outside the list:

    in W's release's work state, for every shard S of W (its shards' table):
        search/S/<every folder>            the candidates, R6's vectors, R5's rows of the shard
        prerank/S/<every folder>           R12's vectors, R4's source, the lookups, the table
        prerank_search/m0-panels/S         the panel
        ranking/S/wide                     the wide table
        final_test/lgb_scores/S            the LightGBM scores
        final_test/dcn_scores/S            the DCNv2 scores
    each folder with its record <folder>.json

Kept: the release's manifest, the records and tables, the models, R5's fit, the samples, every
Top-12 and the serving form, the shards' query lists, and the closing tick's buyers' view of W.
What it costs: W's tables cannot be read again; they can be computed again from the kept models
and inputs, exactly except R5's refit (§7).

Every run writes one table of its own, results/retention_<anchor>.<run>.csv of the pipeline state
(one writer per object): one row per file (key, bytes, the folder's kind, listed or deleted).
This module imports neither torch nor lightgbm.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from hmrec.csv_records import read_rows
from hmrec.paths import RecallDiagnosisPaths
from hmrec.preranking.context import other_paths
from hmrec.ranking.steps import PANELS_RUN
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.tick_v2.guard import superseded, withdrawn
from hmrec.tick_v2.layout import PipelineState, release_attempt
from hmrec.tick_v2.records import bucket_key, read_json
from hmrec.tick_v2.settings import TickSettings
from hmrec.tick_v2.shards import SHARD_COLUMNS, shards_table_file

STAGE6_PREFIX = "s6"
SERVED_STATES = ("published", "degraded")
REHEARSAL = "rehearsal"
CLOSE_UNITS = ("c2-evaluate", "c3-samples")
RETENTION_COLUMNS = ("anchor", "release", "key", "bytes", "kind", "action")
LISTED, DELETED = "listed", "deleted"
WEEK_DAYS = 7


@dataclass(frozen=True)
class RetentionFile:
    """One file retention lists.

    Attributes:
        path: The file (in the mounted bucket).
        key: Its key below the bucket.
        size: Its bytes.
        kind: The folder's kind ("search", "prerank", "panel", "wide", "lgb_scores",
            "dcn_scores").
    """

    path: Path
    key: str
    size: int
    kind: str


def require_stage6(settings: TickSettings, name: str) -> None:
    """The state is a pipeline state of stage 6.

    Raises:
        ValueError: For any other state.
    """
    settings.state(name)
    if not name.startswith(STAGE6_PREFIX):
        raise ValueError(f"{name} is not a stage-6 state: retention refuses it")


def week_release(
    state: PipelineState, anchor: date, allowed: tuple[str, ...] = SERVED_STATES
) -> str:
    """The release of the week at `anchor` that is not withdrawn and whose state is allowed.

    Args:
        state: The pipeline state.
        anchor: The week's anchor.
        allowed: The release states retention accepts: published or degraded, and rehearsal too
            in a state whose releases are all rehearsals (the smoke).

    Raises:
        ValueError: If the week has none.
    """
    for release in reversed(state.releases()):
        if not release.startswith(anchor.isoformat()) or withdrawn(state, release):
            continue
        manifest = read_json(state.manifest_file(release))
        if manifest["state"] in allowed:
            return release
    kinds = " or ".join(allowed)
    raise ValueError(f"the week at {anchor} has no {kinds} release that is not withdrawn")


def require_closed(state: PipelineState, next_anchor: date) -> None:
    """The week before `next_anchor` is closed.

    An attempt at `next_anchor` that is not superseded has the records of both close tasks
    (c3-samples moved the week's buyers' rows and built its samples; c2-evaluate evaluated its
    release).

    Raises:
        ValueError: If no such attempt exists.
    """
    for attempt in state.attempts(next_anchor):
        if superseded(state, next_anchor, attempt):
            continue
        if all(state.task_file(next_anchor, attempt, unit).exists() for unit in CLOSE_UNITS):
            return
    raise ValueError(f"the week before {next_anchor} is not closed: retention refuses it")


def shard_folders(work: RecallDiagnosisPaths, shard: str) -> Iterator[tuple[str, Path]]:
    """The named folders of one shard (see the module docstring), with their kind."""
    for kind, parent in (("search", work.search_week_dir(shard)),
                         ("prerank", work.prerank_week_dir(shard))):  # fmt: skip
        if parent.exists():
            for folder in sorted(path for path in parent.iterdir() if path.is_dir()):
                yield kind, folder
    yield "panel", work.prerank_search_dir(PANELS_RUN, shard)
    yield "wide", work.ranking_output_dir(shard, "wide")
    yield "lgb_scores", work.final_test_dir("lgb_scores", shard)
    yield "dcn_scores", work.final_test_dir("dcn_scores", shard)


def listed_files(work: RecallDiagnosisPaths, bucket_root: Path) -> list[RetentionFile]:
    """Every file retention would delete in a week's work state (its shards' named folders).

    Raises:
        ValueError: If the work state has no shards' table (not a full-customer week).
    """
    table = shards_table_file(work.state_root)
    if not table.exists():
        raise ValueError(f"{work.state_root.name} has no shards' table: not a full-customer week")
    files = []
    for row in read_rows(table, SHARD_COLUMNS):
        for kind, folder in shard_folders(work, row["shard"]):
            record = RecallDiagnosisPaths.r6_record_file(folder)
            paths = sorted(folder.rglob("*")) if folder.exists() else []
            paths += [record] if record.exists() else []
            for path in paths:
                if path.is_file():
                    key = bucket_key(path, bucket_root)
                    files.append(RetentionFile(path, key, path.stat().st_size, kind))
    return files


@dataclass(frozen=True)
class RetentionPlan:
    """What one run of retention lists.

    Attributes:
        release: The closed week's release.
        files: The files it would delete.
        table: This run's table.
    """

    release: str
    files: list[RetentionFile]
    table: Path


def retention(
    settings: TickSettings, paths: RecallDiagnosisPaths, anchor: date, run: str
) -> RetentionPlan:
    """What retention lists for the week at `anchor` (see the module docstring).

    Args:
        settings: configs/v2/tick.yaml.
        paths: The process's paths (its state root is the pipeline state).
        anchor: The closed week's anchor.
        run: The job's key (the table's name).

    Raises:
        ValueError: If the state, the week or its release is refused.
        FileExistsError: If this run's table exists.
    """
    name = paths.state_root.name
    require_stage6(settings, name)
    state = PipelineState(paths.state_root)
    # The smoke's releases are rehearsals (configs/v2/tick.yaml, releases): it has no published
    # one, and its plan lists its closed T4 week (results/v2_s6_m2/job_plan.csv).
    allowed = SERVED_STATES if settings.serves(name) else (*SERVED_STATES, REHEARSAL)
    release = week_release(state, anchor, allowed)
    require_closed(state, anchor + timedelta(days=WEEK_DAYS))
    release_anchor, attempt = release_attempt(release)
    work_key = str(read_json(state.attempt_file(release_anchor, attempt))["work_state"])
    work = other_paths(paths, work_key)
    table = state.results / f"retention_{anchor.isoformat()}.{run}.csv"
    if table.exists():
        raise FileExistsError(f"{table.name} exists: one table per run")
    return RetentionPlan(release, listed_files(work, state.root.parent.parent), table)


def record(
    table: Path, anchor: date, release: str, files: list[RetentionFile], action: str
) -> None:
    """This run's table, one row per file, written in ONE write.

    Never row by row: the table lies in the mounted bucket, where every append uploads the whole
    object again. A full week has 3,852 files; appending took about a second a row, and the first
    listing at full size could not have ended within its hour (v2-s6-m2, 2026-12-21).
    """
    rows = [
        {
            "anchor": anchor.isoformat(),
            "release": release,
            "key": file.key,
            "bytes": str(file.size),
            "kind": file.kind,
            "action": action,
        }
        for file in files
    ]
    write_new_table(table, RETENTION_COLUMNS, rows)


def delete(files: list[RetentionFile]) -> int:
    """Delete exactly the listed files; the bytes deleted (only with the user's word)."""
    deleted = 0
    for file in files:
        file.path.unlink()
        deleted += file.size
    return deleted
