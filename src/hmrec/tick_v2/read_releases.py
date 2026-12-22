"""m2's two published releases, read with m3's code (v2-s6-m3; docs/mlops_v2.md §8.4).

m3 changed what a tick writes and checks (every table names the checkpoints behind it), so its code
does not continue a state that m2's code made. m2's releases must still be read:
the live service answers from one of them, and m4's drill 5 rolls back between copies of the two
(the user's addition c of 2026-12-22). A job of its own reads them on the real state (configs/v2/
tick.yaml, release_reading; scripts/v2_tick.py --read-releases) and writes only its own state:

    each release    everything a rollback to it checks (hmrec.tick_v2.pointer.check_target): it
                    exists and is not withdrawn, every file of its manifest has its sha256, and its
                    serving form loads with the service's own loader
    the pointer     the release it names, loaded with the pointer's checks, as the service does

The table results/release_reading.csv of the reading's state is written once: one row a release and
one for the pointer, each with what was read or why it was not. Then a row that could not be read
stops the job with an error (and the milestone: drill 5 and the live service depend on it).

This module imports neither torch nor lightgbm.
"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.logging_utils import get_logger
from hmrec.paths import ProjectPaths
from hmrec.recall_diagnosis.context import load_v2_process
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.serving_release import LoadedRelease, load_current, load_release, read_manifest
from hmrec.tick_v2.layout import PipelineState, state_root_of
from hmrec.tick_v2.pointer import check_target
from hmrec.tick_v2.settings import load_tick_settings

LOGGER = get_logger("tick_v2.read_releases")

TABLE = "release_reading.csv"
POINTER = "pointer/current.json"
COLUMNS = (
    "read", "readable", "release", "state", "ranker", "manifest_sha256", "files", "bytes",
    "customers", "articles_per_customer", "fallback_articles", "seconds", "detail",
)  # fmt: skip


@dataclass(frozen=True)
class ReleaseReading:
    """configs/v2/tick.yaml, release_reading.

    Attributes:
        state: The reading's own state ("states/<name>").
        pipeline: The pipeline state whose releases are read, never written.
        releases: Their ids.
    """

    state: str
    pipeline: str
    releases: tuple[str, ...]


def read_release_reading(raw: Mapping[str, Any]) -> ReleaseReading:
    """The release_reading section of configs/v2/tick.yaml."""
    fields = raw["release_reading"]
    releases = tuple(str(release) for release in fields["releases"])
    return ReleaseReading(str(fields["state"]), str(fields["pipeline"]), releases)


def loaded_fields(state: PipelineState, loaded: LoadedRelease) -> dict[str, str]:
    """What a loaded release's row says, from the loader's answer and the manifest's files."""
    info, record = loaded.info, loaded.serving.record
    manifest, _ = read_manifest(state.manifest_file(info.release_id))
    return {
        "release": info.release_id,
        "state": info.state,
        "ranker": info.ranker,
        "manifest_sha256": info.manifest_sha256,
        "files": str(len(manifest["files"])),
        "bytes": str(sum(int(entry["bytes"]) for entry in manifest["files"])),
        "customers": str(record.n_customers),
        "articles_per_customer": str(record.top_k),
        "fallback_articles": str(len(record.description.fallback.article_ids)),
    }


def reading_row(
    state: PipelineState, name: str, load: Callable[[], LoadedRelease]
) -> dict[str, str]:
    """One row of the table: what was read, or why it was not.

    The error goes into the row, and run_release_reading fails after the table is written: the
    other releases are read all the same, and the state holds what happened.

    Args:
        state: The pipeline state that is read.
        name: What the row reads (a release id, or POINTER).
        load: Loads it with every check.
    """
    started = time.perf_counter()
    fields: dict[str, str] = {column: "" for column in COLUMNS}
    readable, detail = "yes", ""
    try:
        fields.update(loaded_fields(state, load()))
    except (ValueError, OSError, KeyError) as error:
        # ReleaseError is a ValueError; a missing file is an OSError; a missing field a KeyError.
        readable, detail = "no", f"{type(error).__name__}: {error}"[:500]
        LOGGER.error("%s cannot be read: %s", name, detail)
    seconds = time.perf_counter() - started
    return {**fields, "read": name, "readable": readable, "seconds": repr(seconds),
            "detail": detail}  # fmt: skip


def reading_rows(state: PipelineState, releases: tuple[str, ...]) -> list[dict[str, str]]:
    """A row a release, then the pointer's (see the module docstring)."""

    def checked(release: str) -> Callable[[], LoadedRelease]:
        def load() -> LoadedRelease:
            check_target(state, release, allow_rehearsal=False)
            return load_release(state.root, release, allow_rehearsal=False)

        return load

    rows = [reading_row(state, release, checked(release)) for release in releases]
    return [*rows, reading_row(state, POINTER, lambda: load_current(state.root))]


def run_release_reading(project: ProjectPaths, environment: Mapping[str, str]) -> int:
    """The reading's job (see the module docstring); 0 if everything could be read.

    Raises:
        ValueError: If the process's state is not the reading's.
        RuntimeError: If something could not be read (after the table is written).
    """
    process = load_v2_process(project, environment)
    reading = read_release_reading(load_tick_settings(project.tick_config_file).raw)
    root: Path = process.paths.state_root
    if f"{root.parent.name}/{root.name}" != reading.state:
        raise ValueError(f"the releases are read on {reading.state}, not on {root.name}")
    rows = reading_rows(PipelineState(state_root_of(root, reading.pipeline)), reading.releases)
    write_new_table(root / "results" / TABLE, COLUMNS, rows)
    unread = [row["read"] for row in rows if row["readable"] != "yes"]
    if unread:
        raise RuntimeError(f"{unread} of {reading.pipeline} cannot be read by this code: stop")
    LOGGER.info("%d releases of %s and its pointer can be read", len(rows) - 1, reading.pipeline)
    return 0
