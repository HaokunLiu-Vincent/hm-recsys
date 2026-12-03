"""Part C of v2-s1-m2: reading the inputs through the mount against the local copy.

Measured by the parent process of the CPU benchmark job, in this order:

    read-mount         each input file read in full through the mount (before the copy)
    load-tables-mount  the shared tables of the batch path loaded through the mount
    copy, verify       the copy to the local disk and its check (hmrec.local_inputs)
    read-local         each file read in full from the local copy (in the page cache,
                       as a job reads it right after the copy)
    load-tables-local  the shared tables loaded from the local copy

One row per measurement in {state}/results/local_inputs.csv.

This module imports neither torch nor lightgbm.
"""

import time
from collections.abc import Sequence

from hmrec.config import PreprocessConfig
from hmrec.data_manifest import FileEntry
from hmrec.local_inputs import CopyReport, read_seconds
from hmrec.paths import RecallDiagnosisPaths
from hmrec.recall.inputs import load_shared_tables


def file_rows(
    what: str, seconds: dict[str, float], entries: Sequence[FileEntry]
) -> list[dict[str, str]]:
    """One row per file: what was measured, the file, its size, the seconds."""
    sizes = {entry.path: entry.size_bytes for entry in entries}
    return [
        {"what": what, "file": key, "bytes": str(sizes[key]), "seconds": repr(value), "detail": ""}
        for key, value in seconds.items()
    ]


def load_tables_row(
    what: str, paths: RecallDiagnosisPaths, preprocess: PreprocessConfig, where: str
) -> dict[str, str]:
    """The time to load the shared tables of the batch path from the paths' inputs.

    The detail says where they were loaded from in words, never the path: the path of
    the mount holds the bucket's name, which no record of the repository may hold
    (AGENTS.md §12).
    """
    started = time.perf_counter()
    load_shared_tables(paths, preprocess)
    seconds = time.perf_counter() - started
    return {
        "what": what,
        "file": "",
        "bytes": "",
        "seconds": repr(seconds),
        "detail": where,
    }


def mount_rows(
    paths: RecallDiagnosisPaths, entries: Sequence[FileEntry], preprocess: PreprocessConfig
) -> list[dict[str, str]]:
    """The reads through the mount (run them BEFORE the copy)."""
    rows = file_rows("read-mount", read_seconds(paths.inputs_root, entries), entries)
    return [*rows, load_tables_row("load-tables-mount", paths, preprocess, "the mount")]


def local_rows(
    paths: RecallDiagnosisPaths,
    entries: Sequence[FileEntry],
    preprocess: PreprocessConfig,
    report: CopyReport,
) -> list[dict[str, str]]:
    """The copy, its check, and the reads from the local copy."""
    detail = f"{report.copied} of {report.files} files copied"
    rows = [
        {
            "what": "copy",
            "file": "",
            "bytes": str(report.bytes),
            "seconds": repr(report.copy_seconds),
            "detail": detail,
        },
        {
            "what": "verify",
            "file": "",
            "bytes": str(report.bytes),
            "seconds": repr(report.verify_seconds),
            "detail": "size and sha256 of every file",
        },
    ]
    rows += file_rows("read-local", read_seconds(paths.inputs_root, entries), entries)
    return [*rows, load_tables_row("load-tables-local", paths, preprocess, "the local copy")]
