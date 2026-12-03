"""The inputs of a v2 batch job copied to the machine's local disk (v2-s1-m2, part C).

A v2 job reads its inputs through the Cloud Storage FUSE mount of /gcs. At the start
of a batch job, the files it needs are copied from the mount into a local folder
(configs/v2/gpu_compute.yaml, local_inputs.folder), each is checked against its
manifest by size and sha256, and the job reads them there.

Which files: every file of configs/data_manifest.json below data/processed,
data/bootstrap and artifacts/features (the inputs of the weekly pipeline, the copy of
v2-s1-m0) and every file of configs/v2/r6_chain_manifest.json (the R6 chain models of
the D weeks). Their manifest paths are their keys below the inputs root.

A copy is written under a temporary name and renamed when complete; a file already
there with the recorded size and sha256 is not copied again, so a job that resumes
checks instead of copying.

Bottom layer: this module imports only the standard library and hmrec.data_manifest;
it loads neither polars, torch nor lightgbm (both sides of the batch path use it).
"""

import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hmrec.data_manifest import (
    PIPELINE_INPUT_PREFIXES,
    FileEntry,
    hash_file,
    read_data_manifest,
    select_entries,
)

READ_BLOCK_BYTES = 8 * 1024 * 1024  # files are read 8 MB at a time when timing a read
PARTIAL_SUFFIX = ".partial"


@dataclass(frozen=True)
class CopyReport:
    """What a copy of the inputs did.

    Attributes:
        files: How many files are in the copy.
        bytes: Their total size.
        copied: How many were copied now (the others were there and checked).
        copy_seconds: Time spent copying.
        verify_seconds: Time spent checking sizes and sha256.
    """

    files: int
    bytes: int
    copied: int
    copy_seconds: float
    verify_seconds: float


def needed_inputs(
    data_manifest_file: Path, r6_chain_manifest_file: Path, extra_manifests: Sequence[Path] = ()
) -> list[FileEntry]:
    """The files a batch job of v2 reads, with their recorded size and sha256.

    extra_manifests: manifests of inputs a later milestone added below their own folder
    (v2-s2-m0: configs/v2/article_departments_manifest.json); every file of each is read.
    """
    pipeline = select_entries(read_data_manifest(data_manifest_file), PIPELINE_INPUT_PREFIXES)
    extra = [entry for manifest in extra_manifests for entry in read_data_manifest(manifest)]
    return [*pipeline, *read_data_manifest(r6_chain_manifest_file), *extra]


def entry_problem(file: Path, entry: FileEntry) -> str | None:
    """Why `file` is not the recorded file, or None if it is (size, then sha256)."""
    if not file.is_file():
        return f"{entry.path}: missing"
    size, sha256, _ = hash_file(file)
    if size != entry.size_bytes:
        return f"{entry.path}: size {size}, recorded {entry.size_bytes}"
    if sha256 != entry.sha256:
        return f"{entry.path}: sha256 {sha256}, recorded {entry.sha256}"
    return None


def copy_inputs(source_root: Path, target_root: Path, entries: Sequence[FileEntry]) -> CopyReport:
    """Copy the entries from the mounted inputs to the local folder and check each.

    Args:
        source_root: The mounted inputs root, e.g. /gcs/<v2 bucket>/inputs.
        target_root: The local folder (configs/v2/gpu_compute.yaml).
        entries: The files (needed_inputs).

    Raises:
        ValueError: If a copied file differs from its manifest entry; nothing that
            failed its check is left under its final name.
    """
    if target_root == source_root or source_root in target_root.parents:
        raise ValueError(f"the local copy must lie outside the inputs, got {target_root}")
    copy_seconds = verify_seconds = 0.0
    copied = 0
    for entry in entries:
        target = target_root / entry.path
        started = time.perf_counter()
        present = entry_problem(target, entry) is None
        verify_seconds += time.perf_counter() - started
        if present:
            continue
        started = time.perf_counter()
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + PARTIAL_SUFFIX)
        shutil.copyfile(source_root / entry.path, partial)
        copy_seconds += time.perf_counter() - started
        started = time.perf_counter()
        problem = entry_problem(partial, entry)
        verify_seconds += time.perf_counter() - started
        if problem is not None:
            partial.unlink()
            raise ValueError(f"the copy differs from the manifest: {problem}")
        partial.replace(target)
        copied += 1
    return CopyReport(
        files=len(entries),
        bytes=sum(entry.size_bytes for entry in entries),
        copied=copied,
        copy_seconds=copy_seconds,
        verify_seconds=verify_seconds,
    )


def read_seconds(root: Path, entries: Sequence[FileEntry]) -> dict[str, float]:
    """How long reading each file in full takes below `root` (8 MB blocks).

    Used to compare the mount with the local copy. The local copy is read while it
    is still in the page cache, as a job reads it right after copying it.
    """
    seconds: dict[str, float] = {}
    for entry in entries:
        started = time.perf_counter()
        with (root / entry.path).open("rb") as handle:
            while handle.read(READ_BLOCK_BYTES):
                pass
        seconds[entry.path] = time.perf_counter() - started
    return seconds
