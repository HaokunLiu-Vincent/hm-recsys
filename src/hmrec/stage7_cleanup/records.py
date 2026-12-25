"""The small records of the states that are deleted, against this laptop (v2-s7-m0).

`infra/operate.sh v2-download-records` copies a state's small records, its JSON files and CSV
tables, into artifacts/v2_cloud/ (not in git). Before a state goes, every file that this rule names
must be there with the size of its object. What the rule leaves out is counted by its kind, so that
a small file it misses is seen before it is gone.

This module only reads. It imports neither polars, torch nor lightgbm.
"""

import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from hmrec.stage7_cleanup.lists import IN_ALL, NO_FOLDER, Listed, folder_of
from hmrec.stage7_cleanup.mirror import same_content

RECORD_COLUMNS = (
    "folder",
    "records_due",
    "bytes_due",
    "here_with_this_size",
    "missing",
    "left_out",
    "bytes_left_out",
    "left_out_but_here",
    "left_out_kinds",
)
CONTENT_COLUMNS = ("what", "files", "bytes", "same_content", "other_content", "missing")
# Left out by the rule and fetched all the same: text that a document may want to quote. The kinds
# are those of kind_left_out; "" is a small record of the rule.
FETCHED = {
    "": "the small records that v2-download-records takes",
    ".log": "log files, which it leaves out",
    ".failed": "failed tries, which it leaves out",
}
# The rule of v2-download-records: what it leaves out (tests/unit/test_stage7_cleanup_lists.py
# compares the two).
LEFT_OUT_ENDINGS = (".parquet", ".npy", ".pt", ".bin", ".txt", ".log")
LEFT_OUT_FOLDERS = re.compile(r"(?:^|/)\.staging/|^\.volume-check/|^submission/")
FAILED_TRIES = re.compile(r"(?:^|/)\.failed/")
# A drill's failed tries are its evidence: its state's are downloaded too.
DRILL_STATE = re.compile(r"states/s6m[45]-drill-")


def kind_left_out(key: str) -> str:
    """Why the rule leaves a file out: its ending or its folder; "" for a small record."""
    folder = folder_of(key)
    inside = key[len(folder) + 1 :]
    ending = PurePosixPath(key).suffix
    if ending in LEFT_OUT_ENDINGS:
        return ending
    found = LEFT_OUT_FOLDERS.search(inside)
    if found is None and DRILL_STATE.match(folder) is None:
        found = FAILED_TRIES.search(inside)
    return "" if found is None else found.group(0).strip("/")


def is_here(one: Listed, local: Path) -> bool:
    """True if the file lies on this laptop with the size of its object."""
    path = local / one.key
    return path.is_file() and path.stat().st_size == one.size


def record_rows(objects: Sequence[Listed], local: Path) -> list[dict[str, str]]:
    """small_records.csv: one row per folder and their total; markers are not counted.

    Args:
        objects: The objects of the folders that lose something.
        local: artifacts/v2_cloud/, laid out like the bucket.
    """
    folders: dict[str, list[Listed]] = {}
    for one in objects:
        if not one.key.endswith("/"):
            folders.setdefault(folder_of(one.key), []).append(one)
    folders.pop(NO_FOLDER, None)

    def row(name: str, files: Sequence[Listed]) -> dict[str, str]:
        kinds = {one.key: kind_left_out(one.key) for one in files}
        due = [one for one in files if not kinds[one.key]]
        others = [one for one in files if kinds[one.key]]
        here = sum(is_here(one, local) for one in due)
        counted = Counter(kinds[one.key] for one in others)
        return {
            "folder": name,
            "records_due": str(len(due)),
            "bytes_due": str(sum(one.size for one in due)),
            "here_with_this_size": str(here),
            "missing": str(len(due) - here),
            "left_out": str(len(others)),
            "bytes_left_out": str(sum(one.size for one in others)),
            "left_out_but_here": str(sum(is_here(one, local) for one in others)),
            "left_out_kinds": ", ".join(f"{kind} {n}" for kind, n in sorted(counted.items())),
        }

    rows = [row(name, folders[name]) for name in sorted(folders)]
    return [*rows, row(IN_ALL, [one for files in folders.values() for one in files])]


def content_rows(objects: Sequence[Listed], local: Path) -> list[dict[str, str]]:
    """small_records_content.csv: every fetched file against the hash of its object, by its kind.

    small_records.csv compares sizes. A file can have the right size and another content, and once
    its object is gone nobody can look again.

    Args:
        objects: The objects of the folders that lose something.
        local: artifacts/v2_cloud/, laid out like the bucket.
    """
    kinds: dict[str, list[Listed]] = {kind: [] for kind in FETCHED}
    for one in objects:
        kind = kind_left_out(one.key)
        if kind in kinds and not one.key.endswith("/") and folder_of(one.key) != NO_FOLDER:
            kinds[kind].append(one)
    rows = []
    for kind, files in kinds.items():
        missing = sum(not (local / one.key).is_file() for one in files)
        same = sum(same_content(local / one.key, one) for one in files)
        rows.append(
            {
                "what": FETCHED[kind],
                "files": str(len(files)),
                "bytes": str(sum(one.size for one in files)),
                "same_content": str(same),
                "other_content": str(len(files) - missing - same),
                "missing": str(missing),
            }
        )
    return rows
