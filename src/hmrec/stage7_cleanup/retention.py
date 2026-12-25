"""Point 9 of the task: what the pipeline's own retention command would delete (v2-s7-m0).

`scripts/v2_tick.py --retention <anchor> --delete` (hmrec.tick_v2.retention; docs/mlops_v2.md §13.1)
has deleted nothing in the cloud so far. Before the user decides, three things are found out here
without a job:

    what it lists      its rule applied to the new listing: the named folders of every shard of a
                       closed week, each with its record <folder>.json. The same rule on the weeks
                       that m2 and m3 listed must give their tables, key by key
    what it deletes    the command itself, run on a copy of the state on this laptop: every file has
                       the name and the size of its object; the small records have their content,
                       every other file is empty space, and no network is there
    how long it takes  read from the times at which a tick moved the same files through the mount

This module calls nothing. It imports neither polars, torch nor lightgbm.
"""

import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from statistics import median

from hmrec.stage7_cleanup.lists import Listed

RETENTION_COLUMNS = (
    "state",
    "what",
    "files",
    "bytes",
    "in_the_bucket_with_this_size",
    "on_the_delete_list",
    "on_the_keep_list",
    "basis",
)
COPY_COLUMNS = (
    "state",
    "files_before",
    "named_by_the_rule",
    "gone",
    "bytes_gone",
    "changed",
    "new",
    "exit_code",
    "last_line",
    "passed",
)
RATE_COLUMNS = ("kind", "folders", "files", "median_seconds_a_file", "largest_seconds_a_file")
# The named folders of one shard, below the week's work state.
SHARD_FOLDER = re.compile(
    r"(?P<folder>(?P<kind>search|prerank)/S\d+/[^/]+"
    r"|(?P<panel>prerank_search/m0-panels)/S\d+"
    r"|(?P<wide>ranking)/S\d+/wide"
    r"|(?P<scores>final_test/(?:lgb|dcn)_scores)/S\d+)"
)
FEWEST_FILES = 5
# The key a job of the copy gets, as v2-submit gives every job one; the new files are named by it.
COPY_KEY = "retention-on-a-copy"


def shard_folder(inside: str) -> tuple[str, str]:
    """(the kind, the shard's folder) of a file below the work state; ("", "") if in none."""
    found = SHARD_FOLDER.match(inside)
    if found is None or not inside[found.end() :].startswith("/"):
        return "", ""
    kind = next(value for name, value in found.groupdict().items() if value and name != "folder")
    return kind, found["folder"]


def files_of_the_rule(objects: Sequence[Listed], work: str) -> list[Listed]:
    """What the command would delete of a work state.

    These are the files of the shards' folders, and the record <folder>.json of each such folder.
    A marker is a folder for the command, no file.

    Args:
        objects: The objects of the bucket, or of this state.
        work: The work state of the closed week's release, "states/<name>".
    """
    inside = {
        one.key.removeprefix(f"{work}/"): one
        for one in objects
        if one.key.startswith(f"{work}/") and not one.key.endswith("/")
    }
    folders = {folder for _, folder in map(shard_folder, inside) if folder}
    records = {f"{folder}.json" for folder in folders}
    return [one for name, one in inside.items() if shard_folder(name)[1] or name in records]


def retention_row(
    state: str,
    what: str,
    files: Mapping[str, int],
    lists: tuple[Sequence[Listed], Sequence[Listed]],
    basis: str,
) -> dict[str, str]:
    """One row of retention.csv: some files against the two lists.

    Args:
        state: The pipeline state.
        what: What the files are.
        files: Key -> its bytes.
        lists: The keep list and the delete list.
        basis: Where the files come from.
    """
    stays, goes = ({one.key: one.size for one in objects} for objects in lists)
    there = {**stays, **goes}
    return {
        "state": state,
        "what": what,
        "files": str(len(files)),
        "bytes": str(sum(files.values())),
        "in_the_bucket_with_this_size": str(sum(there.get(key) == n for key, n in files.items())),
        "on_the_delete_list": str(len(files.keys() & goes.keys())),
        "on_the_keep_list": str(len(files.keys() & stays.keys())),
        "basis": basis,
    }


def build_copy(objects: Sequence[Listed], records: Path, folder: Path) -> int:
    """A copy of some states: real records, and for everything else a file without content.

    Args:
        objects: The objects of the states, from the two lists.
        records: Where this laptop keeps the small records of every state, laid out by key.
        folder: A new folder outside the repository, laid out like the bucket.

    Returns:
        How many files have their real content.
    """
    real = 0
    for one in objects:
        path = folder / one.key
        if one.key.endswith("/"):
            path.mkdir(parents=True, exist_ok=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        record = records / one.key
        if record.is_file() and record.stat().st_size == one.size:
            path.write_bytes(record.read_bytes())
            real += 1
        else:
            # A hole of this size: it takes no room on the disk, and the command reads no content.
            with path.open("wb") as handle:
                handle.truncate(one.size)
    return real


def sizes_and_times(folder: Path) -> dict[str, tuple[int, int]]:
    """Every file below a folder: its path inside it -> (its size, when it was last written)."""
    return {
        path.relative_to(folder).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in folder.rglob("*")
        if path.is_file()
    }


def copy_row(
    state: str,
    named: Mapping[str, int],
    before: Mapping[str, tuple[int, int]],
    after: Mapping[str, tuple[int, int]],
    said: tuple[int, str],
) -> dict[str, str]:
    """What the command did to the copy: it must delete exactly what the rule names.

    Args:
        state: The pipeline state.
        named: Key -> bytes of the files of the rule.
        before: The copy before the run (sizes_and_times).
        after: And after it.
        said: The exit code of the command and its last line.
    """
    gone = {key: before[key][0] for key in before.keys() - after.keys()}
    changed = [key for key in before.keys() & after.keys() if before[key] != after[key]]
    new = sorted(after.keys() - before.keys())
    # Its own table, and the two records of the job (hmrec.job_once).
    own = [key for key in new if key.startswith(f"{state}/") and COPY_KEY in key]
    passed = said[0] == 0 and gone == dict(named) and not changed and len(own) == len(new) == 3
    return {
        "state": state,
        "files_before": str(len(before)),
        "named_by_the_rule": str(len(named)),
        "gone": str(len(gone)),
        "bytes_gone": str(sum(gone.values())),
        "changed": str(len(changed)),
        "new": " ".join(new),
        "exit_code": str(said[0]),
        "last_line": said[1],
        "passed": str(passed),
    }


def rate_rows(rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """How long a tick took to move one file of a shard's folder through the mount, by kind.

    A folder is committed by moving its files one after another; a move writes the object anew and
    deletes the old one. So the time from a folder's first file to its last, over the files between
    them, is more than one deletion takes. The times are whole seconds: a folder needs some files.

    Args:
        rows: The files of a work state: object (below the state) and written_at_utc.
    """
    times: dict[tuple[str, str], list[datetime]] = {}
    for row in rows:
        kind, folder = shard_folder(row["object"])
        if folder and not row["object"].endswith("/"):
            written = datetime.fromisoformat(row["written_at_utc"].replace("Z", "+00:00"))
            times.setdefault((kind, folder), []).append(written)
    kinds: dict[str, list[tuple[int, float]]] = {}
    for (kind, _), written in times.items():
        if len(written) >= FEWEST_FILES:
            seconds = (max(written) - min(written)).total_seconds() / (len(written) - 1)
            kinds.setdefault(kind, []).append((len(written), seconds))
    return [
        {
            "kind": kind,
            "folders": str(len(folders)),
            "files": str(sum(count for count, _ in folders)),
            "median_seconds_a_file": repr(round(median(seconds for _, seconds in folders), 3)),
            "largest_seconds_a_file": repr(round(max(seconds for _, seconds in folders), 3)),
        }
        for kind, folders in sorted(kinds.items())
    ]
