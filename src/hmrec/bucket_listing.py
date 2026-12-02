"""Listings of the objects of one folder of a bucket: read, compare, record (v2-s1-m1).

A copy of a v2 state (`infra/operate.sh v2-copy-state`, docs/proposal.md §5.1) is
made bucket to bucket, so no byte of it passes through this machine. It is checked
from the listings the bucket gives: every object of the source must be in the copy
with the same size, md5 and crc32c, and the copy holds nothing else. The listing of
the copy is then written once to a table under results/. That table is the record a
later run starts from: the same comparison against it says whether the copy is still
the state it was when it was made.

A listing line is "name,size,md5,crc32c", as

    gcloud storage objects list --format 'csv[no-heading](name,size,md5_hash,crc32c_hash)'

prints it. The hashes are in base64. An object composed of parts has no md5, so the
two hashes are compared as text: an empty md5 must stay empty.

Folders: a bucket mounted with gcsfuse may hold an empty object whose name ends with
"/" for a folder (a "folder marker"). A copy may leave out the marker of a folder that
holds other objects, because the folder exists through them. An EMPTY folder of the
source that the copy does not have is a difference.

This module is at the bottom layer and imports only the standard library.
"""

import csv
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

LISTING_COLUMNS = ("key", "size_bytes", "md5_base64", "crc32c_base64")
# One row per copy of a state, in results/v2_s<n>_m<n>/state_copies.csv.
COPY_TABLE = "state_copies.csv"
COPY_COLUMNS = (
    "checked_at",
    "source",
    "target",
    "objects",
    "size_bytes",
    "listing_file",
    "git_commit",
    "git_dirty",
)
V2_RESULTS_FOLDER = re.compile(r"v2_s\d+_m\d+")


@dataclass(frozen=True)
class ListedObject:
    """One object of a listing.

    Attributes:
        size_bytes: The object's size.
        md5: Its md5 in base64, or "" for an object without one.
        crc32c: Its crc32c in base64.
    """

    size_bytes: int
    md5: str
    crc32c: str


def objects_below(rows: Iterable[Sequence[str]], folder: str) -> dict[str, ListedObject]:
    """The objects of a listing that lie below one folder, keyed relative to it.

    Args:
        rows: Listing lines split into (name, size, md5, crc32c); the name is the
            object's full name in the bucket, e.g. "states/a/weeks/x/step.json".
        folder: The folder, e.g. "states/a". Rows below other folders are skipped,
            so one listing of two folders can be split by calling this twice.

    Returns:
        Key relative to the folder (e.g. "weeks/x/step.json") -> the object.

    Raises:
        ValueError: If a row does not have four fields, a size is not a whole
            number, or a key appears twice.
    """
    prefix = folder.rstrip("/") + "/"
    objects: dict[str, ListedObject] = {}
    for row in rows:
        if len(row) != len(LISTING_COLUMNS):
            raise ValueError(f"a listing line has 4 fields (name,size,md5,crc32c), got {row!r}")
        name, size, md5, crc32c = row
        if not name.startswith(prefix):
            continue
        key = name.removeprefix(prefix)
        if key in objects:
            raise ValueError(f"object {name!r} is listed twice")
        objects[key] = ListedObject(int(size), md5.strip(), crc32c.strip())
    return objects


def folders_of(keys: Iterable[str]) -> set[str]:
    """Every folder that holds one of the keys, each ending with "/".

    "weeks/x/step.json" gives "weeks/" and "weeks/x/". A folder marker "weeks/y/"
    gives "weeks/" only: the marker is not inside itself.
    """
    folders: set[str] = set()
    for key in keys:
        parts = key.rstrip("/").split("/")[:-1]
        for depth in range(1, len(parts) + 1):
            folders.add("/".join(parts[:depth]) + "/")
    return folders


def is_folder_marker(key: str, listed: ListedObject) -> bool:
    """True for the empty object a mounted bucket keeps for a folder."""
    return key.endswith("/") and listed.size_bytes == 0


def compare_listings(
    expected: Mapping[str, ListedObject], found: Mapping[str, ListedObject]
) -> list[str]:
    """Compare a copy (or a state now) with what it must be, object by object.

    Args:
        expected: The source's objects, or the recorded listing.
        found: The copy's objects, keyed the same way (relative to their folder).

    Returns:
        One line per difference: an object that is missing, that has another size,
        md5 or crc32c, or that the source does not have. A folder marker missing on
        one side is no difference when that side holds objects inside the folder.
        Empty if the two are the same.
    """
    problems: list[str] = []
    found_folders = folders_of(found)
    expected_folders = folders_of(expected)
    for key in sorted(expected):
        wanted = expected[key]
        if key not in found:
            if is_folder_marker(key, wanted) and key in found_folders:
                continue
            problems.append(f"{key}: missing")
        elif found[key] != wanted:
            problems.append(f"{key}: {found[key]}, expected {wanted}")
    for key in sorted(set(found) - set(expected)):
        if is_folder_marker(key, found[key]) and key in expected_folders:
            continue
        problems.append(f"{key}: not in the source")
    return problems


def write_listing_record(path: Path, objects: Mapping[str, ListedObject]) -> None:
    """Write a listing to a new CSV file, one row per object sorted by key.

    The file is written once: an existing file is never replaced.

    Raises:
        FileExistsError: If the file exists.
    """
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(LISTING_COLUMNS)
        for key in sorted(objects):
            listed = objects[key]
            writer.writerow([key, listed.size_bytes, listed.md5, listed.crc32c])


def read_listing_record(path: Path) -> dict[str, ListedObject]:
    """Read a listing written by write_listing_record.

    Raises:
        ValueError: If the header is not LISTING_COLUMNS or a key appears twice.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or tuple(header) != LISTING_COLUMNS:
            raise ValueError(f"{path}: the header is {header}, expected {list(LISTING_COLUMNS)}")
        objects: dict[str, ListedObject] = {}
        for key, size, md5, crc32c in reader:
            if key in objects:
                raise ValueError(f"{path}: key {key!r} appears twice")
            objects[key] = ListedObject(int(size), md5, crc32c)
    return objects


def listing_file_name(target: str) -> str:
    """The name of the listing record of a copy, e.g. "state_copy_s1m1-v1-after-v4.csv".

    Args:
        target: The copy's folder in the bucket, e.g. "states/s1m1-v1-after-v4".
    """
    return f"state_copy_{target.rstrip('/').rsplit('/', 1)[-1]}.csv"


def require_v2_results_folder(folder: Path, results_root: Path) -> None:
    """Fail unless the records of a copy go to a v2 milestone's folder of results/.

    Raises:
        ValueError: If the folder is not results_root/v2_s<n>_m<n>.
    """
    if folder.parent.resolve() != results_root.resolve() or not V2_RESULTS_FOLDER.fullmatch(
        folder.name
    ):
        raise ValueError(f"the records of a copy go to {results_root}/v2_s<n>_m<n>, got {folder}")


def copy_row(
    checked_at: str,
    source: str,
    target: str,
    objects: Mapping[str, ListedObject],
    listing_file: str,
    git: tuple[str, bool],
) -> dict[str, str]:
    """The row of state_copies.csv for one checked copy (columns COPY_COLUMNS).

    Args:
        checked_at: When the copy was checked (UTC, ISO 8601).
        source: The source's folder in the bucket, e.g. "states/s1m1-v1-baseline".
        target: The copy's folder.
        objects: The copy's objects.
        listing_file: Where its listing record is, relative to the repository.
        git: (commit, dirty) of the code that checked it.
    """
    return {
        "checked_at": checked_at,
        "source": source,
        "target": target,
        "objects": str(len(objects)),
        "size_bytes": str(sum(listed.size_bytes for listed in objects.values())),
        "listing_file": listing_file,
        "git_commit": git[0],
        "git_dirty": str(git[1]),
    }
