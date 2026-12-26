"""The two lists of objects: what stays in the v2 bucket and what goes (v2-s7-m0).

The measure is `infra/operate.sh v2-bucket-listings` (a CSV file per folder of the bucket: name,
size, md5, crc32c) and `v2-bucket-loose` (the objects that lie in no folder). The keep list is the
keep set of stage 6, made by its own rules (hmrec.stage6_close.bucket), and the folders the config
adds; the delete list is every other object. So each object of the bucket is on exactly one list.

The lists are published. A key never holds the bucket's name, but a key of the pipelines' root holds
the PROJECT'S NUMBER as a folder; it is replaced by a word before a key is written or compared.

This module imports neither polars, torch nor lightgbm.
"""

import csv
import io
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from hmrec.stage6_close.bucket import (
    BYTES_PER_GIB,
    FOLDERS_FILE,
    NamedFiles,
    StoredObject,
    keep_rows,
    kept_keys,
)
from hmrec.stage6_close.settings import Stage6Close
from hmrec.stage7_cleanup.settings import ObjectRules, file_sha256

KEEP_FILE, DELETE_FILE = "objects_keep.csv", "objects_delete.csv"
KEEP_COLUMNS = ("key", "bytes", "md5", "crc32c")
DELETE_COLUMNS = ("key", "bytes", "crc32c")
FOLDER_COLUMNS = (
    "folder",
    "goes",
    "objects_kept",
    "bytes_kept",
    "objects_deleted",
    "bytes_deleted",
    "gib_deleted",
)
LISTS_COLUMNS = ("file", "rows", "bytes_of_the_rows", "sha256", "listed_at_utc")
HOLDS_FILE = "bucket_after.csv"
HOLDS_COLUMNS = (
    "folder",
    "objects",
    "bytes",
    "gib",
    "usd_per_month",
    "written_by_phase_2",
    "listed_at_utc",
)
# The folder of the keys that lie in none: the markers `states/` and `scratch/` themselves.
NO_FOLDER = "(the markers states/ and scratch/ themselves)"
IN_ALL = "in all"
WHOLE = "whole"  # what folders.csv says of a folder of which nothing stays
PARENTS = ("states", "scratch")
# <root>/<state>/<the project's number>/...: only the pipelines' root has such a folder.
NUMBER_FOLDER = re.compile(r"^(pipelines/[^/]+/)[0-9]+(?=/)")
NUMBER_WORD = "<project number>"
# Every key a deletion may name: below states/ or scratch/, of plain characters only. A wildcard, a
# space, a quote or a backslash in a key would stop the lists.
DELETABLE_KEY = re.compile(r"(?:states|scratch)/[A-Za-z0-9_./=-]*")


@dataclass(frozen=True)
class Listed:
    """One object of a listing; its md5 is "" if it was written in parts (a composite object)."""

    key: str
    size: int
    md5: str
    crc32c: str


def without_number(key: str) -> str:
    """The key without the project's number."""
    return NUMBER_FOLDER.sub(rf"\g<1>{NUMBER_WORD}", key)


def folder_of(key: str) -> str:
    """The folder of the bucket's list that holds a key (states/<name>, or a top folder)."""
    parts = key.split("/")
    if parts[0] in PARENTS:
        return "/".join(parts[:2]) if parts[1] else NO_FOLDER
    return parts[0]


def read_listing(path: Path) -> list[Listed]:
    """The objects of one listing file."""
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            Listed(without_number(row[0]), int(row[1] or 0), row[2], row[3])
            for row in csv.reader(handle)
            if row
        ]


def read_bucket(folder: Path, loose: Path) -> dict[str, list[Listed]]:
    """Folder of the bucket -> its objects, then the objects that lie in none.

    Args:
        folder: The folder of `v2-bucket-listings`: folders.txt and a file per folder.
        loose: The answer of `v2-bucket-loose`.

    Raises:
        ValueError: If a folder's listing is missing, an object lies in another folder than its
            listing says, a hash is missing, or a key is listed twice.
    """
    listings = {}
    for name in (folder / FOLDERS_FILE).read_text(encoding="utf-8").split():
        path = folder / f"{name.replace('/', '_')}.csv"
        if not path.exists():
            raise ValueError(f"{name} was not listed")
        listings[name] = read_listing(path)
    listings[NO_FOLDER] = read_listing(loose)
    for name, objects in listings.items():
        outside = [one.key for one in objects if folder_of(one.key) != name]
        if outside:
            raise ValueError(f"the listing of {name} holds {outside[0]}")
    everything = [one for objects in listings.values() for one in objects]
    if any(not one.crc32c for one in everything):
        raise ValueError("an object is listed without its crc32c")
    if len({one.key for one in everything}) != len(everything):
        raise ValueError("a key is listed twice")
    return listings


def with_additions(stage6: Stage6Close, rules: ObjectRules) -> Stage6Close:
    """The settings of stage 6 with the folders that this milestone keeps beside its keep set."""
    return replace(stage6, keep=(*stage6.keep, *rules.also_kept))


def stored(listings: Mapping[str, Sequence[Listed]]) -> dict[str, list[StoredObject]]:
    """The listings in the form of hmrec.stage6_close.bucket (key and size)."""
    return {
        name: [StoredObject(one.key, one.size) for one in objects]
        for name, objects in listings.items()
    }


def split(
    listings: Mapping[str, Sequence[Listed]], stage6: Stage6Close, named: NamedFiles
) -> tuple[list[Listed], list[Listed]]:
    """(what stays, what goes), each sorted by key: every object is in exactly one of them.

    Args:
        listings: The bucket.
        stage6: The settings whose keep rows make the keep list (with_additions).
        named: The files that the manifests of the two releases name.

    Raises:
        ValueError: If a key that would go lies outside states/ and scratch/ or holds a character
            that no key of this project has.
    """
    kept = kept_keys(stored(listings), stage6, named)
    everything = sorted((one for objects in listings.values() for one in objects), key=by_key)
    goes = [one for one in everything if one.key not in kept]
    for one in goes:
        if DELETABLE_KEY.fullmatch(one.key) is None:
            raise ValueError(f"{one.key!r} may not be on the delete list")
    return [one for one in everything if one.key in kept], goes


def by_key(one: Listed) -> str:
    """The order of the lists."""
    return one.key


def total_bytes(objects: Iterable[Listed]) -> int:
    """The bytes of some objects."""
    return sum(one.size for one in objects)


def check_counts(stays: Sequence[Listed], goes: Sequence[Listed], rules: ObjectRules) -> None:
    """The two lists hold what the config says.

    Raises:
        ValueError: If a number differs.
    """
    found = (len(stays), len(goes), total_bytes(goes))
    expected = (rules.kept_objects, rules.deleted_objects, rules.deleted_bytes)
    if found != expected:
        raise ValueError(f"(kept, deleted, bytes deleted) are {found}, expected {expected}")


def check_parts(
    listings: Mapping[str, Sequence[Listed]],
    stage6: Stage6Close,
    named: NamedFiles,
    before: Sequence[Mapping[str, str]],
) -> int:
    """The keep set of stage 6, made again, equals its committed table part by part; the parts.

    Args:
        listings: The bucket now.
        stage6: The settings of stage 6, without this milestone's additions.
        named: The files that the manifests of the two releases name.
        before: The rows of the committed keep_set.csv.

    Raises:
        ValueError: If a part has other objects or bytes, or is new or gone.
    """
    columns = ("in_the_set", "purpose", "folder", "parts", "objects", "bytes")
    now = keep_rows(stored(listings), stage6, named, "")
    then, today = ([tuple(row[name] for name in columns) for row in rows] for rows in (before, now))
    if then != today:
        raise ValueError(f"the keep set differs: {sorted(set(then) ^ set(today))[:4]}")
    return len(today)


def folder_rows(stays: Sequence[Listed], goes: Sequence[Listed]) -> list[dict[str, str]]:
    """folders.csv: one row per folder, with what stays and what goes, and their total."""
    names = sorted({folder_of(one.key) for one in (*stays, *goes)})
    by_folder: dict[str, tuple[list[Listed], list[Listed]]] = {name: ([], []) for name in names}
    for position, objects in enumerate((stays, goes)):
        for one in objects:
            by_folder[folder_of(one.key)][position].append(one)

    def row(name: str, kept: Sequence[Listed], gone: Sequence[Listed]) -> dict[str, str]:
        return {
            "folder": name,
            "goes": "nothing" if not gone else ("partly" if kept else WHOLE),
            "objects_kept": str(len(kept)),
            "bytes_kept": str(total_bytes(kept)),
            "objects_deleted": str(len(gone)),
            "bytes_deleted": str(total_bytes(gone)),
            "gib_deleted": repr(round(total_bytes(gone) / BYTES_PER_GIB, 3)),
        }

    rows = [row(name, *by_folder[name]) for name in names]
    return [*rows, {**row(IN_ALL, stays, goes), "goes": ""}]


def holds_rows(
    now: Sequence[Listed], written: Sequence[Listed], usd_per_gib_month: float, listed_at: str
) -> list[dict[str, str]]:
    """bucket_after.csv: one row per folder of the bucket after the deletion, and their total.

    Args:
        now: Every object of the bucket, from a new listing.
        written: The objects that phase 2 itself wrote and that stay.
        usd_per_gib_month: The list price of the storage.
        listed_at: When the bucket was listed (UTC).
    """
    from_phase_2 = {one.key for one in written}

    def row(name: str, objects: Sequence[Listed]) -> dict[str, str]:
        gib = total_bytes(objects) / BYTES_PER_GIB
        return {
            "folder": name,
            "objects": str(len(objects)),
            "bytes": str(total_bytes(objects)),
            "gib": repr(round(gib, 3)),
            "usd_per_month": repr(round(gib * usd_per_gib_month, 4)),
            "written_by_phase_2": str(sum(one.key in from_phase_2 for one in objects)),
            "listed_at_utc": listed_at,
        }

    names = sorted({folder_of(one.key) for one in now})
    rows = [row(name, [one for one in now if folder_of(one.key) == name]) for name in names]
    return [*rows, row(IN_ALL, now)]


def second_list(
    written: Sequence[Listed], now: Sequence[Listed], folders: Sequence[Mapping[str, str]]
) -> list[Listed]:
    """What phase 2 itself wrote into folders that go whole: a delete list of its own.

    The first list was made before these objects existed. The retention command writes three files
    into the state of the smoke, and that state goes.

    Args:
        written: The objects, named one by one when they were written (written.csv's form).
        now: Every object of the bucket, from a new listing.
        folders: The rows of folders.csv.

    Raises:
        ValueError: If there is none, one is not in the bucket as it was written, or its folder
            does not go whole.
    """
    found = {one.key: (one.size, one.crc32c) for one in now}
    whole = {row["folder"] for row in folders if row["goes"] == WHOLE}
    wrong = [
        one.key
        for one in written
        if found.get(one.key) != (one.size, one.crc32c) or folder_of(one.key) not in whole
    ]
    if wrong or not written:
        raise ValueError(f"{len(wrong)} of {len(written)} objects cannot go: {wrong[:1]}")
    return sorted(written, key=by_key)


def object_rows(objects: Iterable[Listed], columns: Sequence[str]) -> list[dict[str, str]]:
    """The rows of a list, in its columns."""
    rows = (
        {"key": one.key, "bytes": str(one.size), "md5": one.md5, "crc32c": one.crc32c}
        for one in objects
    )
    return [{column: row[column] for column in columns} for row in rows]


def table_text(columns: Sequence[str], rows: Iterable[Mapping[str, str]]) -> str:
    """A table as CSV text with plain line ends (a shell script reads some of these tables)."""
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    writer.writerows(dict(row) for row in rows)
    return text.getvalue()


def write_table(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, str]]) -> None:
    """Write a table once: an existing file must hold exactly this text.

    Raises:
        ValueError: If the file exists with another text; it is never replaced.
    """
    text = table_text(columns, rows)
    if path.exists():
        if path.read_bytes() != text.encode("utf-8"):
            raise ValueError(f"{path.name} exists with other rows; it is never replaced")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def read_table(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    """The rows of a table that must exist and have these columns.

    Raises:
        ValueError: If the header is another one.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if list(reader.fieldnames or []) != list(columns):
            raise ValueError(f"{path.name} has the columns {reader.fieldnames}")
        return list(reader)


def read_list(path: Path) -> list[Listed]:
    """The objects of the keep list or the delete list, as committed."""
    columns = KEEP_COLUMNS if path.name == KEEP_FILE else DELETE_COLUMNS
    return [
        Listed(row["key"], int(row["bytes"]), row.get("md5", ""), row["crc32c"])
        for row in read_table(path, columns)
    ]


def list_row(path: Path, rows: int, n_bytes: int, listed_at: str) -> dict[str, str]:
    """A row of lists.csv: what one list holds, and the sha256 of its file."""
    return {
        "file": path.name,
        "rows": str(rows),
        "bytes_of_the_rows": str(n_bytes),
        "sha256": file_sha256(path),
        "listed_at_utc": listed_at,
    }
