"""What the v2 bucket holds, folder by folder, and the proposed keep set (v2-s6-m4).

The measure is `infra/operate.sh v2-bucket-listings`: one CSV file of objects (name, size, ...) for
each state below states/ and scratch/ and for each other top folder, and folders.txt with every
folder the bucket has. A folder without a description, or a described folder the bucket does not
have, stops the list: nothing can be left out by mistake.

A rollback reads every file that its target's manifest names (hmrec.tick_v2.pointer.changed_files).
So the keep set is checked against the manifests of the releases a rollback can name: a file of one
of them that is not listed, has another size or lies outside the set stops the list too.

This module imports neither polars, torch nor lightgbm.
"""

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

from hmrec.stage6_close.settings import Described, KeptPart, Rollback, Stage6Close

FOLDERS_FILE = "folders.txt"
BUCKET_COLUMNS = ("folder", "objects", "bytes", "gib", "usd_per_month", "kept_gib", "what_it_is",
                  "what_reads_it", "what_is_lost_with_it", "measured_at_utc")  # fmt: skip
KEEP_COLUMNS = ("in_the_set", "purpose", "folder", "parts", "objects", "bytes", "gib",
                "usd_per_month", "why", "measured_at_utc")  # fmt: skip
ROLLBACK_COLUMNS = ("release", "part", "files", "bytes", "listed_with_this_size",
                    "in_the_keep_set", "measured_at_utc")  # fmt: skip
BYTES_PER_GIB = 1024**3
TOTAL = "in all"
WHOLE = "the whole folder"

# Release -> the files its manifest names: key below the bucket -> size in bytes.
NamedFiles = Mapping[str, Mapping[str, int]]


@dataclass(frozen=True)
class StoredObject:
    """One object: its key below the bucket and its size."""

    key: str
    size: int


def read_objects(path: Path) -> list[StoredObject]:
    """The objects of one listing file (its first two columns: name, size in bytes)."""
    with path.open(newline="", encoding="utf-8") as handle:
        return [StoredObject(row[0], int(row[1] or 0)) for row in csv.reader(handle) if row]


def read_listings(folder: Path) -> dict[str, list[StoredObject]]:
    """Folder of the bucket -> its objects, in the order of folders.txt.

    Raises:
        ValueError: If a folder's listing is missing, or an object lies outside its folder.
    """
    listings = {}
    for name in (folder / FOLDERS_FILE).read_text(encoding="utf-8").split():
        path = folder / f"{name.replace('/', '_')}.csv"
        if not path.exists():
            raise ValueError(f"{name} was not listed")
        listings[name] = read_objects(path)
        if any(not entry.key.startswith(f"{name}/") for entry in listings[name]):
            raise ValueError(f"the listing of {name} holds an object of another folder")
    return listings


def description_of(folder: str, described: Sequence[Described]) -> Described:
    """The one description of a folder.

    Raises:
        ValueError: If no entry, or more than one, describes it.
    """
    found = [entry for entry in described if entry.holds(folder)]
    if len(found) != 1:
        raise ValueError(f"{folder} has {len(found)} descriptions in configs/v2/stage6_close.yaml")
    return found[0]


def check_described(folders: Sequence[str], described: Sequence[Described]) -> None:
    """Every folder is described once, and every name that is described exists.

    Raises:
        ValueError: If one is not.
    """
    for folder in folders:
        description_of(folder, described)
    absent = sorted({name for entry in described for name in entry.names} - set(folders))
    if absent:
        raise ValueError(f"described, but not in the bucket: {absent}")


def read_named_files(results: Path, rollback: Rollback) -> dict[str, dict[str, int]]:
    """The files that each release's manifest names (NamedFiles), from the committed copies.

    Args:
        results: The results folder of the project.
        rollback: The releases and where their records are.
    """
    named = {}
    for release in rollback.releases:
        path = results / rollback.records / "releases" / release / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        named[release] = {str(entry["key"]): int(entry["bytes"]) for entry in manifest["files"]}
    return named


def in_part(key: str, kept: KeptPart, named: NamedFiles) -> bool:
    """True if the object lies in the kept part."""
    if not key.startswith(f"{kept.folder}/"):
        return False
    if kept.manifest_of:
        return key in named[kept.manifest_of]
    inside = key[len(kept.folder) + 1 :]
    return not kept.parts or any(
        fnmatchcase(inside, part) or fnmatchcase(inside, f"{part}/*") for part in kept.parts
    )


def kept_objects(listings: Mapping[str, Sequence[StoredObject]], kept: KeptPart,
                 named: NamedFiles) -> list[StoredObject]:  # fmt: skip
    """The objects of a kept part.

    Raises:
        ValueError: If a folder it names holds none (a name that is written wrong).
    """
    objects = listings.get(kept.folder, [])
    for part in kept.parts:
        one = KeptPart(kept.purpose, kept.folder, (part,), kept.why)
        if not any(in_part(entry.key, one, named) for entry in objects):
            raise ValueError(f"the keep set names {kept.folder}/{part}, which holds no object")
    found = [entry for entry in objects if in_part(entry.key, kept, named)]
    if not found:
        raise ValueError(f"the keep set names {kept.folder}, which holds no object")
    return found


def sizes(objects: Sequence[StoredObject], usd_per_gib_month: float) -> dict[str, str]:
    """The count, the bytes, the GiB and the list price a month of some objects."""
    total = sum(entry.size for entry in objects)
    gib = total / BYTES_PER_GIB
    return {"objects": str(len(objects)), "bytes": str(total), "gib": repr(round(gib, 3)),
            "usd_per_month": repr(round(gib * usd_per_gib_month, 4))}  # fmt: skip


def kept_keys(listings: Mapping[str, Sequence[StoredObject]], settings: Stage6Close,
              named: NamedFiles) -> set[str]:  # fmt: skip
    """The keys of every object in the keep set."""
    return {entry.key for part in settings.keep for entry in kept_objects(listings, part, named)}


def bucket_rows(listings: Mapping[str, Sequence[StoredObject]], settings: Stage6Close,
                named: NamedFiles, measured_at: str) -> list[dict[str, str]]:  # fmt: skip
    """bucket_states.csv: one row per folder of the bucket, then their total."""
    check_described(list(listings), settings.folders)
    kept = kept_keys(listings, settings, named)
    rows, everything = [], []
    for folder, objects in listings.items():
        entry = description_of(folder, settings.folders)
        kept_bytes = sum(one.size for one in objects if one.key in kept)
        everything.extend(objects)
        rows.append({
            "folder": folder, **sizes(objects, settings.usd_per_gib_month),
            "kept_gib": repr(round(kept_bytes / BYTES_PER_GIB, 3)), "what_it_is": entry.what,
            "what_reads_it": entry.read_by, "what_is_lost_with_it": entry.lost,
            "measured_at_utc": measured_at,
        })  # fmt: skip
    kept_bytes = sum(one.size for one in everything if one.key in kept)
    rows.append({
        "folder": TOTAL, **sizes(everything, settings.usd_per_gib_month),
        "kept_gib": repr(round(kept_bytes / BYTES_PER_GIB, 3)), "what_it_is": "",
        "what_reads_it": "", "what_is_lost_with_it": "", "measured_at_utc": measured_at,
    })  # fmt: skip
    return rows


def parts_text(kept: KeptPart) -> str:
    """The parts of a row, in words."""
    if kept.manifest_of:
        return f"the files that the manifest of {kept.manifest_of} names"
    return " ".join(kept.parts) or WHOLE


def keep_rows(listings: Mapping[str, Sequence[StoredObject]], settings: Stage6Close,
              named: NamedFiles, measured_at: str) -> list[dict[str, str]]:  # fmt: skip
    """keep_set.csv: one row per kept part and their total (each object counted once).

    The parts outside the set follow the total: they are not in it.
    """

    def row(in_the_set: str, kept: KeptPart, objects: Sequence[StoredObject]) -> dict[str, str]:
        return {"in_the_set": in_the_set, "purpose": kept.purpose, "folder": kept.folder,
                "parts": parts_text(kept), **sizes(objects, settings.usd_per_gib_month),
                "why": kept.why, "measured_at_utc": measured_at}  # fmt: skip

    rows, union = [], {}
    for kept in settings.keep:
        objects = kept_objects(listings, kept, named)
        union.update({entry.key: entry for entry in objects})
        rows.append(row("yes", kept, objects))
    rows.append({**row("", KeptPart(TOTAL, "", (), ""), list(union.values())), "parts": ""})
    rows.extend(row("no", kept, kept_objects(listings, kept, named)) for kept in settings.outside)
    return rows


def rollback_rows(listings: Mapping[str, Sequence[StoredObject]], settings: Stage6Close,
                  named: NamedFiles, measured_at: str) -> list[dict[str, str]]:  # fmt: skip
    """rollback_files.csv: what a rollback to each release reads, and that the keep set holds it.

    One row per release and folder of its files: those its manifest names (grouped by the first two
    folders of the work state), then the release's own folder (the manifest and the serving form).

    Raises:
        ValueError: If a file is not listed with its size, or lies outside the keep set.
    """
    listed = {entry.key: entry.size for objects in listings.values() for entry in objects}
    kept = kept_keys(listings, settings, named)
    rows = []
    for release, files in named.items():
        own = f"{settings.rollback.state}/releases/{release}/"
        parts: dict[str, dict[str, int]] = {}
        for key, size in files.items():
            parts.setdefault("/".join(key.split("/")[:4]), {})[key] = size
        parts[own.rstrip("/")] = {key: size for key, size in listed.items()
                                  if key.startswith(own) and not key.endswith("/")}  # fmt: skip
        if not parts[own.rstrip("/")]:
            raise ValueError(f"the release {release} has no folder in the bucket's listing")
        for part, wanted in parts.items():
            same = [key for key, size in wanted.items() if listed.get(key) == size]
            inside = [key for key in wanted if key in kept]
            if not len(same) == len(inside) == len(wanted):
                missing = sorted(set(wanted) - (set(same) & set(inside)))
                raise ValueError(f"a rollback to {release} reads {len(missing)} files that are not "
                                 f"listed with their size or not kept: {missing[:3]}")  # fmt: skip
            rows.append({
                "release": release, "part": part, "files": str(len(wanted)),
                "bytes": str(sum(wanted.values())), "listed_with_this_size": str(len(same)),
                "in_the_keep_set": str(len(inside)), "measured_at_utc": measured_at,
            })  # fmt: skip
    return rows
