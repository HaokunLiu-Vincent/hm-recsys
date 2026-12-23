"""What a drill's copy takes from its source state, and the check and record of the copy (v2-s6-m4).

A copy is made bucket to bucket by `infra/operate.sh v2-drill-copy` (gcloud storage rsync with one
exclude pattern), so no byte of it passes through this machine. A rule names keys by globs:

    *    any characters inside one folder name or file name
    **   any characters, "/" included

A rule either keeps only what its `keep` globs match, or takes everything; what its `leave_out`
globs match is never taken. The same rule gives the pattern rsync gets (exclude_pattern) and the
expected copy (taken), and the copy is then compared with the expectation from the two listings,
file by file (size, md5, crc32c). If gcloud read the pattern in another way than Python does, that
comparison would show it.

The record of a copy (results/v2_s6_m4/drill_copy_<state>.csv) has one row for each object that was
LEFT OUT and for each object the drill's tooling WROTE, with its sha256, and one row "copied" for
each copied state with the count and the bytes. An object's sha256 is not in a bucket's listing. It
comes from the records of the source state: a committed folder's record names the sha256 of every
file in it, and a small record or table is read from its downloaded copy, whose md5 must be the
listing's.

This module imports only the standard library, hmrec.bucket_listing and the drills' settings.
"""

import base64
import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hmrec.bucket_listing import ListedObject, compare_listings, files_only

LEFT_OUT, WRITTEN, COPIED = "left out", "written", "copied"
COPY_RECORD_COLUMNS = ("state", "source", "key", "what", "size_bytes", "md5_base64", "sha256")
COPY_PLAN_COLUMNS = ("drill", "state", "source", "rule", "objects", "gib", "objects_left_out",
                     "gib_left_out", "written_by_the_tooling", "sizes_from")  # fmt: skip
FOLDER_RECORD_FILES = "files"  # a committed folder's record names its files' sha256 here


def glob_pattern(glob: str) -> str:
    """A glob as a regular expression without anchors ("*" stays inside a name, "**" does not)."""
    pieces = re.split(r"(\*\*|\*)", glob)
    translated = {"**": ".*", "*": "[^/]*"}
    return "".join(translated.get(piece, re.escape(piece)) for piece in pieces)


def any_of(globs: Iterable[str]) -> str:
    """One pattern that matches what any of the globs matches."""
    return "|".join(glob_pattern(glob) for glob in globs)


@dataclass(frozen=True)
class CopyRule:
    """What a copy takes from its source state (see the module docstring).

    Attributes:
        keep: Globs of the only keys to take; () takes every key.
        leave_out: Globs of keys never taken.
    """

    keep: tuple[str, ...]
    leave_out: tuple[str, ...]

    def exclude_pattern(self) -> str:
        r"""The regular expression of the keys that are NOT copied (gcloud's --exclude).

        It is anchored at both ends, so it means the same whether it is matched or searched: with
        \A and \Z, because gcloud reads an option's value that begins with "^" as a list with a
        delimiter of its own. Returns "" when everything is copied. gcloud splits the option at
        commas, so a rule may hold none.

        Raises:
            ValueError: If the pattern holds a comma.
        """
        parts = []
        if self.keep:
            parts.append(rf"(?!(?:{any_of(self.keep)})\Z).*")
        if self.leave_out:
            parts.append(any_of(self.leave_out))
        if not parts:
            return ""
        pattern = rf"\A(?:{'|'.join(parts)})\Z"
        if "," in pattern:
            raise ValueError(f"a copy rule may hold no comma: {pattern}")
        return pattern

    def takes(self, key: str) -> bool:
        """True if the copy holds this key of the source."""
        pattern = self.exclude_pattern()
        return not pattern or re.match(pattern, key) is None

    def with_left_out(self, globs: Sequence[str]) -> "CopyRule":
        """The same rule that also leaves these keys out."""
        return CopyRule(self.keep, (*self.leave_out, *globs))


def split_listing(
    source: Mapping[str, ListedObject], rule: CopyRule
) -> tuple[dict[str, ListedObject], dict[str, ListedObject]]:
    """(what the copy takes, what it leaves out) of a source's files, folder markers aside."""
    files = files_only(source)
    taken = {key: listed for key, listed in files.items() if rule.takes(key)}
    left = {key: listed for key, listed in files.items() if key not in taken}
    return taken, left


def check_copy(
    source: Mapping[str, ListedObject], target: Mapping[str, ListedObject], rule: CopyRule
) -> list[str]:
    """One line per difference between a copy and what its rule says it holds ([] when equal)."""
    return compare_listings(split_listing(source, rule)[0], target)


def check_dry_run(
    source: Mapping[str, ListedObject], keys: Iterable[str], rule: CopyRule
) -> list[str]:
    """One line per key that gcloud's dry run and the rule disagree on ([] when they agree)."""
    taken, copied = set(split_listing(source, rule)[0]), set(keys)
    return [f"gcloud would not copy {key}" for key in sorted(taken - copied)] + [
        f"gcloud would copy {key}, which the rule leaves out" for key in sorted(copied - taken)
    ]


def sizes(source: Mapping[str, ListedObject], rule: CopyRule) -> dict[str, tuple[int, int]]:
    """How much a rule takes and leaves out: "taken", "left out" -> (objects, bytes)."""
    named = zip(("taken", "left out"), split_listing(source, rule), strict=True)
    return {name: (len(part), sum(listed.size_bytes for listed in part.values()))
            for name, part in named}  # fmt: skip


def copy_plan_row(names: Mapping[str, str], source: Mapping[str, ListedObject], rule: CopyRule,
                  written: Sequence[str]) -> dict[str, str]:  # fmt: skip
    """A row of copy_plan.csv: what one copy would take from its source, in a saved listing.

    Args:
        names: The drill, the copy's state, its source, its rule's name and whose listing it is.
        source: The source's objects.
        rule: What the copy takes.
        written: The keys the drill's tooling writes into the copy, once.
    """
    (taken, taken_bytes), (left, left_bytes) = sizes(source, rule).values()
    return {
        **names, "objects": str(taken), "gib": f"{taken_bytes / 2**30:.3f}",
        "objects_left_out": str(left), "gib_left_out": f"{left_bytes / 2**30:.3f}",
        "written_by_the_tooling": " ".join(written),
    }  # fmt: skip


# ---------------------------------------------------------------- the sha256 of what was left out


def md5_base64(content: bytes) -> str:
    """The md5 of some bytes as a bucket's listing gives it (base64)."""
    return base64.b64encode(hashlib.md5(content).digest()).decode("ascii")  # noqa: S324


def recorded_sha256(records_root: Path, listed: Mapping[str, ListedObject]) -> dict[str, str]:
    """Key -> sha256 of the source's files, as far as its downloaded records give it.

    Args:
        records_root: The source state's downloaded records (its small JSON and CSV files, at the
            same keys).
        listed: The source's files, from the bucket's listing.

    Returns:
        The sha256 of every file downloaded (computed here) and of every file that a committed
        folder's record names. A file that neither gives is not in the answer.

    Raises:
        ValueError: If a downloaded file is not the object of the listing (another md5).
    """
    found: dict[str, str] = {}
    for key, listed_object in listed.items():
        path = records_root / key
        if not path.is_file():
            continue
        content = path.read_bytes()
        if md5_base64(content) != listed_object.md5:
            raise ValueError(f"{key}: the downloaded record is not the object in the bucket")
        found[key] = hashlib.sha256(content).hexdigest()
        if key.endswith(".json"):
            found.update(folder_sha256(key, content, listed))
    return found


def without_sha256(left_out: Iterable[str], known: Mapping[str, str]) -> list[str]:
    """One line for each left-out file whose sha256 no record of the source gives.

    The copy's record names every left-out object with its sha256 (docs/mlops_v2.md §15.1). A
    folder marker of the mounted bucket (a key that ends with "/") holds nothing and is passed over.
    """
    return [f"no record of the source gives the sha256 of {key}"
            for key in sorted(left_out) if not key.endswith("/") and key not in known]  # fmt: skip


def folder_sha256(key: str, content: bytes, listed: Mapping[str, ListedObject]) -> dict[str, str]:
    """The files a record names, by key.

    A state holds three forms of such a record: "<folder>.json" holds {"files": {name: sha256}} for
    the files of <folder>/; "serving.json" holds {"files": {name: {"sha256": ...}}} for the files
    beside it; "queries.json" holds {"sha256": ...} for the one file queries.parquet beside it.
    """
    record = json.loads(content)
    if not isinstance(record, dict):
        return {}
    stem = key.removesuffix(".json")
    named = {}
    if f"{stem}.parquet" in listed and isinstance(record.get("sha256"), str):
        named[f"{stem}.parquet"] = record["sha256"]
    files = record.get(FOLDER_RECORD_FILES)
    if not isinstance(files, dict):
        return named
    for name, entry in files.items():
        sha256 = entry.get("sha256") if isinstance(entry, dict) else entry
        for folder in (stem, key.rsplit("/", 1)[0] if "/" in key else ""):
            candidate = f"{folder}/{name}" if folder else str(name)
            if candidate in listed and isinstance(sha256, str):
                named[candidate] = sha256
    return named


# ---------------------------------------------------------------- the record of a copy


@dataclass(frozen=True)
class CopiedState:
    """One state of a drill, copied and checked.

    Attributes:
        source: The source's folder in the bucket, e.g. "states/s6m3-smoke".
        target: The copy's folder, e.g. "states/s6m4-drill-3".
        taken: What the copy holds of it.
        left_out: What was left out.
        sha256: Key -> sha256, for the keys whose sha256 is known (recorded_sha256).
    """

    source: str
    target: str
    taken: Mapping[str, ListedObject]
    left_out: Mapping[str, ListedObject]
    sha256: Mapping[str, str]


def copy_record_rows(copied: CopiedState) -> list[dict[str, str]]:
    """The rows of one copied state: "copied" (its count and bytes), then what was left out."""
    size = sum(listed.size_bytes for listed in copied.taken.values())
    rows = [record_row(copied.target, copied.source, f"{len(copied.taken)} objects", COPIED, size)]
    for key in sorted(copied.left_out):
        listed = copied.left_out[key]
        sha256 = copied.sha256.get(key, "")
        row = record_row(copied.target, copied.source, key, LEFT_OUT, listed.size_bytes)
        rows.append({**row, "md5_base64": listed.md5, "sha256": sha256})
    return rows


def written_rows(target: str, source: str, written: Mapping[str, bytes]) -> list[dict[str, str]]:
    """The rows of the objects a drill's tooling wrote into one of its states (small ones)."""
    rows = []
    for key in sorted(written):
        content = written[key]
        row = record_row(target, source, key, WRITTEN, len(content))
        sha256 = hashlib.sha256(content).hexdigest()
        rows.append({**row, "md5_base64": md5_base64(content), "sha256": sha256})
    return rows


def unrecorded(
    rows: Sequence[dict[str, str]], recorded: Iterable[Mapping[str, str]]
) -> list[dict[str, str]]:
    """The rows of written objects that a state's record does not hold yet.

    An upload that a network error interrupted is run again, and then compares every file again.

    Args:
        rows: Rows of COPY_RECORD_COLUMNS, of written objects.
        recorded: The rows of the state's record.

    Raises:
        ValueError: If the record holds another object under one of the keys: a key is written once.
    """
    known = {row["key"]: row for row in recorded if row["what"] == WRITTEN}
    other = sorted(row["key"] for row in rows if known.get(row["key"], row) != row)
    if other:
        raise ValueError(f"the record holds another object under {other}; a key is written once")
    return [row for row in rows if row["key"] not in known]


def record_row(target: str, source: str, key: str, what: str, size: int) -> dict[str, str]:
    """A row of COPY_RECORD_COLUMNS without its hashes."""
    return {"state": target, "source": source, "key": key, "what": what, "size_bytes": str(size),
            "md5_base64": "", "sha256": ""}  # fmt: skip


def object_row(
    target: str, source_object: str, key: str, listed: ListedObject, sha256: str
) -> dict[str, str]:
    """The row of an object copied from another state to one key (drill 9b's checkpoint)."""
    row = record_row(target, source_object, key, WRITTEN, listed.size_bytes)
    return {**row, "md5_base64": listed.md5, "sha256": sha256}
