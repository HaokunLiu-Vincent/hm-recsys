"""The settings of the clean-up (configs/v2/stage7_cleanup.yaml) and the user's word (v2-s7-m0).

    objects    what stays beside the keep set of stage 6, and what the two lists must hold
    images     the images that stay, by the days or the commit they were made from
    resources  what goes of the other resources, and why the rest stays
    mirror     the proof of a rollback on a copy of the state, and its rows
    retention  the state and the image of the pipeline's own deletion (point 9 of the task)
    after      the rows of the checks after the deletion

THE USER'S WORD is a file of its own, configs/v2/stage7_word.yaml: the sha256 of each list that the
user wrote may be deleted. It is written in phase 2, in a commit of its own. Without it, or for a
list it does not name with the sha256 the file has now, nothing can be deleted.

This module imports neither polars, torch nor lightgbm.
"""

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.config import (
    check_keys,
    get_date,
    get_int,
    get_mapping,
    get_str,
    get_str_list,
    load_yaml,
)
from hmrec.stage6_close.settings import KeptPart

MILESTONE = "v2-s7-m0"
# The milestone's folder below results/.
RECORDS = MILESTONE.replace("-", "_")
CONFIG = "stage7_cleanup.yaml"
WORD_CONFIG = "stage7_word.yaml"
SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ObjectRules:
    """What makes the two lists of objects.

    Attributes:
        also_kept: Folders, or parts of a folder, that stay beside the keep set of stage 6.
        keep_set_of: The folder below results/ whose keep_set.csv the new keep set must equal.
        kept_objects: How many objects the keep list must hold.
        deleted_objects: How many the delete list must hold.
        deleted_bytes: Their bytes.
    """

    also_kept: tuple[KeptPart, ...]
    keep_set_of: str
    kept_objects: int
    deleted_objects: int
    deleted_bytes: int


@dataclass(frozen=True)
class KeptImages:
    """Images that stay: those made on some days (UTC), or those of one commit.

    Attributes:
        days: The days, "2026-11-22"; empty with a commit.
        commit: The commit, or "" with days.
        count: How many images that must be.
        why: Why they stay.
    """

    days: tuple[str, ...]
    commit: str
    count: int
    why: str

    def holds(self, image: Mapping[str, str]) -> bool:
        """True if the image is one of them (a row of registry_images.csv)."""
        return image["created_utc"][:10] in self.days or bool(
            self.commit and self.commit in image["tags"]
        )


@dataclass(frozen=True)
class Goes:
    """One resource that is deleted by its name."""

    kind: str
    name: str
    why: str


@dataclass(frozen=True)
class MirrorRules:
    """The proof of a rollback on a copy of the state.

    Attributes:
        state: The pipeline state whose copy it is.
        back_to: The release of the first move.
        forward_to: The release of the second, the one the pointer names before the first.
        manifest_sha256: The sha256 of its manifest, as the pointer names it.
        written: The files of the state that a move writes.
        rows: The rows: id -> rule.
    """

    state: str
    back_to: str
    forward_to: str
    manifest_sha256: str
    written: tuple[str, ...]
    rows: Mapping[str, str]


@dataclass(frozen=True)
class RetentionRules:
    """The pipeline's own deletion of a closed week: where it runs first, and then."""

    anchor: str
    first_state: str
    state: str
    image_commit: str


@dataclass(frozen=True)
class AfterRules:
    """The checks after the deletion: how many questions, how many policies, and the rows."""

    service_questions: int
    alert_policies: int
    rows: Mapping[str, str]


@dataclass(frozen=True)
class Stage7Cleanup:
    """configs/v2/stage7_cleanup.yaml."""

    objects: ObjectRules
    images: tuple[KeptImages, ...]
    goes: tuple[Goes, ...]
    stays: Mapping[str, str]
    mirror: MirrorRules
    retention: RetentionRules
    restore_test: str
    first_folder: str
    after: AfterRules


def entries(raw: Mapping[str, Any], key: str, where: str) -> list[Mapping[str, Any]]:
    """The list of mappings under a key."""
    value = raw.get(key)
    if not isinstance(value, list) or not all(isinstance(entry, Mapping) for entry in value):
        raise ValueError(f"{where}.{key}: expected a list of mappings")
    return value


def texts(raw: Mapping[str, Any], key: str, where: str) -> dict[str, str]:
    """A mapping of names to texts under a key."""
    found = get_mapping(raw, key, where)
    return {name: get_str(found, name, f"{where}.{key}") for name in found}


def parse_objects(raw: Mapping[str, Any]) -> ObjectRules:
    """The objects block."""
    where = "stage7_cleanup.objects"
    check_keys(
        raw,
        {"also_kept", "keep_set_of", "kept_objects", "deleted_objects", "deleted_bytes"},
        where,
    )
    kept = []
    for entry in entries(raw, "also_kept", where):
        # An entry without "parts" keeps the whole folder.
        check_keys(entry, {"folder", "why"} | ({"parts"} & set(entry)), f"{where}.also_kept")
        folder, why = get_str(entry, "folder", where), get_str(entry, "why", where)
        parts = get_str_list(entry, "parts", where) if "parts" in entry else ()
        kept.append(KeptPart(f"{MILESTONE}'s addition", folder, parts, why))
    return ObjectRules(
        tuple(kept),
        get_str(raw, "keep_set_of", where),
        get_int(raw, "kept_objects", where),
        get_int(raw, "deleted_objects", where),
        get_int(raw, "deleted_bytes", where),
    )


def parse_images(raw: Mapping[str, Any]) -> tuple[KeptImages, ...]:
    """The images block: every entry names days, or a commit."""
    where = "stage7_cleanup.images"
    found = []
    for entry in entries(raw, "images", "stage7_cleanup"):
        by_day = "made_on" in entry
        check_keys(entry, {"made_on" if by_day else "commit", "count", "why"}, where)
        found.append(
            KeptImages(
                tuple(str(day) for day in entry["made_on"]) if by_day else (),
                "" if by_day else get_str(entry, "commit", where),
                get_int(entry, "count", where),
                get_str(entry, "why", where),
            )
        )
    return tuple(found)


def parse_resources(raw: Mapping[str, Any]) -> tuple[tuple[Goes, ...], dict[str, str]]:
    """The resources block: what goes by its name, and why the rest of each kind stays."""
    where = "stage7_cleanup.resources"
    check_keys(raw, {"delete", "keep"}, where)
    goes = []
    for entry in entries(raw, "delete", where):
        check_keys(entry, {"kind", "name", "why"}, where)
        goes.append(Goes(*(get_str(entry, key, where) for key in ("kind", "name", "why"))))
    return tuple(goes), texts(raw, "keep", where)


def parse_mirror(raw: Mapping[str, Any]) -> MirrorRules:
    """The mirror block."""
    where = "stage7_cleanup.mirror"
    names = ("state", "back_to", "forward_to", "manifest_sha256")
    check_keys(raw, {*names, "written", "rows"}, where)
    state, back_to, forward_to, sha256 = (get_str(raw, name, where) for name in names)
    if SHA256.fullmatch(sha256) is None:
        raise ValueError(f"{where}.manifest_sha256 is not a sha256: {sha256}")
    written = get_str_list(raw, "written", where)
    return MirrorRules(state, back_to, forward_to, sha256, written, texts(raw, "rows", where))


def parse_retention(raw: Mapping[str, Any]) -> RetentionRules:
    """The retention block."""
    where = "stage7_cleanup.retention"
    check_keys(raw, {"anchor", "first_state", "state", "image_commit"}, where)
    return RetentionRules(
        get_date(raw, "anchor", where).isoformat(),
        get_str(raw, "first_state", where),
        get_str(raw, "state", where),
        get_str(raw, "image_commit", where),
    )


def parse_after(raw: Mapping[str, Any]) -> AfterRules:
    """The after block."""
    where = "stage7_cleanup.after"
    check_keys(raw, {"service_questions", "alert_policies", "rows"}, where)
    return AfterRules(
        get_int(raw, "service_questions", where),
        get_int(raw, "alert_policies", where),
        texts(raw, "rows", where),
    )


def load_stage7_cleanup(folder: Path) -> Stage7Cleanup:
    """configs/v2/stage7_cleanup.yaml of a config folder, checked."""
    raw, where = load_yaml(folder / CONFIG), "stage7_cleanup"
    blocks = ("objects", "resources", "mirror", "retention", "after")
    check_keys(raw, {*blocks, "images", "restore_test", "first_folder"}, where)
    objects, resources, mirror, retention, after = (get_mapping(raw, key, where) for key in blocks)
    goes, stays = parse_resources(resources)
    return Stage7Cleanup(
        objects=parse_objects(objects),
        images=parse_images(raw),
        goes=goes,
        stays=stays,
        mirror=parse_mirror(mirror),
        retention=parse_retention(retention),
        restore_test=get_str(raw, "restore_test", where),
        first_folder=get_str(raw, "first_folder", where),
        after=parse_after(after),
    )


def file_sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def approved_lists(folder: Path) -> dict[str, str]:
    """The lists the user's word names: file name -> sha256; empty while there is no word.

    The file has three keys: `given_at` (the day of the user's message), `words` (what the user
    wrote about the lists) and `lists`.

    Raises:
        ValueError: If the file names something that is no sha256.
    """
    path = folder / WORD_CONFIG
    if not path.exists():
        return {}
    raw, where = load_yaml(path), "stage7_word"
    check_keys(raw, {"given_at", "words", "lists"}, where)
    get_date(raw, "given_at", where)
    get_str(raw, "words", where)
    lists = texts(raw, "lists", where)
    wrong = sorted(name for name, sha256 in lists.items() if SHA256.fullmatch(sha256) is None)
    if wrong:
        raise ValueError(f"{where}.lists: no sha256 for {wrong}")
    return lists


def require_word(folder: Path, path: Path) -> str:
    """The sha256 of a list that the user's word covers.

    Args:
        folder: The config folder.
        path: The list's file.

    Raises:
        ValueError: If there is no word, it does not name the file, or the file has another sha256.
    """
    approved = approved_lists(folder).get(path.name)
    if approved is None:
        raise ValueError(f"the user's word ({WORD_CONFIG}) does not name {path.name}")
    actual = file_sha256(path)
    if actual != approved:
        raise ValueError(f"{path.name} has the sha256 {actual}; the user's word names {approved}")
    return actual
