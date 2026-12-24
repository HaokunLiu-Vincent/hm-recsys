"""The settings of the lists and the bill of stage 6 (configs/v2/stage6_close.yaml).

m4 wrote the lists after its drills. m5 writes them again, and then the bill, by the same commands:
the config describes the bucket as it is after m5, and MILESTONE names the folder of results/ that
the tables go to. m4's own tables stay as they are.

    storage   the list price of the bucket's storage
    folders   what each state and each other top folder of the v2 bucket is, what reads it, and
              what is lost with it
    keep      the proposed keep set: parts of the bucket, each with its reason
    outside   parts that are not in the set, listed with their size for the user's decision
    rollback  the releases a rollback can name, and where the copies of their manifests are
    images    the commits whose images something runs or needs, each with its reason
    billing   what stage 6 adds to stage 5's settings of the bill (configs/v2/stage5_close.yaml)

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.config import (
    check_keys,
    get_date,
    get_float,
    get_mapping,
    get_str,
    get_str_list,
    load_yaml,
    require_positive,
)
from hmrec.stage5_close.settings import CategoryRule, parse_categories

MILESTONE = "v2-s6-m5"
# The milestone's folder below results/.
RECORDS = MILESTONE.replace("-", "_")
CONFIG = "stage6_close.yaml"


@dataclass(frozen=True)
class Described:
    """One or several folders of the bucket that share a description.

    Attributes:
        names: Their exact names ("states/s5m0-test", "inputs"), or empty with a prefix.
        prefix: Every folder whose name starts with it, or "" with names.
        what: What the folder is.
        read_by: What still reads it.
        lost: What is lost with it.
    """

    names: tuple[str, ...]
    prefix: str
    what: str
    read_by: str
    lost: str

    def holds(self, folder: str) -> bool:
        """True if the description is the folder's."""
        return folder in self.names or bool(self.prefix and folder.startswith(self.prefix))


@dataclass(frozen=True)
class KeptPart:
    """A part of one folder in the proposed keep set.

    Attributes:
        purpose: The purpose it is kept for (the sets of the task of 2026-12-23, or an addition).
        folder: The state or top folder.
        parts: Folders or files inside it ("*" stands for any text); empty: the whole folder.
        why: What it is needed for.
        manifest_of: A release: the part is the files its manifest names in the folder ("" if not).
    """

    purpose: str
    folder: str
    parts: tuple[str, ...]
    why: str
    manifest_of: str = ""


@dataclass(frozen=True)
class Rollback:
    """What a rollback of a pipeline state can name.

    Attributes:
        state: The pipeline state, "states/<name>".
        records: Its committed records, a folder below results/.
        releases: The releases whose manifests are among them.
    """

    state: str
    records: str
    releases: tuple[str, ...]


@dataclass(frozen=True)
class NeededImages:
    """The images built from one commit, needed for a reason of their own."""

    commit: str
    why: str


@dataclass(frozen=True)
class BillPeriod:
    """What stage 6 adds to stage 5's billing settings.

    Attributes:
        first_day: The first day of stage 6's jobs, as the billing account counts days.
        run_fee_category: The category of SKU a pipeline run's fee falls into.
        categories: The rules added after stage 5's.
        milestones: The record folders whose jobs.csv is stage 6's (results/<folder>/jobs.csv).
    """

    first_day: str
    run_fee_category: str
    categories: tuple[CategoryRule, ...]
    milestones: tuple[str, ...]


@dataclass(frozen=True)
class Stage6Close:
    """configs/v2/stage6_close.yaml."""

    usd_per_gib_month: float
    price_source: str
    folders: tuple[Described, ...]
    keep: tuple[KeptPart, ...]
    outside: tuple[KeptPart, ...]
    rollback: Rollback
    images: tuple[NeededImages, ...]
    billing: BillPeriod


def entries(raw: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    """The list of mappings under a key."""
    value = raw.get(key)
    if not isinstance(value, list) or not all(isinstance(entry, Mapping) for entry in value):
        raise ValueError(f"stage6_close.{key}: expected a list of mappings")
    return value


def parse_described(raw: Mapping[str, Any]) -> tuple[Described, ...]:
    """The folders block; no name may be described twice."""
    found: list[Described] = []
    for position, entry in enumerate(entries(raw, "folders")):
        where = f"stage6_close.folders[{position}]"
        by_name = "names" in entry
        check_keys(entry, {"names" if by_name else "prefix", "what", "read_by", "lost"}, where)
        found.append(Described(
            get_str_list(entry, "names", where) if by_name else (),
            "" if by_name else get_str(entry, "prefix", where),
            get_str(entry, "what", where), get_str(entry, "read_by", where),
            get_str(entry, "lost", where),
        ))  # fmt: skip
    names = [name for entry in found for name in entry.names]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise ValueError(f"stage6_close.folders describes twice: {twice}")
    return tuple(found)


def parse_parts(raw: Mapping[str, Any], block: str) -> tuple[KeptPart, ...]:
    """The keep block, or the outside block: parts of folders."""
    found = []
    for position, entry in enumerate(entries(raw, block)):
        where = f"stage6_close.{block}[{position}]"
        chosen_by = {key for key in ("parts", "manifest_of") if key in entry}
        if len(chosen_by) == 2:
            raise ValueError(f"{where} names parts and a manifest; a row takes one of them")
        check_keys(entry, {"purpose", "folder", "why"} | chosen_by, where)
        parts = get_str_list(entry, "parts", where) if "parts" in entry else ()
        release = get_str(entry, "manifest_of", where) if "manifest_of" in entry else ""
        found.append(KeptPart(get_str(entry, "purpose", where), get_str(entry, "folder", where),
                              parts, get_str(entry, "why", where), release))  # fmt: skip
    return tuple(found)


def parse_rollback(raw: Mapping[str, Any], parts: Sequence[KeptPart]) -> Rollback:
    """The rollback block; every release a part names must be one of its releases."""
    where = "stage6_close.rollback"
    check_keys(raw, {"state", "records", "releases"}, where)
    rollback = Rollback(get_str(raw, "state", where), get_str(raw, "records", where),
                        get_str_list(raw, "releases", where))  # fmt: skip
    named = {part.manifest_of for part in parts if part.manifest_of}
    if not named <= set(rollback.releases):
        raise ValueError(f"{where}.releases misses {sorted(named - set(rollback.releases))}")
    return rollback


def parse_images(raw: Mapping[str, Any]) -> tuple[NeededImages, ...]:
    """The images block."""
    found = []
    for position, entry in enumerate(entries(raw, "images")):
        where = f"stage6_close.images[{position}]"
        check_keys(entry, {"commit", "why"}, where)
        found.append(NeededImages(get_str(entry, "commit", where), get_str(entry, "why", where)))
    return tuple(found)


def parse_period(raw: Mapping[str, Any]) -> BillPeriod:
    """The billing block."""
    where = "stage6_close.billing"
    check_keys(raw, {"first_day", "run_fee_category", "categories", "milestones"}, where)
    rules = parse_categories(raw["categories"])
    category = get_str(raw, "run_fee_category", where)
    if category not in {rule.name for rule in rules}:
        raise ValueError(f"{where}.run_fee_category {category!r} is not one of its categories")
    first = get_date(raw, "first_day", where)
    return BillPeriod(first.isoformat(), category, rules, get_str_list(raw, "milestones", where))


def parse_stage6_close(raw: Mapping[str, Any]) -> Stage6Close:
    """Build Stage6Close from the parsed YAML.

    Raises:
        ValueError: If a key is missing or unknown, or a value is malformed.
    """
    check_keys(raw, {"milestone", "storage", "folders", "keep", "outside", "rollback", "images",
                     "billing"}, "stage6_close")  # fmt: skip
    if raw["milestone"] != MILESTONE:
        raise ValueError(f"stage6_close.milestone must be {MILESTONE}, got {raw['milestone']!r}")
    storage = get_mapping(raw, "storage", "stage6_close")
    check_keys(storage, {"usd_per_gib_month", "price_source"}, "stage6_close.storage")
    price = get_float(storage, "usd_per_gib_month", "stage6_close.storage")
    require_positive(price, "stage6_close.storage.usd_per_gib_month")
    keep, outside = parse_parts(raw, "keep"), parse_parts(raw, "outside")
    return Stage6Close(
        usd_per_gib_month=price,
        price_source=get_str(storage, "price_source", "stage6_close.storage"),
        folders=parse_described(raw),
        keep=keep,
        outside=outside,
        rollback=parse_rollback(get_mapping(raw, "rollback", "stage6_close"), (*keep, *outside)),
        images=parse_images(raw),
        billing=parse_period(get_mapping(raw, "billing", "stage6_close")),
    )


def load_stage6_close(configs_dir: Path) -> Stage6Close:
    """Read stage6_close.yaml of the folder of v2's configs."""
    return parse_stage6_close(load_yaml(configs_dir / CONFIG))
