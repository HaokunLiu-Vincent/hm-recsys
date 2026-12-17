"""The settings of v2-s5-m4 (configs/v2/stage5_close.yaml; docs/proposal.md §5.14).

Three blocks: the recorded leaderboard (the position of a Private score), the bill (the currency,
the machine whose list price gives the rate, the SKUs of each machine type, the categories of the
SKUs) and the storage (the list price, what still reads a state).

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.config import (
    check_keys,
    get_float,
    get_int,
    get_mapping,
    get_str,
    get_str_list,
    load_yaml,
    require_positive,
)

MILESTONE = "v2-s5-m4"


@dataclass(frozen=True)
class Leaderboard:
    """The final private leaderboard, as v1 recorded its top scores.

    Attributes:
        teams: The number of teams of the final leaderboard.
        top_private: Its first Private scores, highest first.
        source: Where the scores were recorded.
        label: How a position is labelled ("late submission, not an official rank").
        v1_private: v1's Private score, placed by the same count as a check.
    """

    teams: int
    top_private: tuple[float, ...]
    source: str
    label: str
    v1_private: float


@dataclass(frozen=True)
class MachineSkus:
    """The SKU descriptions of one machine type's core, RAM and boot disk."""

    core: str
    ram: str
    boot_disk: str


@dataclass(frozen=True)
class CategoryRule:
    """A SKU belongs to `name` if its service is `service` and its description holds the text."""

    name: str
    service: str
    sku_contains: str


@dataclass(frozen=True)
class BillingSettings:
    """The bill's block.

    Attributes:
        currency: The billing account's currency (the export writes only "$").
        currency_source: Where the currency comes from.
        rate_machine: The machine type whose billed cost over its list price gives the rate.
        machines: Machine type -> its SKUs.
        boot_disk_gib: The boot disk of a job's machine, in GiB.
        accelerators: Accelerator type -> the text its SKU's description holds.
        categories: The rules, the first match wins.
        computed: Category -> what its computed cost comes from: ("machine", machine type)
            or ("accelerator", accelerator type). Every other category was never computed.
    """

    currency: str
    currency_source: str
    rate_machine: str
    machines: Mapping[str, MachineSkus]
    boot_disk_gib: float
    accelerators: Mapping[str, str]
    categories: tuple[CategoryRule, ...]
    computed: Mapping[str, tuple[str, str]]


@dataclass(frozen=True)
class StorageSettings:
    """The storage block.

    Attributes:
        usd_per_gib_month: The list price of Standard storage.
        price_source: Where the price was read.
        still_read_by: The files whose naming of a state means it is still read.
        stage6_starts_from: The state stage 6 starts from.
    """

    usd_per_gib_month: float
    price_source: str
    still_read_by: tuple[str, ...]
    stage6_starts_from: str


@dataclass(frozen=True)
class CloseSettings:
    """configs/v2/stage5_close.yaml."""

    leaderboard: Leaderboard
    billing: BillingSettings
    storage: StorageSettings


def parse_leaderboard(raw: Mapping[str, Any]) -> Leaderboard:
    """The leaderboard block; its scores must fall strictly from the first."""
    where = "stage5_close.leaderboard"
    check_keys(raw, {"teams", "top_private", "source", "label", "v1_private"}, where)
    scores = raw["top_private"]
    if not isinstance(scores, list) or not scores:
        raise ValueError(f"{where}.top_private: expected a list of scores")
    top = tuple(float(score) for score in scores)
    # A strictly falling list is what lets a score be placed between two of its entries.
    for higher, lower in zip(top, top[1:], strict=False):
        if not higher > lower:
            raise ValueError(f"{where}.top_private must fall strictly, got {top}")
    teams = get_int(raw, "teams", where)
    if teams < len(top):
        raise ValueError(f"{where}: {teams} teams but {len(top)} recorded scores")
    return Leaderboard(
        teams=teams,
        top_private=top,
        source=get_str(raw, "source", where),
        label=get_str(raw, "label", where),
        v1_private=get_float(raw, "v1_private", where),
    )


def parse_machines(raw: Mapping[str, Any]) -> dict[str, MachineSkus]:
    """Machine type -> its SKUs."""
    machines = {}
    for name in raw:
        where = f"stage5_close.billing.machines.{name}"
        entry = get_mapping(raw, name, "stage5_close.billing.machines")
        check_keys(entry, {"core", "ram", "boot_disk"}, where)
        machines[str(name)] = MachineSkus(
            core=get_str(entry, "core", where),
            ram=get_str(entry, "ram", where),
            boot_disk=get_str(entry, "boot_disk", where),
        )
    return machines


def parse_categories(raw: Any) -> tuple[CategoryRule, ...]:
    """The category rules, in order; an empty text matches every SKU of the service."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("stage5_close.billing.categories: expected a list of rules")
    rules = []
    for position, entry in enumerate(raw):
        where = f"stage5_close.billing.categories[{position}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{where}: expected a mapping")
        check_keys(entry, {"name", "service", "sku_contains"}, where)
        text = entry["sku_contains"]
        if not isinstance(text, str):
            raise ValueError(f"{where}.sku_contains: expected a string (it may be empty)")
        rules.append(CategoryRule(get_str(entry, "name", where), get_str(entry, "service", where),
                                  text))  # fmt: skip
    return tuple(rules)


def parse_computed(
    raw: Mapping[str, Any],
    categories: tuple[CategoryRule, ...],
    machines: Mapping[str, MachineSkus],
    accelerators: Mapping[str, Any],
) -> dict[str, tuple[str, str]]:
    """Category -> ("machine", type) or ("accelerator", type); each must be known."""
    where = "stage5_close.billing.computed"
    names = {rule.name for rule in categories}
    known = {"machine": set(machines), "accelerator": set(accelerators)}
    computed = {}
    for category in raw:
        entry = get_mapping(raw, category, where)
        if category not in names or len(entry) != 1:
            raise ValueError(f"{where}.{category}: a category of the rules with one source")
        kind, source = next(iter(entry.items()))
        if kind not in known or source not in known[kind]:
            raise ValueError(f"{where}.{category}: {kind} {source!r} is not configured")
        computed[str(category)] = (str(kind), str(source))
    return computed


def parse_billing(raw: Mapping[str, Any]) -> BillingSettings:
    """The bill's block; the rate machine and every computed category must be listed."""
    where = "stage5_close.billing"
    keys = {"currency", "currency_source", "rate_machine", "machines", "boot_disk_gib",
            "accelerators", "categories", "computed"}  # fmt: skip
    check_keys(raw, keys, where)
    machines = parse_machines(get_mapping(raw, "machines", where))
    rate_machine = get_str(raw, "rate_machine", where)
    if rate_machine not in machines:
        raise ValueError(f"{where}.rate_machine {rate_machine!r} is not one of {sorted(machines)}")
    categories = parse_categories(raw["categories"])
    accelerators = get_mapping(raw, "accelerators", where)
    computed = parse_computed(get_mapping(raw, "computed", where), categories, machines,
                              accelerators)  # fmt: skip
    boot_disk_gib = get_float(raw, "boot_disk_gib", where)
    require_positive(boot_disk_gib, f"{where}.boot_disk_gib")
    return BillingSettings(
        currency=get_str(raw, "currency", where),
        currency_source=get_str(raw, "currency_source", where),
        rate_machine=rate_machine,
        machines=machines,
        boot_disk_gib=boot_disk_gib,
        accelerators={str(name): str(text) for name, text in accelerators.items()},
        categories=categories,
        computed=computed,
    )


def parse_storage(raw: Mapping[str, Any]) -> StorageSettings:
    """The storage block."""
    where = "stage5_close.storage"
    check_keys(raw, {"usd_per_gib_month", "price_source", "still_read_by",
                     "stage6_starts_from"}, where)  # fmt: skip
    price = get_float(raw, "usd_per_gib_month", where)
    require_positive(price, f"{where}.usd_per_gib_month")
    return StorageSettings(
        usd_per_gib_month=price,
        price_source=get_str(raw, "price_source", where),
        still_read_by=get_str_list(raw, "still_read_by", where),
        stage6_starts_from=get_str(raw, "stage6_starts_from", where),
    )


def parse_close_settings(raw: Mapping[str, Any]) -> CloseSettings:
    """Build CloseSettings from the parsed YAML.

    Raises:
        ValueError: If a key is missing or unknown, or a value is malformed.
    """
    check_keys(raw, {"milestone", "leaderboard", "billing", "storage"}, "stage5_close")
    if raw["milestone"] != MILESTONE:
        raise ValueError(f"stage5_close.milestone must be {MILESTONE}, got {raw['milestone']!r}")
    return CloseSettings(
        leaderboard=parse_leaderboard(get_mapping(raw, "leaderboard", "stage5_close")),
        billing=parse_billing(get_mapping(raw, "billing", "stage5_close")),
        storage=parse_storage(get_mapping(raw, "storage", "stage5_close")),
    )


def load_close_settings(path: Path) -> CloseSettings:
    """Read configs/v2/stage5_close.yaml."""
    return parse_close_settings(load_yaml(path))
