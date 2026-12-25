"""The computed costs of v2 against the bill (v2-s5-m4; docs/proposal.md §5.14).

The bill is the billing report of the project grouped by SKU, from 2026-12-01, exported by the user
to a file OUTSIDE the repository (the script refuses a path inside it). Only aggregated rows
(service, SKU, usage, unit, cost, currency) leave this module; the export holds no project id or
bucket name in the columns read here, and none is written.

Three comparisons:

    hours    The machine hours of every v2 job (the jobs.csv tables, start to end as Vertex AI
             reports them) against the usage of the machines' SKUs: core-hours = hours x vCPUs,
             GiB-hours of RAM = hours x memory (configs/v2/runtime.yaml), accelerator hours =
             hours x accelerators. A boot disk is billed in GiB-months; its row gives the GiB-hours
             of the jobs (hours x 100 GiB) per billed GiB-month. No currency is needed.
    rate     The billing currency per USD, derived only from the export: the billed cost of the
             rate machine's core and RAM SKUs over its machine hours (its core SKU's usage /
             vCPUs), divided by its list price (configs/v2/cloud.yaml). Every machine type gets the
             same row, so the C4 SKU's charge is read against the C4 list price at that rate.
    costs    One row per category of SKU: the computed USD of jobs.csv (machine hours x list
             price; the accelerator's hours x its price), the billed cost in the billing currency,
             the same in USD at the derived rate, and the billed cost after the export's savings.

This module imports neither polars, torch nor lightgbm.
"""

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hmrec.stage5_close.settings import BillingSettings, CategoryRule

SERVICE = "Service description"
SKU = "SKU description"
USAGE = "Usage amount"
UNIT = "Usage unit"
COST = "Usage cost ($)"
AFTER_SAVINGS = "Unrounded subtotal ($)"
# The footer rows that hold the sum of the SKU rows, the first one found is read. The export of
# 2026-12-17 ended with "Filtered total", the one of 2026-12-25 with "Subtotal", "Tax" and "Total".
# "Total" is not read: it holds the tax, and no SKU row does.
FOOTER_TOTALS = ("Filtered total", "Subtotal")
SKU_COLUMNS = ("service", "sku", "usage", "unit", "cost", "cost_after_savings", "currency",
               "category")  # fmt: skip
NO_ACCELERATOR = "none"
# The export rounds a cost to cents; the sum of its unrounded subtotals must equal its footer's.
FOOTER_TOLERANCE = 1e-5


@dataclass(frozen=True)
class SkuRow:
    """One SKU of the bill over the export's period.

    Attributes:
        service: The service's description.
        sku: The SKU's description.
        usage: Its usage amount in `unit`.
        unit: The usage unit ("hour", "gibibyte hour", "gibibyte month", "count", ...).
        cost: The usage cost in the billing currency, before savings (the export's cents).
        cost_after_savings: The cost after the export's savings (its unrounded subtotal).
    """

    service: str
    sku: str
    usage: float
    unit: str
    cost: float
    cost_after_savings: float


def parse_number(text: str) -> float:
    """A number of the export, which separates thousands with commas ("1,904.37")."""
    return float(text.replace(",", ""))


def footer_total(rows: Sequence[Sequence[str]]) -> float:
    """The unrounded sum of the SKU rows, as the export's footer rows give it (before tax).

    Raises:
        ValueError: If the footer has none of the rows FOOTER_TOTALS.
    """
    for label in FOOTER_TOTALS:
        for row in rows:
            if label in row:
                return parse_number(row[row.index(label) + 1])
    raise ValueError(f"the export has none of the footer rows {FOOTER_TOTALS}")


def read_export(path: Path) -> list[SkuRow]:
    """Read the export's SKU rows; the footer rows (empty service) are checked, not kept.

    Raises:
        ValueError: If a needed column is missing, or the subtotals do not add up to the footer.
    """
    with path.open(newline="", encoding="utf-8-sig") as handle:
        lines = list(csv.reader(handle))
    header = lines[0]
    missing = [name for name in (SERVICE, SKU, USAGE, UNIT, COST, AFTER_SAVINGS)
               if name not in header]  # fmt: skip
    if missing:
        raise ValueError(f"the export lacks the columns {missing}; it has {header}")
    index = {name: header.index(name) for name in header}
    rows = []
    for line in lines[1:]:
        if not line[index[SERVICE]]:
            continue
        rows.append(SkuRow(
            service=line[index[SERVICE]], sku=line[index[SKU]],
            usage=parse_number(line[index[USAGE]]), unit=line[index[UNIT]],
            cost=parse_number(line[index[COST]]),
            cost_after_savings=parse_number(line[index[AFTER_SAVINGS]]),
        ))  # fmt: skip
    total = footer_total([line for line in lines[1:] if not line[index[SERVICE]]])
    summed = sum(row.cost_after_savings for row in rows)
    if abs(summed - total) > FOOTER_TOLERANCE:
        raise ValueError(f"the SKU rows add up to {summed}, the export's footer says {total}")
    return rows


def aggregate(rows: Sequence[SkuRow]) -> list[SkuRow]:
    """One row per (service, SKU description, unit), in the order of first appearance.

    Two SKU ids may share a description (the export lists both); their usage and costs add up.
    """
    merged: dict[tuple[str, str, str], SkuRow] = {}
    for row in rows:
        key = (row.service, row.sku, row.unit)
        if key in merged:
            old = merged[key]
            after_savings = old.cost_after_savings + row.cost_after_savings
            row = SkuRow(row.service, row.sku, old.usage + row.usage, row.unit,
                         old.cost + row.cost, after_savings)  # fmt: skip
        merged[key] = row
    return list(merged.values())


def category_of(row: SkuRow, rules: Sequence[CategoryRule]) -> str:
    """The first rule whose service is the row's and whose text the description holds.

    Raises:
        ValueError: If no rule matches (every SKU of the bill must fall in a category).
    """
    for rule in rules:
        if row.service == rule.service and rule.sku_contains in row.sku:
            return rule.name
    raise ValueError(f"no category for the SKU {row.service!r} / {row.sku!r}")


def sku_table(rows: Sequence[SkuRow], billing: BillingSettings) -> list[dict[str, str]]:
    """The rows of billing_skus.csv: the aggregated SKUs with their category."""
    return [
        {
            "service": row.service,
            "sku": row.sku,
            "usage": repr(round(row.usage, 6)),
            "unit": row.unit,
            "cost": repr(round(row.cost, 6)),
            "cost_after_savings": repr(round(row.cost_after_savings, 6)),
            "currency": billing.currency,
            "category": category_of(row, billing.categories),
        }
        for row in rows
    ]


@dataclass(frozen=True)
class MachineHours:
    """The v2 jobs of one machine type.

    Attributes:
        jobs: How many jobs ran on it (failed ones included: they were billed too).
        hours: Their run time, start to end, in hours.
        accelerator: The accelerator type its jobs carry, or "none".
        accelerator_hours: Hours x accelerators of its jobs.
        computed_usd: The sum of the jobs' computed cost (jobs.csv).
    """

    jobs: int
    hours: float
    accelerator: str
    accelerator_hours: float
    computed_usd: float


def hours_by_machine(job_rows: Sequence[Mapping[str, str]]) -> dict[str, MachineHours]:
    """Sum the jobs.csv rows by machine type (the tables of v2-s1-m0/m1 have no accelerator).

    Raises:
        ValueError: If a row has no run time, or one machine type carries two accelerators.
    """
    sums: dict[str, MachineHours] = {}
    for row in job_rows:
        if not row["wall_seconds"]:
            raise ValueError(f"the job {row['label']} has no run time")
        hours = float(row["wall_seconds"]) / 3600.0
        accelerator = row.get("accelerator") or NO_ACCELERATOR
        count = int(row.get("accelerator_count") or 0)
        old = sums.get(row["machine_type"], MachineHours(0, 0.0, accelerator, 0.0, 0.0))
        if old.accelerator != accelerator:
            raise ValueError(f"{row['machine_type']} carries {old.accelerator} and {accelerator}")
        sums[row["machine_type"]] = MachineHours(
            old.jobs + 1, old.hours + hours, accelerator,
            old.accelerator_hours + hours * count, old.computed_usd + float(row["cost_usd"]),
        )  # fmt: skip
    return sums


def read_job_rows(paths: Sequence[Path]) -> list[dict[str, str]]:
    """Every row of the given jobs.csv tables (their headers differ by the accelerator columns)."""
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def sku_named(rows: Sequence[SkuRow], description: str) -> SkuRow:
    """The one aggregated row of a SKU description.

    Raises:
        ValueError: If the bill has no such SKU.
    """
    for row in rows:
        if row.sku == description:
            return row
    raise ValueError(f"the bill has no SKU {description!r}")


def skus_holding(rows: Sequence[SkuRow], text: str) -> list[SkuRow]:
    """The aggregated Vertex AI rows whose description holds the text (an accelerator's SKU)."""
    return [row for row in rows if row.service == "Vertex AI" and text in row.sku]
