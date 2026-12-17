"""The three comparisons of the bill with the computed costs (v2-s5-m4; see billing.py).

    hours_rows  billing_hours.csv: the jobs' machine, RAM, boot-disk and accelerator usage against
                the billed usage of the matching SKUs (no currency).
    rate_rows   billing_rate.csv: each machine type's billed cost per machine hour over its list
                price; the rate machine's ratio is the rate of the billing currency per USD, and
                every machine type is read in USD at that rate.
    cost_rows   billing_compare.csv: per category of SKU, the computed USD, the billed cost in the
                billing currency, the same in USD at the rate, and the cost after savings.

The export rounds each SKU's cost to cents (half a cent either way), so a machine type's billed
cost, the sum of its core and RAM SKUs, is known to +-0.01 of its currency; rounding_bound is that
over the cost, the relative bound of its rate.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hmrec.stage5_close.billing import (
    MachineHours,
    SkuRow,
    category_of,
    sku_named,
    skus_holding,
)
from hmrec.stage5_close.settings import BillingSettings

HOURS_COLUMNS = ("item", "machine_type", "jobs", "job_hours", "per_job_hour", "expected_usage",
                 "expected_unit", "sku", "billed_usage", "billed_unit", "billed_over_expected",
                 "job_gib_hours_per_billed_gib_month")  # fmt: skip
RATE_COLUMNS = ("machine_type", "core_usage_hours", "vcpus", "machine_hours", "billed_cost",
                "currency", "billed_per_machine_hour", "list_usd_per_hour", "billed_per_list_usd",
                "rounding_bound", "usd_per_hour_at_rate", "against_list", "role")  # fmt: skip
COST_COLUMNS = ("category", "in_computed", "computed_usd", "billed_cost", "currency",
                "billed_usd_at_rate", "billed_cost_after_savings",
                "billed_over_computed")  # fmt: skip
# Half a cent either way on each of a machine type's two SKUs (core and RAM).
COST_ROUNDING = 0.01
TOTAL = "total"
COMPUTED_CATEGORIES = "computed categories"


@dataclass(frozen=True)
class Shape:
    """A machine type's vCPUs and memory in GiB (configs/v2/runtime.yaml)."""

    vcpus: int
    memory_gib: float


@dataclass(frozen=True)
class ListPrices:
    """USD per hour of each machine type and of each accelerator (configs/v2/cloud.yaml)."""

    machines: Mapping[str, float]
    accelerators: Mapping[str, float]


def text(value: float) -> str:
    """A number of a table, rounded to 6 decimals."""
    return repr(round(value, 6))


def usage_row(item: str, machine: str, hours: MachineHours, per_hour: float,
              unit: str, billed: SkuRow) -> dict[str, str]:  # fmt: skip
    """A row of billing_hours.csv for a SKU billed in the same unit as the jobs' usage."""
    expected = hours.hours * per_hour
    return {
        "item": item, "machine_type": machine, "jobs": str(hours.jobs),
        "job_hours": text(hours.hours), "per_job_hour": text(per_hour),
        "expected_usage": text(expected), "expected_unit": unit, "sku": billed.sku,
        "billed_usage": text(billed.usage), "billed_unit": billed.unit,
        "billed_over_expected": text(billed.usage / expected),
        "job_gib_hours_per_billed_gib_month": "",
    }  # fmt: skip


def disk_row(machine: str, hours: MachineHours, gib: float, billed: SkuRow) -> dict[str, str]:
    """A row of billing_hours.csv for a boot disk: GiB-hours of the jobs per billed GiB-month."""
    expected = hours.hours * gib
    return {
        "item": "boot disk", "machine_type": machine, "jobs": str(hours.jobs),
        "job_hours": text(hours.hours), "per_job_hour": text(gib),
        "expected_usage": text(expected), "expected_unit": "gibibyte hour", "sku": billed.sku,
        "billed_usage": text(billed.usage), "billed_unit": billed.unit,
        "billed_over_expected": "",
        "job_gib_hours_per_billed_gib_month": text(expected / billed.usage),
    }  # fmt: skip


def accelerator_row(machine: str, hours: MachineHours, billing: BillingSettings,
                    skus: Sequence[SkuRow]) -> dict[str, str]:  # fmt: skip
    """A row of billing_hours.csv for the accelerators a machine type's jobs carried.

    The accelerator's SKUs are the Vertex AI SKUs whose description holds its text; an export
    without one gives a billed usage of 0 and names the text it looked for.
    """
    found = skus_holding(skus, billing.accelerators[hours.accelerator])
    names = "; ".join(row.sku for row in found)
    if not found:
        names = f"no SKU of the export holds {billing.accelerators[hours.accelerator]!r}"
    billed = sum((row.usage for row in found), 0.0)
    return {
        "item": f"accelerator {hours.accelerator}", "machine_type": machine,
        "jobs": str(hours.jobs), "job_hours": text(hours.hours),
        "per_job_hour": text(hours.accelerator_hours / hours.hours),
        "expected_usage": text(hours.accelerator_hours), "expected_unit": "hour", "sku": names,
        "billed_usage": text(billed), "billed_unit": "hour",
        "billed_over_expected": text(billed / hours.accelerator_hours),
        "job_gib_hours_per_billed_gib_month": "",
    }  # fmt: skip


def hours_rows(skus: Sequence[SkuRow], billing: BillingSettings, shapes: Mapping[str, Shape],
               jobs: Mapping[str, MachineHours]) -> list[dict[str, str]]:  # fmt: skip
    """billing_hours.csv: core, RAM, boot disk and accelerator of every machine type of the jobs.

    Raises:
        ValueError: If a machine type of the jobs has no SKUs or no shape configured.
    """
    rows = []
    for machine, hours in jobs.items():
        if machine not in billing.machines or machine not in shapes:
            raise ValueError(f"the jobs ran on {machine}, which has no SKUs or shape configured")
        names, shape = billing.machines[machine], shapes[machine]
        rows.append(usage_row("core", machine, hours, shape.vcpus, "hour",
                              sku_named(skus, names.core)))  # fmt: skip
        rows.append(usage_row("ram", machine, hours, shape.memory_gib, "gibibyte hour",
                              sku_named(skus, names.ram)))  # fmt: skip
        rows.append(disk_row(machine, hours, billing.boot_disk_gib,
                             sku_named(skus, names.boot_disk)))  # fmt: skip
        if hours.accelerator in billing.accelerators:
            rows.append(accelerator_row(machine, hours, billing, skus))
    return rows


def billed_per_hour(skus: Sequence[SkuRow], billing: BillingSettings, machine: str,
                    shape: Shape) -> tuple[float, float, float]:  # fmt: skip
    """(core usage in hours, machine hours, billed cost) of a machine type's core and RAM SKUs.

    The machine hours are the core SKU's usage over the vCPUs: the export's own usage, so the
    rate depends on nothing but the export and the list price.
    """
    core = sku_named(skus, billing.machines[machine].core)
    ram = sku_named(skus, billing.machines[machine].ram)
    return core.usage, core.usage / shape.vcpus, core.cost + ram.cost


def rate_of(skus: Sequence[SkuRow], billing: BillingSettings, shapes: Mapping[str, Shape],
            prices: ListPrices) -> float:  # fmt: skip
    """The billing currency per USD: the rate machine's billed cost per hour over its list price."""
    machine = billing.rate_machine
    _, machine_hours, cost = billed_per_hour(skus, billing, machine, shapes[machine])
    return cost / machine_hours / prices.machines[machine]


def rate_rows(skus: Sequence[SkuRow], billing: BillingSettings, shapes: Mapping[str, Shape],
              prices: ListPrices, machines: Sequence[str]) -> list[dict[str, str]]:  # fmt: skip
    """billing_rate.csv: each machine type's billed cost per hour, read in USD at the rate."""
    rate = rate_of(skus, billing, shapes, prices)
    rows = []
    for machine in machines:
        core_usage, machine_hours, cost = billed_per_hour(skus, billing, machine, shapes[machine])
        per_hour = cost / machine_hours
        listed = prices.machines[machine]
        rows.append({
            "machine_type": machine, "core_usage_hours": text(core_usage),
            "vcpus": str(shapes[machine].vcpus), "machine_hours": text(machine_hours),
            "billed_cost": text(cost), "currency": billing.currency,
            "billed_per_machine_hour": text(per_hour), "list_usd_per_hour": repr(listed),
            "billed_per_list_usd": text(per_hour / listed),
            "rounding_bound": text(COST_ROUNDING / cost),
            "usd_per_hour_at_rate": text(per_hour / rate),
            "against_list": text(per_hour / rate / listed - 1.0),
            "role": "the rate" if machine == billing.rate_machine else "read at the rate",
        })  # fmt: skip
    return rows


def computed_usd(billing: BillingSettings, jobs: Mapping[str, MachineHours],
                 prices: ListPrices) -> dict[str, float]:  # fmt: skip
    """Category -> its computed USD: hours x list price of its machine type or accelerator."""
    computed = {}
    for category, (kind, source) in billing.computed.items():
        if kind == "machine":
            hours = jobs[source].hours if source in jobs else 0.0
            computed[category] = hours * prices.machines[source]
        else:
            hours = sum(entry.accelerator_hours for entry in jobs.values()
                        if entry.accelerator == source)  # fmt: skip
            computed[category] = hours * prices.accelerators[source]
    return computed


def cost_row(category: str, computed: float | None, billed: Sequence[SkuRow], rate: float,
             currency: str, in_computed: str) -> dict[str, str]:  # fmt: skip
    """A row of billing_compare.csv; computed is None for a category never computed."""
    cost = sum((row.cost for row in billed), 0.0)
    ratio = "" if not computed else text(cost / rate / computed)
    return {
        "category": category, "in_computed": in_computed,
        "computed_usd": text(computed or 0.0), "billed_cost": text(cost), "currency": currency,
        "billed_usd_at_rate": text(cost / rate),
        "billed_cost_after_savings": text(sum((row.cost_after_savings for row in billed), 0.0)),
        "billed_over_computed": ratio,
    }  # fmt: skip


def cost_rows(skus: Sequence[SkuRow], billing: BillingSettings, rate: float,
              computed: Mapping[str, float]) -> list[dict[str, str]]:  # fmt: skip
    """billing_compare.csv: one row per category (in the rules' order), then two sums.

    "computed categories" sums the categories the computed cost covers (bill against computed, like
    for like); "total" sums every SKU of the bill against the whole computed cost.
    """
    order = list(dict.fromkeys(rule.name for rule in billing.categories))
    by_category: dict[str, list[SkuRow]] = {name: [] for name in order}
    for row in skus:
        by_category[category_of(row, billing.categories)].append(row)
    rows = []
    for name in order:
        flag = "yes" if name in computed else "no"
        rows.append(cost_row(name, computed.get(name), by_category[name], rate,
                             billing.currency, flag))  # fmt: skip
    covered = [row for name in computed for row in by_category[name]]
    rows.append(cost_row(COMPUTED_CATEGORIES, sum(computed.values()), covered, rate,
                         billing.currency, "yes"))  # fmt: skip
    rows.append(cost_row(TOTAL, sum(computed.values()), skus, rate, billing.currency, ""))
    return rows
