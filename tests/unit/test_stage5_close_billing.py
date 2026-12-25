"""Tests of hmrec.stage5_close.billing and .compare (v2-s5-m4) on a small hand-made export.

The export (written by the test, in the layout of the billing report's CSV) has two machine types:

    m1  2 vCPUs, 4 GiB, list 0.5 USD/h: core 20 h for 6.00, RAM 40 GiB-h for 1.50, so 10 machine
        hours at 0.75 a hour: 0.75 / 0.5 = a rate of 1.5 (m1 is the rate machine);
    m2  4 vCPUs, 8 GiB, list 1.0 USD/h: core "1,000" h for 300.00, RAM "2,000" GiB-h for 75.00,
        so 250 machine hours at 1.5 a hour, 1.5 / 1.5 = 1.0 USD: the list price exactly;

two boot disks (0.10 and 0.20) and one storage SKU listed twice under two SKU ids (10 and 5
GiB-months for 0.30 and 0.15). The jobs: m1 two jobs of 1 h and 9 h (10 h, 5.0 USD); m2 one job of
250 h with one accelerator GPU_X at 0.2 USD/h (300.0 USD), whose SKU the export does not hold.

So the computed USD is 5.0 (m1), 250.0 (m2) and 50.0 (GPU_X); the billed USD at the rate is
7.5 / 1.5 = 5.0, 375 / 1.5 = 250.0 and 0.
"""

import csv
from pathlib import Path

import pytest

from hmrec.stage5_close.billing import (
    aggregate,
    category_of,
    hours_by_machine,
    read_export,
    sku_table,
)
from hmrec.stage5_close.compare import (
    ListPrices,
    Shape,
    computed_usd,
    cost_rows,
    hours_rows,
    rate_of,
    rate_rows,
)
from hmrec.stage5_close.settings import BillingSettings, CategoryRule, MachineSkus

HEADER = ["Service description", "Service ID", "SKU description", "SKU ID", "Usage amount",
          "Usage unit", "Usage cost ($)", "Negotiated savings ($)", "Savings programmes ($)",
          "Other savings ($)", "Unrounded subtotal ($)", "Subtotal ($)",
          "Percent change in subtotal compared to previous period"]  # fmt: skip
LINES = [
    ("Vertex AI", "M1 Core", "20", "hour", "6.00", "1.000000"),
    ("Vertex AI", "M1 Ram", "40", "gibibyte hour", "1.50", "0.500000"),
    ("Vertex AI", "M2 Core", "1,000", "hour", "300.00", "2.000000"),
    ("Vertex AI", "M2 Ram", "2,000", "gibibyte hour", "75.00", "0.250000"),
    ("Vertex AI", "Disk A", "0.5", "gibibyte month", "0.10", "0.010000"),
    ("Vertex AI", "Disk B", "1", "gibibyte month", "0.20", "0.020000"),
    ("Cloud Storage", "Standard Storage", "10", "gibibyte month", "0.30", "0.100000"),
    ("Cloud Storage", "Standard Storage", "5", "gibibyte month", "0.15", "0.050000"),
]
FOOTER_TOTAL = "3.930000"
# The footer rows of an export: (label, amount).
Footer = tuple[tuple[str, str], ...]
BILLING = BillingSettings(
    currency="AUD", currency_source="the test", rate_machine="m1",
    machines={"m1": MachineSkus("M1 Core", "M1 Ram", "Disk A"),
              "m2": MachineSkus("M2 Core", "M2 Ram", "Disk B")},
    boot_disk_gib=100.0, accelerators={"GPU_X": "GPUX"},
    categories=(CategoryRule("m1 machines", "Vertex AI", "M1 "),
                CategoryRule("m2 machines", "Vertex AI", "M2 "),
                CategoryRule("accelerators", "Vertex AI", "GPUX"),
                CategoryRule("disks", "Vertex AI", "Disk"),
                CategoryRule("storage", "Cloud Storage", "")),
    computed={"m1 machines": ("machine", "m1"), "m2 machines": ("machine", "m2"),
              "accelerators": ("accelerator", "GPU_X")},
)  # fmt: skip
SHAPES = {"m1": Shape(2, 4.0), "m2": Shape(4, 8.0)}
PRICES = ListPrices(machines={"m1": 0.5, "m2": 1.0}, accelerators={"GPU_X": 0.2})
JOBS = [
    {"label": "a", "machine_type": "m1", "wall_seconds": "3600", "cost_usd": "0.5"},
    {"label": "b", "machine_type": "m1", "wall_seconds": "32400", "cost_usd": "4.5"},
    {"label": "c", "machine_type": "m2", "accelerator": "GPU_X", "accelerator_count": "1",
     "wall_seconds": "900000", "cost_usd": "300.0"},
]  # fmt: skip


def write_export(path: Path, total: str = FOOTER_TOTAL, footer: Footer | None = None) -> Path:
    """The hand-made export, with the report's footer rows (by default those of 2026-12-17)."""
    if footer is None:
        footer = (("Subtotal", total), ("Tax", "0.000000"), ("Filtered total", total))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for service, sku, usage, unit, cost, subtotal in LINES:
            writer.writerow([service, "id", sku, "id", usage, unit, cost, "0.00", "0.00", "0.00",
                             subtotal, subtotal, "New"])  # fmt: skip
        for label, value in footer:
            writer.writerow(["", "", "", "", "", "", "", "", "", label, value, value])
    return path


def test_the_export_is_read_and_its_footer_checked(tmp_path: Path) -> None:
    rows = read_export(write_export(tmp_path / "bill.csv"))
    assert len(rows) == 8
    assert rows[2].usage == 1000.0 and rows[2].cost == 300.0
    with pytest.raises(ValueError, match="footer says"):
        read_export(write_export(tmp_path / "wrong.csv", total="4.000000"))


def test_a_footer_that_ends_with_total_is_read_by_its_subtotal(tmp_path: Path) -> None:
    """The footer of 2026-12-25: 3.93 before tax (what the SKU rows add up to), 4.43 after it."""

    def export(name: str, subtotal: str) -> Path:
        footer = (("Subtotal", subtotal), ("Tax", "0.500000"), ("Total", "4.430000"))
        return write_export(tmp_path / name, footer=footer)

    assert len(read_export(export("bill.csv", "3.930000"))) == 8
    with pytest.raises(ValueError, match="footer says 4.43"):
        read_export(export("wrong.csv", "4.430000"))


def test_an_export_without_a_sum_in_its_footer_is_refused(tmp_path: Path) -> None:
    path = write_export(tmp_path / "bill.csv", footer=(("Total", FOOTER_TOTAL),))
    with pytest.raises(ValueError, match="none of the footer rows"):
        read_export(path)


def test_an_export_without_a_needed_column_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "bill.csv"
    path.write_text("Service description,SKU description\nVertex AI,M1 Core\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lacks the columns"):
        read_export(path)


def test_two_sku_ids_of_one_description_are_added_up(tmp_path: Path) -> None:
    rows = aggregate(read_export(write_export(tmp_path / "bill.csv")))
    assert len(rows) == 7
    storage = rows[-1]
    assert (storage.usage, storage.cost) == (15.0, pytest.approx(0.45))
    table = sku_table(rows, BILLING)
    machines = ["m1 machines", "m1 machines", "m2 machines", "m2 machines"]
    assert [row["category"] for row in table] == [*machines, "disks", "disks", "storage"]
    assert {row["currency"] for row in table} == {"AUD"}


def test_a_sku_outside_every_category_stops(tmp_path: Path) -> None:
    rows = aggregate(read_export(write_export(tmp_path / "bill.csv")))
    with pytest.raises(ValueError, match="no category"):
        category_of(rows[0], BILLING.categories[1:])


def test_the_jobs_are_summed_by_machine_type() -> None:
    jobs = hours_by_machine(JOBS)
    assert (jobs["m1"].jobs, jobs["m1"].hours, jobs["m1"].computed_usd) == (2, 10.0, 5.0)
    assert jobs["m1"].accelerator == "none"
    assert (jobs["m2"].hours, jobs["m2"].accelerator_hours) == (250.0, 250.0)
    with pytest.raises(ValueError, match="no run time"):
        hours_by_machine([{**JOBS[0], "wall_seconds": ""}])


def test_the_hours_match_and_the_missing_accelerator_is_shown(tmp_path: Path) -> None:
    skus = aggregate(read_export(write_export(tmp_path / "bill.csv")))
    rows = {(row["item"], row["machine_type"]): row
            for row in hours_rows(skus, BILLING, SHAPES, hours_by_machine(JOBS))}  # fmt: skip
    assert rows[("core", "m1")]["expected_usage"] == "20.0"
    assert rows[("core", "m2")]["billed_over_expected"] == "1.0"
    assert rows[("ram", "m2")]["expected_usage"] == "2000.0"
    # 10 h x 100 GiB = 1,000 GiB-hours over 0.5 billed GiB-months.
    assert rows[("boot disk", "m1")]["job_gib_hours_per_billed_gib_month"] == "2000.0"
    gpu = rows[("accelerator GPU_X", "m2")]
    assert (gpu["expected_usage"], gpu["billed_usage"]) == ("250.0", "0.0")
    assert gpu["sku"] == "no SKU of the export holds 'GPUX'"


def test_the_rate_and_each_machine_at_the_rate(tmp_path: Path) -> None:
    skus = aggregate(read_export(write_export(tmp_path / "bill.csv")))
    assert rate_of(skus, BILLING, SHAPES, PRICES) == pytest.approx(1.5)
    rows = {row["machine_type"]: row
            for row in rate_rows(skus, BILLING, SHAPES, PRICES, ["m1", "m2"])}  # fmt: skip
    assert rows["m1"]["role"] == "the rate" and rows["m1"]["billed_per_list_usd"] == "1.5"
    assert rows["m2"]["usd_per_hour_at_rate"] == "1.0" and rows["m2"]["against_list"] == "0.0"
    # Two SKUs rounded to half a cent each: 0.01 over 375.
    assert rows["m2"]["rounding_bound"] == repr(round(0.01 / 375.0, 6))


def test_the_costs_by_category(tmp_path: Path) -> None:
    skus = aggregate(read_export(write_export(tmp_path / "bill.csv")))
    jobs = hours_by_machine(JOBS)
    computed = computed_usd(BILLING, jobs, PRICES)
    assert computed == {"m1 machines": 5.0, "m2 machines": 250.0, "accelerators": 50.0}
    rows = {row["category"]: row for row in cost_rows(skus, BILLING, 1.5, computed)}
    assert rows["m1 machines"]["billed_usd_at_rate"] == "5.0"
    assert rows["m2 machines"]["billed_over_computed"] == "1.0"
    assert rows["accelerators"]["billed_cost"] == "0.0"
    assert rows["disks"]["in_computed"] == "no" and rows["disks"]["billed_cost"] == "0.3"
    assert rows["computed categories"]["billed_cost"] == "382.5"
    assert rows["total"]["computed_usd"] == "305.0"
    assert rows["total"]["billed_usd_at_rate"] == repr(round(383.25 / 1.5, 6))
