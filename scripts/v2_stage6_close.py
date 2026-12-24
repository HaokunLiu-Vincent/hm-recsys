"""CLI for the lists and the bill of stage 6, on the laptop (hmrec.stage6_close).

    uv run python scripts/v2_stage6_close.py resource-rows <folder>
    uv run python scripts/v2_stage6_close.py resources --listing <file>
    uv run python scripts/v2_stage6_close.py bucket --listings <folder>
    uv run python scripts/v2_stage6_close.py images --listing <file> --resources <file>
    uv run python scripts/v2_stage6_close.py bill --export <file> --last-day <yyyy-mm-dd>

resource-rows  what `infra/operate.sh v2-cloud-resources` calls: the answers in the folder as CSV
               rows on stdout (it reads the names of the services and jobs from the environment).
resources      those rows into cloud_resources.csv.
bucket         the folder of `infra/operate.sh v2-bucket-listings` into bucket_states.csv (every
               state: its size, what it is, what reads it, what is lost with it), keep_set.csv and
               rollback_files.csv (what a rollback reads, and that the keep set holds it).
images         the answer of `infra/operate.sh v2-images-list` into registry_images.csv, with the
               tracked files that name each digest and what runs it.
bill           the billing export where it lies (never copied into the repository) against the
               jobs.csv tables of stage 6: billing_*.csv.

Every table is written once into the folder of the milestone that the config names (m4 wrote the
lists after its drills, m5 writes them again; --out for a trial). NOTHING IS DELETED: these are
lists. No cloud job runs here and no label is read. Config: configs/v2/stage6_close.yaml.
"""

import argparse
import csv
import logging
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

from hmrec.cloud_costs import load_v2_cloud_config
from hmrec.csv_records import read_rows
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import ProjectPaths, get_paths
from hmrec.stage5_close.billing import (
    SKU_COLUMNS,
    aggregate,
    hours_by_machine,
    read_export,
    read_job_rows,
    sku_table,
)
from hmrec.stage5_close.compare import (
    COST_COLUMNS,
    HOURS_COLUMNS,
    RATE_COLUMNS,
    ListPrices,
    Shape,
    computed_usd,
    cost_rows,
    hours_rows,
    rate_of,
    rate_rows,
)
from hmrec.stage5_close.records import write_once
from hmrec.stage5_close.settings import load_close_settings
from hmrec.stage6_close.bill import (
    DAYS_COLUMNS,
    INCLUDED_COLUMNS,
    SPANS,
    STORAGE_COLUMNS,
    day_rows,
    included_rows,
    jobs_inside,
    runs_inside,
    storage_rows,
)
from hmrec.stage6_close.bucket import (
    BUCKET_COLUMNS,
    FOLDERS_FILE,
    KEEP_COLUMNS,
    ROLLBACK_COLUMNS,
    TOTAL,
    bucket_rows,
    keep_rows,
    read_listings,
    read_named_files,
    rollback_rows,
)
from hmrec.stage6_close.images import IMAGE_COLUMNS, image_rows, named_digests, parse_images
from hmrec.stage6_close.resources import RESOURCE_COLUMNS, resource_rows, running_images
from hmrec.stage6_close.settings import MILESTONE, RECORDS, Stage6Close, load_stage6_close
from hmrec.v2_runtime import load_v2_runtime_config

LOGGER = get_logger("scripts.v2_stage6_close")
# Environment variable of infra/operate.sh -> the role its value is the name of.
ROLES = {"V1_SERVICE": "v1's service", "V2_SERVICE": "v2's service",
         "V2_DRILL_SERVICE": "v2's drill service", "V1_JOB": "v1's weekly job"}  # fmt: skip
# The tracked files that can name an image: the records, the configs, the documents.
RECORD_FOLDERS = ("results", "configs", "docs")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Stage 6: the lists of the cloud, and the bill.")
    commands = parser.add_subparsers(dest="command", required=True)
    rows = commands.add_parser("resource-rows", help="the cloud's answers as CSV rows")
    rows.add_argument("folder", type=Path)
    resources = commands.add_parser("resources", help="cloud_resources.csv")
    resources.add_argument("--listing", type=Path, required=True)
    bucket = commands.add_parser("bucket", help="the states, the keep set, a rollback's files")
    bucket.add_argument("--listings", type=Path, required=True)
    images = commands.add_parser("images", help="registry_images.csv")
    images.add_argument("--listing", type=Path, required=True)
    images.add_argument("--resources", type=Path, required=True)
    bill = commands.add_parser("bill", help="billing_*.csv")
    bill.add_argument("--export", type=Path, required=True, help="the export, outside the repo")
    bill.add_argument("--last-day", type=date.fromisoformat, required=True,
                      help="the export's last day (Pacific time)")  # fmt: skip
    for command in (resources, bucket, images, bill):
        command.add_argument("--out", type=Path, help="another folder for a trial")
    return parser.parse_args()


def written_at(path: Path) -> str:
    """When an answer was saved: the time of its file, in UTC."""
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")


def write_table(folder: Path, name: str, columns: Sequence[str],
                rows: Sequence[Mapping[str, str]]) -> None:  # fmt: skip
    """Write one table once (or check the existing one holds these rows)."""
    write_once(folder / name, columns, rows)
    LOGGER.info("%s: %d rows", name, len(rows))


def print_resource_rows(folder: Path) -> None:
    """The answers of the cloud as CSV rows on stdout."""
    roles = {os.environ[variable]: role for variable, role in ROLES.items()}
    writer: csv.DictWriter[str] = csv.DictWriter(sys.stdout, fieldnames=list(RESOURCE_COLUMNS),
                                                 lineterminator="\n")  # fmt: skip
    writer.writeheader()
    writer.writerows(resource_rows(folder, roles))


def run_bucket(project: ProjectPaths, out: Path, settings: Stage6Close, folder: Path) -> None:
    """bucket_states.csv, keep_set.csv and rollback_files.csv."""
    listings, measured_at = read_listings(folder), written_at(folder / FOLDERS_FILE)
    named = read_named_files(project.results_root, settings.rollback)
    # The check of the rollback comes first: a keep set that would break one is never written.
    checked = rollback_rows(listings, settings, named, measured_at)
    write_table(out, "bucket_states.csv", BUCKET_COLUMNS,
                bucket_rows(listings, settings, named, measured_at))  # fmt: skip
    write_table(out, "keep_set.csv", KEEP_COLUMNS,
                keep_rows(listings, settings, named, measured_at))  # fmt: skip
    write_table(out, "rollback_files.csv", ROLLBACK_COLUMNS, checked)


def tracked_texts(root: Path) -> dict[str, str]:
    """The tracked files of the record folders -> their text (what is not text is left out)."""
    names = subprocess.run(["git", "ls-files", "-z", "--", *RECORD_FOLDERS], cwd=root,
                           capture_output=True, text=True, check=True).stdout  # fmt: skip
    texts = {}
    for name in filter(None, names.split("\0")):
        path = root / name
        if path.suffix in (".csv", ".json", ".yaml", ".md") and path.exists():
            texts[name] = path.read_text(encoding="utf-8")
    return texts


def run_images(project: ProjectPaths, out: Path, settings: Stage6Close,
               args: argparse.Namespace) -> None:  # fmt: skip
    """registry_images.csv."""
    images = parse_images(args.listing.read_text(encoding="utf-8").splitlines())
    running = running_images(read_rows(args.resources, RESOURCE_COLUMNS))
    rows = image_rows(images, named_digests(tracked_texts(project.project_root)), running,
                      settings.images, written_at(args.listing))  # fmt: skip
    write_table(out, "registry_images.csv", IMAGE_COLUMNS, rows)


def list_prices(project: ProjectPaths) -> ListPrices:
    """The list prices of configs/v2/cloud.yaml."""
    cloud = load_v2_cloud_config(project.v2_cloud_config_file)
    return ListPrices(
        machines={name: price.usd_per_hour for name, price in cloud.prices.items()
                  if price.usd_per_hour is not None},
        accelerators={name: price.usd_per_hour for name, price in cloud.accelerators.items()
                      if price.usd_per_hour is not None},
    )  # fmt: skip


def run_bill(project: ProjectPaths, out: Path, settings: Stage6Close,
             args: argparse.Namespace) -> None:  # fmt: skip
    """The tables of the bill. The export stays where it is, outside the repository."""
    if args.export.resolve().is_relative_to(project.project_root.resolve()):
        raise ValueError("the billing export must lie outside the repository; it is never copied")
    stage5 = load_close_settings(project.stage5_close_config_file).billing
    billing = replace(stage5, categories=(*stage5.categories, *settings.billing.categories))
    first, last = date.fromisoformat(settings.billing.first_day), args.last_day
    skus, prices = aggregate(read_export(args.export)), list_prices(project)
    runtime = load_v2_runtime_config(project.v2_runtime_config_file)
    shapes = {name: Shape(machine.vcpus, machine.memory_gb)
              for name, machine in runtime.machine_types.items()}  # fmt: skip
    jobs = read_job_rows([project.v2_records_dir(name) / "jobs.csv"
                          for name in settings.billing.milestones])  # fmt: skip
    inside = {span: hours_by_machine(jobs_inside(jobs, first, last, span)) for span in SPANS}
    started, rate = inside["start to end"], rate_of(skus, billing, shapes, prices)
    LOGGER.info("rate: %.6f %s per USD (%s)", rate, billing.currency, billing.rate_machine)
    computed = computed_usd(billing, started, prices)
    fees = sum(float(row["cost_usd"]) for row in runs_inside(jobs, first, last))
    computed[settings.billing.run_fee_category] = fees
    hours = [{"span": span, **row} for span, machines in inside.items()
             for row in hours_rows(skus, billing, shapes, machines)]  # fmt: skip
    total = read_rows(out / "bucket_states.csv", BUCKET_COLUMNS)[-1]
    if total["folder"] != TOTAL:
        raise ValueError("bucket_states.csv does not end with its total")
    for name, columns, rows in (
        ("billing_skus.csv", SKU_COLUMNS, sku_table(skus, billing)),
        ("billing_days.csv", DAYS_COLUMNS, day_rows(jobs, first, last)),
        ("billing_hours.csv", ("span", *HOURS_COLUMNS), hours),
        ("billing_rate.csv", RATE_COLUMNS,
         rate_rows(skus, billing, shapes, prices, sorted(started))),
        ("billing_compare.csv", COST_COLUMNS, cost_rows(skus, billing, rate, computed)),
        ("billing_included.csv", INCLUDED_COLUMNS, included_rows(jobs, first, last, MILESTONE)),
        ("billing_storage.csv", STORAGE_COLUMNS,
         storage_rows(skus, float(total["gib"]), first, last, rate, billing.currency)),
    ):  # fmt: skip
        write_table(out, name, columns, rows)


def main() -> int:
    """Run one command."""
    args = parse_args()
    if args.command == "resource-rows":
        print_resource_rows(args.folder)
        return 0
    setup_logging(logging.INFO)
    project = get_paths()
    settings = load_stage6_close(project.v2_configs_dir)
    out = args.out or project.v2_records_dir(RECORDS)
    if args.command == "resources":
        write_table(out, "cloud_resources.csv", (*RESOURCE_COLUMNS, "measured_at_utc"), [
            {**row, "measured_at_utc": written_at(args.listing)}
            for row in read_rows(args.listing, RESOURCE_COLUMNS)
        ])  # fmt: skip
    elif args.command == "bucket":
        run_bucket(project, out, settings, args.listings)
    elif args.command == "images":
        run_images(project, out, settings, args)
    else:
        run_bill(project, out, settings, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
