"""CLI for v2-s5-m4 on the laptop: the Kaggle position, the bill, the bucket's states.

    uv run python scripts/v2_stage5_close.py position
    uv run python scripts/v2_stage5_close.py billing --export <a file outside the repository>
    uv run python scripts/v2_stage5_close.py storage --listing <file> \
        --states-total <bytes> --scratch-total <bytes>

position  reads results/v2_s5_m4/kaggle_verdict.csv (scripts/v2_kaggle_verdict.py) and writes
          kaggle_position.csv: where each Private score would stand (late submission, not an
          official rank).
billing   reads the billing export where it lies (it is never copied into the repository) and every
          results/v2_s<n>_m<n>/jobs.csv, and writes billing_skus.csv, billing_hours.csv,
          billing_rate.csv and billing_compare.csv: aggregated rows only.
storage   reads the per-state listing of `infra/operate.sh v2-state-size` and the folders' totals of
          `infra/operate.sh v2-bucket-size`, and writes bucket_states.csv.

Every table is written once into results/v2_s5_m4/ (hmrec.stage5_close; configs/v2/
stage5_close.yaml). No cloud job runs, and no label is read.
"""

import argparse
import csv
import logging
import sys
from pathlib import Path

from hmrec.cloud_costs import load_v2_cloud_config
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
from hmrec.stage5_close.position import POSITION_COLUMNS, position_rows, private_scores
from hmrec.stage5_close.records import write_once
from hmrec.stage5_close.settings import CloseSettings, load_close_settings
from hmrec.stage5_close.storage import (
    STATE_COLUMNS,
    check_folder_totals,
    parse_listing,
    state_rows,
)
from hmrec.v2_runtime import load_v2_runtime_config

LOGGER = get_logger("scripts.v2_stage5_close")
RECORDS = "v2_s5_m4"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="v2-s5-m4: the position, the bill, the storage.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("position", help="where the two Private scores would stand")
    billing = commands.add_parser("billing", help="the computed costs against the bill")
    billing.add_argument("--export", type=Path, required=True, help="the export, outside the repo")
    storage = commands.add_parser("storage", help="the bucket's states")
    storage.add_argument("--listing", type=Path, required=True, help="the per-state listing")
    storage.add_argument("--states-total", type=int, required=True, help="bytes of states/")
    storage.add_argument("--scratch-total", type=int, required=True, help="bytes of scratch/")
    return parser.parse_args()


def write_table(project: ProjectPaths, name: str, columns: tuple[str, ...],
                rows: list[dict[str, str]]) -> None:  # fmt: skip
    """Write results/v2_s5_m4/<name> once (or check the existing one holds these rows)."""
    path = project.v2_records_dir(RECORDS) / name
    write_once(path, columns, rows)
    LOGGER.info("%d rows: %s", len(rows), path.relative_to(project.project_root))


def run_position(project: ProjectPaths, settings: CloseSettings) -> None:
    """kaggle_position.csv from the verdict's table."""
    verdict = project.v2_records_dir(RECORDS) / "kaggle_verdict.csv"
    with verdict.open(newline="", encoding="utf-8") as handle:
        scores = private_scores(list(csv.DictReader(handle)))
    rows = position_rows(scores, settings.leaderboard)
    write_table(project, "kaggle_position.csv", POSITION_COLUMNS, rows)
    for row in rows:
        LOGGER.info("%s %s: position %s", row["submission"], row["private_score"], row["position"])


def refuse_inside_repository(path: Path, project: ProjectPaths) -> None:
    """The export stays outside the repository; a path inside it is refused."""
    if path.resolve().is_relative_to(project.project_root.resolve()):
        raise ValueError(
            "the billing export must lie outside the repository; it is never copied in"
        )


def run_billing(project: ProjectPaths, settings: CloseSettings, export: Path) -> None:
    """The four billing tables."""
    refuse_inside_repository(export, project)
    skus = aggregate(read_export(export))
    billing = settings.billing
    runtime = load_v2_runtime_config(project.v2_runtime_config_file)
    shapes = {name: Shape(machine.vcpus, machine.memory_gb)
              for name, machine in runtime.machine_types.items()}  # fmt: skip
    cloud = load_v2_cloud_config(project.v2_cloud_config_file)
    prices = ListPrices(
        machines={name: price.usd_per_hour for name, price in cloud.prices.items()
                  if price.usd_per_hour is not None},
        accelerators={name: price.usd_per_hour for name, price in cloud.accelerators.items()
                      if price.usd_per_hour is not None},
    )  # fmt: skip
    job_paths = sorted(project.results_root.glob("v2_s*_m*/jobs.csv"))
    jobs = hours_by_machine(read_job_rows(job_paths))
    LOGGER.info("%d jobs.csv tables, %d jobs", len(job_paths), sum(j.jobs for j in jobs.values()))
    rate = rate_of(skus, billing, shapes, prices)
    LOGGER.info("rate: %.6f %s per USD (%s)", rate, billing.currency, billing.rate_machine)
    write_table(project, "billing_skus.csv", SKU_COLUMNS, sku_table(skus, billing))
    write_table(project, "billing_hours.csv", HOURS_COLUMNS,
                hours_rows(skus, billing, shapes, jobs))  # fmt: skip
    write_table(project, "billing_rate.csv", RATE_COLUMNS,
                rate_rows(skus, billing, shapes, prices, sorted(jobs)))  # fmt: skip
    computed = computed_usd(billing, jobs, prices)
    write_table(project, "billing_compare.csv", COST_COLUMNS,
                cost_rows(skus, billing, rate, computed))  # fmt: skip


def run_storage(project: ProjectPaths, settings: CloseSettings, args: argparse.Namespace) -> None:
    """bucket_states.csv from the listing, checked against the folders' totals."""
    sizes = parse_listing(args.listing.read_text(encoding="utf-8").splitlines())
    check_folder_totals(sizes, {"states": args.states_total, "scratch": args.scratch_total})
    configs = {
        str(path.relative_to(project.project_root)): path.read_text(encoding="utf-8")
        for path in sorted(project.v2_configs_dir.glob("*.yaml"))
    }
    rows = state_rows(sizes, configs, settings.storage)
    write_table(project, "bucket_states.csv", STATE_COLUMNS, rows)


def main() -> int:
    """Run one command."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    settings = load_close_settings(project.stage5_close_config_file)
    if args.command == "position":
        run_position(project, settings)
    elif args.command == "billing":
        run_billing(project, settings, args.export)
    else:
        run_storage(project, settings, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
