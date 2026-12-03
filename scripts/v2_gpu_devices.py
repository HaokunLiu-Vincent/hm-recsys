"""CLI for v2-s1-m2: the device the rule gives each benchmarked step, from the records.

    uv run python scripts/v2_gpu_devices.py --records v2_s1_m2 \
        --state cpu=s1m2-cpu --state gpu=s1m2-gpu \
        --state e2e-cpu=s1m2-e2e-cpu --state e2e-gpu=s1m2-e2e-gpu

Reads the copies of the jobs' tables in results/<records>/ (gpu_bench_<state>.csv for
each state, and gpu_equivalence.csv of the equivalence job) and writes
results/<records>/device_rule.csv once (hmrec.gpu_compute.devices).

The R5 fit alone (option A of 2026-12-03):

    uv run python scripts/v2_gpu_devices.py --records v2_s1_m2 --fit \
        --state fit-cpu=s1m2-fit-cpu --state fit-gpu=s1m2-fit-gpu \
        --equivalence gpu_equivalence_s1m2-fit-equivalence

reads the bench tables of the two fit-only jobs, their rows of jobs.csv (by display
name: the state's name) and the named equivalence table, and writes
results/<records>/device_rule_r5_fit.csv once: one row per D week (the step) and one
row for the job.

Runs on the laptop, reads no label and starts no job.
"""

import argparse
from pathlib import Path

from hmrec.cloud_costs import V2_JOB_COLUMNS, load_v2_cloud_config
from hmrec.csv_records import append_row, read_rows
from hmrec.gpu_compute.compare import EQUIVALENCE_TABLE_COLUMNS, STATE_KEYS
from hmrec.gpu_compute.devices import (
    DEVICE_RULE_COLUMNS,
    BenchTable,
    bench_table,
    device_rows,
    fit_job_row,
    fit_rows,
)
from hmrec.gpu_compute.records import BENCH_COLUMNS, BENCH_TABLE, EQUIVALENCE_TABLE
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import ProjectPaths, get_paths

LOGGER = get_logger("scripts.v2_gpu_devices")
DEVICE_RULE_TABLE = "device_rule"
FIT_RULE_TABLE = "device_rule_r5_fit"
FIT_KEYS = ("fit-cpu", "fit-gpu")
JOBS_TABLE = "jobs"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Apply the device rule to the benchmarks.")
    parser.add_argument("--records", required=True, help="the milestone's folder, e.g. v2_s1_m2")
    parser.add_argument(
        "--state", action="append", default=[], help="key=name of a state, e.g. cpu=s1m2-cpu"
    )
    parser.add_argument("--fit", action="store_true", help="the R5 fit alone (fit-only jobs)")
    parser.add_argument(
        "--equivalence", default=EQUIVALENCE_TABLE, help="the equivalence table's file name"
    )
    return parser.parse_args()


def state_names(entries: list[str], keys: tuple[str, ...]) -> dict[str, str]:
    """key=name pairs of the command line, checked against the expected keys."""
    names = dict(entry.split("=", 1) for entry in entries)
    if set(names) != set(keys):
        raise ValueError(f"name the states {list(keys)} with --state key=name")
    return names


def bench_tables(paths: ProjectPaths, records: str, names: dict[str, str]) -> dict[str, BenchTable]:
    """The copied bench table of each named state, by step key."""
    tables: dict[str, BenchTable] = {}
    for key, name in names.items():
        rows = read_rows(paths.v2_table_file(records, f"{BENCH_TABLE}_{name}"), BENCH_COLUMNS)
        tables[key] = bench_table(rows)
    return tables


def job_by_name(paths: ProjectPaths, records: str, name: str) -> dict[str, str]:
    """The one row of jobs.csv whose display name is name.

    Raises:
        ValueError: If there is none or more than one.
    """
    rows = read_rows(paths.v2_table_file(records, JOBS_TABLE), V2_JOB_COLUMNS)
    found = [row for row in rows if row["display_name"] == name]
    if len(found) != 1:
        raise ValueError(f"{len(found)} jobs named {name!r} in jobs.csv; expected one")
    return found[0]


def write_once(output: Path, rows: list[dict[str, str]]) -> None:
    """Write the rows to a new table and log each decision."""
    for row in rows:
        append_row(output, DEVICE_RULE_COLUMNS, row)
    for row in rows:
        LOGGER.info(
            "%s %s %s %s: %s (%s)",
            row["step"],
            row["fold"],
            row["channel"],
            row["cpu_arm"],
            row["device"],
            row["reason"],
        )
    LOGGER.info("%d rows written to %s", len(rows), output)


def main() -> None:
    """Read the tables, apply the rule, write the table once."""
    args = parse_args()
    setup_logging()
    paths = get_paths()
    output = paths.v2_table_file(args.records, FIT_RULE_TABLE if args.fit else DEVICE_RULE_TABLE)
    if output.exists():
        raise FileExistsError(f"{output} exists; it is written once")
    equivalence_file = paths.v2_table_file(args.records, args.equivalence)
    equivalence = read_rows(equivalence_file, EQUIVALENCE_TABLE_COLUMNS)
    settings = load_gpu_compute_settings(paths.gpu_compute_config_file)
    prices = load_v2_cloud_config(paths.v2_cloud_config_file)
    if args.fit:
        names = state_names(args.state, FIT_KEYS)
        tables = bench_tables(paths, args.records, names)
        cpu_job = job_by_name(paths, args.records, names["fit-cpu"])
        gpu_job = job_by_name(paths, args.records, names["fit-gpu"])
        rows = fit_rows(settings, tables, equivalence, prices)
        rows.append(fit_job_row(settings, cpu_job, gpu_job, equivalence, prices))
    else:
        tables = bench_tables(paths, args.records, state_names(args.state, STATE_KEYS))
        rows = device_rows(settings, tables, equivalence, prices)
    write_once(output, rows)


if __name__ == "__main__":
    main()
