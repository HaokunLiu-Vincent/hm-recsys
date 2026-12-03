"""CLI for v2-s1-m2: the device the rule gives each benchmarked step, from the records.

    uv run python scripts/v2_gpu_devices.py --records v2_s1_m2 \
        --state cpu=s1m2-cpu --state gpu=s1m2-gpu \
        --state e2e-cpu=s1m2-e2e-cpu --state e2e-gpu=s1m2-e2e-gpu

Reads the copies of the jobs' tables in results/<records>/ (gpu_bench_<state>.csv for
each state, and gpu_equivalence.csv of the equivalence job) and writes
results/<records>/device_rule.csv once (hmrec.gpu_compute.devices). Runs on the laptop,
reads no label and starts no job.
"""

import argparse

from hmrec.cloud_costs import load_v2_cloud_config
from hmrec.csv_records import append_row, read_rows
from hmrec.gpu_compute.compare import EQUIVALENCE_TABLE_COLUMNS, STATE_KEYS
from hmrec.gpu_compute.devices import DEVICE_RULE_COLUMNS, bench_table, device_rows
from hmrec.gpu_compute.records import BENCH_COLUMNS, BENCH_TABLE, EQUIVALENCE_TABLE
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths

LOGGER = get_logger("scripts.v2_gpu_devices")
DEVICE_RULE_TABLE = "device_rule"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Apply the device rule to the benchmarks.")
    parser.add_argument("--records", required=True, help="the milestone's folder, e.g. v2_s1_m2")
    parser.add_argument(
        "--state", action="append", default=[], help="key=name of a state, e.g. cpu=s1m2-cpu"
    )
    return parser.parse_args()


def state_names(entries: list[str]) -> dict[str, str]:
    """key=name pairs of the command line, checked against the four state keys."""
    names = dict(entry.split("=", 1) for entry in entries)
    if set(names) != set(STATE_KEYS):
        raise ValueError(f"name the states {list(STATE_KEYS)} with --state key=name")
    return names


def main() -> None:
    """Read the tables, apply the rule, write device_rule.csv once."""
    args = parse_args()
    setup_logging()
    paths = get_paths()
    output = paths.v2_table_file(args.records, DEVICE_RULE_TABLE)
    if output.exists():
        raise FileExistsError(f"{output} exists; it is written once")
    tables = {}
    for key, name in state_names(args.state).items():
        rows = read_rows(paths.v2_table_file(args.records, f"{BENCH_TABLE}_{name}"), BENCH_COLUMNS)
        tables[key] = bench_table(rows)
    equivalence_file = paths.v2_table_file(args.records, EQUIVALENCE_TABLE)
    equivalence = read_rows(equivalence_file, EQUIVALENCE_TABLE_COLUMNS)
    settings = load_gpu_compute_settings(paths.gpu_compute_config_file)
    prices = load_v2_cloud_config(paths.v2_cloud_config_file)
    rows = device_rows(settings, tables, equivalence, prices)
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


if __name__ == "__main__":
    main()
