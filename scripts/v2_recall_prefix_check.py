"""CLI for v2-s1-m1: the prefixes at v1's quotas against v1's D-week record (on the laptop).

    bash infra/operate.sh v2-download-records states/<name>
    uv run python scripts/v2_recall_prefix_check.py --records artifacts/v2_cloud/states/<name>

Reads recall_depth.csv and recall_profiles.csv from the copy of the state's tables
(<records>/results/), compares the recall of each channel at its locked quota and the
union recall at v1's quotas with results/m4_union_check_r3_active_pool.csv
(hmrec.recall_diagnosis.prefix_check), and writes results/v2_s1_m1/prefix_check.csv
once. No label is read. Needs a clean working tree (the rows carry the commit).

Exit code 1 if an acceptance quantity is outside the threshold of configs/v2/runtime.yaml.
"""

import argparse
import csv
import sys
from pathlib import Path

from hmrec.git_state import git_state
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.recall_diagnosis.evaluate import v1_quotas
from hmrec.recall_diagnosis.prefix_check import (
    PREFIX_COLUMNS,
    failed_rows,
    prefix_check_rows,
    read_v1_record,
)
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import load_v2_runtime_config

LOGGER = get_logger("scripts.v2_recall_prefix_check")
MILESTONE = "v2_s1_m1"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Prefixes at v1's quotas against v1's record.")
    parser.add_argument("--records", type=Path, required=True, help="the copy of the state")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    """Rows of a CSV table."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    """Compare and write results/v2_s1_m1/prefix_check.csv."""
    args = parse_args()
    setup_logging()
    paths = get_paths()
    commit, dirty = git_state(paths.project_root, paths.results_root)
    stamp = RunStamp(commit, dirty)
    if stamp.git_dirty:
        LOGGER.error("the working tree differs from %s; commit first", stamp.git_commit)
        sys.exit(1)
    tables = args.records / "results"
    threshold = load_v2_runtime_config(paths.v2_runtime_config_file).max_relative_difference
    rows = prefix_check_rows(
        read_rows(tables / "recall_depth.csv"),
        read_rows(tables / "recall_profiles.csv"),
        read_v1_record(paths.v1_d_week_record_file),
        v1_quotas(paths),
        threshold,
    )
    target = paths.v2_table_file(MILESTONE, "prefix_check")
    write_new_table(target, PREFIX_COLUMNS, rows)
    failed = failed_rows(rows)
    exact = sum(1 for row in rows if row["exact"] == "True")
    LOGGER.info(
        "%d comparisons (%d exact), %d outside %s -> %s",
        len(rows),
        exact,
        len(failed),
        threshold,
        target,
    )
    for row in failed:
        LOGGER.error(
            "outside: %s %s: %s against %s",
            row["quantity"],
            row["week"],
            row["value"],
            row["record"],
        )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
