"""CLI for v2: check and record a copy of a v2 state, or check a state against its record.

    bash infra/operate.sh v2-copy-state <source> <target> results/v2_s<n>_m<n>
        copies states/<source> to states/<target> (bucket to bucket) and then runs
    ... | uv run python scripts/v2_state_copy.py check --source states/<source>
              --target states/<target> --records results/v2_s<n>_m<n>
        which reads the listing of both states from standard input (name, size, md5,
        crc32c per object), compares their files (folder markers are not compared,
        hmrec.bucket_listing), and only if they are the same writes the copy's
        listing once (state_copy_<target>.csv) and appends a row to state_copies.csv
        in the records folder.

    bash infra/operate.sh v2-verify-state states/<target> <listing record>
        runs "verify": the state's listing now against its recorded listing. A run
        that starts from a copy (the final test, docs/proposal.md §5.1) runs it first.

The comparison is hmrec.bucket_listing. No object is downloaded.

Exit code 1 if the two listings differ (nothing is written then).
"""

import argparse
import csv
import sys
from datetime import UTC, datetime
from pathlib import Path

from hmrec.bucket_listing import (
    COPY_COLUMNS,
    COPY_TABLE,
    compare_listings,
    copy_row,
    files_only,
    listing_file_name,
    objects_below,
    read_listing_record,
    require_v2_results_folder,
    write_listing_record,
)
from hmrec.csv_records import append_row
from hmrec.git_state import git_state
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths

LOGGER = get_logger("scripts.v2_state_copy")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Check and record a copy of a v2 state.")
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("check", help="a copy against its source; record it if equal")
    check.add_argument("--source", required=True, help="e.g. states/s1m1-v1-baseline")
    check.add_argument("--target", required=True, help="e.g. states/s1m1-v1-after-v4")
    check.add_argument("--records", required=True, type=Path, help="results/v2_s<n>_m<n>")
    verify = actions.add_parser("verify", help="a state against its recorded listing")
    verify.add_argument("--state", required=True, help="e.g. states/s1m1-v1-after-v4")
    verify.add_argument("--listing", required=True, type=Path, help="the listing record")
    return parser.parse_args()


def report(problems: list[str], expected: int, found: int) -> None:
    """Log every difference and exit 1 if there is one."""
    for problem in problems:
        LOGGER.error("differs: %s", problem)
    LOGGER.info("%d files expected, %d found, %d difference(s)", expected, found, len(problems))
    if problems:
        sys.exit(1)


def main() -> None:
    """Compare the listing on standard input and write the records of a checked copy."""
    args = parse_args()
    setup_logging()
    rows = list(csv.reader(sys.stdin))
    if args.action == "verify":
        expected = read_listing_record(args.listing)
        found = objects_below(rows, args.state)
        report(compare_listings(expected, found), len(expected), len(files_only(found)))
        return
    paths = get_paths()
    records = args.records.resolve()
    require_v2_results_folder(records, paths.results_root)
    if args.source.rstrip("/") == args.target.rstrip("/"):
        raise ValueError("the copy needs a folder of its own")
    source = objects_below(rows, args.source)
    target = objects_below(rows, args.target)
    source_files, target_files = files_only(source), files_only(target)
    if not source_files:
        raise ValueError(f"the listing holds no file of {args.source}")
    LOGGER.info(
        "folder markers (not compared): %d in the source, %d in the copy",
        len(source) - len(source_files),
        len(target) - len(target_files),
    )
    report(compare_listings(source, target), len(source_files), len(target_files))
    listing_file = records / listing_file_name(args.target)
    write_listing_record(listing_file, target)
    checked_at = datetime.now(UTC).isoformat(timespec="seconds")
    relative = listing_file.relative_to(paths.project_root.resolve()).as_posix()
    git = git_state(paths.project_root, paths.results_root)
    row = copy_row(checked_at, args.source, args.target, target, relative, git)
    append_row(records / COPY_TABLE, COPY_COLUMNS, row)
    LOGGER.info("recorded the copy in %s and %s", listing_file, records / COPY_TABLE)


if __name__ == "__main__":
    main()
