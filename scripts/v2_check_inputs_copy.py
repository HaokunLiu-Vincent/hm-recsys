"""CLI for v2: check the copy of the pipeline's inputs in the v2 bucket against the data manifest.

    bash infra/operate.sh v2-list-inputs | uv run python scripts/v2_check_inputs_copy.py

Reads the listing of the inputs prefix (one object per line: name, size, md5 as
the bucket lists them) from standard input and compares every object with its
entry of configs/data_manifest.json: the files of data/processed/, data/bootstrap/
and artifacts/features/ must all be there, with the recorded size and md5, and
nothing else. No object is downloaded. Reading every file with its sha256 is the
smoke test's part (scripts/m13_volume_check.py --hash-inputs in a v2 job).

Exit code 0: the copy is exactly the manifest's inputs. 1: it is not (each
difference is logged).
"""

import argparse
import csv
import sys

from hmrec.data_manifest import (
    PIPELINE_INPUT_PREFIXES,
    compare_object_listing,
    read_data_manifest,
    select_entries,
)
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths

LOGGER = get_logger("scripts.v2_check_inputs_copy")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Check the copied inputs against the manifest.")
    parser.add_argument(
        "--prefix", default="inputs", help="the inputs prefix of the bucket (default: inputs)"
    )
    return parser.parse_args()


def main() -> None:
    """Compare the listing with the manifest and exit 1 on any difference."""
    args = parse_args()
    setup_logging()
    paths = get_paths()
    prefix = args.prefix.rstrip("/") + "/"
    objects: dict[str, tuple[int, str]] = {}
    for name, size, md5 in csv.reader(sys.stdin):
        if not name.startswith(prefix):
            raise ValueError(f"object {name!r} is not below the prefix {prefix!r}")
        objects[name.removeprefix(prefix)] = (int(size), md5)
    wanted = select_entries(read_data_manifest(paths.data_manifest_file), PIPELINE_INPUT_PREFIXES)
    problems = compare_object_listing(wanted, objects)
    for problem in problems:
        LOGGER.error("copy differs: %s", problem)
    total = sum(entry.size_bytes for entry in wanted)
    LOGGER.info(
        "%d objects listed, %d entries (%d bytes) expected, %d difference(s)",
        len(objects),
        len(wanted),
        total,
        len(problems),
    )
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
