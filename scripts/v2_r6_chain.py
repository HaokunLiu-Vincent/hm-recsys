"""CLI for v2-s1-m1: the R6 chain models of the D weeks and their manifest.

    uv run python scripts/v2_r6_chain.py write      hash this machine's chain models and
                                                    write configs/v2/r6_chain_manifest.json
                                                    (refuses to change an existing one)
    uv run python scripts/v2_r6_chain.py sources    print "<local file> <key>" per model,
                                                    after checking each file against the
                                                    manifest (read by operate.sh)
    bash infra/operate.sh v2-list-r6-chain | uv run python scripts/v2_r6_chain.py check
                                                    compare the bucket's listing (name,
                                                    size, md5) with the manifest

Which models: hmrec.recall_diagnosis.r6_models (D1.pt, D2.pt, D3.pt of the D-phase chain
of v1; the base model is in the inputs already). Model files never enter the repository.

Exit code 1 if a file or an object differs from the manifest.
"""

import argparse
import csv
import sys

from hmrec.data_manifest import read_data_manifest, write_data_manifest
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.recall_diagnosis.r6_models import (
    chain_models_needed,
    listing_problems,
    local_chain_sources,
    local_problems,
    manifest_entries,
)
from hmrec.recall_diagnosis.settings import load_recall_diagnosis_settings

LOGGER = get_logger("scripts.v2_r6_chain")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The R6 chain models of the D weeks.")
    parser.add_argument("action", choices=("write", "sources", "check"))
    parser.add_argument("--prefix", default="inputs", help="inputs folder of the bucket")
    return parser.parse_args()


def main() -> None:
    """Write the manifest, print the upload sources, or check the bucket's listing."""
    args = parse_args()
    setup_logging()
    paths = get_paths()
    settings = load_recall_diagnosis_settings(paths.recall_diagnosis_config_file)
    manifest_file = paths.r6_chain_manifest_file
    if args.action == "write":
        entries = manifest_entries(paths, settings)
        if manifest_file.exists():
            if list(read_data_manifest(manifest_file)) != entries:
                LOGGER.error("%s exists with other files; it is not changed", manifest_file)
                sys.exit(1)
            LOGGER.info("%s already holds these %d files", manifest_file, len(entries))
            return
        write_data_manifest(manifest_file, entries)
        LOGGER.info("wrote %s (%d files)", manifest_file, len(entries))
        return
    entries = list(read_data_manifest(manifest_file))
    if args.action == "sources":
        problems = local_problems(paths, settings, entries)
        for problem in problems:
            LOGGER.error("local model differs: %s", problem)
        if problems:
            sys.exit(1)
        keys = [entry.path for entry in entries]
        sources = dict(
            zip(chain_models_needed(settings), local_chain_sources(paths, settings), strict=True)
        )
        for fold, source in sources.items():
            key = next(k for k in keys if k.endswith(f"/{fold}.pt"))
            sys.stdout.write(f"{source} {key}\n")
        return
    listing = [(name, int(size), md5) for name, size, md5 in csv.reader(sys.stdin)]
    problems = listing_problems(entries, listing, args.prefix)
    for problem in problems:
        LOGGER.error("bucket differs: %s", problem)
    LOGGER.info(
        "%d objects listed, %d expected, %d difference(s)",
        len(listing),
        len(entries),
        len(problems),
    )
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
