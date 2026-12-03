"""CLI for v2-s2-m0: the departments table (article_idx -> department_no) and its manifest.

    uv run python scripts/v2_departments.py write      build the table from data/raw/articles.csv
                                                      and the article id map into
                                                      artifacts/v2_inputs/, and write
                                                      configs/v2/article_departments_manifest.json
                                                      (refuses to replace either)
    uv run python scripts/v2_departments.py sources    print "<local file> <key>" after checking
                                                      the file against the manifest
                                                      (read by infra/operate.sh)
    bash infra/operate.sh v2-list-departments | uv run python scripts/v2_departments.py check
                                                      compare the bucket's listing with the
                                                      manifest

The processed articles of v1 have no department; R8's department taxonomy needs one
(hmrec.recall_v2.inputs). The table never enters the repository; its manifest does.

Exit code 1 if a file or an object differs from the manifest.
"""

import argparse
import csv
import sys

import polars as pl

from hmrec.config import load_preprocess_config
from hmrec.data.metadata import scan_processed_parquet
from hmrec.data_manifest import (
    FileEntry,
    hash_file,
    read_data_manifest,
    write_data_manifest,
)
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import ARTICLE_DEPARTMENTS_KEY, get_paths
from hmrec.recall_v2.inputs import build_departments, departments_listing_problems

LOGGER = get_logger("scripts.v2_departments")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The departments table of v2-s2-m0.")
    parser.add_argument("action", choices=("write", "sources", "check"))
    parser.add_argument("--prefix", default="inputs", help="inputs folder of the bucket")
    return parser.parse_args()


def local_entry() -> FileEntry:
    """The manifest entry of this machine's table."""
    size, sha256, md5 = hash_file(get_paths().local_article_departments_file)
    return FileEntry(path=ARTICLE_DEPARTMENTS_KEY, size_bytes=size, sha256=sha256, md5=md5)


def write() -> int:
    """Build the table and its manifest once."""
    paths = get_paths()
    target, manifest = paths.local_article_departments_file, paths.article_departments_manifest_file
    if target.exists() or manifest.exists():
        LOGGER.error("%s or %s exists; neither is replaced", target, manifest)
        return 1
    preprocess = load_preprocess_config(paths.preprocess_config_file)
    id_map = scan_processed_parquet(
        paths.article_id_map_file, paths.processed_metadata_file, preprocess
    ).collect()
    raw = pl.scan_csv(paths.articles_csv, schema_overrides={"article_id": pl.String})
    table = build_departments(raw, id_map)
    target.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(target)
    write_data_manifest(manifest, [local_entry()])
    LOGGER.info("%d articles, %d departments: %s and %s", table.height,
                table["department_no"].n_unique(), target, manifest)  # fmt: skip
    return 0


def main() -> int:
    """Write the table and manifest, print the upload source, or check the bucket's listing."""
    args = parse_args()
    setup_logging()
    if args.action == "write":
        return write()
    entries = list(read_data_manifest(get_paths().article_departments_manifest_file))
    if args.action == "sources":
        if entries != [local_entry()]:
            LOGGER.error("this machine's table is not the manifest's")
            return 1
        sys.stdout.write(
            f"{get_paths().local_article_departments_file} {ARTICLE_DEPARTMENTS_KEY}\n"
        )
        return 0
    listing = [(name, int(size), md5) for name, size, md5 in csv.reader(sys.stdin)]
    problems = departments_listing_problems(entries, listing, args.prefix)
    for problem in problems:
        LOGGER.error("bucket differs: %s", problem)
    LOGGER.info(
        "%d objects listed, %d expected, %d difference(s)",
        len(listing),
        len(entries),
        len(problems),
    )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
