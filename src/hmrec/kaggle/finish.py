"""The submission part of m2: the two files, their checks, the label-free table (v2-s5-m2).

docs/proposal.md §5.15. In order:

    1. for the blend and the LightGBM arm alone, the Top-12 of every customer from the 18 shards
       (a customer with fewer than 12 stops m2 with the count) and the file written once into
       {m2's state}/submission/ (hmrec.kaggle.submission);
    2. each file checked by the separate reader (hmrec.kaggle.file_check), pass or fail, its
       sha256 and size recorded (results/submission_files_{part}.csv,
       results/submission_checks_{part}.csv); any fail stops m2 after the tables are written;
    3. the label-free table of K (hmrec.kaggle.table), reported.

The files are named in the records by their place in the state, never by a mount path.

This module imports neither torch nor lightgbm.
"""

import numpy as np

from hmrec.data.id_maps import ARTICLE_ID, ARTICLE_IDX, CUSTOMER_ID, CUSTOMER_IDX, read_id_map
from hmrec.kaggle.context import KaggleRun
from hmrec.kaggle.file_check import FileCheck, check_file, expected_top12
from hmrec.kaggle.submission import order_rows, top_array, write_file
from hmrec.kaggle.table import run_table
from hmrec.kaggle.weeks import query_base
from hmrec.logging_utils import get_logger
from hmrec.ranking.records import write_once

LOGGER = get_logger("kaggle.finish")
ORDERS = ("blend", "lightgbm")
FILE_COLUMNS = ("order", "file", "rows", "bytes", "sha256")
CHECK_COLUMNS = ("order", "check", "passed", "detail")


def reader_maps(run: KaggleRun) -> tuple[np.ndarray, dict[str, int]]:
    """The reader's maps: customer ids by customer_idx, and article_id -> article_idx."""
    customers = read_id_map(run.paths.customer_id_map_file, CUSTOMER_ID, CUSTOMER_IDX).sort(
        CUSTOMER_IDX
    )
    if not np.array_equal(customers[CUSTOMER_IDX].to_numpy(), np.arange(customers.height)):
        raise ValueError("the customer id map's idx are not 0..n-1")
    articles = read_id_map(run.paths.article_id_map_file, ARTICLE_ID, ARTICLE_IDX)
    index = dict(zip(articles[ARTICLE_ID].to_list(), articles[ARTICLE_IDX].to_list(), strict=True))
    return customers[CUSTOMER_ID].to_numpy(), index


def check_order(run: KaggleRun, order: str, maps: tuple[np.ndarray, dict[str, int]]) -> FileCheck:
    """The reader's checks of one order's file."""
    shards = run.settings.shard_names()
    folders = {shard: run.paths.final_test_dir(f"top12-{order}", shard) for shard in shards}
    bases = {shard: query_base(run.settings, shard) for shard in shards}
    expected = expected_top12(folders, bases, run.settings.customers, run.settings.top_k)
    path = (
        run.paths.kaggle_submission_dir(run.settings.submission_folder)
        / run.settings.submissions[order]
    )
    return check_file(path, maps, expected)


def run_submission(run: KaggleRun, part: str) -> None:
    """The two files, their checks, then the label-free table (see the module docstring).

    Raises:
        ValueError: If a customer has fewer than 12 predictions, or a check of a file fails.
    """
    for order in ORDERS:
        array = top_array(order_rows(run, order), run.settings.customers, run.settings.top_k)
        write_file(run, order, array)
        LOGGER.info("%s: the file of %s is written", part, order)
    maps = reader_maps(run)
    files, checks, failed = [], [], []
    for order in ORDERS:
        found = check_order(run, order, maps)
        relative = f"{run.settings.submission_folder}/{run.settings.submissions[order]}"
        files.append(
            {
                "order": order,
                "file": relative,
                "rows": str(found.rows),
                "bytes": str(found.size),
                "sha256": found.sha256,
            }
        )
        for name, passed in found.checks.items():
            checks.append(
                {
                    "order": order,
                    "check": name,
                    "passed": str(passed),
                    "detail": found.details[name],
                }
            )
            if not passed:
                failed.append(f"{order}:{name}")
    write_once(run.results / f"submission_files_{part}.csv", FILE_COLUMNS, files)
    write_once(run.results / f"submission_checks_{part}.csv", CHECK_COLUMNS, checks)
    if failed:
        raise ValueError(f"a structural check of the files failed: {failed}; m2 stops")
    run_table(run, part)
    LOGGER.info("%s: both files passed every check; the label-free table is written", part)
