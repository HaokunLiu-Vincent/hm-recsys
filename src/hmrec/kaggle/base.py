"""The base parts of m2: the shards' query lists and their rows of R5's one fit (torch side).

docs/proposal.md §5.15; configs/v2/kaggle.yaml.

    r-base   the rehearsal: the query lists of R01 and R02 (every customer of K01 and K02, at
             T4's anchor; no label) and their rows of m0's R5 factors of T4 (no refit: m0 kept
             the factors of T4's buyers only, so the others get no R5 row)
    k-base   K: the query list of every customer (the week K), R5's ONE fit at K's anchor by
             part C's step (implicit's ALS on several threads is not bit-reproducible on Linux,
             so it is fitted once and every shard reads it), then each shard's query list and
             its rows of the fit, and the shards' table (shards.csv) with its sha256

A query list is written and recorded as part C writes a week's (hmrec.frozen_candidates.week:
write_queries, record_step), so that part C's steps of the shard find it done. A shard's R5
rows are the fit's rows of its customers, every article kept (hmrec.vectors.select_users): the
same numbers, no refit.

Torch side (part C's week module); no lightgbm.
"""

import time
from pathlib import Path

import numpy as np

from hmrec.final_test.candidates import candidates_view
from hmrec.final_test.context import frozen_view
from hmrec.final_test.records import CHECK_COLUMNS, CHECKS, check_row, file_sha256, write_rows
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.steps import QUERIES_STEP, R5_FACTORS_STEP
from hmrec.frozen_candidates.week import (
    WALS_SOURCE,
    StepOutput,
    generation_row,
    record_step,
    run_week_step,
    step_is_done,
    write_queries,
)
from hmrec.kaggle.context import KaggleRun
from hmrec.kaggle.weeks import query_base, query_list, shard_customers
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.r6_search.records import commit_folder, verified_folder
from hmrec.ranking.records import write_once
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.vectors import UserItemVectors, load_vectors, save_vectors, select_users

LOGGER = get_logger("kaggle.base")
SHARDS_TABLE = "shards.csv"
SHARD_COLUMNS = (
    "shard",
    "first_customer_idx",
    "last_customer_idx",
    "customers",
    "customers_with_r5_factors",
    "query_id_first",
    "query_id_last",
)


def staged_folder(view: FrozenRun, week: str, step: str) -> Path:
    """A new staging folder of the run for one step of one week."""
    staged = view.paths.search_staging_dir(view.run_id) / week / step
    staged.mkdir(parents=True, exist_ok=False)
    return staged


def write_query_list(view: FrozenRun, week: str, customers: np.ndarray, base: int) -> int:
    """The week's query list of every given customer, written and recorded once; its size.

    Args:
        view: Part C's context whose week it is.
        week: The week (K, a shard, or a rehearsal shard).
        customers: int32 [n], the week's customer_idx.
        base: The query_id of customer_idx 0.

    Returns:
        The queries written, or -1 if the list was written before (skipped).
    """
    if step_is_done(view, week, QUERIES_STEP):
        LOGGER.info("%s: the query list was written before", week)
        return -1
    fold = view.manifest.get(week)
    started = time.perf_counter()
    queries = query_list(customers, fold, base)
    output = write_queries(
        view,
        fold,
        queries,
        staged_folder(view, week, QUERIES_STEP),
        f"every customer of the week ({queries.height}); no label",
    )
    cost = (time.perf_counter() - started, read_process_peak_memory().process_max_rss_gb)
    record_step(
        view,
        week,
        QUERIES_STEP,
        generation_row(view, week, QUERIES_STEP, output, cost),
        output.output,
    )
    return queries.height


def write_r5_rows(
    view: FrozenRun, week: str, customers: np.ndarray, fit: tuple[UserItemVectors, str]
) -> int:
    """The week's rows of an R5 fit (its customers, every article), committed once.

    Args:
        view: Part C's context whose week it is.
        week: The shard.
        customers: int32 [n], the shard's customer_idx.
        fit: (the fit's factors, where they were read from, for the record).

    Returns:
        The customers with a row, or -1 if the rows were written before (skipped).
    """
    if step_is_done(view, week, R5_FACTORS_STEP):
        LOGGER.info("%s: R5's rows were written before", week)
        return -1
    vectors, source = fit
    started = time.perf_counter()
    kept = select_users(vectors, customers)
    staged = staged_folder(view, week, R5_FACTORS_STEP)
    save_vectors(kept, staged, WALS_SOURCE, week, None, overwrite=False)
    target = view.paths.search_week_dir(week) / R5_FACTORS_STEP
    users = int(kept.user_customer_idx.size)
    commit_folder(
        staged,
        target,
        {
            "fold": week,
            "users": users,
            "items": int(kept.item_article_idx.size),
            "rows_of": source,
            "run_id": view.run_id,
        },
    )
    output = StepOutput(
        target,
        None,
        int(kept.item_article_idx.size),
        users,
        f"{users} customers' rows of {source}; no refit",
    )
    cost = (time.perf_counter() - started, read_process_peak_memory().process_max_rss_gb)
    record_step(
        view,
        week,
        R5_FACTORS_STEP,
        generation_row(view, week, R5_FACTORS_STEP, output, cost),
        target,
    )
    return users


def shard_rows(run: KaggleRun, shard: str, fit: tuple[UserItemVectors, str]) -> dict[str, str]:
    """A shard's query list and R5 rows; its row of the shards' table."""
    view = candidates_view(run.shard_view(shard), shard)
    customers = shard_customers(run.settings, shard)
    base = query_base(run.settings, shard)
    write_query_list(view, shard, customers, base)
    if not np.array_equal(
        read_week_queries(view.paths, shard)["customer_idx"].to_numpy(), customers
    ):
        raise ValueError(f"{shard}: the committed query list is not the shard's customers")
    write_r5_rows(view, shard, customers, fit)
    users = load_vectors(
        verified_folder(view.paths.search_week_dir(shard) / R5_FACTORS_STEP), WALS_SOURCE, shard
    ).user_customer_idx.size
    return {
        "shard": shard,
        "first_customer_idx": str(int(customers[0])),
        "last_customer_idx": str(int(customers[-1])),
        "customers": str(customers.size),
        "customers_with_r5_factors": str(users),
        "query_id_first": str(base + int(customers[0])),
        "query_id_last": str(base + int(customers[-1])),
    }


def write_shards_table(run: KaggleRun, part: str, rows: list[dict[str, str]]) -> None:
    """results/shards_{part}.csv once, and a check row with its sha256."""
    target = run.results / f"shards_{part}.csv"
    write_once(target, SHARD_COLUMNS, rows)
    detail = f"{len(rows)} shards; shards_{part}.csv sha256 {file_sha256(target)}"
    week = run.settings.rehearsal.week if part == "r-base" else run.settings.week.name
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, [check_row(part, week, "shards", detail)])


def run_rehearsal_base(run: KaggleRun, part: str) -> None:
    """r-base: R01's and R02's query lists at T4's anchor and their rows of m0's R5 of T4."""
    models = run.models(run.settings.rehearsal.shards[0])
    fit = load_vectors(verified_folder(models.r5), WALS_SOURCE, models.r5_fold)
    source = f"states/s5m0-test/search/{models.r5_fold}/r5_factors (m0's fit of T4)"
    rows = [shard_rows(run, shard, (fit, source)) for shard in run.settings.rehearsal.shards]
    write_shards_table(run, part, rows)


def fit_k(run: KaggleRun) -> UserItemVectors:
    """K's query list of every customer and R5's one fit at K's anchor (part C's step)."""
    k = run.settings.week.name
    view = frozen_view(run.k_view(), (k,), run.settings.week.window[-1])
    customers = np.arange(run.settings.customers, dtype=np.int32)
    write_query_list(view, k, customers, run.settings.week.query_id_base)
    run_week_step(view, k, R5_FACTORS_STEP)
    return load_vectors(
        verified_folder(view.paths.search_week_dir(k) / R5_FACTORS_STEP), WALS_SOURCE, k
    )


def run_k_base(run: KaggleRun, part: str) -> None:
    """k-base: K's query list, R5's one fit, every shard's query list and R5 rows, the table."""
    fit = fit_k(run)
    source = f"{run.settings.state}/search/{run.settings.week.name}/r5_factors (K's one fit)"
    rows = [shard_rows(run, shard, (fit, source)) for shard in run.settings.shard_names()]
    write_shards_table(run, part, rows)
    LOGGER.info("%s: %d shards written", part, len(rows))
