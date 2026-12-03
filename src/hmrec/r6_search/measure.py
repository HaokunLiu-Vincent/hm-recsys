"""One D week's measurements of the search of R6 (v2-s2-m1; docs/proposal.md §5.4).

A CPU job per D week (scripts/v2_r6_measure.py --folds Dk; up to three side by side, each
writing only r6_measures_{fold}.csv and label_access_{fold}.csv):

  1. reads the week's label sets through hmrec.eval.d_week_labels (D weeks only; the read
     is recorded FIRST in label_access_{fold}.csv), and their slices;
  2. reads the five v1 channels' frozen files at the reference quotas from the stage-2
     state (checked by sha256): the base union of R6's statistic;
  3. for every model whose vectors of the week are complete and not yet measured: scores
     its top 700 of A(a) with the torch path on the CPU (hmrec.gpu_compute.scoring, the
     user's decision of 2026-12-03), measures the candidates in memory against the labels
     and the base, and appends one row of the week's sums. Nothing is written for the
     candidates themselves.

v1's R6 files at 700 of v2-s2-m0 (r6_twotower.active, the reference V1_CHAIN) are measured
from the file. A job that is started again measures only what has no row yet, so the same
command runs after the combination and after part C.

This is the only module of hmrec.r6_search that reads label sets. Torch side; no lightgbm.
"""

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hmrec.config import load_catalog_config, load_queries_config
from hmrec.csv_records import append_row, read_rows
from hmrec.data.catalog import build_catalog
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.d_week_labels import load_d_week_answers
from hmrec.eval.label_access import R6_SEARCH_LABELS_PURPOSE
from hmrec.eval.slices import article_freshness_slices, user_history_slices
from hmrec.gpu_compute.scoring import candidates_from_vectors_torch
from hmrec.locks import ALL_CHANNELS, R6_CHANNEL
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.r6_search.context import SearchRun
from hmrec.r6_search.records import (
    LABEL_ACCESS_TABLE,
    MEASURE_COLUMNS,
    MEASURE_TABLE,
    SOURCE_BASE,
    SOURCE_REFERENCE,
    SOURCE_UPDATE,
    output_is_done,
    part_table_file,
    verified_folder,
)
from hmrec.r6_search.select import NO_EPOCH, sums_fields
from hmrec.r6_search.settings import V1_BASE, V1_CHAIN, update_options
from hmrec.r6_search.stages import all_trainings
from hmrec.recall.base import QUERY_ID
from hmrec.recall.build import twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall.twotower.infer import TWOTOWER_SPEC
from hmrec.recall_diagnosis.records import read_week_queries, verified_step_file
from hmrec.recall_search.measure import (
    FileMeasures,
    WeekLabels,
    add_file_chunk,
    chunk_keys,
    contained,
    week_labels,
)
from hmrec.recall_search.records import verified_output
from hmrec.recall_search.select import Sums, add_file_week, empty_sums
from hmrec.recall_search.settings import load_search_settings
from hmrec.vectors import load_vectors

LOGGER = get_logger("r6_search.measure")
V1_R6_FILE = "r6_twotower.active"  # v1's R6 at 700 on A(a), v2-s2-m0's kept state
# hmrec.eval.slices needs a recent-purchase window; "no_history" (no purchase before the
# anchor) does not depend on it (as in hmrec.recall_search.evaluate).
RECENT_PURCHASE_DAYS = 30
TWOTOWER_SOURCE = "twotower"


@dataclass(frozen=True)
class WeekBase:
    """What every measurement of one week shares.

    Attributes:
        fold: The D week.
        labels: Its answers as arrays.
        base_keys: Sorted int64 pair keys of the five v1 channels at the reference quotas.
        base_hit: bool [n_l]: the five channels hold the label.
        queries: One row per query (query_id, customer_idx), from the stage-2 state.
        active_pool: A(a) of the week (article_idx).
    """

    fold: str
    labels: WeekLabels
    base_keys: np.ndarray
    base_hit: np.ndarray
    queries: pl.DataFrame
    active_pool: pl.DataFrame


@dataclass(frozen=True)
class Target:
    """One thing to measure in the week.

    Attributes:
        source: base, update or reference.
        option: The training, the update option, V1_BASE or V1_CHAIN.
        epoch: The epoch (NO_EPOCH for an update chain or v1's file).
        path: The vectors folder, or the candidates file of v1's R6.
    """

    source: str
    option: str
    epoch: int
    path: Path

    @property
    def key(self) -> tuple[str, str, int]:
        """(source, option, epoch)."""
        return self.source, self.option, self.epoch


def week_answers(run: SearchRun, fold: str) -> WeekLabels:
    """The week's label sets (the read recorded first) and their slices, as arrays."""
    paths, preprocess = run.paths, run.preprocess
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    week = run.manifest.get(fold)
    answers = load_d_week_answers(
        transactions,
        catalog,
        week,
        run.manifest,
        preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
        part_table_file(paths, LABEL_ACCESS_TABLE, fold),
        {"run_id": run.run_id, "script": run.script, "git_commit": run.stamp.git_commit},
        purpose=R6_SEARCH_LABELS_PURPOSE,
    )
    new_days = load_search_settings(paths.recall_search_config_file).new_article_days
    articles = article_freshness_slices(
        answers.labels, transactions, week.anchor, preprocess.day_zero, new_days
    )
    users = user_history_slices(
        answers.queries, transactions, week.anchor, preprocess.day_zero, RECENT_PURCHASE_DAYS
    )
    return week_labels(answers.queries, answers.labels, articles, users)


def load_week_base(run: SearchRun, fold: str) -> WeekBase:
    """The week's labels, the five channels' union and the queries.

    Raises:
        ValueError: If the stage-2 query list is not the list of the labels' queries.
    """
    labels = week_answers(run, fold)
    queries = read_week_queries(run.stage2, fold)
    if not np.array_equal(np.sort(queries[QUERY_ID].to_numpy()), labels.query_ids):
        raise ValueError(f"{fold}: the stage-2 query list differs from the week's queries")
    quotas = load_search_settings(run.paths.recall_search_config_file).reference_quotas
    five = {
        channel: verified_step_file(run.stage2, fold, channel)
        for channel in ALL_CHANNELS
        if channel != R6_CHANNEL
    }
    low, high = int(labels.query_ids[0]), int(labels.query_ids[-1])
    base_keys = chunk_keys(five, quotas, low, high)
    inputs = build_recall_inputs(
        load_shared_tables(run.paths, run.preprocess),
        run.manifest.get(fold),
        run.preprocess,
        load_catalog_config(run.paths.catalog_config_file),
    )
    return WeekBase(
        fold,
        labels,
        base_keys,
        contained(base_keys, labels.label_keys),
        queries,
        inputs.active_pool,
    )


def file_measures(base: WeekBase, candidates: pl.DataFrame) -> FileMeasures:
    """The candidates' label ranks, rows per query and rows outside the base, for the week."""
    labels = base.labels
    n_q, n_l = len(labels.query_ids), len(labels.label_keys)
    measures = FileMeasures(
        np.zeros(n_l, dtype=np.int32), np.zeros(n_q, dtype=np.int32), np.zeros(n_q, dtype=np.int32)
    )
    rows = candidates.select("query_id", "article_idx", "rank")
    add_file_chunk(measures, rows, base.base_keys, labels, slice(0, n_l))
    return measures


def week_sums(base: WeekBase, measures: FileMeasures, ladder: tuple[int, ...]) -> Sums:
    """One week's sums of the statistic (hmrec.recall_search.select) against the five channels."""
    sums = empty_sums(len(ladder))
    add_file_week(sums, base.labels, measures, ladder, base.base_hit)
    return sums


def scored_candidates(run: SearchRun, base: WeekBase, target: Target) -> pl.DataFrame:
    """The target's top ladder_max of A(a) per query: scored from vectors, or read (v1's file)."""
    if target.option == V1_CHAIN:
        return pl.read_parquet(target.path, columns=["query_id", "article_idx", "rank"])
    vectors = load_vectors(verified_folder(target.path), TWOTOWER_SOURCE, base.fold)
    chunks = twotower_chunks(run.base)
    return candidates_from_vectors_torch(
        base.queries, vectors, base.active_pool, run.settings.ladder_max,
        chunks.score_queries, chunks.pairs, TWOTOWER_SPEC, torch.device("cpu"),
    )  # fmt: skip


def week_targets(run: SearchRun, fold: str, epochs: int) -> list[Target]:
    """Everything of the week that can be measured now (complete outputs only)."""
    paths, settings = run.paths, run.settings
    found: list[Target] = []
    folders: list[tuple[str, str, int, Path]] = [
        (SOURCE_BASE, option.name, epoch, paths.r6_vectors_dir(option.name, epoch, fold))
        for option in all_trainings(run)
        for epoch in range(1, epochs + 1)
    ]
    folders.append(
        (SOURCE_REFERENCE, V1_BASE, settings.reference_epoch,
         paths.r6_vectors_dir(V1_BASE, settings.reference_epoch, fold))
    )  # fmt: skip
    if fold in settings.update_folds:
        folders.extend(
            (SOURCE_UPDATE, option.name, NO_EPOCH, paths.r6_update_vectors_dir(option.name, fold))
            for option in update_options(settings)
        )
    for source, option, epoch, folder in folders:
        if output_is_done(folder):
            found.append(Target(source, option, epoch, folder))
    v1_file = verified_output(run.stage2, fold, V1_R6_FILE)
    found.append(Target(SOURCE_REFERENCE, V1_CHAIN, NO_EPOCH, v1_file))
    return found


def measured_keys(run: SearchRun, fold: str) -> set[tuple[str, str, int]]:
    """(source, option, epoch) of the rows the week's table holds already."""
    rows = read_rows(part_table_file(run.paths, MEASURE_TABLE, fold), MEASURE_COLUMNS)
    return {(row["source"], row["option"], int(row["epoch"])) for row in rows}


def measure_row(run: SearchRun, base: WeekBase, target: Target) -> dict[str, str]:
    """Score (or read), measure and sum one target; its row of r6_measures_{fold}.csv."""
    started = time.perf_counter()
    candidates = scored_candidates(run, base, target)
    score_seconds = time.perf_counter() - started
    started = time.perf_counter()
    sums = week_sums(base, file_measures(base, candidates), run.settings.ladder)
    measure_seconds = time.perf_counter() - started
    row = {
        "run_id": run.run_id,
        "fold": base.fold,
        "source": target.source,
        "option": target.option,
        "epoch": str(target.epoch),
        "labels": str(len(base.labels.label_keys)),
        **sums_fields(sums),
        "score_seconds": repr(score_seconds),
        "measure_seconds": repr(measure_seconds),
        "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
        **run.runtime.columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    # The columns in the table's order.
    return {column: row[column] for column in MEASURE_COLUMNS}


def run_week(run: SearchRun, fold: str, epochs: int) -> int:
    """Measure everything of the week that has no row yet; return how many rows were added.

    Raises:
        ValueError: If the week is not one of the search's weeks.
        RuntimeError: If the process's true peak passed the memory line (after the row).
    """
    if fold not in run.settings.folds:
        raise ValueError(f"{fold} is not a week of the search {run.settings.folds}")
    torch.set_num_threads(run.base.num_threads)
    done = measured_keys(run, fold)
    targets = [target for target in week_targets(run, fold, epochs) if target.key not in done]
    if not targets:
        LOGGER.info("%s: nothing new to measure", fold)
        return 0
    base = load_week_base(run, fold)
    table = part_table_file(run.paths, MEASURE_TABLE, fold)
    for target in targets:
        row = measure_row(run, base, target)
        append_row(table, MEASURE_COLUMNS, row)
        LOGGER.info(
            "%s %s %s@%d: statistic %s (score %.1f s, measure %.1f s)", fold, target.source,
            target.option, target.epoch, row["statistic"], float(row["score_seconds"]),
            float(row["measure_seconds"]),
        )  # fmt: skip
        if float(row["process_max_rss_gb"]) > run.runtime.memory_limit_gb:
            raise RuntimeError(
                f"{fold}: true peak {row['process_max_rss_gb']} GB is above the memory line "
                f"{run.runtime.memory_limit_gb} GB; the run stops for the user"
            )
    return len(targets)
