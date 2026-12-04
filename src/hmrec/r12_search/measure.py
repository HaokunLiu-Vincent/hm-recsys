"""One D week's measurements of the search of R12 (v2-s2-m2; docs/proposal.md §5.5).

A CPU job per D week (scripts/v2_r12_measure.py --folds Dk; up to three side by side, each
writing only r12_measures_{fold}.csv and label_access_{fold}.csv):

  1. reads the week's label sets through hmrec.eval.d_week_labels (D weeks only; the read
     is recorded FIRST in label_access_{fold}.csv), and their slices;
  2. builds the base of the user's decision 2 from the stage-2 state, every file checked
     by its sha256: the five v1 channels' frozen files at the reference quotas (R1 200,
     R2 and R3 whole, R4 300, R5 300) and v2's R6 file at 500; and each label's rank in
     v2's R6 file;
  3. for every model whose vectors of the week are complete and not yet measured: scores
     its top 400 of A(a) with the torch path on the CPU (hmrec.gpu_compute.scoring),
     measures the candidates in memory against the labels and the base, and appends one
     row of the week's sums. v2's R6 file is measured the same way (its first 400 rows),
     for R6 alone. Nothing is written for the candidates themselves.

The measuring is the search of R6's (hmrec.r6_search.measure: file_measures, week_sums,
Target, WeekBase), with another base and two more counts. A job that is started again
measures only what has no row yet, so the same command runs after part C.

This is the only module of hmrec.r12_search that reads label sets. Torch side.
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
from hmrec.eval.label_access import R12_SEARCH_LABELS_PURPOSE
from hmrec.eval.slices import article_freshness_slices, user_history_slices
from hmrec.gpu_compute.scoring import candidates_from_vectors_torch
from hmrec.locks import ALL_CHANNELS, R6_CHANNEL
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.r6_search.measure import Target, WeekBase, file_measures, week_sums
from hmrec.r6_search.records import (
    SOURCE_BASE,
    SOURCE_REFERENCE,
    SOURCE_UPDATE,
    output_is_done,
    part_table_file,
    verified_folder,
)
from hmrec.r6_search.select import NO_EPOCH, sums_fields
from hmrec.r12_search.context import R12Run
from hmrec.r12_search.records import LABEL_ACCESS_TABLE, MEASURE_COLUMNS, MEASURE_TABLE
from hmrec.r12_search.settings import R6_V2, base_trainings, update_options
from hmrec.recall.base import QUERY_ID
from hmrec.recall.build import twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall_diagnosis.records import read_week_queries, verified_step_file
from hmrec.recall_search.measure import (
    FileMeasures,
    WeekLabels,
    chunk_keys,
    contained,
    label_ranks,
    week_labels,
)
from hmrec.recall_search.measure import (
    read_rows as read_file_rows,
)
from hmrec.recall_search.records import verified_output
from hmrec.recall_search.settings import load_search_settings
from hmrec.recall_v2.sequential.infer import R12_SPEC, load_sequence_vectors

LOGGER = get_logger("r12_search.measure")
# hmrec.eval.slices needs a recent-purchase window; "no_history" (no purchase before the
# anchor) does not depend on it (as in hmrec.recall_search.evaluate).
RECENT_PURCHASE_DAYS = 30


@dataclass(frozen=True)
class R12WeekBase:
    """What every measurement of one week shares.

    Attributes:
        week: The labels, the base union and its hits, the queries and A(a).
        r6_rank: int32 [n_l]: each label's rank in v2's R6 file, 0 if not within r6_quota.
    """

    week: WeekBase
    r6_rank: np.ndarray


def week_answers(run: R12Run, fold: str) -> WeekLabels:
    """The week's label sets (the read recorded first) and their slices, as arrays."""
    paths, preprocess = run.paths, run.preprocess
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    week = run.manifest.get(fold)
    answers = load_d_week_answers(
        transactions, catalog, week, run.manifest, preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
        part_table_file(paths, LABEL_ACCESS_TABLE, fold),
        {"run_id": run.run_id, "script": run.script, "git_commit": run.stamp.git_commit},
        purpose=R12_SEARCH_LABELS_PURPOSE,
    )  # fmt: skip
    new_days = load_search_settings(paths.recall_search_config_file).new_article_days
    articles = article_freshness_slices(
        answers.labels, transactions, week.anchor, preprocess.day_zero, new_days
    )
    users = user_history_slices(
        answers.queries, transactions, week.anchor, preprocess.day_zero, RECENT_PURCHASE_DAYS
    )
    return week_labels(answers.queries, answers.labels, articles, users)


def base_files(run: R12Run, fold: str) -> tuple[dict[str, Path], dict[str, int]]:
    """The base's files (R1-R5's frozen files, v2's R6 file) and their quotas, all checked."""
    quotas = dict(load_search_settings(run.paths.recall_search_config_file).reference_quotas)
    files = {
        channel: verified_step_file(run.stage2, fold, channel)
        for channel in ALL_CHANNELS
        if channel != R6_CHANNEL
    }
    files[R6_CHANNEL] = verified_output(run.stage2, fold, run.settings.r6_file)
    quotas[R6_CHANNEL] = run.settings.r6_quota
    return files, quotas


def load_week_base(run: R12Run, fold: str) -> R12WeekBase:
    """The week's labels, the base union, v2's R6 ranks of the labels, the queries and A(a).

    Raises:
        ValueError: If the stage-2 query list is not the list of the labels' queries.
    """
    labels = week_answers(run, fold)
    queries = read_week_queries(run.stage2, fold)
    if not np.array_equal(np.sort(queries[QUERY_ID].to_numpy()), labels.query_ids):
        raise ValueError(f"{fold}: the stage-2 query list differs from the week's queries")
    files, quotas = base_files(run, fold)
    low, high = int(labels.query_ids[0]), int(labels.query_ids[-1])
    base_keys = chunk_keys(files, quotas, low, high)
    r6_rows = read_file_rows(files[R6_CHANNEL], low, high, run.settings.r6_quota)
    inputs = build_recall_inputs(
        load_shared_tables(run.paths, run.preprocess),
        run.manifest.get(fold),
        run.preprocess,
        load_catalog_config(run.paths.catalog_config_file),
    )
    week = WeekBase(
        fold,
        labels,
        base_keys,
        contained(base_keys, labels.label_keys),
        queries,
        inputs.active_pool,
    )
    return R12WeekBase(week, label_ranks(r6_rows, labels.label_keys))


def shared_hits(measures: FileMeasures, r6_rank: np.ndarray, ladder_max: int) -> tuple[int, int]:
    """(labels the file holds within ladder_max, those of them v2's R6 also holds)."""
    hit = (measures.label_rank > 0) & (measures.label_rank <= ladder_max)
    return int(np.count_nonzero(hit)), int(np.count_nonzero(hit & (r6_rank > 0)))


def scored_candidates(run: R12Run, base: R12WeekBase, target: Target) -> pl.DataFrame:
    """The target's top ladder_max of A(a) per query: scored from vectors, or read (R6's file)."""
    ladder_max = run.settings.ladder_max
    if target.option == R6_V2:
        rows = pl.read_parquet(target.path, columns=["query_id", "article_idx", "rank"])
        return rows.filter(pl.col("rank") <= ladder_max)
    vectors = load_sequence_vectors(verified_folder(target.path), base.week.fold)
    chunks = twotower_chunks(run.base)
    return candidates_from_vectors_torch(
        base.week.queries, vectors, base.week.active_pool, ladder_max,
        chunks.score_queries, chunks.pairs, R12_SPEC, torch.device("cpu"),
    )  # fmt: skip


def week_targets(run: R12Run, fold: str) -> list[Target]:
    """Everything of the week that can be measured now (complete outputs only)."""
    paths, settings = run.paths, run.settings
    folders: list[tuple[str, str, int, Path]] = [
        (SOURCE_BASE, training.name, epoch, paths.r12_vectors_dir(training.name, epoch, fold))
        for training in base_trainings(settings)
        for epoch in range(1, settings.epochs + 1)
    ]
    if fold in settings.update_folds:
        folders.extend(
            (SOURCE_UPDATE, option.name, NO_EPOCH, paths.r12_update_vectors_dir(option.name, fold))
            for option in update_options(settings)
        )
    found = [
        Target(source, option, epoch, folder)
        for source, option, epoch, folder in folders
        if output_is_done(folder)
    ]
    r6_file = verified_output(run.stage2, fold, settings.r6_file)
    found.append(Target(SOURCE_REFERENCE, R6_V2, NO_EPOCH, r6_file))
    return found


def measured_keys(run: R12Run, fold: str) -> set[tuple[str, str, int]]:
    """(source, option, epoch) of the rows the week's table holds already."""
    rows = read_rows(part_table_file(run.paths, MEASURE_TABLE, fold), MEASURE_COLUMNS)
    return {(row["source"], row["option"], int(row["epoch"])) for row in rows}


def measure_row(run: R12Run, base: R12WeekBase, target: Target) -> dict[str, str]:
    """Score (or read), measure and sum one target; its row of r12_measures_{fold}.csv."""
    started = time.perf_counter()
    candidates = scored_candidates(run, base, target)
    score_seconds = time.perf_counter() - started
    started = time.perf_counter()
    measures = file_measures(base.week, candidates)
    sums = week_sums(base.week, measures, run.settings.ladder)
    hits, in_r6 = shared_hits(measures, base.r6_rank, run.settings.ladder_max)
    row = {
        "run_id": run.run_id,
        "fold": base.week.fold,
        "source": target.source,
        "option": target.option,
        "epoch": str(target.epoch),
        "labels": str(len(base.week.labels.label_keys)),
        **sums_fields(sums),
        "hits_at_max": str(hits),
        "hits_at_max_in_r6": str(in_r6),
        "score_seconds": repr(score_seconds),
        "measure_seconds": repr(time.perf_counter() - started),
        "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
        **run.runtime.columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    return {column: row[column] for column in MEASURE_COLUMNS}


def run_week(run: R12Run, fold: str) -> int:
    """Measure everything of the week that has no row yet; return how many rows were added.

    Raises:
        ValueError: If the week is not one of the search's weeks.
        RuntimeError: If the process's true peak passed the memory line (after the row).
    """
    if fold not in run.settings.folds:
        raise ValueError(f"{fold} is not a week of the search {run.settings.folds}")
    torch.set_num_threads(run.base.num_threads)
    done = measured_keys(run, fold)
    targets = [target for target in week_targets(run, fold) if target.key not in done]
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
