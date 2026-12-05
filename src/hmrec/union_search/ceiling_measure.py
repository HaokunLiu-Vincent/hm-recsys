"""What a D week gives at the ceiling: each channel alone, and the union's material (v2-s2-m3).

docs/proposal.md §5.6, the second run of part A. The last step of a week job
(scripts/v2_ceiling_week.py), after the twelve channels are committed: the week's label sets
through hmrec.eval.d_week_labels (the read recorded FIRST in label_access_{fold}.csv), then ONE
pass over the week's chunks of queries. Each chunk reads one part of every channel and gives:

    each channel alone   per query its rows, per label its rank in the channel (0 if absent);
                         from these, per K of the grid, the sums of Table 1
                         (ceiling_channel_sums_{fold}.csv) and once per channel its coverage
                         and the sum of AP@12 of its own order (ceiling_channel_once_{fold}.csv)
    the union            the chunk's pairs at each channel's depth (R2 and R3 at their cap of
                         100, the others at the ceiling), counted by their band signature
                         (hmrec.union_search.allocate), and the bands of every label

The refitted channel (R5) is also measured from its old file (the stage-2 state's frozen file)
at the depths of configs/v2/union_ceiling.yaml: ceiling_refit_{fold}.csv.

The union's material is written once into {state}/ceiling/{fold}/material/ (its record last):
the week's distinct signature keys and their counts, and its labels' bands, weights, slices and
queries. The tables job merges the four weeks (hmrec.union_search.material).

Definitions (pooled by query, as the first run):
    recall@K        mean over queries of (labels at rank <= K) / |L(q)| (top min(K, rows))
    rows@K          mean over queries of min(K, rows of the query)
    fill rate@K     share of queries with at least K rows
    new-article     labels of new articles at rank <= K / all labels of new articles
    no-history      recall@K over the queries of customers without history
    hit share@K     share of queries with at least one label at rank <= K
    coverage        share of queries with at least one row
    AP@12           sum over the hits at rank r_i <= 12 of i / r_i, over min(12, |L(q)|)
                    (hmrec.eval.metrics.average_precision_at_k)

This module reads label sets; it imports neither torch nor lightgbm.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.config import load_queries_config
from hmrec.data.catalog import build_catalog
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.d_week_labels import load_d_week_answers
from hmrec.eval.label_access import CEILING_LABELS_PURPOSE
from hmrec.eval.slices import article_freshness_slices, user_history_slices
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.r6_search.records import commit_folder, output_is_done, part_table_file
from hmrec.recall.base import ARTICLE_IDX, QUERY_ID, RANK
from hmrec.recall_diagnosis.records import read_week_queries, verified_step_file, write_new_table
from hmrec.recall_search.measure import WeekLabels, week_labels
from hmrec.recall_search.records import verified_output
from hmrec.union_search.allocate import (
    WeekMaterial,
    channel_bands,
    week_labels_part,
    week_signatures,
)
from hmrec.union_search.ceiling_context import CeilingRun, require_ceiling_week
from hmrec.union_search.material import SignatureCounter, save_material
from hmrec.union_search.pairs import (
    LABEL_KEY_BITS,
    ChannelRows,
    chunk_labels,
    pairs_from_rows,
)
from hmrec.union_search.parts import chunk_count, chunk_rows, read_part_rows
from hmrec.union_search.settings import STEP_SOURCE

LOGGER = get_logger("union_search.ceiling_measure")

LABEL_ACCESS = "label_access"  # label_access_{fold}.csv, label_access_tables.csv
SUMS_TABLE = "ceiling_channel_sums"  # ceiling_channel_sums_{fold}.csv
ONCE_TABLE = "ceiling_channel_once"  # ceiling_channel_once_{fold}.csv
REFIT_TABLE = "ceiling_refit"  # ceiling_refit_{fold}.csv
REFIT_COLUMNS = ("fold", "channel", "depth", "queries", "old_recall_sum", "new_recall_sum")
SUMS_COLUMNS = (
    "fold", "channel", "k", "queries", "recall_sum", "rows_sum", "filled", "hit_queries",
    "new_hits", "new_labels", "no_history_recall_sum", "no_history_queries", "max_rows",
)  # fmt: skip
ONCE_COLUMNS = (
    "fold", "channel", "queries", "covered", "ap_sum", "map_k", "max_rows", "rows",
)  # fmt: skip


def ceiling_answers(
    run: CeilingRun, fold: str, part: str, purpose: str = CEILING_LABELS_PURPOSE
) -> WeekLabels:
    """The week's label sets (the read recorded first) and their slices, as arrays.

    Args:
        run: The run.
        fold: The D week.
        part: The label access table's part: the week (week jobs), "tables" or "lock_check".
        purpose: The purpose recorded with the read (part B's check names its own).

    Raises:
        ValueError: If the stage-2 query list is not the week's queries.
    """
    paths, preprocess = run.paths, run.preprocess
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    week = run.manifest.get(fold)
    answers = load_d_week_answers(
        transactions, catalog, week, run.manifest, preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
        part_table_file(paths, LABEL_ACCESS, part),
        {"run_id": run.run_id, "script": run.script, "git_commit": run.stamp.git_commit},
        purpose=purpose,
    )  # fmt: skip
    articles = article_freshness_slices(
        answers.labels, transactions, week.anchor, preprocess.day_zero,
        run.union.new_article_days,
    )  # fmt: skip
    users = user_history_slices(
        answers.queries, transactions, week.anchor, preprocess.day_zero,
        run.union.recent_purchase_days,
    )  # fmt: skip
    labels = week_labels(answers.queries, answers.labels, articles, users)
    queries = read_week_queries(run.stage2, fold)
    if not np.array_equal(np.sort(queries[QUERY_ID].to_numpy()), labels.query_ids):
        raise ValueError(f"{fold}: the stage-2 query list differs from the week's queries")
    return labels


# ---------------------------------------------------------------- each channel alone


@dataclass
class ChannelWeek:
    """One channel over one week: rows per query and each label's rank (0 if absent)."""

    n_rows: np.ndarray
    label_rank: np.ndarray


def new_channel_week(labels: WeekLabels) -> ChannelWeek:
    """Empty arrays for a week: int32 [Q] and int32 [L]."""
    return ChannelWeek(
        np.zeros(labels.query_ids.size, dtype=np.int32),
        np.zeros(labels.label_keys.size, dtype=np.int32),
    )


def add_chunk(
    week: ChannelWeek, rows: ChannelRows, labels: WeekLabels, bounds: tuple[int, int]
) -> None:
    """Add one chunk's rows of a channel (bounds: the chunk's first and last query rows).

    Args:
        week: The channel's arrays for the whole week.
        rows: The channel's rows of the chunk (every rank).
        labels: The WHOLE week's labels.
        bounds: The chunk's query rows, first..last-1.
    """
    first, last = bounds
    query_rows = np.searchsorted(labels.query_ids, rows.query_ids)
    week.n_rows[first:last] += np.bincount(query_rows - first, minlength=last - first).astype(
        np.int32
    )
    keys = (rows.query_ids.astype(np.int64) << LABEL_KEY_BITS) | rows.articles.astype(np.int64)
    position = np.searchsorted(labels.label_keys, keys)
    inside = position < labels.label_keys.size
    found = inside & (labels.label_keys[np.where(inside, position, 0)] == keys)
    week.label_rank[position[found]] = rows.ranks[found].astype(np.int32)


def label_weights(labels: WeekLabels) -> np.ndarray:
    """float64 [L]: 1 / |L(q)| of each label's query."""
    return 1.0 / labels.labels_per_query.astype(np.float64)[labels.label_rows]


def ap_sum(week: ChannelWeek, labels: WeekLabels, k: int) -> float:
    """Sum over the week's queries of AP@k of the channel's own order.

    For the i-th hit of a query at rank r_i <= k, the precision is i / r_i; AP@k is their sum
    over min(k, |L(q)|) (hmrec.eval.metrics.average_precision_at_k).
    """
    hit = (week.label_rank > 0) & (week.label_rank <= k)
    query_rows = labels.label_rows[hit]
    ranks = week.label_rank[hit].astype(np.float64)
    order = np.lexsort((ranks, query_rows))
    query_rows, ranks = query_rows[order], ranks[order]
    first = np.searchsorted(query_rows, query_rows, side="left")
    hit_number = np.arange(query_rows.size) - first + 1
    precision = np.bincount(query_rows, weights=hit_number / ranks, minlength=labels.query_ids.size)
    denominator = np.minimum(labels.labels_per_query, k).astype(np.float64)
    return float(np.sum(precision / denominator))


def sums_rows(
    fold: str, channel: str, week: ChannelWeek, labels: WeekLabels, k_grid: Sequence[int]
) -> list[dict[str, str]]:
    """ceiling_channel_sums_{fold}.csv rows of one channel: one per K."""
    weights = label_weights(labels)
    no_history = labels.no_history[labels.label_rows]
    rows = []
    for k in k_grid:
        hit = (week.label_rank > 0) & (week.label_rank <= k)
        rows.append({
            "fold": fold, "channel": channel, "k": str(k),
            "queries": str(labels.query_ids.size),
            "recall_sum": repr(float(np.sum(weights[hit]))),
            "rows_sum": str(int(np.minimum(week.n_rows, k).sum())),
            "filled": str(int(np.count_nonzero(week.n_rows >= k))),
            "hit_queries": str(int(np.unique(labels.label_rows[hit]).size)),
            "new_hits": str(int(np.count_nonzero(hit & labels.new_article))),
            "new_labels": str(int(np.count_nonzero(labels.new_article))),
            "no_history_recall_sum": repr(float(np.sum(weights[hit & no_history]))),
            "no_history_queries": str(int(np.count_nonzero(labels.no_history))),
            "max_rows": str(int(week.n_rows.max(initial=0))),
        })  # fmt: skip
    return rows


def once_row(
    fold: str, channel: str, week: ChannelWeek, labels: WeekLabels, map_k: int
) -> dict[str, str]:
    """ceiling_channel_once_{fold}.csv row of one channel."""
    return {
        "fold": fold, "channel": channel, "queries": str(labels.query_ids.size),
        "covered": str(int(np.count_nonzero(week.n_rows > 0))),
        "ap_sum": repr(ap_sum(week, labels, map_k)), "map_k": str(map_k),
        "max_rows": str(int(week.n_rows.max(initial=0))), "rows": str(int(week.n_rows.sum())),
    }  # fmt: skip


# ---------------------------------------------------------------- the pass


def depth_rows(rows: ChannelRows, depth: int) -> ChannelRows:
    """The rows with rank <= depth (the union reads R2 and R3 to their cap only)."""
    keep = rows.ranks <= depth
    return ChannelRows(rows.query_ids[keep], rows.articles[keep], rows.ranks[keep])


def old_file(run: CeilingRun, fold: str, channel: str) -> Path:
    """A channel's old file of the stage-2 state, after its sha256 was checked."""
    item = run.ceiling.channel(channel)
    if item.compare.source == STEP_SOURCE:
        return verified_step_file(run.stage2, fold, item.compare.name)
    return verified_output(run.stage2, fold, item.compare.name)


def old_rows(old: Path, depth: int, chunk_ids: np.ndarray) -> ChannelRows:
    """The old file's rows of one chunk's queries with rank <= depth."""
    low, high = int(chunk_ids[0]), int(chunk_ids[-1])
    table = (
        pl.scan_parquet(old)
        .select(QUERY_ID, ARTICLE_IDX, RANK)
        .filter(pl.col(QUERY_ID).is_between(low, high) & (pl.col(RANK) <= depth))
        .sort(QUERY_ID, RANK)
        .collect()
    )
    return ChannelRows(
        table[QUERY_ID].to_numpy().astype(np.int32),
        table[ARTICLE_IDX].to_numpy().astype(np.int32),
        table[RANK].to_numpy().astype(np.int16),
    )


def refit_rows(
    fold: str, channel: str, weeks: tuple[ChannelWeek, ChannelWeek], labels: WeekLabels,
    depths: Sequence[int],
) -> list[dict[str, str]]:  # fmt: skip
    """ceiling_refit_{fold}.csv: the refitted channel's recall sums, old file against new."""
    old, new = weeks
    weights = label_weights(labels)
    rows = []
    for depth in depths:
        sums = [
            float(np.sum(weights[(week.label_rank > 0) & (week.label_rank <= depth)]))
            for week in (old, new)
        ]
        rows.append({
            "fold": fold, "channel": channel, "depth": str(depth),
            "queries": str(labels.query_ids.size), "old_recall_sum": repr(sums[0]),
            "new_recall_sum": repr(sums[1]),
        })  # fmt: skip
    return rows


def week_pass(
    run: CeilingRun, fold: str, labels: WeekLabels
) -> tuple[dict[str, ChannelWeek], WeekMaterial, ChannelWeek]:
    """One pass over the week's chunks.

    It gives every channel alone, the union's material, and the refitted channel's old file
    alone (R5: the frozen file the new fit is compared with).
    """
    channels = run.ceiling.channel_names
    bands = channel_bands(run.allocation)
    size = run.ceiling.query_chunk_size
    weeks = {channel: new_channel_week(labels) for channel in channels}
    refit_old = new_channel_week(labels)
    old = old_file(run, fold, run.ceiling.refit_channel)
    depth = max(run.ceiling.refit_depths)
    counter = SignatureCounter()
    label_parts = []
    for chunk in range(chunk_count(labels.query_ids.size, size)):
        first, last = chunk_rows(labels.query_ids.size, size, chunk)
        chunk_ids = labels.query_ids[first:last]
        add_chunk(refit_old, old_rows(old, depth, chunk_ids), labels, (first, last))
        union_rows = {}
        for channel in channels:
            folder = run.paths.ceiling_channel_dir(fold, channel)
            rows = read_part_rows(folder, chunk, run.ceiling.ceiling, chunk_ids)
            add_chunk(weeks[channel], rows, labels, (first, last))
            union_rows[channel] = depth_rows(rows, run.ceiling.depth(channel))
        sub_labels = chunk_labels(labels, first, last)
        pairs = pairs_from_rows(fold, union_rows, sub_labels, max(last - first, 1))
        counter.add(*week_signatures(pairs, bands))
        part = week_labels_part(pairs, bands)
        part["query"] = part["query"] + first
        label_parts.append(part)
        LOGGER.info("%s chunk %d: %d pairs", fold, chunk, pairs.n_pairs)
    material = WeekMaterial.from_parts(fold, counter.result(), label_parts, labels.no_history)
    return weeks, material, refit_old


def measure_week(run: CeilingRun, fold_name: str) -> bool:
    """Table 1's sums and the union's material of one D week; False if done by an earlier run.

    Raises:
        FileNotFoundError: If a channel's folder of the week is not committed.
        RuntimeError: If the true peak passed the memory line (after the outputs).
    """
    fold = require_ceiling_week(run, fold_name).name
    target = run.paths.ceiling_material_dir(fold)
    if output_is_done(target):
        LOGGER.info("%s: measured by an earlier run; skipped", fold)
        return False
    for channel in run.ceiling.channel_names:
        if not output_is_done(run.paths.ceiling_channel_dir(fold, channel)):
            raise FileNotFoundError(f"{fold} {channel}: the channel is not committed")
    started = time.perf_counter()
    labels = ceiling_answers(run, fold, fold)
    weeks, material, refit_old = week_pass(run, fold, labels)
    sums, once = [], []
    for channel, week in weeks.items():
        sums.extend(sums_rows(fold, channel, week, labels, run.ceiling.k_grid))
        once.append(once_row(fold, channel, week, labels, run.ceiling.map_k))
    write_new_table(part_table_file(run.paths, SUMS_TABLE, fold), SUMS_COLUMNS, sums)
    write_new_table(part_table_file(run.paths, ONCE_TABLE, fold), ONCE_COLUMNS, once)
    refit = run.ceiling.refit_channel
    refits = refit_rows(fold, refit, (refit_old, weeks[refit]), labels, run.ceiling.refit_depths)
    write_new_table(part_table_file(run.paths, REFIT_TABLE, fold), REFIT_COLUMNS, refits)
    staged = run.paths.ceiling_staging_dir(run.run_id) / fold / "material"
    save_material(material, staged, channel_bands(run.allocation))
    peak = read_process_peak_memory().process_max_rss_gb
    fields = {
        "fold": fold, "signatures": material.sig_keys.size, "labels": material.label_query.size,
        "seconds": time.perf_counter() - started, "process_max_rss_gb": peak,
        "run_id": run.run_id, "git_commit": run.stamp.git_commit,
    }  # fmt: skip
    commit_folder(staged, target, fields)
    LOGGER.info("%s: %d signatures, peak %.2f GB", fold, material.sig_keys.size, peak)
    if peak > run.runtime.memory_limit_gb:
        raise RuntimeError(
            f"{fold} measure: true peak {peak:.2f} GB is above the memory line "
            f"{run.runtime.memory_limit_gb} GB of the runtime; the run stops for the user"
        )
    return True
