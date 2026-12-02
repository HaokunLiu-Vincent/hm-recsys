"""Chunked recall measurements of one D week from its frozen candidate files (v2-s1-m1).

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/eval/phase1.py: Scenario, _read_chunk, _measure, measure_fold): every channel
file is read once per chunk of whole queries, the chunk's pairs are deduplicated with
one rank column per channel (0 = not returned), and every scenario (a quota per
channel) is applied to those ranks without generating anything again. Changes:

  - The reference added up per-chunk sums. Here the per-query hit and candidate counts
    of every scenario are KEPT, so a value over several weeks is computed from the
    per-query values themselves, as hmrec.eval.metrics does it: the query-weighted
    pooled mean of configs/selection_rule.yaml, summed with math.fsum (in
    hmrec.recall_diagnosis.tables).
  - The per-label hit flags are kept for the article slices and the misses.
  - New: the RRF order of a union (rrf = sum over channels of 1 / (k + rank), per query
    rrf DESC, best rank ASC, article_idx ASC, as hmrec.fusion.rrf) and its Recall@top.
  - New: the overlap counts at the maximum cutoffs.

Shapes: n_q queries of the week (sorted by query_id), n_l labels (sorted by
(query_id, article_idx)); per scenario int32 [n_q] counts and bool [n_l] flags.
Recall of a query = hits / labels of the query (docs/v1/proposal.md §2.5).

This module reads no label itself: the label pairs are passed in.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.locks import ALL_CHANNELS

QUERY_ID = "query_id"
ARTICLE_IDX = "article_idx"
RANK = "rank"
PAIR = [QUERY_ID, ARTICLE_IDX]
# A pair key packs (row of the query in the chunk, article_idx) into one int64.
ARTICLE_BITS = 32
NO_RANK = np.iinfo(np.int64).max

type Quotas = dict[str, int]


@dataclass(frozen=True)
class Scenario:
    """Channel cutoffs applied to the frozen files.

    Attributes:
        name: Unique name, e.g. "depth/r4_itemcf/200" or "profile/v1_quotas".
        quotas: Channel -> cutoff, for the channels of the scenario only.
        rrf: True for a union whose RRF Recall@top is measured too.
    """

    name: str
    quotas: Quotas
    rrf: bool = False


@dataclass(frozen=True)
class WeekInputs:
    """One D week: its queries, its label pairs and its candidate files.

    Attributes:
        fold: The week, e.g. "D1".
        query_ids: int32 [n_q], sorted and unique; every query has a label.
        label_query_ids: int32 [n_l]; with label_articles, sorted by (query, article).
        label_articles: int32 [n_l].
        candidate_files: Channel -> its file at the maximum cutoff.
        max_cutoffs: Channel -> the cutoff its file was written with.
    """

    fold: str
    query_ids: np.ndarray
    label_query_ids: np.ndarray
    label_articles: np.ndarray
    candidate_files: Mapping[str, Path]
    max_cutoffs: Quotas


@dataclass
class OverlapCounts:
    """The overlap of the channels at their maximum cutoffs (table 3).

    Attributes:
        unique_candidates: Channel -> int32 [n_q]: pairs only this channel returns.
        unique_hits: Channel -> int32 [n_q]: labels only this channel returns.
        channel_pairs: Channel -> its pairs (all queries).
        channel_pair_channels: Channel -> sum over its pairs of the number of
            channels that return the pair.
        union_pairs: Distinct pairs of the union.
        union_pair_channels: Sum over the union's pairs of their number of channels.
    """

    unique_candidates: dict[str, np.ndarray]
    unique_hits: dict[str, np.ndarray]
    channel_pairs: dict[str, int] = field(default_factory=dict)
    channel_pair_channels: dict[str, int] = field(default_factory=dict)
    union_pairs: int = 0
    union_pair_channels: int = 0


@dataclass
class WeekMeasures:
    """Everything measured on one D week.

    Attributes:
        fold: The week.
        query_ids: int32 [n_q], sorted.
        n_labels: int64 [n_q]: labels of each query.
        query_hits: Scenario -> int32 [n_q]: labels returned.
        query_candidates: Scenario -> int32 [n_q]: distinct pairs kept.
        label_hit: Scenario -> bool [n_l]: was the label returned.
        rrf_hits: RRF scenario -> int32 [n_q]: labels in the RRF top.
        overlap: The overlap at the maximum cutoffs.
    """

    fold: str
    query_ids: np.ndarray
    n_labels: np.ndarray
    query_hits: dict[str, np.ndarray]
    query_candidates: dict[str, np.ndarray]
    label_hit: dict[str, np.ndarray]
    rrf_hits: dict[str, np.ndarray]
    overlap: OverlapCounts


@dataclass(frozen=True)
class Chunk:
    """The deduplicated pairs of a chunk of whole queries and where its labels are.

    Attributes:
        n_queries: Queries in the chunk.
        query_rows: int64 [n_pairs]: the row of each pair's query in the chunk.
        articles: int32 [n_pairs].
        ranks: Channel -> int32 [n_pairs]: its rank, 0 if it did not return the pair.
        label_rows: int64 [n_labels_chunk]: the pair of each label, n_pairs if none.
        label_query_rows: int64 [n_labels_chunk]: the row of each label's query.
    """

    n_queries: int
    query_rows: np.ndarray
    articles: np.ndarray
    ranks: dict[str, np.ndarray]
    label_rows: np.ndarray
    label_query_rows: np.ndarray


# ---------------------------------------------------------------- reading


def check_file_queries(files: Mapping[str, Path], query_ids: np.ndarray) -> None:
    """Fail if a candidate file holds a query that is not a query of the week.

    Raises:
        ValueError: Naming the channel (a file of another week, or a bug).
    """
    for channel, path in files.items():
        found = pl.scan_parquet(path).select(pl.col(QUERY_ID).unique()).collect()
        unknown = ~np.isin(found[QUERY_ID].to_numpy(), query_ids)
        if unknown.any():
            raise ValueError(f"{channel}: {path} holds queries that are not queries of the week")


def read_chunk_pairs(
    files: Mapping[str, Path], first_query: int, last_query: int, cutoffs: Quotas
) -> pl.DataFrame:
    """The distinct pairs of the queries first_query..last_query, one rank column per channel.

    Returns:
        One row per (query_id, article_idx), sorted; one int32 column per channel
        with its rank, 0 where the channel did not return the pair.
    """
    in_chunk = pl.col(QUERY_ID).is_between(first_query, last_query)
    tables = [
        pl.scan_parquet(path)
        .filter(in_chunk & (pl.col(RANK) <= cutoffs[channel]))
        .select(QUERY_ID, ARTICLE_IDX, pl.col(RANK).alias(channel))
        for channel, path in files.items()
    ]
    # A channel has at most one row per pair, so max() is its rank (null if absent).
    union = (
        pl.concat(tables, how="diagonal")
        .group_by(PAIR)
        .agg(pl.col(channel).max() for channel in files)
        .collect()
    )
    filled = union.with_columns(pl.col(channel).fill_null(0).cast(pl.Int32) for channel in files)
    return filled.sort(PAIR)


def pair_keys(query_rows: np.ndarray, articles: np.ndarray) -> np.ndarray:
    """int64 keys (query row << 32) | article_idx; sorted pairs give sorted keys."""
    return (query_rows.astype(np.int64) << ARTICLE_BITS) | articles.astype(np.int64)


def build_chunk(
    pairs: pl.DataFrame,
    chunk_query_ids: np.ndarray,
    label_query_ids: np.ndarray,
    label_articles: np.ndarray,
) -> Chunk:
    """Positions of the chunk's pairs and labels (see Chunk).

    Raises:
        ValueError: If a pair's query is not a query of the chunk.
    """
    pair_queries = pairs[QUERY_ID].to_numpy()
    query_rows = np.searchsorted(chunk_query_ids, pair_queries)
    # `or` stops before the indexing when a row is past the end of the chunk.
    if (query_rows >= chunk_query_ids.size).any() or not np.array_equal(
        chunk_query_ids[query_rows], pair_queries
    ):
        raise ValueError("a candidate pair belongs to a query outside the chunk")
    articles = pairs[ARTICLE_IDX].to_numpy()
    keys = pair_keys(query_rows, articles)
    label_query_rows = np.searchsorted(chunk_query_ids, label_query_ids)
    label_keys = pair_keys(label_query_rows, label_articles)
    positions = np.searchsorted(keys, label_keys)
    found = positions < keys.size
    found[found] = keys[positions[found]] == label_keys[found]
    label_rows = np.where(found, positions, keys.size)
    ranks = {name: pairs[name].to_numpy() for name in pairs.columns if name in ALL_CHANNELS}
    return Chunk(
        n_queries=chunk_query_ids.size,
        query_rows=query_rows.astype(np.int64),
        articles=articles,
        ranks=ranks,
        label_rows=label_rows.astype(np.int64),
        label_query_rows=label_query_rows.astype(np.int64),
    )


# ---------------------------------------------------------------- one scenario on one chunk


def kept_pairs(chunk: Chunk, quotas: Quotas) -> np.ndarray:
    """Mark the pairs some channel returns within its quota: bool [n_pairs + 1].

    The last entry is a sentinel that is always False: label_rows points at it
    for a label no channel returned.
    """
    kept = np.zeros(chunk.query_rows.size + 1, dtype=bool)
    for channel, cutoff in quotas.items():
        rank = chunk.ranks[channel]
        kept[:-1] |= (rank > 0) & (rank <= cutoff)
    return kept


def count_per_query(rows: np.ndarray, n_queries: int) -> np.ndarray:
    """int32 [n_queries]: how often each query row occurs in `rows`."""
    return np.bincount(rows, minlength=n_queries).astype(np.int32)


def rrf_top_pairs(chunk: Chunk, quotas: Quotas, kept: np.ndarray, k: int, top: int) -> np.ndarray:
    """Mark the first `top` kept pairs of each query in the RRF order: bool [n_pairs + 1].

    rrf = sum over the scenario's channels, in the order R1 ... R6 (the summation
    order of hmrec.fusion.rrf.rrf_score_expr), of 1 / (k + rank), in float64 and
    stored as float32; order per query: rrf DESC, best rank ASC, article_idx ASC.
    """
    n_pairs = chunk.query_rows.size
    scores = np.zeros(n_pairs, dtype=np.float64)
    best = np.full(n_pairs, NO_RANK, dtype=np.int64)
    for channel in ALL_CHANNELS:
        if channel not in quotas:
            continue
        rank = chunk.ranks[channel]
        inside = (rank > 0) & (rank <= quotas[channel])
        scores[inside] += 1.0 / (k + rank[inside].astype(np.float64))
        best[inside] = np.minimum(best[inside], rank[inside])
    stored = scores.astype(np.float32)
    rows = np.flatnonzero(kept[:-1])
    # np.lexsort sorts by the LAST key first: query, then -rrf, then best rank, then article.
    order = np.lexsort((chunk.articles[rows], best[rows], -stored[rows], chunk.query_rows[rows]))
    ordered = rows[order]
    query_of = chunk.query_rows[ordered]
    first_of_query = np.searchsorted(query_of, query_of, side="left")
    position = np.arange(ordered.size) - first_of_query
    in_top = np.zeros(n_pairs + 1, dtype=bool)
    in_top[ordered[position < top]] = True
    return in_top


def add_overlap(overlap: OverlapCounts, chunk: Chunk, cutoffs: Quotas, rows: slice) -> None:
    """Add one chunk's overlap counts at the maximum cutoffs (rows: the chunk's query rows)."""
    masks = {
        channel: (chunk.ranks[channel] > 0) & (chunk.ranks[channel] <= cutoffs[channel])
        for channel in ALL_CHANNELS
    }
    n_channels = np.zeros(chunk.query_rows.size, dtype=np.int64)
    for mask in masks.values():
        n_channels += mask
    for channel, mask in masks.items():
        unique = np.append(mask & (n_channels == 1), False)
        overlap.unique_candidates[channel][rows] = count_per_query(
            chunk.query_rows[unique[:-1]], chunk.n_queries
        )
        overlap.unique_hits[channel][rows] = count_per_query(
            chunk.label_query_rows[unique[chunk.label_rows]], chunk.n_queries
        )
        overlap.channel_pairs[channel] = overlap.channel_pairs.get(channel, 0) + int(mask.sum())
        channels_of_pairs = int(n_channels[mask].sum())
        overlap.channel_pair_channels[channel] = (
            overlap.channel_pair_channels.get(channel, 0) + channels_of_pairs
        )
    overlap.union_pairs += int((n_channels > 0).sum())
    overlap.union_pair_channels += int(n_channels.sum())


# ---------------------------------------------------------------- one week


def check_week_inputs(inputs: WeekInputs) -> None:
    """Fail unless the queries are sorted and unique and the labels fit them.

    Raises:
        ValueError: With what is wrong.
    """
    ids = inputs.query_ids
    if ids.size == 0 or not np.all(ids[1:] > ids[:-1]):
        raise ValueError(f"{inputs.fold}: query ids must be non-empty, sorted and unique")
    keys = pair_keys(np.searchsorted(ids, inputs.label_query_ids), inputs.label_articles)
    if not np.all(keys[1:] > keys[:-1]):
        raise ValueError(f"{inputs.fold}: labels must be distinct pairs sorted by query, article")
    if not np.array_equal(np.unique(inputs.label_query_ids), ids):
        raise ValueError(f"{inputs.fold}: every query needs a label and every label a query")
    if set(inputs.candidate_files) != set(ALL_CHANNELS):
        raise ValueError(f"{inputs.fold}: expected a candidate file of each of {ALL_CHANNELS}")


def empty_measures(inputs: WeekInputs, scenarios: Sequence[Scenario]) -> WeekMeasures:
    """Zeroed arrays of the right shapes for one week."""
    n_q, n_l = inputs.query_ids.size, inputs.label_query_ids.size
    label_rows = np.searchsorted(inputs.query_ids, inputs.label_query_ids)
    return WeekMeasures(
        fold=inputs.fold,
        query_ids=inputs.query_ids,
        n_labels=np.bincount(label_rows, minlength=n_q).astype(np.int64),
        query_hits={s.name: np.zeros(n_q, dtype=np.int32) for s in scenarios},
        query_candidates={s.name: np.zeros(n_q, dtype=np.int32) for s in scenarios},
        label_hit={s.name: np.zeros(n_l, dtype=bool) for s in scenarios},
        rrf_hits={s.name: np.zeros(n_q, dtype=np.int32) for s in scenarios if s.rrf},
        overlap=OverlapCounts(
            unique_candidates={c: np.zeros(n_q, dtype=np.int32) for c in ALL_CHANNELS},
            unique_hits={c: np.zeros(n_q, dtype=np.int32) for c in ALL_CHANNELS},
        ),
    )


def measure_chunk(
    measures: WeekMeasures,
    chunk: Chunk,
    scenarios: Sequence[Scenario],
    query_rows: slice,
    label_rows: slice,
    rrf: tuple[int, int],
) -> None:
    """Apply every scenario to one chunk and store its counts (rrf: (k, top))."""
    for scenario in scenarios:
        kept = kept_pairs(chunk, scenario.quotas)
        hit = kept[chunk.label_rows]
        measures.query_hits[scenario.name][query_rows] = count_per_query(
            chunk.label_query_rows[hit], chunk.n_queries
        )
        measures.query_candidates[scenario.name][query_rows] = count_per_query(
            chunk.query_rows[kept[:-1]], chunk.n_queries
        )
        measures.label_hit[scenario.name][label_rows] = hit
        if scenario.rrf:
            in_top = rrf_top_pairs(chunk, scenario.quotas, kept, rrf[0], rrf[1])
            measures.rrf_hits[scenario.name][query_rows] = count_per_query(
                chunk.label_query_rows[in_top[chunk.label_rows]], chunk.n_queries
            )


def measure_week(
    inputs: WeekInputs,
    scenarios: Sequence[Scenario],
    rrf: tuple[int, int],
    chunk_size: int,
) -> WeekMeasures:
    """Measure every scenario on one D week, reading the files chunk by chunk.

    Args:
        inputs: The week's queries, labels and candidate files.
        scenarios: The cutoffs to apply; names must be unique.
        rrf: (k, top) of the RRF order.
        chunk_size: Queries per chunk (memory only; a query is never split).

    Returns:
        The per-query and per-label counts of every scenario, and the overlap.
    """
    check_week_inputs(inputs)
    if chunk_size <= 0 or len({s.name for s in scenarios}) != len(scenarios):
        raise ValueError("expected a positive chunk size and unique scenario names")
    check_file_queries(inputs.candidate_files, inputs.query_ids)
    measures = empty_measures(inputs, scenarios)
    ids = inputs.query_ids
    for start in range(0, ids.size, chunk_size):
        chunk_ids = ids[start : start + chunk_size]
        low = int(np.searchsorted(inputs.label_query_ids, chunk_ids[0], side="left"))
        high = int(np.searchsorted(inputs.label_query_ids, chunk_ids[-1], side="right"))
        pairs = read_chunk_pairs(
            inputs.candidate_files, int(chunk_ids[0]), int(chunk_ids[-1]), inputs.max_cutoffs
        )
        chunk = build_chunk(
            pairs, chunk_ids, inputs.label_query_ids[low:high], inputs.label_articles[low:high]
        )
        query_rows = slice(start, start + chunk_ids.size)
        measure_chunk(measures, chunk, scenarios, query_rows, slice(low, high), rrf)
        add_overlap(measures.overlap, chunk, inputs.max_cutoffs, query_rows)
    return measures
