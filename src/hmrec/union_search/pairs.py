"""The deduplicated pairs of one D week with one rank column per channel (v2-s2-m3).

docs/proposal.md §5.6. Every channel's file is read once (query_id, article_idx, rank, the rows
within its cutoff); the pairs of a chunk of whole queries are deduplicated with one int16 rank
per channel (0: the channel did not return the pair). A quota is a rank prefix of a file, so
every allocation of the union is a mask on these ranks and nothing is generated again (as in
hmrec.recall_diagnosis.measure, which builds the same pairs per chunk; here a week's pairs are
kept whole, so the allocation and the RRF pass can apply many quotas to them).

A pair key packs (row of the query, article_idx) into one int64: row << 17 | article_idx;
article_idx < 2**17 (checked). Pairs are sorted by query row, then article_idx.

This module reads no label itself: the week's labels are passed in. It imports neither torch
nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.recall_search.measure import WeekLabels

QUERY_ID = "query_id"
ARTICLE_IDX = "article_idx"
RANK = "rank"
ARTICLE_BITS = 17
ARTICLE_MASK = (1 << ARTICLE_BITS) - 1
LABEL_KEY_BITS = 32  # hmrec.recall_search.measure.pair_keys: query_id << 32 | article_idx


@dataclass(frozen=True)
class ChannelRows:
    """One channel's rows within its cutoff, sorted by query_id (int32, int32, int16)."""

    query_ids: np.ndarray
    articles: np.ndarray
    ranks: np.ndarray


@dataclass(frozen=True)
class WeekPairs:
    """The deduplicated pairs of one week, and where its labels are.

    Attributes:
        fold: The week.
        channels: The channels of the rank columns, in order.
        query_ids: int32 [Q], sorted: every query of the week.
        offsets: int64 [Q + 1]: the pairs of query row i are rows offsets[i]:offsets[i + 1].
        articles: int32 [P], ascending within a query.
        ranks: int16 [P, C]: the channel's rank, 0 where it did not return the pair.
        is_label: bool [P]: the pair is a label of the week.
        n_labels: int64 [Q]: the labels of each query.
        label_pair: int64 [L]: the row of each label's pair, P if no channel returned it.
        label_query: int64 [L]: the row of each label's query.
        new_article: bool [L]: the label's article was first sold within 28 days.
        no_history: bool [Q]: the customer bought nothing before the anchor.
    """

    fold: str
    channels: tuple[str, ...]
    query_ids: np.ndarray
    offsets: np.ndarray
    articles: np.ndarray
    ranks: np.ndarray
    is_label: np.ndarray
    n_labels: np.ndarray
    label_pair: np.ndarray
    label_query: np.ndarray
    new_article: np.ndarray
    no_history: np.ndarray

    @property
    def n_pairs(self) -> int:
        """Rows of the week's pairs."""
        return int(self.articles.size)

    @property
    def query_rows(self) -> np.ndarray:
        """int64 [P]: the query row of each pair."""
        return np.repeat(np.arange(self.query_ids.size, dtype=np.int64), np.diff(self.offsets))


def read_channel_rows(path: Path, cutoff: int, query_ids: np.ndarray) -> ChannelRows:
    """A channel's rows with rank <= cutoff, sorted by query_id.

    The files were validated when they were written (hmrec.recall.base.write_candidates: one
    row per pair, consecutive ranks) and are read only after their sha256 was checked.

    Raises:
        ValueError: If a row's query is not a query of the week, or a rank is not in
            1..cutoff.
    """
    table = (
        pl.scan_parquet(path)
        .select(QUERY_ID, ARTICLE_IDX, RANK)
        .filter(pl.col(RANK) <= cutoff)
        .sort(QUERY_ID, RANK)
        .collect()
    )
    queries = table[QUERY_ID].to_numpy().astype(np.int32)
    rows = np.searchsorted(query_ids, queries)
    inside = rows < query_ids.size
    known = inside & (query_ids[np.where(inside, rows, 0)] == queries)
    if not known.all():
        raise ValueError(f"{path} holds queries that are not queries of the week")
    ranks = table[RANK].to_numpy()
    if ranks.size and (ranks.min() < 1 or ranks.max() > cutoff):
        raise ValueError(f"{path}: ranks must be 1..{cutoff}")
    articles = table[ARTICLE_IDX].to_numpy().astype(np.int32)
    return ChannelRows(queries, articles, ranks.astype(np.int16))


def chunk_pairs(
    rows: Mapping[str, ChannelRows], channels: tuple[str, ...], chunk_queries: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The deduplicated pairs of a chunk of queries: sorted keys int64 [U], ranks int16 [U, C].

    A key is (row of the query within the chunk) << 17 | article_idx.
    """
    low, high = int(chunk_queries[0]), int(chunk_queries[-1])
    keys, columns, values = [], [], []
    for column, channel in enumerate(channels):
        data = rows[channel]
        start = int(np.searchsorted(data.query_ids, low, side="left"))
        stop = int(np.searchsorted(data.query_ids, high, side="right"))
        query_rows = np.searchsorted(chunk_queries, data.query_ids[start:stop])
        keys.append((query_rows.astype(np.int64) << ARTICLE_BITS) | data.articles[start:stop])
        columns.append(np.full(stop - start, column, dtype=np.int64))
        values.append(data.ranks[start:stop])
    all_keys = np.concatenate(keys)
    unique_keys, inverse = np.unique(all_keys, return_inverse=True)
    ranks = np.zeros((unique_keys.size, len(channels)), dtype=np.int16)
    ranks[inverse, np.concatenate(columns)] = np.concatenate(values)
    # A channel has one row per pair, so every row fills a cell of its own.
    if np.count_nonzero(ranks) != all_keys.size:
        raise ValueError("a channel returns a pair twice in a chunk")
    return unique_keys, ranks


def locate_labels(labels: WeekLabels, pair_keys: np.ndarray) -> np.ndarray:
    """int64 [L]: the pair row of each label, P where no channel returned it.

    Args:
        labels: The week's answers.
        pair_keys: int64 [P], sorted: (query row << 17) | article_idx of every pair.
    """
    n_pairs = pair_keys.size
    label_articles = labels.label_keys & ((1 << LABEL_KEY_BITS) - 1)
    label_keys = (labels.label_rows << ARTICLE_BITS) | label_articles
    position = np.searchsorted(pair_keys, label_keys)
    found = position < n_pairs
    found[found] = pair_keys[position[found]] == label_keys[found]
    return np.where(found, position, n_pairs).astype(np.int64)


def concatenate_freeing(parts: list[np.ndarray]) -> np.ndarray:
    """The parts as one array, each part freed once it is copied (a week's pairs are large)."""
    total = sum(part.shape[0] for part in parts)
    out = np.empty((total, *parts[0].shape[1:]), dtype=parts[0].dtype)
    start = 0
    while parts:
        part = parts.pop(0)
        out[start : start + part.shape[0]] = part
        start += part.shape[0]
    return out


def build_week_pairs(
    fold: str,
    files: Mapping[str, Path],
    cutoffs: Mapping[str, int],
    labels: WeekLabels,
    chunk_size: int,
) -> WeekPairs:
    """Read every channel's file once and build the week's pairs (see WeekPairs).

    Args:
        fold: The week.
        files: Channel -> its file, in the order of the rank columns.
        cutoffs: Channel -> the deepest rank read (the maximum cutoff, or a quota).
        labels: The week's answers (hmrec.recall_search.measure.week_labels).
        chunk_size: Queries per chunk (memory only; a query is never split).

    Raises:
        ValueError: If an article_idx is not below 2**17, or a file fails read_channel_rows.
    """
    rows = {
        channel: read_channel_rows(path, cutoffs[channel], labels.query_ids)
        for channel, path in files.items()
    }
    return pairs_from_rows(fold, rows, labels, chunk_size)


def pairs_from_rows(
    fold: str, rows: dict[str, ChannelRows], labels: WeekLabels, chunk_size: int
) -> WeekPairs:
    """The pairs of the queries of `labels` from every channel's rows already read.

    Args:
        fold: The week.
        rows: Channel -> its rows (read_channel_rows), in the order of the rank columns. The
            mapping is emptied: each channel's rows are freed once the pairs hold them.
        labels: The answers of the queries (a whole week, or a chunk of it).
        chunk_size: Queries per chunk (memory only; a query is never split).

    Raises:
        ValueError: If an article_idx is not below 2**17.
    """
    channels = tuple(rows)
    query_ids = labels.query_ids
    if max((int(data.articles.max(initial=0)) for data in rows.values()), default=0) > ARTICLE_MASK:
        raise ValueError(f"article_idx must be below 2**{ARTICLE_BITS}")
    key_parts, rank_parts = [], []
    for start in range(0, query_ids.size, chunk_size):
        chunk = query_ids[start : start + chunk_size]
        keys, ranks = chunk_pairs(rows, channels, chunk)
        key_parts.append(keys + (np.int64(start) << ARTICLE_BITS))
        rank_parts.append(ranks)
    rows.clear()
    keys = concatenate_freeing(key_parts)
    offsets = np.zeros(query_ids.size + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.bincount(keys >> ARTICLE_BITS, minlength=query_ids.size))
    articles = (keys & ARTICLE_MASK).astype(np.int32)
    label_pair = locate_labels(labels, keys)
    del keys
    is_label = np.zeros(articles.size + 1, dtype=bool)
    is_label[label_pair] = True
    return WeekPairs(
        fold=fold,
        channels=channels,
        query_ids=query_ids,
        offsets=offsets,
        articles=articles,
        ranks=concatenate_freeing(rank_parts),
        is_label=is_label[:-1],
        n_labels=labels.labels_per_query.astype(np.int64),
        label_pair=label_pair,
        label_query=labels.label_rows.astype(np.int64),
        new_article=labels.new_article,
        no_history=labels.no_history,
    )


ARRAYS = (
    "query_ids", "offsets", "articles", "ranks", "is_label", "n_labels", "label_pair",
    "label_query", "new_article", "no_history",
)  # fmt: skip


def save_week_pairs(pairs: WeekPairs, folder: Path) -> None:
    """Write the arrays of a week's pairs into an empty folder (the job's local disk)."""
    folder.mkdir(parents=True, exist_ok=False)
    for name in ARRAYS:
        np.save(folder / f"{name}.npy", getattr(pairs, name))
    (folder / "channels.txt").write_text("\n".join(pairs.channels), encoding="utf-8")


def load_week_pairs(folder: Path, fold: str) -> WeekPairs:
    """Read the arrays written by save_week_pairs."""
    arrays = {name: np.load(folder / f"{name}.npy", allow_pickle=False) for name in ARRAYS}
    channels = tuple((folder / "channels.txt").read_text(encoding="utf-8").split("\n"))
    return WeekPairs(fold=fold, channels=channels, **arrays)


def chunk_labels(labels: WeekLabels, first: int, last: int) -> WeekLabels:
    """The answers of the week's query rows first..last-1, with rows counted from `first`.

    The labels are sorted by pair key, so by query, and a chunk's labels are one slice.
    """
    low = int(np.searchsorted(labels.label_rows, first, side="left"))
    high = int(np.searchsorted(labels.label_rows, last, side="left"))
    return WeekLabels(
        query_ids=labels.query_ids[first:last],
        label_query=labels.label_query[low:high],
        label_keys=labels.label_keys[low:high],
        label_rows=labels.label_rows[low:high] - first,
        new_article=labels.new_article[low:high],
        no_history=labels.no_history[first:last],
    )
