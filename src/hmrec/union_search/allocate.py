"""The greedy allocation of the union's places (v2-s2-m3; docs/proposal.md §5.6).

The user's decision 2 of 2026-12-04: from the start (R2 and R3 whole, every other channel at
0), each step adds `step` places to one channel: the step with the highest gain in union
recall per added candidate, both pooled by query over the weeks and the candidates counted
after deduplication,

    gain(c) = (sum over the labels it newly covers of 1 / |L(q)|) / (pairs it newly adds),

until every channel is at its maximum. A step that adds no pair adds no label either; such a
step is taken first (it changes nothing but the quota). A tie goes to the earlier channel.

How it stays cheap. A pair's rank in a channel matters to an allocation only through its band
ceil(rank / step) (a whole channel: present or not). So the pairs of all weeks are counted by
their signature, the vector of their bands (hmrec.union_search.pairs gives the ranks), and a
step on channel c touches only the signatures whose band of c is the next one. The labels (a
few hundred thousand per week) are kept one by one with their bands. Nothing reads the pairs
again during an allocation; the RRF order, which needs the exact ranks, is measured afterwards
for the allocations that are reported (hmrec.union_search.rrf).

Values are pooled by query over the weeks, as configs/selection_rule.yaml asks; a week's value
is the mean over its queries:

    candidates   distinct pairs of the union per query
    recall       mean over queries of hits / |L(q)|
    zero_hit     share of queries with no label in the union
    new_article  hits on labels whose article was first sold within 28 days / those labels
    no_history   recall over the queries of customers without history

This module imports neither torch nor lightgbm.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from hmrec.union_search.pairs import WeekPairs
from hmrec.union_search.settings import Quotas, UnionSettings

ROW_CHUNK = 5_000_000  # pairs per pass when the signatures are counted (memory only: ~1.5 GB)


@dataclass(frozen=True)
class Bands:
    """How a rank becomes a band.

    Attributes:
        channels: The channels, in order.
        step: Places per step.
        max_bands: int64 [C]: the deepest band (max_cutoff / step; 1 for a whole channel).
        whole: bool [C]: in the union whole (band 1 = present).
        max_cutoffs: int64 [C].
    """

    channels: tuple[str, ...]
    step: int
    max_bands: np.ndarray
    whole: np.ndarray
    max_cutoffs: np.ndarray

    @property
    def bits(self) -> np.ndarray:
        """int64 [C]: bits of each channel's band in a signature key."""
        return np.array([int(band).bit_length() for band in self.max_bands], dtype=np.int64)


def channel_bands(settings: UnionSettings) -> Bands:
    """The bands of the union's channels.

    Raises:
        ValueError: If a signature key would need more than 63 bits.
    """
    whole = np.array([item.whole for item in settings.channels], dtype=bool)
    max_cutoffs = np.array([item.max_cutoff for item in settings.channels], dtype=np.int64)
    max_bands = np.where(whole, 1, max_cutoffs // settings.step)
    bands = Bands(settings.channel_names, settings.step, max_bands, whole, max_cutoffs)
    if int(bands.bits.sum()) > 63:
        raise ValueError("the bands of the channels do not fit one int64 key")
    return bands


def rank_bands(ranks: np.ndarray, bands: Bands) -> np.ndarray:
    """uint8 [N, C]: ceil(rank / step), 1 for any rank of a whole channel, 0 for no rank."""
    ranks64 = ranks.astype(np.int64)
    stepped = (ranks64 + bands.step - 1) // bands.step
    return np.where(bands.whole[None, :], (ranks64 > 0).astype(np.int64), stepped).astype(np.uint8)


def pack_bands(band_rows: np.ndarray, bands: Bands) -> np.ndarray:
    """int64 [N]: the bands of each row packed into one key (channel 0 in the lowest bits)."""
    keys = np.zeros(band_rows.shape[0], dtype=np.int64)
    shift = 0
    for column, width in enumerate(bands.bits):
        keys |= band_rows[:, column].astype(np.int64) << shift
        shift += int(width)
    return keys


def unpack_bands(keys: np.ndarray, bands: Bands) -> np.ndarray:
    """uint8 [N, C]: the inverse of pack_bands."""
    out = np.zeros((keys.size, len(bands.channels)), dtype=np.uint8)
    shift = 0
    for column, width in enumerate(bands.bits):
        out[:, column] = (keys >> shift) & ((1 << int(width)) - 1)
        shift += int(width)
    return out


def week_signatures(pairs: WeekPairs, bands: Bands) -> tuple[np.ndarray, np.ndarray]:
    """The distinct signature keys of a week's pairs and their counts (int64, int64)."""
    keys_parts, count_parts = [], []
    for start in range(0, pairs.n_pairs, ROW_CHUNK):
        keys = pack_bands(rank_bands(pairs.ranks[start : start + ROW_CHUNK], bands), bands)
        unique, counts = np.unique(keys, return_counts=True)
        keys_parts.append(unique)
        count_parts.append(counts.astype(np.int64))
    keys = np.concatenate(keys_parts)
    counts = np.concatenate(count_parts)
    unique, inverse = np.unique(keys, return_inverse=True)
    return unique, np.bincount(inverse, weights=counts, minlength=unique.size).astype(np.int64)


@dataclass(frozen=True)
class UnionData:
    """Everything an allocation reads, for all weeks.

    Attributes:
        bands: The channels' bands.
        weeks: The weeks, in order.
        sig_bands: uint8 [S, C]: the bands of each distinct signature.
        sig_counts: int64 [S, W]: the pairs of each signature in each week.
        label_bands: uint8 [L, C]: the bands of each label's pair (0 where absent).
        label_week, label_query: int64 [L]: the week and the global query of each label.
        label_weight: float64 [L]: 1 / |L(q)| of the label's query.
        label_new: bool [L]: a new-article label.
        query_week: int64 [Q]: the week of each global query.
        query_no_history: bool [Q].
    """

    bands: Bands
    weeks: tuple[str, ...]
    sig_bands: np.ndarray
    sig_counts: np.ndarray
    label_bands: np.ndarray
    label_week: np.ndarray
    label_query: np.ndarray
    label_weight: np.ndarray
    label_new: np.ndarray
    query_week: np.ndarray
    query_no_history: np.ndarray

    @property
    def n_weeks(self) -> int:
        """W."""
        return len(self.weeks)

    def queries_per_week(self) -> np.ndarray:
        """int64 [W]."""
        return np.bincount(self.query_week, minlength=self.n_weeks)


def week_labels_part(pairs: WeekPairs, bands: Bands) -> dict[str, np.ndarray]:
    """One week's label arrays (query rows within the week)."""
    found = pairs.label_pair < pairs.n_pairs
    ranks = np.zeros((pairs.label_pair.size, pairs.ranks.shape[1]), dtype=np.int16)
    ranks[found] = pairs.ranks[pairs.label_pair[found]]
    return {
        "bands": rank_bands(ranks, bands),
        "query": pairs.label_query,
        "weight": 1.0 / pairs.n_labels[pairs.label_query].astype(np.float64),
        "new": pairs.new_article,
    }


@dataclass(frozen=True)
class WeekMaterial:
    """One week's part of the allocation's material.

    Attributes:
        fold: The week.
        sig_keys: int64 [S]: the week's distinct signature keys (pack_bands), ascending.
        sig_counts: int64 [S]: the pairs of each.
        label_bands: uint8 [L, C]: the bands of each label's pair (0 where absent).
        label_query: int64 [L]: the row of each label's query within the week.
        label_weight: float64 [L]: 1 / |L(q)|.
        label_new: bool [L]: a new-article label.
        no_history: bool [Q]: per query of the week.
    """

    fold: str
    sig_keys: np.ndarray
    sig_counts: np.ndarray
    label_bands: np.ndarray
    label_query: np.ndarray
    label_weight: np.ndarray
    label_new: np.ndarray
    no_history: np.ndarray

    @classmethod
    def from_parts(
        cls,
        fold: str,
        signatures: tuple[np.ndarray, np.ndarray],
        label_parts: Sequence[dict[str, np.ndarray]],
        no_history: np.ndarray,
    ) -> "WeekMaterial":
        """A week's material from its signatures and its labels' parts (week_labels_part)."""
        keys, counts = signatures

        def joined(name: str) -> np.ndarray:
            return np.concatenate([part[name] for part in label_parts])

        return cls(
            fold, keys, counts, joined("bands"), joined("query").astype(np.int64),
            joined("weight"), joined("new").astype(bool), no_history,
        )  # fmt: skip


def week_material(pairs: WeekPairs, bands: Bands) -> WeekMaterial:
    """A week's material from its pairs (the first run keeps a week's pairs whole)."""
    if pairs.channels != bands.channels:
        raise ValueError(f"{pairs.fold}: its rank columns are not the union's channels")
    signatures = week_signatures(pairs, bands)
    return WeekMaterial.from_parts(
        pairs.fold, signatures, [week_labels_part(pairs, bands)], pairs.no_history
    )


def build_union_data(weeks: Iterable[WeekPairs], bands: Bands) -> UnionData:
    """The allocation's material from the weeks' pairs (in the order of the weeks).

    Raises:
        ValueError: If a week's channels are not the bands' channels.
    """
    # The weeks are read once (they may come one at a time from the disk).
    return union_data_from_material((week_material(pairs, bands) for pairs in weeks), bands)


def union_data_from_material(weeks: Iterable[WeekMaterial], bands: Bands) -> UnionData:
    """The allocation's material from each week's part (in the order of the weeks)."""
    sig_keys, sig_counts, parts, folds = [], [], [], []
    query_week, no_history, query_offset = [], [], 0
    for position, week in enumerate(weeks):
        folds.append(week.fold)
        sig_keys.append(week.sig_keys)
        sig_counts.append((position, week.sig_counts))
        parts.append({
            "bands": week.label_bands, "query": week.label_query + query_offset,
            "weight": week.label_weight, "new": week.label_new,
            "week": np.full(week.label_query.size, position, dtype=np.int64),
        })  # fmt: skip
        query_week.append(np.full(week.no_history.size, position, dtype=np.int64))
        no_history.append(week.no_history)
        query_offset += week.no_history.size
    unique, inverse = np.unique(np.concatenate(sig_keys), return_inverse=True)
    counts = np.zeros((unique.size, len(folds)), dtype=np.int64)
    start = 0
    for position, week_counts in sig_counts:
        rows = inverse[start : start + week_counts.size]
        counts[rows, position] = week_counts
        start += week_counts.size
    return UnionData(
        bands=bands,
        weeks=tuple(folds),
        sig_bands=unpack_bands(unique, bands),
        sig_counts=counts,
        label_bands=np.concatenate([part["bands"] for part in parts]),
        label_week=np.concatenate([part["week"] for part in parts]),
        label_query=np.concatenate([part["query"] for part in parts]),
        label_weight=np.concatenate([part["weight"] for part in parts]),
        label_new=np.concatenate([part["new"] for part in parts]),
        query_week=np.concatenate(query_week),
        query_no_history=np.concatenate(no_history),
    )


# ---------------------------------------------------------------- values


@dataclass(frozen=True)
class UnionValues:
    """One union's values: pooled over the weeks, and per week (in the order of the weeks)."""

    candidates: float
    candidates_weekly: tuple[float, ...]
    recall: float
    recall_weekly: tuple[float, ...]
    zero_hit: float
    zero_hit_weekly: tuple[float, ...]
    new_article: float
    new_article_weekly: tuple[float, ...]
    no_history: float
    no_history_weekly: tuple[float, ...]


def ratio(numerator: float, denominator: float) -> float:
    """The quotient numerator / denominator; NaN for an empty denominator."""
    return numerator / denominator if denominator else math.nan


def pooled_and_weekly(sums: np.ndarray, totals: np.ndarray) -> tuple[float, tuple[float, ...]]:
    """(sum / total over all weeks, per-week sum / total)."""
    pooled = ratio(math.fsum(sums.tolist()), float(totals.sum()))
    return pooled, tuple(ratio(float(s), float(t)) for s, t in zip(sums, totals, strict=True))


def union_values(
    data: UnionData, sig_covered: np.ndarray, label_covered: np.ndarray
) -> UnionValues:
    """The values of the union whose covered signatures and labels are given (bool masks)."""
    w = data.n_weeks
    queries = data.queries_per_week().astype(np.float64)
    # Summed in place (no copy of the covered rows: the second run has ~10^8 signatures).
    pairs = data.sig_counts.sum(axis=0, where=sig_covered[:, None]).astype(np.float64)
    hits = np.bincount(
        data.label_week[label_covered], weights=data.label_weight[label_covered], minlength=w
    )
    query_hits = np.bincount(data.label_query[label_covered], minlength=data.query_week.size)
    zero = np.bincount(data.query_week, weights=(query_hits == 0).astype(np.float64), minlength=w)
    new_hits = np.bincount(data.label_week[label_covered & data.label_new], minlength=w)
    new_total = np.bincount(data.label_week[data.label_new], minlength=w)
    nohist_label = data.query_no_history[data.label_query]
    nohist_hits = np.bincount(
        data.label_week[label_covered & nohist_label],
        weights=data.label_weight[label_covered & nohist_label],
        minlength=w,
    )
    nohist_queries = np.bincount(data.query_week[data.query_no_history], minlength=w)
    candidates, candidates_weekly = pooled_and_weekly(pairs, queries)
    recall, recall_weekly = pooled_and_weekly(hits, queries)
    zero_hit, zero_hit_weekly = pooled_and_weekly(zero, queries)
    new_article, new_weekly = pooled_and_weekly(new_hits.astype(np.float64), new_total)
    no_history, no_history_weekly = pooled_and_weekly(nohist_hits, nohist_queries)
    return UnionValues(
        candidates=candidates,
        candidates_weekly=candidates_weekly,
        recall=recall,
        recall_weekly=recall_weekly,
        zero_hit=zero_hit,
        zero_hit_weekly=zero_hit_weekly,
        new_article=new_article,
        new_article_weekly=new_weekly,
        no_history=no_history,
        no_history_weekly=no_history_weekly,
    )


# ---------------------------------------------------------------- the allocation


@dataclass(frozen=True)
class BandIndex:
    """For each channel and band, the signatures and the labels in that band.

    Attributes:
        signatures: [channel][band] -> int32 rows of sig_bands (band 0 empty: never read).
        labels: [channel][band] -> int32 rows of label_bands (band 0 empty).
    """

    signatures: tuple[tuple[np.ndarray, ...], ...]
    labels: tuple[tuple[np.ndarray, ...], ...]


def band_rows(column: np.ndarray, max_band: int) -> tuple[np.ndarray, ...]:
    """int32 rows of each band 1..max_band of one channel's column; band 0 empty.

    Band 0 (the channel does not return the pair) is never read by an allocation, and its list
    would hold most of the signatures of every channel: it is left empty (the second run of part
    A has about 50-70 million signatures a week). The rows are ascending, as np.flatnonzero
    gives them; int32 halves the index (the caller checks that the rows fit).
    """
    empty = np.zeros(0, dtype=np.int32)
    return (empty, *(np.flatnonzero(column == b).astype(np.int32) for b in range(1, max_band + 1)))


def band_index(data: UnionData) -> BandIndex:
    """Index every (channel, band) once; a step reads only its own band's rows.

    Raises:
        ValueError: If the signatures or labels do not fit int32 rows.
    """
    if max(data.sig_bands.shape[0], data.label_bands.shape[0]) >= 2**31:
        raise ValueError("the allocation's material does not fit int32 rows")
    signatures, labels = [], []
    for column, max_band in enumerate(data.bands.max_bands):
        signatures.append(band_rows(data.sig_bands[:, column], int(max_band)))
        labels.append(band_rows(data.label_bands[:, column], int(max_band)))
    return BandIndex(tuple(signatures), tuple(labels))


@dataclass
class AllocationState:
    """Where an allocation is: each channel's band, what the union covers, its pairs per week."""

    band: np.ndarray
    active: np.ndarray
    sig_covered: np.ndarray
    label_covered: np.ndarray
    pairs: np.ndarray


@dataclass(frozen=True)
class PathPoint:
    """One point of an allocation's path: after `step` steps, the last on `channel`.

    Attributes:
        step: Steps taken (0: the start).
        channel: The channel of the last step ("" at the start).
        quotas: Channel -> quota, for the allocation's channels.
        candidates: Distinct pairs per query, pooled over the weeks (exact).
        values: The union's values, where they were computed (None elsewhere).
        gain: The step's gain: the label weight it newly covers over the pairs it newly adds,
            which is the union recall gained per added candidate per query (None at the start
            and for a step that adds no pair).
    """

    step: int
    channel: str
    quotas: Quotas
    candidates: float
    values: UnionValues | None
    gain: float | None = None


@dataclass
class AllocationPath:
    """An allocation from its start to every channel's maximum.

    Attributes:
        channels: The channels of the allocation (a subset of the union's).
        points: One point per step, the start first.
        at_budgets: Budget -> the last point whose candidates are not above it (with values).
    """

    channels: tuple[str, ...]
    points: list[PathPoint] = field(default_factory=list)
    at_budgets: dict[int, PathPoint] = field(default_factory=dict)


def cover_band(
    data: UnionData, state: AllocationState, index: BandIndex, column: int, band: int
) -> None:
    """Mark the signatures and labels of one (channel, band) as covered and count new pairs."""
    rows = index.signatures[column][band]
    new_rows = rows[~state.sig_covered[rows]]
    state.pairs += data.sig_counts[new_rows].sum(axis=0)
    state.sig_covered[rows] = True
    state.label_covered[index.labels[column][band]] = True


def start_state(data: UnionData, index: BandIndex, channels: Sequence[str]) -> AllocationState:
    """The start: the whole channels of the set at their band 1, every other at 0.

    Raises:
        ValueError: If a channel is not a channel of the union.
    """
    names = data.bands.channels
    unknown = set(channels) - set(names)
    if unknown:
        raise ValueError(f"unknown channels {sorted(unknown)}")
    active = np.array([name in channels for name in names], dtype=bool)
    state = AllocationState(
        band=np.zeros(len(names), dtype=np.int64),
        active=active,
        sig_covered=np.zeros(data.sig_bands.shape[0], dtype=bool),
        label_covered=np.zeros(data.label_bands.shape[0], dtype=bool),
        pairs=np.zeros(data.n_weeks, dtype=np.int64),
    )
    for column in np.flatnonzero(active & data.bands.whole):
        state.band[column] = 1
        cover_band(data, state, index, int(column), 1)
    return state


def step_gain(
    data: UnionData, index: BandIndex, state: AllocationState, column: int
) -> tuple[int, float]:
    """(pairs, label weight) the next band of a channel adds to the union."""
    band = int(state.band[column]) + 1
    rows = index.signatures[column][band]
    new_rows = rows[~state.sig_covered[rows]]
    pairs = int(data.sig_counts[new_rows].sum())
    labels = index.labels[column][band]
    new_labels = labels[~state.label_covered[labels]]
    return pairs, float(data.label_weight[new_labels].sum())


def choose_step(
    data: UnionData, index: BandIndex, state: AllocationState
) -> tuple[int, int, float | None] | None:
    """(column, pairs added, gain) of the next step (see the module docstring); None at the end.

    The gain is the label weight over the pairs; None for a step that adds no pair.
    """
    open_columns = np.flatnonzero(state.active & (state.band < data.bands.max_bands))
    best, best_pairs, best_ratio = None, 0, -math.inf
    for column in open_columns:
        pairs, weight = step_gain(data, index, state, int(column))
        if pairs == 0:
            return int(column), 0, None
        if weight / pairs > best_ratio:
            best, best_pairs, best_ratio = int(column), pairs, weight / pairs
    return None if best is None else (best, best_pairs, best_ratio)


def state_quotas(data: UnionData, state: AllocationState) -> Quotas:
    """Channel -> its quota (candidates per query) for the active channels."""
    bands = data.bands
    quotas = {}
    for column, name in enumerate(bands.channels):
        if not state.active[column]:
            continue
        if bands.whole[column]:
            quotas[name] = int(bands.max_cutoffs[column]) if state.band[column] else 0
        else:
            quotas[name] = int(state.band[column]) * bands.step
    return quotas


def point_of(
    data: UnionData,
    state: AllocationState,
    labels: tuple[int, str, float | None],
    with_values: bool,
) -> PathPoint:
    """The current state as a path point (labels: step, channel, the step's gain)."""
    values = union_values(data, state.sig_covered, state.label_covered) if with_values else None
    candidates = float(state.pairs.sum()) / float(data.query_week.size)
    quotas = state_quotas(data, state)
    return PathPoint(labels[0], labels[1], quotas, candidates, values, labels[2])


def run_allocation(
    data: UnionData,
    index: BandIndex,
    channels: Sequence[str],
    budgets: Sequence[int] | None = None,
    stop_above: float | None = None,
) -> AllocationPath:
    """The allocation of a set of channels, from its start to every channel's maximum.

    Args:
        data: The allocation's material.
        index: Its band index.
        channels: The channels of the allocation.
        budgets: None: every point gets its values (the curve). Else only the last point
            not above each budget gets them (into at_budgets), which is all a leave-one-out
            or an add-one-in run needs.
        stop_above: None: run to every channel's maximum (the first run of part A). Else stop
            after the first point whose candidates per query are above it (that point is the
            path's last; the second run of part A, which stops above 1,500).
    """
    state = start_state(data, index, channels)
    path = AllocationPath(tuple(channels))
    pending = sorted(budgets) if budgets is not None else []
    n_queries = float(data.query_week.size)
    labels: tuple[int, str, float | None] = (0, "", None)
    while True:
        choice = choose_step(data, index, state)
        current = float(state.pairs.sum()) / n_queries
        following = (
            math.inf if choice is None else (float(state.pairs.sum()) + choice[1]) / n_queries
        )
        reached = [budget for budget in pending if current <= budget < following]
        point = point_of(data, state, labels, budgets is None or bool(reached))
        path.points.append(point)
        for budget in reached:
            path.at_budgets[budget] = point
            pending.remove(budget)
        if choice is None or (stop_above is not None and point.candidates > stop_above):
            return path
        column = choice[0]
        state.band[column] += 1
        cover_band(data, state, index, column, int(state.band[column]))
        labels = (len(path.points), data.bands.channels[column], choice[2])


def quota_values(data: UnionData, index: BandIndex, quotas: Quotas) -> UnionValues:
    """The values of the union at any quotas (each a multiple of the step, or a whole maximum)."""
    state = start_state(data, index, list(quotas))
    for column, name in enumerate(data.bands.channels):
        if name not in quotas or data.bands.whole[column]:
            continue
        for band in range(1, quotas[name] // data.bands.step + 1):
            cover_band(data, state, index, column, band)
    return union_values(data, state.sig_covered, state.label_covered)
