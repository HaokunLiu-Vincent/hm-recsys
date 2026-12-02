"""The five tables of part C of v2-s1-m1, from the counts of hmrec.recall_diagnosis.measure.

docs/proposal.md §5 (v2-s1-m1, part C). Every value is given for each D week, pooled
over the weeks, and as the weekly mean (the mean of the weekly values):

    pooled        the primary statistic of configs/selection_rule.yaml
                  (primary: query_weighted): the queries of the four weeks pooled,
                  each query counts once
    D1 ... D4     the weekly values, next to it
    weekly_mean   reported, not used to select (docs/proposal.md §3)

A query statistic is a mean over queries of a per-query value (recall = hits / labels of
the query, a candidate count, 1 for a query without a hit), summed with math.fsum as
hmrec.eval.metrics.macro_mean does. A label statistic (article slices, misses) is a
share of labels. All values are float64 (AGENTS.md §4).

Tables (columns in *_COLUMNS):
    recall_depth      each channel alone at each cutoff of its ladder
    recall_profiles   the union profiles: union recall, candidates per query,
                      zero-hit share, RRF Recall@top
    recall_overlap    at the maximum cutoffs: candidates only one channel returns,
                      labels only one channel returns, channels per candidate
    recall_slices     customer and label-article slices: share, union and channel recall
    recall_misses     the labels no channel returned at the maximum cutoffs
"""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from hmrec.eval.slices import ARTICLE_SLICES, HISTORY_RELATIONS, POOL_CLASSES, USER_SLICES
from hmrec.locks import ALL_CHANNELS
from hmrec.recall_diagnosis.measure import WeekMeasures
from hmrec.recall_diagnosis.settings import MAX_PROFILE, V1_PROFILE, Quotas

POOLED = "pooled"
WEEKLY_MEAN = "weekly_mean"
UNION = "union"
DEPTH_COLUMNS = ("channel", "cutoff", "week", "n_queries", "recall", "candidates_per_query")
PROFILE_COLUMNS = (
    "profile",
    "quotas",
    "week",
    "n_queries",
    "union_recall",
    "candidates_per_query",
    "zero_hit_share",
    "rrf_top",
    "rrf_recall",
)
OVERLAP_COLUMNS = (
    "channel",
    "cutoff",
    "week",
    "n_queries",
    "candidates_per_query",
    "unique_candidates_per_query",
    "unique_label_recall",
    "mean_channels_per_candidate",
)
SLICE_COLUMNS = (
    "slice_kind",
    "slice",
    "measure",
    "quotas",
    "week",
    "n",
    "share",
    "recall",
    "zero_hit_share",
)
MISS_COLUMNS = (
    "dimension",
    "category",
    "week",
    "n_labels",
    "n_missed",
    "share_of_misses",
    "miss_rate",
)


@dataclass(frozen=True)
class WeekSlices:
    """The slices of one D week, aligned with its WeekMeasures.

    Attributes:
        user_slice: str [n_q], one of USER_SLICES.
        article_slice: str [n_l], one of ARTICLE_SLICES.
        pool_class: str [n_l], one of POOL_CLASSES.
        history_relation: str [n_l], one of HISTORY_RELATIONS.
    """

    user_slice: np.ndarray
    article_slice: np.ndarray
    pool_class: np.ndarray
    history_relation: np.ndarray


@dataclass(frozen=True)
class MeasuredWeek:
    """One D week's counts and slices."""

    measures: WeekMeasures
    slices: WeekSlices


def depth_name(channel: str, cutoff: int) -> str:
    """The scenario of one channel alone at one cutoff."""
    return f"depth/{channel}/{cutoff}"


def profile_name(profile: str) -> str:
    """The scenario of one union profile."""
    return f"profile/{profile}"


def text(value: float | None) -> str:
    """A value as text: repr of the float64, or "" when there is nothing to average."""
    return "" if value is None else repr(float(value))


def mean_of(values: np.ndarray) -> float | None:
    """math.fsum mean of float64 values (exactly rounded, independent of order); None if empty."""
    if values.size == 0:
        return None
    return math.fsum(values.astype(np.float64).tolist()) / values.size


def summarise(
    weeks: Sequence[str], parts: Sequence[np.ndarray]
) -> list[tuple[str, int, float | None]]:
    """(week, n, mean) for every week, the pooled values and the weekly mean.

    Args:
        weeks: The week names, in order.
        parts: Per week, the values of its units (queries or labels).
    """
    rows = [(week, part.size, mean_of(part)) for week, part in zip(weeks, parts, strict=True)]
    total = sum(part.size for part in parts)
    rows.append((POOLED, total, mean_of(np.concatenate(parts))))
    weekly = [value for _, _, value in rows[: len(weeks)]]
    known = [value for value in weekly if value is not None]
    weekly_mean = math.fsum(known) / len(known) if len(known) == len(weekly) else None
    rows.append((WEEKLY_MEAN, total, weekly_mean))
    return rows


def query_recall(measures: WeekMeasures, scenario: str) -> np.ndarray:
    """float64 [n_q]: hits / labels of each query (docs/v1/proposal.md §2.5)."""
    return measures.query_hits[scenario] / measures.n_labels


# ---------------------------------------------------------------- tables 1 and 2


def depth_rows(
    weeks: Sequence[MeasuredWeek], ladders: dict[str, tuple[int, ...]]
) -> list[dict[str, str]]:
    """Table 1: each channel alone at each cutoff of its ladder."""
    names = [week.measures.fold for week in weeks]
    rows: list[dict[str, str]] = []
    for channel in ALL_CHANNELS:
        for cutoff in ladders[channel]:
            scenario = depth_name(channel, cutoff)
            recall = summarise(names, [query_recall(w.measures, scenario) for w in weeks])
            counts = summarise(names, [w.measures.query_candidates[scenario] for w in weeks])
            for (week, n, value), (_, _, candidates) in zip(recall, counts, strict=True):
                rows.append(
                    {
                        "channel": channel,
                        "cutoff": str(cutoff),
                        "week": week,
                        "n_queries": str(n),
                        "recall": text(value),
                        "candidates_per_query": text(candidates),
                    }
                )
    return rows


def quotas_text(quotas: Quotas) -> str:
    """The quotas as compact JSON, channels in the order R1 ... R6."""
    return json.dumps({channel: quotas[channel] for channel in ALL_CHANNELS})


def profile_rows(
    weeks: Sequence[MeasuredWeek], profiles: Sequence[tuple[str, Quotas]], rrf_top: int
) -> list[dict[str, str]]:
    """Table 2: union recall, candidates per query, zero-hit share and RRF Recall@top."""
    names = [week.measures.fold for week in weeks]
    rows: list[dict[str, str]] = []
    for profile, quotas in profiles:
        scenario = profile_name(profile)
        columns = (
            summarise(names, [query_recall(w.measures, scenario) for w in weeks]),
            summarise(names, [w.measures.query_candidates[scenario] for w in weeks]),
            summarise(names, [w.measures.query_hits[scenario] == 0 for w in weeks]),
            summarise(names, [w.measures.rrf_hits[scenario] / w.measures.n_labels for w in weeks]),
        )
        for recall, candidates, zero, rrf in zip(*columns, strict=True):
            rows.append(
                {
                    "profile": profile,
                    "quotas": quotas_text(quotas),
                    "week": recall[0],
                    "n_queries": str(recall[1]),
                    "union_recall": text(recall[2]),
                    "candidates_per_query": text(candidates[2]),
                    "zero_hit_share": text(zero[2]),
                    "rrf_top": str(rrf_top),
                    "rrf_recall": text(rrf[2]),
                }
            )
    return rows


# ---------------------------------------------------------------- table 3


def channels_per_candidate(
    weeks: Sequence[MeasuredWeek], channel: str | None
) -> list[float | None]:
    """Mean number of channels per candidate pair: per week, pooled, weekly mean."""
    sums, counts = [], []
    for week in weeks:
        overlap = week.measures.overlap
        if channel is None:
            sums.append(overlap.union_pair_channels)
            counts.append(overlap.union_pairs)
        else:
            sums.append(overlap.channel_pair_channels[channel])
            counts.append(overlap.channel_pairs[channel])
    weekly = [total / count if count else None for total, count in zip(sums, counts, strict=True)]
    pooled = sum(sums) / sum(counts) if sum(counts) else None
    known = [value for value in weekly if value is not None]
    mean = math.fsum(known) / len(known) if len(known) == len(weekly) else None
    return [*weekly, pooled, mean]


def overlap_rows(weeks: Sequence[MeasuredWeek], maxima: Quotas) -> list[dict[str, str]]:
    """Table 3: at the maximum cutoffs, what each channel alone contributes."""
    names = [week.measures.fold for week in weeks]
    rows: list[dict[str, str]] = []
    for channel in (*ALL_CHANNELS, UNION):
        if channel == UNION:
            scenario, cutoff = profile_name(MAX_PROFILE), ""
            unique: list[tuple[str, int, float | None]] | None = None
            unique_recall: list[tuple[str, int, float | None]] | None = None
        else:
            scenario, cutoff = depth_name(channel, maxima[channel]), str(maxima[channel])
            unique = summarise(
                names, [w.measures.overlap.unique_candidates[channel] for w in weeks]
            )
            unique_recall = summarise(
                names,
                [w.measures.overlap.unique_hits[channel] / w.measures.n_labels for w in weeks],
            )
        candidates = summarise(names, [w.measures.query_candidates[scenario] for w in weeks])
        shared = channels_per_candidate(weeks, None if channel == UNION else channel)
        for position, (week, n, value) in enumerate(candidates):
            rows.append(
                {
                    "channel": channel,
                    "cutoff": cutoff,
                    "week": week,
                    "n_queries": str(n),
                    "candidates_per_query": text(value),
                    "unique_candidates_per_query": ""
                    if unique is None
                    else text(unique[position][2]),
                    "unique_label_recall": ""
                    if unique_recall is None
                    else text(unique_recall[position][2]),
                    "mean_channels_per_candidate": text(shared[position]),
                }
            )
    return rows


# ---------------------------------------------------------------- table 4


def slice_measures(maxima: Quotas) -> list[tuple[str, str, str]]:
    """(measure, quotas, scenario) of table 4: the two unions, then each channel at its maximum."""
    measures = [
        (UNION, V1_PROFILE, profile_name(V1_PROFILE)),
        (UNION, MAX_PROFILE, profile_name(MAX_PROFILE)),
    ]
    for channel in ALL_CHANNELS:
        measures.append((channel, str(maxima[channel]), depth_name(channel, maxima[channel])))
    return measures


def share_texts(in_slice: Sequence[int], totals: Sequence[int]) -> list[str]:
    """Share of the units in a slice: per week, pooled, weekly mean ("" where nothing to share)."""
    weekly = [part / total if total else None for part, total in zip(in_slice, totals, strict=True)]
    pooled = sum(in_slice) / sum(totals) if sum(totals) else None
    known = [value for value in weekly if value is not None]
    mean = math.fsum(known) / len(known) if len(known) == len(weekly) else None
    return [*(text(value) for value in weekly), text(pooled), text(mean)]


def customer_slice_rows(weeks: Sequence[MeasuredWeek], maxima: Quotas) -> list[dict[str, str]]:
    """Table 4, customer slices: query share, recall and zero-hit share of each measure."""
    names = [week.measures.fold for week in weeks]
    rows: list[dict[str, str]] = []
    for name in USER_SLICES:
        masks = [week.slices.user_slice == name for week in weeks]
        totals = [week.measures.query_ids.size for week in weeks]
        shares = share_texts([int(mask.sum()) for mask in masks], totals)
        for measure, quotas, scenario in slice_measures(maxima):
            recall = summarise(
                names,
                [query_recall(w.measures, scenario)[m] for w, m in zip(weeks, masks, strict=True)],
            )
            zero = summarise(
                names,
                [
                    (w.measures.query_hits[scenario] == 0)[m]
                    for w, m in zip(weeks, masks, strict=True)
                ],
            )
            for position, (week, n, value) in enumerate(recall):
                rows.append(
                    {
                        "slice_kind": "customer",
                        "slice": name,
                        "measure": measure,
                        "quotas": quotas,
                        "week": week,
                        "n": str(n),
                        "share": shares[position],
                        "recall": text(value),
                        "zero_hit_share": text(zero[position][2]),
                    }
                )
    return rows


def article_slice_rows(weeks: Sequence[MeasuredWeek], maxima: Quotas) -> list[dict[str, str]]:
    """Table 4, label-article slices: label share and label recall of each measure."""
    names = [week.measures.fold for week in weeks]
    rows: list[dict[str, str]] = []
    for name in ARTICLE_SLICES:
        masks = [week.slices.article_slice == name for week in weeks]
        totals = [week.slices.article_slice.size for week in weeks]
        shares = share_texts([int(mask.sum()) for mask in masks], totals)
        for measure, quotas, scenario in slice_measures(maxima):
            recall = summarise(
                names,
                [w.measures.label_hit[scenario][m] for w, m in zip(weeks, masks, strict=True)],
            )
            for position, (week, n, value) in enumerate(recall):
                rows.append(
                    {
                        "slice_kind": "article",
                        "slice": name,
                        "measure": measure,
                        "quotas": quotas,
                        "week": week,
                        "n": str(n),
                        "share": shares[position],
                        "recall": text(value),
                        "zero_hit_share": "",
                    }
                )
    return rows


# ---------------------------------------------------------------- table 5


def miss_rows(weeks: Sequence[MeasuredWeek]) -> list[dict[str, str]]:
    """Table 5: the labels no channel returned at the maximum cutoffs, by three classifications."""
    names = [week.measures.fold for week in weeks]
    scenario = profile_name(MAX_PROFILE)
    missed = [~week.measures.label_hit[scenario] for week in weeks]
    total_missed = [int(mask.sum()) for mask in missed]
    dimensions = (
        ("article_slice", ARTICLE_SLICES, lambda s: s.article_slice),
        ("pool_class", POOL_CLASSES, lambda s: s.pool_class),
        ("history_relation", HISTORY_RELATIONS, lambda s: s.history_relation),
    )
    rows: list[dict[str, str]] = []
    for dimension, categories, column in dimensions:
        for category in categories:
            in_category = [column(week.slices) == category for week in weeks]
            labels = [int(mask.sum()) for mask in in_category]
            misses = [
                int((mask & miss).sum()) for mask, miss in zip(in_category, missed, strict=True)
            ]
            share = share_texts(misses, total_missed)
            rate = summarise(
                names,
                [miss[mask] for mask, miss in zip(in_category, missed, strict=True)],
            )
            counts = [*zip(labels, misses, strict=True), (sum(labels), sum(misses))]
            counts.append(counts[-1])
            for position, (week, _, value) in enumerate(rate):
                rows.append(
                    {
                        "dimension": dimension,
                        "category": category,
                        "week": week,
                        "n_labels": str(counts[position][0]),
                        "n_missed": str(counts[position][1]),
                        "share_of_misses": share[position],
                        "miss_rate": text(value),
                    }
                )
    return rows
