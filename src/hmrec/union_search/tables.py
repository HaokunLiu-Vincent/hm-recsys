"""The tables of the union search, as rows (v2-s2-m3; docs/proposal.md §5.6).

    union_curve.csv              one row per step of the twelve-channel allocation
    union_budgets.csv            the curve read at each budget
    union_leave_one_out.csv      per budget and channel: the union with and without it, and
                                 the inclusion of R7-R12
    union_proposed.csv           per budget whose union drops a channel: the union without it
    union_add_one_in.csv         per budget: R1-R6, then R7-R12 added one by one
    union_overlap_pairs.csv      per budget and week: the pairs two channels share
    union_overlap_channels.csv   per budget and channel: rows, unique rows, recall alone
    union_reference.csv          v1's six channels at v1's quotas (the check of v2-s1-m1)

Every value is pooled by query over D1-D4 and given per week (columns D1..D4).

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from hmrec.union_search.allocate import PathPoint, UnionValues
from hmrec.union_search.inclusion import Inclusion, Verdict
from hmrec.union_search.settings import Quotas


@dataclass(frozen=True)
class WeekOverlap:
    """The overlap of the channels at one union's quotas on one week.

    Attributes:
        rows: int64 [C]: the channel's pairs within its quota.
        unique_rows: int64 [C]: of them, those no other channel returns within its quota.
        hits: float64 [C]: sum over queries of the channel's labels / |L(q)| (alone).
        unique_hits: float64 [C]: the same for the labels only this channel returns.
        shared: int64 [C, C]: pairs both channels return.
        union_pairs: Distinct pairs of the union.
        channel_sum: Sum over the union's pairs of the number of channels returning them.
    """

    rows: np.ndarray
    unique_rows: np.ndarray
    hits: np.ndarray
    unique_hits: np.ndarray
    shared: np.ndarray
    union_pairs: int
    channel_sum: int


MEASURES = ("candidates", "recall", "zero_hit", "rrf_recall", "new_article", "no_history")
YES, NO = "yes", "no"

type RrfValues = tuple[float, tuple[float, ...]]


def quota_key(channels: Sequence[str], quotas: Quotas) -> tuple[int, ...]:
    """A union's quotas as a hashable key, in the order of the channels (0 if absent)."""
    return tuple(int(quotas.get(channel, 0)) for channel in channels)


def value_columns(weeks: Sequence[str]) -> tuple[str, ...]:
    """Each measure pooled, then per week."""
    return tuple(
        column
        for measure in MEASURES
        for column in (measure, *(f"{measure}_{week}" for week in weeks))
    )


def quota_columns(channels: Sequence[str]) -> tuple[str, ...]:
    """One quota column per channel, e.g. q_r6_twotower."""
    return tuple(f"q_{channel}" for channel in channels)


def value_fields(
    values: UnionValues, rrf: RrfValues | None, weeks: Sequence[str]
) -> dict[str, str]:
    """A union's values as the fields of value_columns (RRF fields empty if it was not measured).

    The second run of part A measures the RRF order only for the unions it reports it for
    (configs/v2/union_ceiling.yaml); every other union maps to None.
    """
    measured: dict[str, tuple[float, tuple[float, ...]] | None] = {
        "candidates": (values.candidates, values.candidates_weekly),
        "recall": (values.recall, values.recall_weekly),
        "zero_hit": (values.zero_hit, values.zero_hit_weekly),
        "rrf_recall": rrf,
        "new_article": (values.new_article, values.new_article_weekly),
        "no_history": (values.no_history, values.no_history_weekly),
    }
    fields = {}
    for measure, item in measured.items():
        if item is None:
            fields.update({measure: "", **{f"{measure}_{week}": "" for week in weeks}})
            continue
        pooled, weekly = item
        fields[measure] = repr(pooled)
        fields.update(
            {f"{measure}_{week}": repr(value) for week, value in zip(weeks, weekly, strict=True)}
        )
    return fields


def quota_fields(channels: Sequence[str], quotas: Quotas) -> dict[str, str]:
    """A union's quotas as the fields of quota_columns (0 for a channel it does not hold)."""
    return {f"q_{channel}": str(quotas.get(channel, 0)) for channel in channels}


def point_fields(
    point: PathPoint,
    rrf: Mapping[tuple[int, ...], RrfValues | None],
    channels: Sequence[str],
    weeks: Sequence[str],
) -> dict[str, str]:
    """A point's step, quotas and values (its RRF Recall@300 looked up by its quotas)."""
    if point.values is None:
        raise ValueError(f"step {point.step} has no values")
    return {
        "step": str(point.step),
        **quota_fields(channels, point.quotas),
        **value_fields(point.values, rrf[quota_key(channels, point.quotas)], weeks),
    }


def point_columns(channels: Sequence[str], weeks: Sequence[str]) -> tuple[str, ...]:
    """The columns of point_fields."""
    return ("step", *quota_columns(channels), *value_columns(weeks))


def curve_rows(
    points: Sequence[PathPoint],
    rrf: Mapping[tuple[int, ...], RrfValues | None],
    channels: Sequence[str],
    weeks: Sequence[str],
) -> list[dict[str, str]]:
    """union_curve.csv: one row per step (the channel the step went to)."""
    return [
        {"channel": point.channel, **point_fields(point, rrf, channels, weeks)} for point in points
    ]


def verdict_fields(prefix: str, item: Verdict | None) -> dict[str, str]:
    """A verdict as fields (empty when there is none)."""
    if item is None:
        return {f"{prefix}_relative": "", f"{prefix}_weeks_higher": "", f"{prefix}_passes": ""}
    return {
        f"{prefix}_relative": repr(item.relative),
        f"{prefix}_weeks_higher": str(item.weeks_higher),
        f"{prefix}_passes": YES if item.passes else NO,
    }


LEAVE_ONE_OUT_COLUMNS_HEAD = (
    "budget", "channel", "decided", "stays", "slice", "rule_relative", "rule_weeks_higher",
    "rule_passes", "slice_relative", "slice_weeks_higher", "slice_passes", "without_step",
)  # fmt: skip


def leave_one_out_columns(channels: Sequence[str], weeks: Sequence[str]) -> tuple[str, ...]:
    """The columns of leave_one_out_rows: the verdicts, then the union without the channel."""
    return (
        *LEAVE_ONE_OUT_COLUMNS_HEAD,
        *quota_columns(channels),
        *value_columns(weeks),
    )


def leave_one_out_rows(
    budget: int,
    inclusions: Sequence[Inclusion],
    slices: Mapping[str, str],
    rrf: Mapping[tuple[int, ...], RrfValues | None],
    names: tuple[Sequence[str], Sequence[str]],
) -> list[dict[str, str]]:
    """union_leave_one_out.csv rows of one budget (names: (channels, weeks))."""
    channels, weeks = names
    columns = leave_one_out_columns(channels, weeks)
    rows = []
    for item in inclusions:
        row = {
            "budget": str(budget), "channel": item.channel, "decided": YES if item.decided else NO,
            "stays": YES if item.stays else NO, "slice": slices.get(item.channel, ""),
            **verdict_fields("rule", item.by_rule), **verdict_fields("slice", item.by_slice),
        }  # fmt: skip
        if item.without is None:
            row["without_step"] = "start above the budget"
        else:
            fields = point_fields(item.without, rrf, channels, weeks)
            row["without_step"] = fields.pop("step")
            row.update(fields)
        rows.append({column: row.get(column, "") for column in columns})
    return rows


def overlap_pair_rows(
    budget: int, week: str, overlap: WeekOverlap, channels: Sequence[str]
) -> list[dict[str, str]]:
    """union_overlap_pairs.csv rows of one budget and week (or "all")."""
    rows = []
    for a, first in enumerate(channels):
        for b in range(a + 1, len(channels)):
            rows.append({
                "budget": str(budget), "week": week, "channel_a": first, "channel_b": channels[b],
                "pairs_a": str(int(overlap.rows[a])), "pairs_b": str(int(overlap.rows[b])),
                "shared": str(int(overlap.shared[a, b])),
            })  # fmt: skip
    return rows


OVERLAP_PAIR_COLUMNS = ("budget", "week", "channel_a", "channel_b", "pairs_a", "pairs_b", "shared")
OVERLAP_CHANNEL_COLUMNS = (
    "budget", "channel", "quota", "rows_per_query", "unique_rows_per_query", "recall_alone",
    "unique_recall", "union_pairs_per_query", "channels_per_pair",
)  # fmt: skip


def overlap_channel_rows(
    budget: int, quotas: Quotas, overlap: WeekOverlap, queries: int, channels: Sequence[str]
) -> list[dict[str, str]]:
    """union_overlap_channels.csv rows of one budget, pooled over the weeks."""
    per_pair = overlap.channel_sum / overlap.union_pairs if overlap.union_pairs else float("nan")
    return [
        {
            "budget": str(budget),
            "channel": channel,
            "quota": str(quotas.get(channel, 0)),
            # float() first: repr of a numpy scalar is "np.float64(...)", not a number.
            "rows_per_query": repr(float(overlap.rows[c]) / queries),
            "unique_rows_per_query": repr(float(overlap.unique_rows[c]) / queries),
            "recall_alone": repr(float(overlap.hits[c]) / queries),
            "unique_recall": repr(float(overlap.unique_hits[c]) / queries),
            "union_pairs_per_query": repr(overlap.union_pairs / queries),
            "channels_per_pair": repr(per_pair),
        }  # fmt: skip
        for c, channel in enumerate(channels)
    ]


def sum_overlaps(parts: Sequence[WeekOverlap]) -> WeekOverlap:
    """The weeks' overlaps added up."""
    return WeekOverlap(
        rows=np.sum([part.rows for part in parts], axis=0),
        unique_rows=np.sum([part.unique_rows for part in parts], axis=0),
        hits=np.sum([part.hits for part in parts], axis=0),
        unique_hits=np.sum([part.unique_hits for part in parts], axis=0),
        shared=np.sum([part.shared for part in parts], axis=0),
        union_pairs=sum(part.union_pairs for part in parts),
        channel_sum=sum(part.channel_sum for part in parts),
    )
