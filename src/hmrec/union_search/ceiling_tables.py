"""The rows of the union tables of part A's second run (v2-s2-m3; docs/proposal.md §5.6).

The first run's row builders (hmrec.union_search.tables) are used as they are; this module adds
what the second run reports besides them:

    ceiling_curve.csv      the first run's curve columns plus gain_per_100: the step's union
                           recall gained per 100 added candidates per query (its gain x 100;
                           for the first run's step 21, R12, 0.0261)
    ceiling_reach.csv      each channel: the step at which it reached its ceiling, if any, and
                           its gain per 100 at that step
    single_vs_union.csv    Table 2: at each budget, R6 alone and R12 alone at K = B, every
                           channel but R6 allocated to B, and all twelve (the curve) at B
    ceiling_channels.csv   for the curve's union AND the proposed union at each decided budget:
                           per channel its quota, rows, rows no other channel returns, its
                           recall alone, the recall of the labels only it returns, and the share
                           of its rows that R6 also returns

An RRF Recall@300 that is not measured for a union (the curve's steps between the budgets,
leave one out) is written empty (RrfTable).

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hmrec.union_search.allocate import PathPoint, UnionValues
from hmrec.union_search.settings import Quotas
from hmrec.union_search.tables import (
    RrfValues,
    WeekOverlap,
    point_columns,
    point_fields,
    quota_columns,
    quota_fields,
    value_columns,
    value_fields,
)

ALONE, WITHOUT, ALL = "alone", "without", "all"


class RrfTable(dict[tuple[int, ...], RrfValues | None]):
    """Quota key -> RRF Recall@300 (pooled, weekly); None for a union not measured."""

    def __missing__(self, key: tuple[int, ...]) -> None:
        """A union whose RRF order was not measured."""
        return None


def gain_field(point: PathPoint) -> str:
    """The step's gain per 100 added candidates per query ("" at the start or a free step)."""
    return "" if point.gain is None else repr(point.gain * 100.0)


def curve_columns(channels: Sequence[str], weeks: Sequence[str]) -> tuple[str, ...]:
    """The columns of ceiling_curve.csv."""
    return ("channel", "gain_per_100", *point_columns(channels, weeks))


def curve_rows(
    points: Sequence[PathPoint], rrf: RrfTable, channels: Sequence[str], weeks: Sequence[str]
) -> list[dict[str, str]]:
    """ceiling_curve.csv: one row per step (the channel the step went to, its gain)."""
    return [
        {
            "channel": point.channel,
            "gain_per_100": gain_field(point),
            **point_fields(point, rrf, channels, weeks),
        }
        for point in points
    ]


REACH_COLUMNS = ("channel", "ceiling", "reached", "step", "gain_per_100", "last_quota")


def reach_rows(
    points: Sequence[PathPoint], channels: Sequence[str], ceilings: Mapping[str, int]
) -> list[dict[str, str]]:
    """ceiling_reach.csv: when each channel reached its ceiling in the curve, if it did."""
    rows = []
    last = points[-1].quotas
    for channel in channels:
        ceiling = ceilings[channel]
        first = next((point for point in points if point.quotas.get(channel, 0) >= ceiling), None)
        reached = first is not None
        rows.append({
            "channel": channel, "ceiling": str(ceiling), "reached": "yes" if reached else "no",
            "step": "" if first is None else str(first.step),
            "gain_per_100": "" if first is None else gain_field(first),
            "last_quota": str(last.get(channel, 0)),
        })  # fmt: skip
    return rows


@dataclass(frozen=True)
class SingleRow:
    """One row of Table 2.

    Attributes:
        budget: B.
        kind: ALONE (one channel at K = B), WITHOUT (every channel but one, allocated to B) or
            ALL (the curve at B).
        channel: The channel alone or left out ("" for ALL).
        step: The allocation's step ("" for ALONE).
        quotas: The union's quotas.
        values: Its values.
        rrf: Its RRF Recall@300 (pooled, weekly).
    """

    budget: int
    kind: str
    channel: str
    step: str
    quotas: Quotas
    values: UnionValues
    rrf: RrfValues | None


def single_columns(channels: Sequence[str], weeks: Sequence[str]) -> tuple[str, ...]:
    """The columns of single_vs_union.csv."""
    head = ("budget", "kind", "channel", "step")
    return (*head, *quota_columns(channels), *value_columns(weeks))


def single_rows(
    rows: Sequence[SingleRow], channels: Sequence[str], weeks: Sequence[str]
) -> list[dict[str, str]]:
    """single_vs_union.csv rows."""
    return [
        {
            "budget": str(row.budget),
            "kind": row.kind,
            "channel": row.channel,
            "step": row.step,
            **quota_fields(channels, row.quotas),
            **value_fields(row.values, row.rrf, weeks),
        }  # fmt: skip
        for row in rows
    ]


CHANNEL_COLUMNS = (
    "budget", "union", "channel", "quota", "rows_per_query", "unique_rows_per_query",
    "recall_alone", "unique_recall", "shared_with_r6_share", "union_pairs_per_query",
    "channels_per_pair",
)  # fmt: skip


def channel_rows(
    labels: tuple[int, str],
    quotas: Quotas,
    overlap: WeekOverlap,
    queries: int,
    channels: Sequence[str],
) -> list[dict[str, str]]:
    """ceiling_channels.csv rows of one union (labels: its budget and "curve" or "proposed")."""
    budget, union = labels
    r6 = channels.index("r6_twotower")
    per_pair = float(overlap.channel_sum) / overlap.union_pairs if overlap.union_pairs else 0.0
    rows = []
    for column, channel in enumerate(channels):
        own = float(overlap.rows[column])
        rows.append({
            "budget": str(budget), "union": union, "channel": channel,
            "quota": str(quotas.get(channel, 0)),
            "rows_per_query": repr(own / queries),
            "unique_rows_per_query": repr(float(overlap.unique_rows[column]) / queries),
            "recall_alone": repr(float(overlap.hits[column]) / queries),
            "unique_recall": repr(float(overlap.unique_hits[column]) / queries),
            "shared_with_r6_share": repr(float(overlap.shared[column, r6]) / own) if own else "",
            "union_pairs_per_query": repr(float(overlap.union_pairs) / queries),
            "channels_per_pair": repr(per_pair),
        })  # fmt: skip
    return rows
