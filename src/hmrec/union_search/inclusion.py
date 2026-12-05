"""Leave one out, inclusion and add one in, at each budget (v2-s2-m3; docs/proposal.md §5.6).

For every budget B of the curve (the last step of the twelve-channel allocation not above B):

    leave one out   for each of the twelve channels, the allocation run again without it,
                    to the same budget (its own last step not above B)
    inclusion       a channel of R7-R12 stays if the union with it is, against the union
                    without it, at least min_relative higher in union recall (pooled) and
                    higher in at least min_weeks weeks; R7 and R11 also stay if they are that
                    much higher on their slice (the user's decision 3 of 2026-12-04: R7 the
                    new-article labels, R11 the customers without history). R1-R6 are reported
                    and never dropped.
    proposed        if a channel fails, the allocation of that budget without every failed
                    channel
    add one in      from R1-R6 allocated to B, add the channel of R7-R12 whose allocation with
                    the channels so far reaches the highest union recall at B; repeat

Every allocation of a set of channels runs once, to every budget at once (cached by its set).

This module imports neither torch nor lightgbm.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from hmrec.union_search.allocate import (
    AllocationPath,
    BandIndex,
    PathPoint,
    UnionData,
    UnionValues,
    run_allocation,
)
from hmrec.union_search.settings import UnionSettings

RECALL = "recall"


@dataclass(frozen=True)
class Verdict:
    """One union against another on one measure.

    Attributes:
        measure: "recall", "new_article" or "no_history".
        value, reference: The two pooled values.
        relative: value / reference - 1 (NaN for a reference of 0).
        weeks_higher: Weeks in which the value is strictly higher.
        passes: relative >= min_relative and weeks_higher >= min_weeks.
    """

    measure: str
    value: float
    reference: float
    relative: float
    weeks_higher: int
    passes: bool


def measure_of(values: UnionValues, measure: str) -> tuple[float, tuple[float, ...]]:
    """(pooled, weekly) of one measure of a union."""
    return getattr(values, measure), getattr(values, f"{measure}_weekly")


def verdict(
    values: UnionValues, reference: UnionValues, measure: str, rule: tuple[float, int]
) -> Verdict:
    """The union against the reference on a measure, by the rule (min_relative, min_weeks)."""
    value, weekly = measure_of(values, measure)
    base, base_weekly = measure_of(reference, measure)
    relative = value / base - 1.0 if base else math.nan
    higher = sum(v > b for v, b in zip(weekly, base_weekly, strict=True))
    passes = relative >= rule[0] and higher >= rule[1]
    return Verdict(measure, value, base, relative, higher, passes)


@dataclass(frozen=True)
class Inclusion:
    """One channel of a budget's union, left out.

    Attributes:
        channel: The channel.
        without: The allocation without it at the budget (None if its start is above it).
        by_rule: The union with it against without it, on union recall.
        by_slice: The same on its slice (R7 and R11 only).
        decided: True for R7-R12 (a v1 channel is reported and never dropped).
        stays: The channel stays in the union of this budget.
    """

    channel: str
    without: PathPoint | None
    by_rule: Verdict | None
    by_slice: Verdict | None
    decided: bool
    stays: bool


class Allocations:
    """Every allocation the search needs, each run once and cached by its set of channels."""

    def __init__(
        self,
        data: UnionData,
        index: BandIndex,
        budgets: Sequence[int],
        stop_above: float | None = None,
    ) -> None:
        """Keep the material, the index, the budgets every run is read at and its stop.

        stop_above: None runs every allocation to every channel's maximum (the first run of
        part A); the second run stops each above its largest budget (run_allocation).
        """
        self.data, self.index, self.budgets = data, index, list(budgets)
        self.stop_above = stop_above
        self.runs: dict[frozenset[str], AllocationPath] = {}

    def path(self, channels: Sequence[str]) -> AllocationPath:
        """The allocation of these channels (ordered as the union), read at every budget."""
        key = frozenset(channels)
        if key not in self.runs:
            ordered = [name for name in self.data.bands.channels if name in key]
            self.runs[key] = run_allocation(
                self.data, self.index, ordered, self.budgets, self.stop_above
            )
        return self.runs[key]

    def at(self, channels: Sequence[str], budget: int) -> PathPoint | None:
        """The allocation's last point not above the budget (None if its start is above)."""
        return self.path(channels).at_budgets.get(budget)


def require_values(point: PathPoint) -> UnionValues:
    """The values of a point read at a budget (they are always computed there)."""
    if point.values is None:
        raise ValueError(f"step {point.step} has no values")
    return point.values


def include(
    settings: UnionSettings, allocations: Allocations, main: PathPoint, budget: int
) -> list[Inclusion]:
    """Leave each channel out at the budget, and decide R7-R12 (see the module docstring)."""
    rule = (settings.min_relative, settings.min_weeks)
    with_values = require_values(main)
    rows = []
    for channel in settings.channel_names:
        others = [name for name in settings.channel_names if name != channel]
        without = allocations.at(others, budget)
        decided = channel in settings.inclusion_candidates
        if without is None:
            rows.append(Inclusion(channel, None, None, None, decided, True))
            continue
        by_rule = verdict(with_values, require_values(without), RECALL, rule)
        slice_name = settings.slice_channels.get(channel)
        by_slice = (
            verdict(with_values, require_values(without), slice_name, rule) if slice_name else None
        )
        passes = by_rule.passes or (by_slice is not None and by_slice.passes)
        rows.append(Inclusion(channel, without, by_rule, by_slice, decided, passes or not decided))
    return rows


def proposed(
    settings: UnionSettings, allocations: Allocations, inclusions: list[Inclusion], budget: int
) -> tuple[tuple[str, ...], PathPoint | None]:
    """(the failed channels, the allocation without them at the budget); (), None if none."""
    failed = tuple(item.channel for item in inclusions if not item.stays)
    if not failed:
        return (), None
    kept = [name for name in settings.channel_names if name not in failed]
    return failed, allocations.at(kept, budget)


def add_one_in(
    settings: UnionSettings, allocations: Allocations, budget: int
) -> list[tuple[str, PathPoint]]:
    """The cumulative unions from R1-R6, adding the best channel of R7-R12 each time.

    Returns:
        ("", R1-R6's point) first, then (channel added, the point with it), in order.
        A set whose start is above the budget is skipped.
    """
    current = list(settings.add_one_in_base)
    base = allocations.at(current, budget)
    if base is None:
        return []
    steps = [("", base)]
    remaining = [name for name in settings.inclusion_candidates if name not in current]
    while remaining:
        scored = []
        for channel in remaining:
            point = allocations.at([*current, channel], budget)
            if point is not None:
                scored.append((require_values(point).recall, channel, point))
        if not scored:
            break
        # The highest union recall; a tie goes to the earlier channel of the union.
        top = max(value for value, _, _ in scored)
        _, channel, point = next(item for item in scored if item[0] == top)
        steps.append((channel, point))
        current.append(channel)
        remaining.remove(channel)
    return steps
