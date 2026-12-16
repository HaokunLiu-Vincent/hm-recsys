"""The readings and the predictions of v2-s5-m3, applied by the config (docs/proposal.md §5.16).

Fixed in configs/v2/depth_followup.yaml before any result, and applied here, not by judgement.
d = (the depth-1,500 value) / (the control's value) - 1, on MAP@12 pooled by query; a week is
higher when its 1,500 value is strictly above the control's in that week.

    "depth 1,500 helps"      d >= +1% and higher in at least 3 of the 4 weeks
    "depth 1,500 hurts"      d <= -1%
    "no detectable effect"   otherwise; a d of +1% or more that is higher in fewer than 3 weeks
                             is named so (the user's point 1 of 2026-12-16)

On V1-V4 the statistic is the mean of the three seeds' pooled values against the mean of the
control's three, and a week's value the mean of the three seeds in that week; on T1-T4 it is seed
42's. The yardstick for noise (S2-f1's seed spread on V1-V4) is reported next to every d and
changes no reading. A prediction is "inside", "below" or "above" its range.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hmrec.depth_followup.settings import Readings

INSIDE, BELOW, ABOVE = "inside", "below", "above"
NOT_CONSISTENT = " (d >= +1%, but higher in fewer than {weeks} weeks)"


@dataclass(frozen=True)
class Comparison:
    """One statistic against the control.

    Attributes:
        measured: The depth-1,500 value (pooled).
        control: The control's value (pooled).
        measured_weeks: Week -> the depth-1,500 value of the week.
        control_weeks: Week -> the control's value of the week.
    """

    measured: float
    control: float
    measured_weeks: Mapping[str, float]
    control_weeks: Mapping[str, float]

    @property
    def difference(self) -> float:
        """The relative difference d = measured / control - 1."""
        return self.measured / self.control - 1.0

    @property
    def weeks_higher(self) -> int:
        """The weeks whose depth-1,500 value is strictly above the control's."""
        return sum(self.measured_weeks[week] > self.control_weeks[week]
                   for week in self.control_weeks)  # fmt: skip


def mean(values: Sequence[float]) -> float:
    """The arithmetic mean.

    Raises:
        ValueError: For no values.
    """
    if not values:
        raise ValueError("the mean of no values")
    return sum(values) / len(values)


def read_effect(readings: Readings, comparison: Comparison) -> str:
    """The reading of one comparison (see the module docstring)."""
    difference, higher = comparison.difference, comparison.weeks_higher
    if difference >= readings.helps_at_least and higher >= readings.weeks_higher_at_least:
        return readings.texts["helps"]
    if difference <= readings.hurts_at_most:
        return readings.texts["hurts"]
    if difference >= readings.helps_at_least:
        return readings.texts["otherwise"] + NOT_CONSISTENT.format(
            weeks=readings.weeks_higher_at_least
        )
    return readings.texts["otherwise"]


def place(difference: float, interval: tuple[float, float]) -> str:
    """Where a measured d lies against a predicted range [low, high]."""
    low, high = interval
    if difference < low:
        return BELOW
    if difference > high:
        return ABOVE
    return INSIDE


def reading_row(
    kind: str, name: str, statistic: str, comparison: Comparison, verdict: tuple[str, str, float]
) -> dict[str, str]:
    """One row of depth_readings (verdict: the range's text, the verdict, the yardstick)."""
    interval, text, yardstick = verdict
    return {"kind": kind, "name": name, "statistic": statistic,
            "measured": repr(comparison.measured), "control": repr(comparison.control),
            "difference": repr(comparison.difference),
            "weeks_higher": str(comparison.weeks_higher), "range": interval,
            "noise_yardstick": repr(yardstick), "verdict": text}  # fmt: skip


def readings_rows(
    readings: Readings,
    predictions: Mapping[str, tuple[float, float]],
    phase: str,
    comparisons: Mapping[str, Comparison],
) -> list[dict[str, str]]:
    """The reading and the two predictions of one target set (phase "V" or "T").

    Args:
        readings: The config's readings.
        predictions: The config's predictions ("V_pooled", "V_new_article", ...).
        phase: "V" or "T".
        comparisons: "all" and "new_article" -> the comparison of that slice.
    """
    statistic = ("the mean of the three seeds' pooled MAP@12" if phase == "V"
                 else "seed 42's pooled MAP@12")  # fmt: skip
    yardstick = readings.noise_yardstick
    overall = comparisons["all"]
    rows = [reading_row("reading", f"depth 1,500 on {phase}1-{phase}4", statistic, overall,
                        ("", read_effect(readings, overall), yardstick))]  # fmt: skip
    for key, slice_name in ((f"{phase}_pooled", "all"), (f"{phase}_new_article", "new_article")):
        interval = predictions[key]
        comparison = comparisons[slice_name]
        verdict = place(comparison.difference, interval)
        rows.append(reading_row("prediction", key, f"{statistic}, slice {slice_name}",
                                comparison, (f"[{interval[0]}, {interval[1]}]", verdict,
                                             yardstick)))  # fmt: skip
    return rows
