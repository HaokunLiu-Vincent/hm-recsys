"""What a signal raises: configs/v2/tick_monitoring.yaml's rules against its history (v2-s6-m3).

m1 and m2 wrote every signal's value and raised nothing, because no signal had a history: the rules
of the config existed, and no code applied them. This module applies them, unchanged:

    history    the state's own earlier ticks (results/monitoring.csv): the same layer, signal and
               mode, one value per earlier anchor (its latest row: an anchor can have several
               attempts), the last 4 of them. A labelled signal of m1's table (orders and stages)
               starts with that table's weeks, T1-T3. With fewer than 4 weeks a signal records its
               value and raises nothing
    same week  a wide column's missing rate       more than 0.05 (absolute) from the mean: a flag
               a wide column's mean, a score mean more than 50% from the mean: a flag
               an output signal                   more than 25% from the mean: a flag
    one week   a channel's recall at its quota, the union's at 800, the panel's at 300: more than
    late       10% below the mean: a flag
               a score source's strength (v2-s6-m3, part D): the channel rule, its number in
               configs/v2/score_sources.yaml
               served above RRF; the blend above the LightGBM arm where the closed week's release
               served the blend: judged without a history
               a labelled flag raised in 3 consecutive weeks: the alert quality_alert (its row, and
               one structured line)

"queries", MAP@12 of every order and the hit value are recorded only. A value or a mean that is not
a number raises nothing here (an empty column shows in its missing rate). The score sources'
same-week signals are not judged here: their limits are fixed ones, computed once from a longer
history (hmrec.tick_v2.score_limits).

This module imports only the standard library, hmrec.csv_records, hmrec.structured_logs and the
tick's plain modules.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

from hmrec.csv_records import read_rows
from hmrec.structured_logs import QUALITY_ALERT, emit_alert
from hmrec.tick_v2.monitoring import (
    LABELLED,
    MONITORING_COLUMNS,
    MONITORING_TABLE,
    NOTHING,
    SAME_WEEK,
    Signal,
    mean_of,
)

FLAG, ALERT = "flag", "alert"
MISSING_RATE, WIDE_MEAN = "wide_missing_rate:", "wide_mean:"
SCORE_MEANS = ("lightgbm_score_mean", "dcnv2_score_mean")
OUTPUT_SIGNALS = (
    "candidates_per_query_800",
    "popularity_share",
    "served_distinct_articles",
    "new_article_share",
    "no_history_share",
    "arms_agreement",
)
CHANNEL_ROWS = "rows_per_query:"
CHANNEL_RECALL = "channel:"
STRENGTH = "strength:"
UNION_RECALL, PANEL_RECALL = "stage:union_recall_800", "stage:panel_recall_300"


@dataclass(frozen=True)
class Rules:
    """The numbers that judge a signal against the mean of its last weeks.

    All of configs/v2/tick_monitoring.yaml, but strength_drop (configs/v2/score_sources.yaml).

    Attributes:
        history_weeks: How many earlier weeks the mean is over (4).
        missing_rate_change: A wide column's missing rate, absolute (0.05).
        wide_mean_change: A wide column's mean, relative (0.50).
        score_mean_change: An arm's score mean, relative (0.50).
        output_change: An output signal, relative (0.25).
        channel_drop: A channel's recall, relative, below the mean (0.10).
        union_drop: The union's recall at 800, the same way (0.10).
        panel_drop: The panel's recall at 300, the same way (0.10).
        alert_weeks: Consecutive weeks of a labelled flag that raise quality_alert (3).
        strength_drop: A score source's Recall@300 alone, the same way (0.10).
    """

    history_weeks: int
    missing_rate_change: float
    wide_mean_change: float
    score_mean_change: float
    output_change: float
    channel_drop: float
    union_drop: float
    panel_drop: float
    alert_weeks: int
    strength_drop: float


def read_rules(raw: Mapping[str, Any], strength_drop: float) -> Rules:
    """The rules of the parsed configs/v2/tick_monitoring.yaml, and the strength's."""
    same_week, labelled = raw["same_week"], raw["labelled"]
    return Rules(
        int(raw["history_weeks"]),
        float(same_week["wide_column_missing_rate_max_change"]),
        float(same_week["wide_column_mean_max_relative_change"]),
        float(same_week["score_mean_max_relative_change"]),
        float(same_week["output_signal_max_relative_change"]),
        float(labelled["channel_recall_max_relative_drop"]),
        float(labelled["union_recall_800_max_relative_drop"]),
        float(labelled["panel_recall_300_max_relative_drop"]),
        int(labelled["consecutive_weeks_for_alert"]),
        strength_drop,
    )


# ---------------------------------------------------------------- the history


@dataclass(frozen=True)
class PastWeek:
    """A signal's latest row of an earlier tick of the state.

    Attributes:
        anchor: The earlier tick's anchor.
        value: The signal's value then.
        raised: What it raised then.
    """

    anchor: date
    value: float
    raised: str


Past = dict[tuple[str, str], list[PastWeek]]


def earlier_weeks(results: Path, mode: str, anchor: date) -> Past:
    """(layer, signal) -> its rows of the state's ticks before `anchor`, oldest first.

    Args:
        results: The pipeline state's results folder.
        mode: The rows' mode: full-customer weeks and buyers weeks are different populations and
            never each other's history.
        anchor: The tick's anchor. Rows of the same anchor (an earlier attempt) are not history.
    """
    latest: dict[tuple[str, str], dict[date, PastWeek]] = {}
    for row in read_rows(results / MONITORING_TABLE, MONITORING_COLUMNS):
        week = date.fromisoformat(row["anchor"])
        if row["mode"] != mode or week >= anchor:
            continue
        # Rows are in the order they were written, so an anchor's last attempt wins.
        past = PastWeek(week, float(row["value"]), row["raised"])
        latest.setdefault((row["layer"], row["signal"]), {})[week] = past
    return {key: [weeks[week] for week in sorted(weeks)] for key, weeks in latest.items()}


def with_history(signals: Sequence[Signal], past: Past, history_weeks: int) -> list[Signal]:
    """Each signal with its last `history_weeks` values: those it holds, then the state's."""
    filled = []
    for signal in signals:
        own = tuple(week.value for week in past.get((signal.layer, signal.name), []))
        filled.append(replace(signal, history=(*signal.history, *own)[-history_weeks:]))
    return filled


# ---------------------------------------------------------------- the rules


def far_from(value: float, mean: float, share: float) -> str:
    """The flag of a value more than `share` away from the mean, relative; else NOTHING."""
    if mean == 0:
        return NOTHING if value == 0 else f"{FLAG}: {value:.6g}, where the mean is 0"
    change = (value - mean) / abs(mean)
    if abs(change) <= share:
        return NOTHING
    return f"{FLAG}: {change:+.1%} from the mean {mean:.6g} (more than {share:.0%})"


def below(value: float, mean: float, share: float) -> str:
    """The flag of a value more than `share` below the mean, relative; else NOTHING."""
    if mean <= 0 or value >= mean * (1.0 - share):
        return NOTHING
    return (
        f"{FLAG}: {value / mean - 1.0:+.1%} from the mean {mean:.6g} (more than {share:.0%} below)"
    )


def raised_against(signal: Signal, mean: float, rules: Rules) -> str:
    """What the signal's rule raises against the mean of its history (NOTHING without a rule)."""
    name, value = signal.name, signal.value
    if name.startswith(MISSING_RATE):
        change = value - mean
        if abs(change) <= rules.missing_rate_change:
            return NOTHING
        limit = rules.missing_rate_change
        return f"{FLAG}: {change:+.4f} from the mean {mean:.6g} (more than {limit})"
    if name.startswith(WIDE_MEAN):
        return far_from(value, mean, rules.wide_mean_change)
    if name in SCORE_MEANS:
        return far_from(value, mean, rules.score_mean_change)
    if name in OUTPUT_SIGNALS or name.startswith(CHANNEL_ROWS):
        return far_from(value, mean, rules.output_change)
    if name.startswith(CHANNEL_RECALL):
        return below(value, mean, rules.channel_drop)
    if name.startswith(STRENGTH):
        return below(value, mean, rules.strength_drop)
    if name == UNION_RECALL:
        return below(value, mean, rules.union_drop)
    if name == PANEL_RECALL:
        return below(value, mean, rules.panel_drop)
    return NOTHING


def consecutive(signal: Signal, past: Past) -> int:
    """Weeks in a row the signal's flag was raised, this week included (0 if it is not raised)."""
    if signal.raised == NOTHING:
        return 0
    count = 1
    for week in reversed(past.get((signal.layer, signal.name), [])):
        if not week.raised.startswith((FLAG, ALERT)):
            break
        count += 1
    return count


def judged(signals: Sequence[Signal], past: Past, rules: Rules) -> list[Signal]:
    """The signals with their history and what each raises (see the module docstring).

    A signal that already raises something (a flag that needs no history) keeps it. A labelled flag
    in its `alert_weeks`-th consecutive week becomes the alert quality_alert.
    """
    result = []
    for signal in with_history(signals, past, rules.history_weeks):
        judge = signal.raised == NOTHING and len(signal.history) >= rules.history_weeks
        mean = mean_of(signal.history)
        if judge and math.isfinite(signal.value) and math.isfinite(mean):
            signal = replace(signal, raised=raised_against(signal, mean, rules))
        weeks = consecutive(signal, past)
        if signal.layer == LABELLED and weeks >= rules.alert_weeks:
            raised = (
                f"{ALERT} {QUALITY_ALERT}: raised in {weeks} consecutive weeks; {signal.raised}"
            )
            signal = replace(signal, raised=raised)
        result.append(signal)
    return result


def emit_quality_alerts(signals: Sequence[Signal], fields: Mapping[str, str | int]) -> int:
    """One structured line per quality_alert among the signals; how many were written.

    Args:
        signals: The judged signals.
        fields: The tick (anchor, attempt, run).
    """
    alerts = [signal for signal in signals if signal.raised.startswith(f"{ALERT} {QUALITY_ALERT}")]
    for signal in alerts:
        emit_alert(
            QUALITY_ALERT,
            f"{signal.layer} signal {signal.name}: {signal.raised}",
            {**fields, "signal": signal.name, "value": signal.value},
        )
    return len(alerts)


def counts(signals: Sequence[Signal]) -> dict[str, int]:
    """How many signals, flags and alerts (the manifest's monitoring field)."""
    return {
        "signals": len(signals),
        "flags": sum(signal.raised.startswith(FLAG) for signal in signals),
        "alerts": sum(signal.raised.startswith(ALERT) for signal in signals),
    }


__all__ = ["LABELLED", "SAME_WEEK", "Rules", "earlier_weeks", "judged", "read_rules"]
