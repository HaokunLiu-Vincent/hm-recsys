"""The monitoring of a tick, put together for its two tasks (docs/mlops_v2.md §12; v2-s6-m3).

Each signal's value comes from the module that defines it; this module reads the configs, the
state's own history and the plan, judges every signal by its rule, and writes the rows:

    c2-evaluate   the closed week's labelled signals (hmrec.tick_v2.monitoring, and the strength of
                  the score sources, hmrec.tick_v2.score_signals), judged against T1-T3's table or
                  the kept weeks' strengths and the state's earlier ticks (hmrec.tick_v2.rules); one
                  quality_alert line per labelled flag in its third consecutive week
    o8-publish    the week's signals (monitoring, hmrec.tick_v2.signals), judged against the state's
                  earlier ticks of the same mode; the cost flags against the plan (tick_cost above
                  the worst case); the score sources' against their committed limits, with one
                  score_source_flag line per flag

A task's rows are one write (docs/mlops_v2.md §6.6). This module imports neither torch nor
lightgbm.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from hmrec.tick_v2.alerts import SCORE_SOURCE_FLAG, TICK_COST, emit_tick_alert
from hmrec.tick_v2.guard import TickPlan
from hmrec.tick_v2.job import TaskContext
from hmrec.tick_v2.monitoring import Signal, labelled_signals, same_week_signals, write_signals
from hmrec.tick_v2.records import read_json, task_rows, utc_now
from hmrec.tick_v2.rules import (
    ALERT,
    FLAG,
    earlier_weeks,
    emit_quality_alerts,
    judged,
    read_rules,
)
from hmrec.tick_v2.score_limits import read_limits
from hmrec.tick_v2.score_signals import score_signals, strength_signals, week_before
from hmrec.tick_v2.score_sources import read_definitions
from hmrec.tick_v2.settings import BUYERS
from hmrec.tick_v2.signals import cost_signals, full_week_signals, generation_signals, plan_of
from hmrec.tick_v2.view import TickView

TRAINING_TASKS = {"prerank": "o2-prerank", "lightgbm": "o3-lgb"}


def monitoring_rules(context: TaskContext) -> dict[str, Any]:
    """configs/v2/tick_monitoring.yaml, parsed."""
    return yaml.safe_load(context.project.tick_monitoring_config_file.read_text(encoding="utf-8"))


def tick_fields(context: TaskContext, plan: TickPlan) -> dict[str, str | int]:
    """What an alert line says of the tick."""
    return {"anchor": plan.plain()["anchor"], "attempt": plan.attempt, "run": context.identity.run}


def record(context: TaskContext, plan: TickPlan, mode: str, signals: Sequence[Signal]) -> None:
    """The signals' rows of monitoring.csv, in one write."""
    tick = {"anchor": plan.plain()["anchor"], "week": plan.week, "mode": mode}
    write_signals(context.state.results, tick, signals, utc_now())


# ---------------------------------------------------------------- c2-evaluate


def closed_week_signals(
    context: TaskContext,
    plan: TickPlan,
    rows: Sequence[Mapping[str, str]],
    release: tuple[str, bool],
) -> list[Signal]:
    """The closed week's signals, judged, recorded, and their alerts written.

    The closed week's labels are its buyers' in both modes, so the rows' mode is "buyers".

    Args:
        context: The task's context.
        plan: guard's plan.
        rows: c2-evaluate's values.
        release: The closed week's release (the order it served, whether it was published).

    Raises:
        ValueError: If the plan has no tick.
    """
    if plan.anchor is None:
        raise ValueError("the closed week's signals exist only inside a tick")
    raw = monitoring_rules(context)
    definitions = read_definitions(context.project)
    source = raw["history_sources"]["orders_and_stages"]
    table = context.project.project_root / str(source["table"])
    signals = [
        *labelled_signals(rows, table, [str(week) for week in source["weeks"]], release),
        *strength_signals(rows, read_limits(context.project, definitions)),
    ]
    past = earlier_weeks(context.state.results, BUYERS, plan.anchor)
    signals = judged(signals, past, read_rules(raw, definitions.strength_drop))
    record(context, plan, BUYERS, signals)
    emit_quality_alerts(signals, tick_fields(context, plan))
    return signals


# ---------------------------------------------------------------- o8-publish


def machine_prices(context: TaskContext, view: TickView) -> dict[str, float]:
    """USD per hour of the tick's two machines ("cpu", "gpu"; configs/v2/cloud.yaml).

    The GPU machine is the n1 machine type plus its accelerator.

    Raises:
        ValueError: If a price is not read.
    """
    machines = context.settings.raw["machines"]
    cpu = view.prices.prices[str(machines["cpu"]["machine_type"])].usd_per_hour
    gpu = view.prices.prices[str(machines["gpu"]["machine_type"])].usd_per_hour
    accelerator = view.prices.accelerators[str(machines["gpu"]["accelerator"])].usd_per_hour
    if cpu is None or gpu is None or accelerator is None:
        raise ValueError("configs/v2/cloud.yaml holds no price of the tick's machines")
    return {"cpu": cpu, "gpu": gpu + accelerator}


def tick_costs(context: TaskContext, view: TickView, plan: TickPlan) -> list[Signal]:
    """A full-customer tick's cost flags; the alert tick_cost above its worst case."""
    settings = context.settings
    listed = settings.state(context.state_name).customers
    prices = machine_prices(context, view)
    cost_plan = plan_of(settings.raw, listed, plan.week, prices, settings.tasks)
    attempt = (str(plan.plain()["anchor"]), plan.attempt)
    signals, alert = cost_signals(task_rows(context.state.results), attempt, cost_plan)
    if alert:
        message = f"the tick at {attempt[0]} costs more than its worst case so far"
        emit_tick_alert(TICK_COST, message, tick_fields(context, plan))
    return signals


def source_signals(
    context: TaskContext, view: TickView, plan: TickPlan, shards: Sequence[str]
) -> list[Signal]:
    """The score sources' same-week signals, judged by the committed limits (part D).

    A flag of theirs writes its alert line here, before the publication, so that a person hears of
    a broken update in its own week. It blocks nothing: the release is published or refused by its
    checks alone.
    """
    if plan.anchor is None:
        raise ValueError("the score sources' signals exist only inside a tick")
    settings, state = context.settings, context.settings.state(context.state_name)
    definitions = read_definitions(context.project)
    closed = settings.shards_of(state.name, view.settings.windows[plan.week][-1])
    training = {
        model: read_json(context.state.task_file(plan.anchor, plan.attempt, task))
        for model, task in TRAINING_TASKS.items()
    }
    every = state.mode != BUYERS and settings.customer_list(state.name).frozen is None
    rules = (definitions, read_limits(context.project, definitions), every)
    signals = score_signals(view, shards, week_before(view, closed), training, rules)
    return alerted_flags(signals, tick_fields(context, plan))


def alerted_flags(signals: Sequence[Signal], fields: Mapping[str, str | int]) -> list[Signal]:
    """The signals, with one score_source_flag line written for each that raised a flag.

    A flagged signal's row then says "alert score_source_flag: flag: ...", as a quality_alert's
    does. Only the update's signals and the PSI come here with a flag: the gain has no limit, and
    the strength is c2-evaluate's (its alert is quality_alert, in the third week).

    Args:
        signals: The score sources' judged signals.
        fields: The tick (anchor, attempt, run).
    """
    told = []
    for signal in signals:
        if not signal.raised.startswith(FLAG):
            told.append(signal)
            continue
        # A broken update can give NaN, and a log line may hold numbers only: NaN goes as text.
        value = signal.value if math.isfinite(signal.value) else str(signal.value)
        emit_tick_alert(
            SCORE_SOURCE_FLAG,
            f"score source signal {signal.name}: {signal.raised}",
            {**fields, "signal": signal.name, "value": value},
        )
        told.append(replace(signal, raised=f"{ALERT} {SCORE_SOURCE_FLAG}: {signal.raised}"))
    return told


def open_week_signals(
    context: TaskContext,
    view: TickView,
    plan: TickPlan,
    shards: Sequence[str],
    served: pl.DataFrame,
) -> list[Signal]:
    """Every signal of the week the tick opens, judged (written after the publication).

    Both modes: monitoring's, candidates per query, each channel's rows per query, the score
    sources'. Full-customer mode also: the wide columns, the popularity, the new articles', the
    customers without history, and the cost flags.

    Args:
        context: The task's context.
        view: The tick's view.
        plan: guard's plan.
        shards: Every shard of the tick.
        served: The served order's rows.

    Raises:
        ValueError: If the plan has no tick.
    """
    if plan.anchor is None:
        raise ValueError("the open week's signals exist only inside a tick")
    mode = context.settings.state(context.state_name).mode
    raw = monitoring_rules(context)
    signals = same_week_signals(view, shards, served)
    costs: list[Signal] = []
    if mode == BUYERS:
        signals += generation_signals(view, shards, served["query_id"].n_unique())
    else:
        popular = raw["same_week"]["popularity"]
        window = (int(popular["days"]), int(popular["top"]))
        signals += full_week_signals(view, shards, served, window)
        costs = tick_costs(context, view, plan)
    past = earlier_weeks(context.state.results, mode, plan.anchor)
    rules = read_rules(raw, read_definitions(context.project).strength_drop)
    # The cost flags and the score sources' signals come judged: by the plan, by fixed limits.
    return [*judged(signals, past, rules), *costs, *source_signals(context, view, plan, shards)]


def values_file(state_root: Path) -> Path:
    """{work state}/results/tick_values.csv: c2-evaluate's values."""
    return state_root / "results" / "tick_values.csv"
