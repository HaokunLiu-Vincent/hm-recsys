"""The monitoring of a tick, put together for c2-evaluate and o8-publish (v2-s6-m3).

A made-up smoke state (configs/v2/tick.yaml, s6m2-smoke) whose T4 release exists, and its K tick
opened by guard. The project root is a copy of the configs and of T1-T3's committed result table,
with limits of its own; the values c2-evaluate computes are stand-ins (their code has its own
tests), everything after them is the task's.
"""

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import polars as pl
import pytest
from tick_v2_example import (
    IDENTITY,
    RUNTIME,
    SETTINGS,
    SMOKE,
    K,
    bucket_root,
    finish_unit,
    pipeline_state,
    state_paths,
    tick_and_publish,
)

from hmrec.cloud_costs import load_v2_cloud_config
from hmrec.csv_records import read_rows
from hmrec.paths import ProjectPaths, get_paths
from hmrec.recall_diagnosis.context import V2Process
from hmrec.tick_v2 import close, job_signals, job_tasks
from hmrec.tick_v2.guard import TickPlan, decide
from hmrec.tick_v2.job import TaskContext
from hmrec.tick_v2.monitoring import (
    MONITORING_COLUMNS,
    MONITORING_TABLE,
    NOTHING,
    SAME_WEEK,
    Signal,
    write_signals,
)
from hmrec.tick_v2.recall_sums import VALUE_COLUMNS, value_row
from hmrec.tick_v2.score_limits import Limits, document, limits_path, write_limits
from hmrec.tick_v2.score_sources import read_definitions
from hmrec.tick_v2.task import InjectedFailure, UnitContext
from hmrec.tick_v2.view import TickView

KEPT = (("V1", 0.20), ("V2", 0.20), ("V3", 0.20), ("V4", 0.20))
FULL = "full-customer"
VALUES = [
    value_row("T4", ("order", "blend", "all"), (10.0, 0.4, 0.040)),
    value_row("T4", ("order", "lightgbm", "all"), (10.0, 0.3, 0.030)),
    value_row("T4", ("order", "rrf", "all"), (10.0, 0.2, 0.020)),
    value_row("T4", ("stage", "union_recall_800", "all"), (10.0, 4.0, 0.40)),
    value_row("T4", ("strength", "seq_dot", "all"), (10.0, 1.5, 0.15)),
    value_row("T4", ("strength", "tt_dot", "all"), (10.0, 1.9, 0.19)),
    value_row("T4", ("hit_value", "blend", "all"), (10.0, 5.0, 5.0)),
]


def project_of(tmp_path: Path) -> ProjectPaths:
    """A project root with the committed configs, T1-T3's table, and made-up limits."""
    real = get_paths()
    paths = replace(real, project_root=tmp_path / "project")
    table = "results/v2_s5_m1/s5m1-eval/final_eval_t.csv"
    for source in (real.tick_monitoring_config_file, real.score_sources_config_file,
                   real.project_root / table):  # fmt: skip
        target = paths.project_root / source.relative_to(real.project_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    limits = Limits({}, {}, {}, "T3", {"seq_dot": KEPT, "tt_dot": KEPT})
    write_limits(limits_path(paths, read_definitions(paths)),
                 document(limits, paths.project_root, []))  # fmt: skip
    return paths


def k_tick(tmp_path: Path) -> tuple[TaskContext, TickPlan]:
    """The K tick's context and plan, after the state's T4 tick was published."""
    tick_and_publish(tmp_path, SETTINGS, SMOKE)
    state = pipeline_state(tmp_path, SMOKE)
    plan = decide(SETTINGS, SMOKE, state, IDENTITY)
    context = TaskContext(project_of(tmp_path), cast(V2Process, None), SETTINGS, SMOKE, state,
                          bucket_root(tmp_path), IDENTITY)  # fmt: skip
    return context, plan


def monitoring(context: TaskContext) -> dict[str, dict[str, str]]:
    """The state's monitoring rows by signal (the last of each)."""
    rows = read_rows(context.state.results / MONITORING_TABLE, MONITORING_COLUMNS)
    return {row["signal"]: row for row in rows}


def alert_lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    """The alert lines written since the last call."""
    lines = [line for line in capsys.readouterr().out.splitlines() if "hmrec_alert" in line]
    return [json.loads(line) for line in lines]


def test_a_second_try_of_c2_evaluate_reads_the_values_and_not_the_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    context, plan = k_tick(tmp_path)
    calls: list[tuple[Any, ...]] = []

    def evaluated(*arguments: Any) -> list[dict[str, str]]:
        calls.append(arguments[1:])
        return VALUES

    monkeypatch.setattr(close, "evaluate_closed_week", evaluated)
    view = cast(TickView, SimpleNamespace(paths=state_paths(tmp_path, plan.work_state)))
    unit = UnitContext(context.state, plan, IDENTITY, "c2-evaluate", "c2-evaluate-1", RUNTIME,
                       "c2-evaluate:values")  # fmt: skip
    with pytest.raises(InjectedFailure):
        job_tasks.evaluate(context, view, unit)
    assert monitoring(context) == {}
    files, facts = job_tasks.evaluate(context, view, replace(unit, fail_task=""))
    # A full-customer week, the order its release served, the four columns and K = 300.
    assert calls == [(True, "blend", (["tt_dot", "seq_dot", "wals_dot", "icf_pair_score"], 300))]
    assert facts["rows"] == len(VALUES)
    table = view.paths.state_root / "results" / "tick_values.csv"
    assert read_rows(table, VALUE_COLUMNS) == VALUES
    assert [entry.key for entry in files] == [f"{plan.work_state}/results/tick_values.csv"]

    rows = monitoring(context)
    # seq_dot alone fell from 0.20 to 0.15 (-25%): the channel rule. tt_dot's 0.19 is 5% below.
    assert rows["strength:seq_dot"]["raised"].startswith("flag: -25.0%")
    assert rows["strength:tt_dot"]["raised"] == NOTHING
    assert rows["strength:seq_dot"]["source"] == "configs/v2/score_sources.yaml"
    assert (rows["strength:seq_dot"]["history_weeks"], rows["strength:seq_dot"]["mean"]) == (
        "4", "0.2")  # fmt: skip
    # T1-T3's table gives the union three weeks, not four: recorded, nothing raised.
    union = rows["stage:union_recall_800"]
    assert (union["history_weeks"], union["raised"], union["mode"]) == ("3", NOTHING, "buyers")
    # A rehearsal release: the blend above LightGBM is recorded; above RRF is judged.
    assert rows["served_beats_rrf"]["raised"] == NOTHING
    # A labelled flag, the strength's too, writes a line only in its third week (quality_alert).
    assert alert_lines(capsys) == []


def test_an_incomplete_table_of_values_is_never_replaced(tmp_path: Path) -> None:
    from hmrec.csv_records import append_rows  # noqa: PLC0415

    table = tmp_path / "results" / "tick_values.csv"
    assert job_tasks.committed_values(table) == []
    append_rows(table, VALUE_COLUMNS, VALUES[:3])
    with pytest.raises(ValueError, match="incomplete"):
        job_tasks.committed_values(table)


def test_the_first_tick_has_no_release_to_evaluate(tmp_path: Path) -> None:
    state = pipeline_state(tmp_path, SMOKE)
    plan = decide(SETTINGS, SMOKE, state, IDENTITY)
    context = TaskContext(get_paths(), cast(V2Process, None), SETTINGS, SMOKE, state,
                          bucket_root(tmp_path), IDENTITY)  # fmt: skip
    with pytest.raises(ValueError, match="no release to evaluate"):
        job_tasks.closed_release(context, plan)


def test_o8_publish_judges_the_week_against_the_states_earlier_ticks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, plan = k_tick(tmp_path)
    earlier = [Signal(SAME_WEEK, "popularity_share", 100.0, (), NOTHING)]
    for anchor in ("2020-08-19", "2020-08-26", "2020-09-02", "2020-09-09"):
        write_signals(context.state.results, {"anchor": anchor, "week": "w", "mode": FULL},
                      earlier, "t")  # fmt: skip
    finish_unit(context.state, plan, "o5-shard-s01")
    week = [Signal(SAME_WEEK, "queries", 1.0, (), NOTHING)]
    full = [Signal(SAME_WEEK, "popularity_share", 10.0, (), NOTHING)]
    # A source's signal comes judged by its fixed limits: the history rules must leave it alone.
    source = [Signal(SAME_WEEK, "psi:seq_dot", 0.5, (0.1,) * 8, "flag: above 0.3", mean=0.1)]
    monkeypatch.setattr(job_signals, "same_week_signals", lambda *_: week)
    monkeypatch.setattr(job_signals, "full_week_signals", lambda *_: full)
    monkeypatch.setattr(job_signals, "source_signals", lambda *_: source)
    prices = load_v2_cloud_config(get_paths().v2_cloud_config_file)
    view = cast(TickView, SimpleNamespace(prices=prices))
    served = pl.DataFrame({"query_id": [1], "article_idx": [2]})
    signals = job_signals.open_week_signals(context, view, plan, ("S01",), served)
    by_name = {signal.name: signal for signal in signals}
    assert by_name["popularity_share"].raised.startswith("flag: -90.0%")
    assert by_name["psi:seq_dot"] is source[0]
    # The unit took 0 s; one run's fee.
    assert by_name["tick_usd_so_far"].value == pytest.approx(0.03)
    assert by_name["minutes:o5-shard-s01"].layer == "cost"
    job_signals.record(context, plan, FULL, signals)
    rows = monitoring(context)
    assert rows["psi:seq_dot"]["mean"] == "0.1" and rows["psi:seq_dot"]["history_weeks"] == "8"
    assert {row["anchor"] for row in rows.values()} >= {K.isoformat()}


def test_the_score_sources_are_compared_with_the_closed_weeks_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context, plan = k_tick(tmp_path)
    for task in ("o2-prerank", "o3-lgb"):
        finish_unit(context.state, plan, task)
    seen: dict[str, Any] = {}

    def signals_of(view: Any, shards: Any, before: Any, training: Any, rules: Any) -> list[Signal]:
        seen.update(before=before, training=training, every=rules[2])
        return []

    monkeypatch.setattr(job_signals, "score_signals", signals_of)
    parts = SimpleNamespace(
        settings=SimpleNamespace(windows={"K": ("T1", "T2", "T3", "T4")}),
        tick=SimpleNamespace(week="K", previous_state="states/s6m2-smoke-20200916-a1"),
        state=lambda _: state_paths(tmp_path, "prev"),
    )
    view = cast(TickView, parts)
    assert job_signals.source_signals(context, view, plan, ("S01",)) == []
    assert seen["before"].shards == ("S01", "S02", "S03", "S04", "S05")
    assert (sorted(seen["training"]), seen["training"]["prerank"]["unit"]) == (
        ["lightgbm", "prerank"], "o2-prerank")  # fmt: skip
    assert seen["every"] is False  # the smoke's customers are T4's buyers, not every customer


def test_a_flag_of_the_update_or_of_a_psi_writes_one_alert_line_in_its_week(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    context, plan = k_tick(tmp_path)
    for task in ("o2-prerank", "o3-lgb"):
        finish_unit(context.state, plan, task)
    # A made-up broken update of R12: its loss is not a number, and the distribution moved.
    found = [
        Signal(SAME_WEEK, "update_loss:r12", math.nan, (6.1,) * 8, "flag: not a number"),
        Signal(SAME_WEEK, "psi:seq_dot", 0.5, (0.1,) * 10, "flag: above 0.3 (mean 0.1)"),
        Signal(SAME_WEEK, "item_cosine:r12", 0.99, (0.98,) * 8, NOTHING),
        Signal(SAME_WEEK, "gain:prerank:seq_dot", 0.0, (), NOTHING),
    ]
    monkeypatch.setattr(job_signals, "score_signals", lambda *_: found)
    monkeypatch.setattr(job_signals, "week_before", lambda *_: None)
    view = SimpleNamespace(settings=SimpleNamespace(windows={"K": ("T1", "T2", "T3", "T4")}))
    signals = job_signals.source_signals(context, cast(TickView, view), plan, ("S01",))
    loss, moved = alert_lines(capsys)
    assert (loss["hmrec_alert"], loss["severity"]) == ("score_source_flag", "ERROR")
    assert (loss["signal"], loss["value"]) == ("update_loss:r12", "nan")  # JSON has no NaN
    assert (moved["signal"], moved["value"]) == ("psi:seq_dot", 0.5)
    assert (moved["anchor"], moved["attempt"], moved["run"]) == (K.isoformat(), 1, IDENTITY.run)
    assert moved["message"] == "score source signal psi:seq_dot: flag: above 0.3 (mean 0.1)"
    # The row says that a line was written; everything else of the signal is as it was judged.
    assert [signal.raised for signal in signals] == [
        "alert score_source_flag: flag: not a number",
        "alert score_source_flag: flag: above 0.3 (mean 0.1)", NOTHING, NOTHING]  # fmt: skip
    assert signals[1] == replace(found[1], raised=signals[1].raised)
    assert signals[2:] == found[2:]
