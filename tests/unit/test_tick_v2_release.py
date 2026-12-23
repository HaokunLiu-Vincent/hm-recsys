"""The release's checks, the monitoring rows, the tick's alert lines, the probe (v2-s6-m1).

docs/mlops_v2.md §8.3 (the checks that refuse a release), §12 (a rule with fewer than 4 weeks of
history records its value and raises nothing; the two flags that need no history), §12.1 (the new
alert kinds), and the probe of configs/v2/quota_probe.yaml. The task records are task.run_unit's,
the releases o8-publish's writers' (tick_v2_example.py), the history table the values' writer's.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from tick_v2_example import (
    IDENTITY,
    PIPELINE,
    SETTINGS,
    finish_unit,
    pipeline_state,
    publish_release,
    tick_and_publish,
)

from hmrec.paths import get_paths
from hmrec.ranking.records import write_once
from hmrec.tick_v2.alerts import PUBLISH_REFUSED, tick_alert_line
from hmrec.tick_v2.guard import RunIdentity, decide
from hmrec.tick_v2.monitoring import (
    MONITORING_COLUMNS,
    MONITORING_TABLE,
    NOTHING,
    labelled_signals,
    mean_of,
    write_signals,
)
from hmrec.tick_v2.pipelines import allowed_states
from hmrec.tick_v2.probe import hold
from hmrec.tick_v2.recall_sums import VALUE_COLUMNS, value_row
from hmrec.tick_v2.release import (
    attempt_records,
    check_next_week,
    check_one_tick,
    check_ranker,
)

CODE = (IDENTITY.git_commit, IDENTITY.pipeline_digest, IDENTITY.gpu_digest)
LOCK = {"serve": "blend", "alternative": {"serve": "lightgbm"}}


def test_one_tick_refuses_a_record_of_other_code_or_another_attempt(tmp_path: Path) -> None:
    state = pipeline_state(tmp_path, "s6m1-rehearsal")
    plan = decide(SETTINGS, "s6m1-rehearsal", state, IDENTITY)
    for unit in ("c1-ingest", "o5-shard-t4"):
        finish_unit(state, plan, unit)
    records = attempt_records(state, plan)
    assert [record["unit"] for record in records] == ["c1-ingest", "o5-shard-t4"]
    assert check_one_tick(records, plan, CODE).passed
    other_code = RunIdentity("run-9", "b" * 40, IDENTITY.pipeline_digest, IDENTITY.gpu_digest)
    finish_unit(state, plan, "o3-lgb", other_code)
    other = check_one_tick(attempt_records(state, plan), plan, CODE)
    assert not other.passed and "o3-lgb" in other.detail
    assert not check_one_tick(records, replace(plan, attempt=2), CODE).passed


def test_the_served_order_is_the_locks_serve_or_its_alternative() -> None:
    assert check_ranker("blend", LOCK).passed
    assert check_ranker("lightgbm", LOCK).passed
    assert not check_ranker("dcnv2", LOCK).passed


def test_a_release_must_be_the_next_one(tmp_path: Path) -> None:
    state = pipeline_state(tmp_path, PIPELINE)
    plan = decide(SETTINGS, PIPELINE, state, IDENTITY)
    assert check_next_week(state, plan).passed
    publish_release(tmp_path, SETTINGS, PIPELINE, plan)
    assert not check_next_week(state, plan).passed  # its own release exists
    tick_and_publish(tmp_path, SETTINGS, PIPELINE)  # K
    later = check_next_week(state, replace(plan, attempt=2))
    assert not later.passed and "2020-09-23-a1" in later.detail


def test_a_rule_without_four_weeks_of_history_records_and_raises_nothing(tmp_path: Path) -> None:
    assert mean_of([1.0, 2.0, 3.0]) != mean_of([1.0, 2.0, 3.0])  # NaN: fewer than 4 weeks
    assert mean_of([1.0, 2.0, 3.0, 4.0, 6.0]) == 3.75
    rows = [
        {"week": "T4", "kind": "order", "name": "blend", "slice": "all", "value": "0.044"},
        {"week": "T4", "kind": "order", "name": "lightgbm", "slice": "all", "value": "0.043"},
        {"week": "T4", "kind": "order", "name": "rrf", "slice": "all", "value": "0.010"},
    ]
    history = tmp_path / "final_eval_t.csv"
    weeks = (("T1", 0.038), ("T2", 0.039), ("T3", 0.04))
    history_rows = [value_row(week, ("order", "blend", "all"), (1.0, 1.0, value))
                    for week, value in weeks]  # fmt: skip
    write_once(history, VALUE_COLUMNS, history_rows)
    signals = {signal.name: signal for signal in labelled_signals(rows, history, ("T1", "T2", "T3"),
                                                                    ("blend", False))}  # fmt: skip
    assert signals["order:blend"].history == (0.038, 0.039, 0.04)
    assert all(signal.raised == NOTHING for signal in signals.values())
    write_signals(tmp_path, {"anchor": "2020-09-23", "week": "K", "mode": "buyers"},
                  list(signals.values()), "now")  # fmt: skip
    header = (tmp_path / MONITORING_TABLE).read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == list(MONITORING_COLUMNS)


def test_the_two_flags_without_history() -> None:
    rows = [
        {"week": "T4", "kind": "order", "name": "blend", "slice": "all", "value": "0.010"},
        {"week": "T4", "kind": "order", "name": "lightgbm", "slice": "all", "value": "0.020"},
        {"week": "T4", "kind": "order", "name": "rrf", "slice": "all", "value": "0.030"},
    ]
    signals = {signal.name: signal for signal in labelled_signals(
        rows, Path("missing.csv"), (), ("blend", True))}  # fmt: skip
    assert signals["served_beats_rrf"].raised.startswith("flag")
    assert signals["blend_beats_lightgbm"].raised.startswith("flag")
    # A rehearsal release's blend below the LightGBM arm is recorded, not flagged.
    rehearsal = {signal.name: signal for signal in labelled_signals(
        rows, Path("missing.csv"), (), ("blend", False))}  # fmt: skip
    assert rehearsal["blend_beats_lightgbm"].raised == NOTHING
    assert rehearsal["served_beats_rrf"].raised.startswith("flag")


def test_a_degraded_week_is_judged_by_the_order_it_served() -> None:
    # The week served the LightGBM arm alone: it made no blend, so only served > RRF is judged.
    rows = [
        {"week": "T4", "kind": "order", "name": "lightgbm", "slice": "all", "value": "0.040"},
        {"week": "T4", "kind": "order", "name": "rrf", "slice": "all", "value": "0.030"},
    ]
    signals = {signal.name: signal for signal in labelled_signals(
        rows, Path("missing.csv"), (), ("lightgbm", False))}  # fmt: skip
    assert signals["served_beats_rrf"].raised == NOTHING
    assert signals["served_beats_rrf"].value == pytest.approx(0.010)
    assert "blend_beats_lightgbm" not in signals


def test_a_tick_alert_has_the_fixed_field_and_a_drills_note() -> None:
    line = json.loads(tick_alert_line(PUBLISH_REFUSED, "refused", {"release": "r"},
                                      {"HMREC_ALERT_NOTE": "drill"}))  # fmt: skip
    assert (line["hmrec_alert"], line["note"], line["severity"]) == (PUBLISH_REFUSED, "drill",
                                                                     "ERROR")  # fmt: skip
    with pytest.raises(ValueError, match="unknown tick alert"):
        tick_alert_line("step_failed", "m", {}, {})


def test_the_probe_holds_once(tmp_path: Path) -> None:
    waited = []
    hold(tmp_path, "p1", 90.0, {"run": "1"}, waited.append)
    assert waited == [90.0]
    written = json.loads((tmp_path / "probe" / "p1.json").read_text(encoding="utf-8"))
    assert (written["item"], written["hold_seconds"]) == ("p1", 90.0)
    with pytest.raises(FileExistsError, match="runs once"):
        hold(tmp_path, "p1", 90.0, {}, waited.append)


def test_each_pipeline_runs_only_on_its_states() -> None:
    project = get_paths()
    # The drill states of m4 and m5 come after these (tests/unit/test_tick_v2_drills.py).
    ticks = [state for state in allowed_states(project, "tick") if "-drill-" not in state]
    assert ticks == [
        "states/s6m1-rehearsal",
        "states/s6m2-smoke",
        "states/s6m2-pipeline",
        "states/s6m3-smoke",
        "states/s6m3-smoke2",
        "states/s6m5-smoke",
    ]
    assert allowed_states(project, "probe") == ("scratch/s6m1-probe",)
    with pytest.raises(ValueError, match="unknown pipeline"):
        allowed_states(project, "other")
