"""The release's checks, the monitoring rows, the tick's alert lines, the probe (v2-s6-m1).

docs/mlops_v2.md §8.3 (the checks that refuse a release), §12 (a rule with fewer than 4 weeks of
history records its value and raises nothing; the two flags that need no history), §12.1 (the new
alert kinds), and the probe of configs/v2/quota_probe.yaml.
"""

import json
from datetime import date
from pathlib import Path

import pytest

from hmrec.paths import get_paths
from hmrec.tick_v2.alerts import PUBLISH_REFUSED, tick_alert_line
from hmrec.tick_v2.guard import TickPlan
from hmrec.tick_v2.layout import PipelineState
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
from hmrec.tick_v2.release import check_next_week, check_one_tick, check_ranker

T4 = date(2020, 9, 16)
PLAN = TickPlan(T4, "T4", 1, "open", "states/s6m1-rehearsal-20200916-a1", True, ("T4",))
CODE = ("a" * 40, "sha256:" + "1" * 64, "sha256:" + "2" * 64)
LOCK = {"serve": "blend", "alternative": {"serve": "lightgbm"}}


def record(**changes: object) -> dict[str, object]:
    """A task record of the attempt, with its code."""
    base = {"unit": "c1-ingest", "anchor": "2020-09-16", "attempt": 1, "git_commit": CODE[0],
            "pipeline_digest": CODE[1], "gpu_digest": CODE[2]}  # fmt: skip
    return {**base, **changes}


def test_one_tick_refuses_a_record_of_other_code_or_another_attempt() -> None:
    assert check_one_tick([record(), record(unit="o5-shard-t4")], PLAN, CODE).passed
    other = check_one_tick([record(), record(unit="o3-lgb", git_commit="b" * 40)], PLAN, CODE)
    assert not other.passed and "o3-lgb" in other.detail
    assert not check_one_tick([record(attempt=2)], PLAN, CODE).passed


def test_the_served_order_is_the_locks_serve_or_its_alternative() -> None:
    assert check_ranker("blend", LOCK).passed
    assert check_ranker("lightgbm", LOCK).passed
    assert not check_ranker("dcnv2", LOCK).passed


def test_a_release_must_be_the_next_one(tmp_path: Path) -> None:
    state = PipelineState(tmp_path / "states" / "s6m1-rehearsal")
    assert check_next_week(state, PLAN).passed
    later = state.manifest_file("2020-09-23-a1")
    later.parent.mkdir(parents=True)
    later.write_text("{}", encoding="utf-8")
    assert not check_next_week(state, PLAN).passed


def test_a_rule_without_four_weeks_of_history_records_and_raises_nothing(tmp_path: Path) -> None:
    assert mean_of([1.0, 2.0, 3.0]) != mean_of([1.0, 2.0, 3.0])  # NaN: fewer than 4 weeks
    assert mean_of([1.0, 2.0, 3.0, 4.0, 6.0]) == 3.75
    rows = [
        {"week": "T4", "kind": "order", "name": "blend", "slice": "all", "value": "0.044"},
        {"week": "T4", "kind": "order", "name": "lightgbm", "slice": "all", "value": "0.043"},
        {"week": "T4", "kind": "order", "name": "rrf", "slice": "all", "value": "0.010"},
    ]
    history = tmp_path / "final_eval_t.csv"
    history.write_text(
        "week,kind,name,slice,count,total,value\n"
        "T1,order,blend,all,1,1,0.038\nT2,order,blend,all,1,1,0.039\nT3,order,blend,all,1,1,0.04\n",
        encoding="utf-8",
    )
    signals = {signal.name: signal for signal in labelled_signals(rows, history, ("T1", "T2", "T3"),
                                                                    published=False)}  # fmt: skip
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
        rows, Path("missing.csv"), (), published=True)}  # fmt: skip
    assert signals["served_beats_rrf"].raised.startswith("flag")
    assert signals["blend_beats_lightgbm"].raised.startswith("flag")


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
    assert allowed_states(project, "tick") == ("states/s6m1-rehearsal", "states/s6m2-pipeline")
    assert allowed_states(project, "probe") == ("scratch/s6m1-probe",)
    with pytest.raises(ValueError, match="unknown pipeline"):
        allowed_states(project, "other")
