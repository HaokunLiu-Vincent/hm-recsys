"""What m3 built for m4's drills (docs/mlops_v2.md §15), so that m4 changes no code of the tick.

the states    configs/v2/tick.yaml, drills: s6m4-drill-<drill>, and -r2, -r3 for a drill made
              again; ten drills (1 to 8, 9a, 9b), so 30 states, all of v2-s6-m4
the failure   allowed on every drill state, on none of m3's: "o4-dcn:start" fails before C is
              trained, "o6-dcn:scores" after the scores and before the Top-12s
the options   a short time limit and other inputs: a drill's run only (infra/operate.sh asks
              hmrec.tick_v2.pipelines.check_run_options before it compiles anything)
the labels    stage 6's door refuses m4 and every drill state
"""

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from tick_v2_example import IDENTITY, MANIFEST, RUNTIME, SETTINGS, K, pipeline_state

from hmrec.eval.s6_close_labels import CloseRead, require_close_read
from hmrec.paths import get_paths
from hmrec.tick_v2 import job_tasks, steps_torch
from hmrec.tick_v2.guard import OPEN, TickPlan
from hmrec.tick_v2.job import TaskArgs, TaskContext
from hmrec.tick_v2.layout import STATE_NAME
from hmrec.tick_v2.pipelines import allowed_states, check_run_options
from hmrec.tick_v2.settings import parse_tick_settings
from hmrec.tick_v2.task import InjectedFailure, UnitContext, check_injection
from hmrec.tick_v2.view import TickView, tick_manifest

PROJECT = get_paths()
DRILLS = ("1", "2", "3", "4", "5", "6", "7", "8", "9a", "9b")
DRILL_2, DRILL_8 = "states/s6m4-drill-2", "states/s6m4-drill-8"
SMOKE_WORK = "s6m3-smoke-20200923-a1"


def test_every_drill_has_three_states_of_its_own() -> None:
    assert len(SETTINGS.drills.names) == 3 * len(DRILLS)
    for drill in DRILLS:
        for name in (f"s6m4-drill-{drill}", f"s6m4-drill-{drill}-r2", f"s6m4-drill-{drill}-r3"):
            assert SETTINGS.is_drill(name) and SETTINGS.state(name).milestone == "v2-s6-m4"
            # Every state next to it has a name infra/operate.sh accepts, also a tenth attempt's.
            names = SETTINGS.names(name)
            for key in (names.work_key(K, 10), names.bootstrap_key(), names.check_key()):
                assert STATE_NAME.match(key.split("/")[1])
    assert "drill of v2-s6-m4" in SETTINGS.drills.note


def test_the_drills_modes_and_what_they_serve() -> None:
    modes = {drill: SETTINGS.state(f"s6m4-drill-{drill}") for drill in DRILLS}
    assert {drill for drill, state in modes.items() if state.mode == "buyers"} == {"1", "8"}
    assert {drill for drill, state in modes.items() if state.releases == "served"} == {"2", "5"}
    # Drill 5 holds copies of the pipeline's two releases; the others the smoke's customers.
    assert {drill for drill, state in modes.items() if state.customers == "all"} == {"5"}
    # A buyers-mode drill opens T4 first, from its own bootstrap, and closes nothing.
    assert [str(anchor) for anchor in SETTINGS.anchors_of("s6m4-drill-8")] == [
        str(anchor) for anchor in SETTINGS.anchors_of("s6m1-rehearsal")
    ]


def test_a_failure_is_injected_on_a_drill_and_on_none_of_m3s_states() -> None:
    check_injection("o4-dcn:start", "s6m4-drill-2", SETTINGS.injection_states)
    check_injection("o6-dcn:scores", "s6m4-drill-2-r3", SETTINGS.injection_states)
    for name in ("s6m3-smoke", "s6m3-smoke2", "s6m2-pipeline"):
        with pytest.raises(ValueError, match="a failure is injected only in"):
            check_injection("o4-dcn:start", name, SETTINGS.injection_states)
    raw = {**SETTINGS.raw, "failure_injection": {"allowed_states": ["s6m2-smoke"], "drills": False}}
    assert parse_tick_settings(raw).injection_states == ("s6m2-smoke",)


def with_drills(**fields: Any) -> dict[str, Any]:
    """The committed config with some fields of its drills replaced."""
    return {**SETTINGS.raw, "drills": {**SETTINGS.raw["drills"], **fields}}


def test_a_malformed_drills_section_is_refused() -> None:
    with pytest.raises(ValueError, match="the drills' alone"):
        parse_tick_settings(with_drills(prefix="s6m2-"))  # s6m2-pipeline would look like a drill
    with pytest.raises(ValueError, match="needs a note"):
        parse_tick_settings(with_drills(note=" "))
    with pytest.raises(ValueError, match="not a v2 state name"):
        parse_tick_settings(with_drills(prefix="S6M4_"))
    with pytest.raises(ValueError, match="the same name"):
        parse_tick_settings(with_drills(prefix="", states={"s6m3-smoke": {"mode": "buyers"}}))


# ---------------------------------------------------------------- where a unit fails on purpose


def unit(name: str, fail_task: str, tmp_path: Path) -> UnitContext:
    """A unit of a drill's K tick with an injected failure."""
    state = pipeline_state(tmp_path, "s6m4-drill-2")
    plan = TickPlan(K, "K", 1, OPEN, "states/s6m4-drill-2-20200923-a1", False, ("S01",))
    return UnitContext(state, plan, IDENTITY, name, f"{name}-1", RUNTIME, fail_task)


@pytest.mark.parametrize("task", ["c1-ingest", "o3-lgb", "o4-dcn", "o8-publish"])
def test_a_unit_fails_at_its_start_before_it_reads_anything(task: str, tmp_path: Path) -> None:
    failing = unit(task, f"{task}:start", tmp_path)
    args = TaskArgs(task, "", "run-1", "1", "", f"{task}:start", ("", ""), "", "")
    # No context at all: a unit that went on would fail with another error.
    with pytest.raises(InjectedFailure, match=f"{task} fails on purpose after start"):
        job_tasks.run(cast(TaskContext, None), args, failing.plan, failing, Path("s"))


def test_o6_dcn_fails_between_its_scores_and_its_top12(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done: list[str] = []
    monkeypatch.setattr(steps_torch, "dcn_scores", lambda view, shard: done.append("scores"))
    monkeypatch.setattr(steps_torch, "shard_predictions", lambda view, shard: done.append("top12"))
    context, view = cast(TaskContext, SimpleNamespace()), cast(TickView, SimpleNamespace())
    failing = unit("o6-dcn-s01", "o6-dcn:scores", tmp_path)
    with pytest.raises(InjectedFailure, match="o6-dcn-s01 fails on purpose after scores"):
        job_tasks.shard_dcn(context, view, "S01", failing)
    assert done == ["scores"]


# ---------------------------------------------------------------- what operate.sh checks


def test_the_tick_and_the_chains_run_on_the_drills() -> None:
    drills = tuple(f"states/{name}" for name in SETTINGS.drills.names)
    assert allowed_states(PROJECT, "tick-chains") == drills
    ticks = allowed_states(PROJECT, "tick")
    assert set(drills) < set(ticks) and "states/s6m2-pipeline" in ticks


def test_a_run_without_the_options_is_never_refused() -> None:
    for pipeline, state in (("tick", "states/s6m3-smoke"), ("trial", "scratch/other")):
        check_run_options(PROJECT, (pipeline, state), {}, "")


def test_a_short_limit_and_other_inputs_are_a_drills_alone() -> None:
    check_run_options(PROJECT, ("tick", DRILL_8), {"o3-lgb": 3}, "")
    check_run_options(PROJECT, ("tick", DRILL_2), {}, f"{DRILL_2}-inputs")
    check_run_options(PROJECT, ("tick-chains", DRILL_2), {"c1-ingest": 5}, f"{DRILL_2}-bad-inputs")
    for run in (("tick", "states/s6m3-smoke"), ("tick", "states/s6m2-pipeline"),
                ("probe", "scratch/s6m1-probe")):  # fmt: skip
        with pytest.raises(ValueError, match="a drill's alone"):
            check_run_options(PROJECT, run, {"o3-lgb": 3}, "")
        with pytest.raises(ValueError, match="a drill's alone"):
            check_run_options(PROJECT, run, {}, f"{run[1]}-inputs")


def test_a_wrong_limit_or_folder_is_refused() -> None:
    own = SETTINGS.tasks["o3-lgb"].timeout_minutes
    for limits, message in (({"o9": 3}, "no task"), ({"o3-lgb": own}, "is 1 to"),
                            ({"o3-lgb": 0}, "is 1 to")):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            check_run_options(PROJECT, ("tick", DRILL_8), limits, "")
    for inputs in ("inputs", "states/s6m2-pipeline", "states/s6m4-drill-1-inputs", DRILL_8,
                   "scratch/s6m4-drill-8-inputs", f"{DRILL_8}-inputs/data"):  # fmt: skip
        with pytest.raises(ValueError, match="a drill's inputs are"):
            check_run_options(PROJECT, ("tick", DRILL_8), {}, inputs)


# ---------------------------------------------------------------- the labels


def test_the_label_door_refuses_m4_and_every_drill_state() -> None:
    view = tick_manifest(SETTINGS, MANIFEST, "K")
    t4, anchor = view.get("T4"), date(2020, 9, 23)
    # What m3's smoke may do: the same read, by its milestone, in its own work state.
    require_close_read(t4, view, CloseRead("v2-s6-m3", "c3-samples", anchor, SMOKE_WORK))
    with pytest.raises(ValueError, match="v2-s6-m4"):
        require_close_read(t4, view, CloseRead("v2-s6-m4", "c3-samples", anchor, SMOKE_WORK))
    for name in SETTINGS.drills.names:
        work = SETTINGS.names(name).work_key(anchor, 1).split("/")[1]
        with pytest.raises(ValueError, match=work):
            require_close_read(t4, view, CloseRead("v2-s6-m3", "c3-samples", anchor, work))
