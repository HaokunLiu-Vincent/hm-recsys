"""What only a drill's run may ask of the pipeline (v2-s6-m3, for m4; orchestration/drills.py).

Runs with the other compile tests (`make orchestration-check`). The deployment is made up.

    the note      on a drill state every task's environment holds its milestone's note;
                  on any other state no task's does, and nothing else of the environment differs
    a limit       one task's time limit, below the config's own, on a drill state only
    tick-chains   guard, c1-ingest and the two chains' tasks, on a drill state only
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import compile_request
from compile_request import compiled_spec
from drills import ALERT_NOTE_VARIABLE, with_limits
from test_tick_compile import PROBE_FILE, TICK_FILE, load
from test_trial_compile import (
    DEPLOYMENT,
    RUN,
    all_dag_tasks,
    custom_job_inputs,
    task_by_display_name,
)
from tick import build_chains_pipeline, build_tick_pipeline
from trial import Deployment, deployment_from

TICK = load(TICK_FILE)
NOTE = TICK["drills"]["note"]


def deployment_on(name: str, milestone: str = "v2-s6-m4") -> dict[str, Any]:
    """The made-up deployment on states/<name>."""
    state = f"states/{name}"
    root = f"/gcs/bucket.example.invalid/{state}"
    return {**DEPLOYMENT, "state": state, "state_root": root, "milestone": milestone}


def on(name: str) -> Deployment:
    """The made-up deployment on states/<name>, as the builders take it."""
    return deployment_from(deployment_on(name))


def environments(spec: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Each task's environment, by the task's name."""
    found = {}
    for name, task in task_by_display_name(spec).items():
        pool = custom_job_inputs(spec, task)["worker_pool_specs"][0]
        found[name] = {entry["name"]: entry["value"] for entry in pool["container_spec"]["env"]}
    return found


def limits_of(spec: dict[str, Any]) -> dict[str, str]:
    """Each task's time limit ("180s"), by the task's name."""
    tasks = task_by_display_name(spec)
    return {name: custom_job_inputs(spec, task)["timeout"] for name, task in tasks.items()}


class DrillCompileTest(unittest.TestCase):
    """The note, a limit, and the chains-only pipeline."""

    def test_only_a_drill_states_tasks_carry_the_note(self) -> None:
        drill = environments(compiled_spec(build_tick_pipeline(TICK, on("s6m4-drill-2"))))
        smoke = environments(compiled_spec(build_tick_pipeline(TICK, on("s6m3-smoke"))))
        self.assertEqual(set(drill), set(TICK["tasks"]))
        for name, variables in drill.items():
            self.assertEqual(variables.pop(ALERT_NOTE_VARIABLE), NOTE, name)
            self.assertNotIn(ALERT_NOTE_VARIABLE, smoke[name], name)
            # Only the state's own path differs besides.
            differing = {key for key in variables if variables[key] != smoke[name][key]}
            self.assertEqual(set(variables), set(smoke[name]), name)
            self.assertEqual(differing, {"HMREC_PIPELINE_STATE_ROOT"}, name)

    def test_the_drill_of_m5_carries_its_own_note_and_its_smoke_none(self) -> None:
        (mine,) = TICK["more_drills"]
        self.assertNotEqual(mine["note"], NOTE)
        drill = environments(compiled_spec(build_tick_pipeline(TICK, on("s6m5-drill-10-r2"))))
        self.assertEqual({env[ALERT_NOTE_VARIABLE] for env in drill.values()}, {mine["note"]})
        smoke = environments(compiled_spec(build_tick_pipeline(TICK, on("s6m5-smoke"))))
        for name, variables in smoke.items():
            self.assertNotIn(ALERT_NOTE_VARIABLE, variables, name)

    def test_a_limit_changes_one_tasks_time_and_nothing_else(self) -> None:
        own = limits_of(compiled_spec(build_tick_pipeline(TICK, on("s6m4-drill-8"))))
        before = json.dumps(TICK, sort_keys=True, default=str)
        short = with_limits(TICK, "s6m4-drill-8", {"o3-lgb": 3})
        cut = limits_of(compiled_spec(build_tick_pipeline(short, on("s6m4-drill-8"))))
        self.assertEqual(cut, {**own, "o3-lgb": "180s"})
        self.assertNotEqual(own["o3-lgb"], "180s")
        self.assertEqual(json.dumps(TICK, sort_keys=True, default=str), before)

    def test_a_limit_is_refused_outside_a_drill_or_above_the_tasks_own(self) -> None:
        own = TICK["tasks"]["o3-lgb"]["timeout_minutes"]
        for state, limits, message in (
            ("s6m3-smoke", {"o3-lgb": 3}, "only for a drill"),
            ("s6m2-pipeline", {"o3-lgb": 3}, "only for a drill"),
            ("s6m4-drill-8", {"o9-other": 3}, "no task"),
            ("s6m4-drill-8", {"o3-lgb": own}, "1 to"),
            ("s6m4-drill-8", {"o3-lgb": 0}, "1 to"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                with_limits(TICK, state, limits)
        with self.assertRaisesRegex(ValueError, "only for a drill"):
            with_limits(load(PROBE_FILE), "s6m1-probe", {"hold": 1})
        self.assertEqual(with_limits(TICK, "s6m3-smoke", {}), TICK)

    def test_the_chains_alone_are_guard_ingest_and_the_two_chain_tasks(self) -> None:
        spec = compiled_spec(build_chains_pipeline(TICK, on("s6m4-drill-7")))
        tasks = task_by_display_name(spec)
        self.assertEqual(set(tasks), {"guard", "c1-ingest", "c4-chain-r6", "c4-chain-r12"})
        names = {key: task["taskInfo"]["name"] for key, task in all_dag_tasks(spec)}
        for chain in ("c4-chain-r6", "c4-chain-r12"):
            after = [names[key] for key in tasks[chain]["dependentTasks"]]
            self.assertEqual(after, ["c1-ingest"], chain)
        for name, task in tasks.items():
            self.assertFalse(task.get("cachingOptions", {}).get("enableCache", False), name)
        # The tick's own components: the same command, machine, limit and environment.
        whole = compiled_spec(build_tick_pipeline(TICK, on("s6m4-drill-7")))
        for name, task in tasks.items():
            mine = custom_job_inputs(spec, task)
            theirs = custom_job_inputs(whole, task_by_display_name(whole)[name])
            self.assertEqual(mine, theirs, name)

    def test_the_chains_alone_are_refused_outside_a_drill(self) -> None:
        for state in ("s6m3-smoke", "s6m2-pipeline"):
            with self.assertRaisesRegex(ValueError, "only in a drill"):
                build_chains_pipeline(TICK, on(state))
        with self.assertRaisesRegex(ValueError, "final config"):
            build_chains_pipeline({**TICK, "status": "draft"}, on("s6m4-drill-7"))

    def test_a_requests_limits_reach_the_compiled_run(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            request, body = Path(folder) / "request.json", Path(folder) / "body.json"
            run = {**RUN, "parameters": {}, "limits": {"o3-lgb": 3}}
            content = {"deployment": deployment_on("s6m4-drill-8"), "run": run}
            request.write_text(json.dumps(content), encoding="utf-8")
            arguments = ["compile_request.py", "tick", "--config", str(TICK_FILE),
                         "--request", str(request), "--out", str(body)]  # fmt: skip
            with mock.patch.object(sys, "argv", arguments):
                compile_request.main()
            compiled = json.loads(body.read_text(encoding="utf-8"))
        self.assertEqual(limits_of(compiled["pipelineSpec"])["o3-lgb"], "180s")
        self.assertEqual(compiled["labels"]["state"], "s6m4-drill-8")


if __name__ == "__main__":
    unittest.main()
