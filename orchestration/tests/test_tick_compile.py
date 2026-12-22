"""The compile test of the tick's and the probe's pipelines (v2-s6-m1; docs/mlops_v2.md §4).

Runs in orchestration/'s own environment with the standard library's unittest: `make
orchestration-check`, and CI's job "orchestration". The deployment is made up (example.invalid).

The tick: every task of configs/v2/tick.yaml is a custom job with the config's machine, boot
disk, time limit, image, account and labels, no restart, running scripts/v2_tick.py; guard's four
outputs drive the graph (the loop over the shards at the config's parallelism, the two
conditions); a failed o4-dcn stops no shard (the loop waits for o4-ready, which runs after a
failure, and only o6-dcn asks for its answer); o7-decide runs after a failure; o8-publish only when
the answer is not "stop"; caching is off everywhere. The probe: four C4 tasks in one loop at
parallelism 4.
"""

import unittest
from typing import Any

import yaml
from compile_request import BUILDERS, compiled_spec, pipeline_job_body, request_parts
from probe import build_probe_pipeline
from test_trial_compile import (
    DEPLOYMENT,
    REPO_ROOT,
    RUN,
    all_dag_tasks,
    custom_job_inputs,
    task_by_display_name,
)
from tick import build_tick_pipeline
from trial import deployment_from

TICK_FILE = REPO_ROOT / "configs" / "v2" / "tick.yaml"
PROBE_FILE = REPO_ROOT / "configs" / "v2" / "quota_probe.yaml"
TICK_DEPLOYMENT = {
    **DEPLOYMENT,
    "state": "states/s6m1-rehearsal",
    "state_root": "/gcs/bucket.example.invalid/states/s6m1-rehearsal",
    "milestone": "v2-s6-m1",
}
PROBE_DEPLOYMENT = {
    **DEPLOYMENT,
    "state": "scratch/s6m1-probe",
    "state_root": "/gcs/bucket.example.invalid/scratch/s6m1-probe",
    "milestone": "v2-s6-m1",
}


def load(path: Any) -> dict[str, Any]:
    """A config as parsed."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class TickCompileTest(unittest.TestCase):
    """The tick's compiled spec."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tick = load(TICK_FILE)
        cls.spec = compiled_spec(build_tick_pipeline(cls.tick, deployment_from(TICK_DEPLOYMENT)))
        cls.tasks = task_by_display_name(cls.spec)

    def test_every_task_of_the_config_is_in_the_spec(self) -> None:
        self.assertEqual(set(self.tasks), set(self.tick["tasks"]))

    def test_every_task_is_a_custom_job_with_the_configs_settings(self) -> None:
        for name, task in self.tasks.items():
            settings = self.tick["tasks"][name]
            machine = self.tick["machines"][settings["machine"]]
            inputs = custom_job_inputs(self.spec, task)
            pool = inputs["worker_pool_specs"][0]
            self.assertEqual(pool["machine_spec"]["machine_type"], machine["machine_type"], name)
            self.assertEqual(pool["disk_spec"]["boot_disk_type"], machine["boot_disk"], name)
            self.assertEqual(pool["disk_spec"]["boot_disk_size_gb"], machine["boot_disk_gb"], name)
            self.assertEqual(inputs["timeout"], f"{settings['timeout_minutes'] * 60}s", name)
            self.assertIs(inputs["restart_job_on_worker_restart"], False, name)
            self.assertEqual(inputs["service_account"], "runtime@example.invalid", name)
            self.assertEqual(inputs["strategy"], "STANDARD", name)
            container = pool["container_spec"]
            self.assertEqual(container["command"], ["python", "scripts/v2_tick.py"], name)
            self.assertIn("--task", container["args"], name)
            self.assertEqual(container["args"][container["args"].index("--task") + 1], name)
            labels = inputs["labels"]
            self.assertEqual((labels["pipeline"], labels["task"]), ("tick", name))
            self.assertEqual(labels["milestone"], "v2-s6-m1")

    def test_the_gpu_tasks_run_on_the_t4_with_the_gpu_image(self) -> None:
        for name, task in self.tasks.items():
            pool = custom_job_inputs(self.spec, task)["worker_pool_specs"][0]
            gpu = self.tick["tasks"][name]["machine"] == "gpu"
            image = pool["container_spec"]["image_uri"]
            self.assertEqual(image, DEPLOYMENT["images"]["gpu" if gpu else "pipeline"], name)
            self.assertEqual("accelerator_type" in pool["machine_spec"], gpu, name)

    def test_the_loop_runs_at_the_configs_parallelism(self) -> None:
        loops = [
            component
            for key, component in self.spec["components"].items()
            if key.startswith("comp-for-loop")
        ]
        self.assertEqual(len(loops), 1)
        groups = [task for key, task in all_dag_tasks(self.spec) if key.startswith("for-loop")]
        self.assertEqual(len(groups), 1)
        limit = groups[0]["iteratorPolicy"]["parallelismLimit"]
        self.assertEqual(limit, self.tick["loop"]["parallelism"])

    def test_decide_runs_after_a_failure_and_publish_on_its_answer(self) -> None:
        decide = self.tasks["o7-decide"]
        self.assertEqual(decide["triggerPolicy"]["strategy"], "ALL_UPSTREAM_TASKS_COMPLETED")
        conditions = [
            task["triggerPolicy"]["condition"]
            for key, task in all_dag_tasks(self.spec)
            if key.startswith("condition") and "condition" in task.get("triggerPolicy", {})
        ]
        self.assertEqual(len(conditions), 4)  # ticks, opens, o4-ready's answer, o7-decide's
        self.assertTrue(any("decision" in condition and "stop" in condition
                            for condition in conditions))  # fmt: skip
        self.assertTrue(any("opens" in condition for condition in conditions))
        self.assertTrue(any("ticks" in condition for condition in conditions))

    def test_a_failed_o4_dcn_stops_no_shard(self) -> None:
        """v2-s6-m3: a degraded release needs every shard's LightGBM scores (§10).

        kfp lifts what a task in the loop waits for to the whole loop, so the loop must not wait
        for o4-dcn, only for o4-ready, which runs after a failure.
        """
        tasks = dict(all_dag_tasks(self.spec))
        names = {key: task["taskInfo"]["name"] for key, task in tasks.items()}
        (loop,) = [task for key, task in tasks.items() if key.startswith("for-loop")]
        after = {names.get(key, key) for key in loop["dependentTasks"]}
        self.assertEqual(after, {"o1-base", "o2-prerank", "o3-lgb", "o4-ready"})
        ready = self.tasks["o4-ready"]
        self.assertEqual([names[key] for key in ready["dependentTasks"]], ["o4-dcn"])
        self.assertEqual(ready["triggerPolicy"]["strategy"], "ALL_UPSTREAM_TASKS_COMPLETED")
        self.assertNotIn("triggerPolicy", loop)  # the loop itself runs only after successes
        # Inside the loop: o5-shard, then o6-dcn in a condition on o4-ready's answer.
        inside = self.spec["components"][loop["componentRef"]["name"]]["dag"]["tasks"]
        (condition,) = [task for key, task in inside.items() if key.startswith("condition")]
        self.assertIn("decision", condition["triggerPolicy"]["condition"])
        self.assertIn("== 'yes'", condition["triggerPolicy"]["condition"])
        self.assertEqual([inside[key]["taskInfo"]["name"] for key in condition["dependentTasks"]],
                         ["o5-shard"])  # fmt: skip
        held = self.spec["components"][condition["componentRef"]["name"]]["dag"]["tasks"]
        self.assertEqual([task["taskInfo"]["name"] for task in held.values()], ["o6-dcn"])

    def test_evaluate_waits_for_the_samples_and_the_close_waits_for_ingest(self) -> None:
        """v2-s6-m2: c2-evaluate reads the buyers' view c3-samples moves (docs/mlops_v2.md §7)."""
        names = {key: task["taskInfo"]["name"] for key, task in all_dag_tasks(self.spec)}
        evaluate = self.tasks["c2-evaluate"]
        after = {names.get(key, key) for key in evaluate.get("dependentTasks", [])}
        self.assertIn("c3-samples", after)
        for name in ("c3-samples", "c4-chain-r6", "c4-chain-r12"):
            after = {names.get(key, key) for key in self.tasks[name].get("dependentTasks", [])}
            self.assertIn("c1-ingest", after)
        self.assertEqual(self.tick["tasks"]["c2-evaluate"]["after"], ["c3-samples"])

    def test_caching_is_off_for_every_task(self) -> None:
        for name, task in self.tasks.items():
            self.assertFalse(task.get("cachingOptions", {}).get("enableCache", False), name)

    def test_the_run_body_names_the_tick(self) -> None:
        deployment, run = request_parts({"deployment": TICK_DEPLOYMENT, "run": {
            **RUN, "name": "s6m1-t4", "parameters": {"fail_task": "o5-shard:week"}}})  # fmt: skip
        body = pipeline_job_body(self.spec, self.tick, deployment, run)
        self.assertEqual(body["labels"]["pipeline"], "tick")
        self.assertEqual(body["labels"]["state"], "s6m1-rehearsal")
        self.assertEqual(body["runtimeConfig"]["parameterValues"], {"fail_task": "o5-shard:week"})

    def test_the_compiler_knows_the_four_pipelines(self) -> None:
        self.assertEqual(set(BUILDERS), {"trial", "tick", "tick-chains", "probe"})


class ProbeCompileTest(unittest.TestCase):
    """The probe's compiled spec."""

    def test_four_c4_tasks_in_one_loop_at_parallelism_four(self) -> None:
        probe = load(PROBE_FILE)
        spec = compiled_spec(build_probe_pipeline(probe, deployment_from(PROBE_DEPLOYMENT)))
        groups = [task for key, task in all_dag_tasks(spec) if key.startswith("for-loop")]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["iteratorPolicy"]["parallelismLimit"], 4)
        self.assertEqual(len(probe["items"]), 4)
        tasks = task_by_display_name(spec)
        pool = custom_job_inputs(spec, tasks["hold"])["worker_pool_specs"][0]
        self.assertEqual(pool["machine_spec"]["machine_type"], "c4-highcpu-16")
        self.assertEqual(pool["disk_spec"]["boot_disk_type"], "hyperdisk-balanced")
        self.assertIn("--probe", pool["container_spec"]["args"])


if __name__ == "__main__":
    unittest.main()
