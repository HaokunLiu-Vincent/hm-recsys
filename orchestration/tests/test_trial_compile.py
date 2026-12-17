"""The compile test of the trial's pipeline (v2-s6-m0; docs/mlops_v2.md §17, §19).

Runs in orchestration/'s own environment with the standard library's unittest (no test package
is added to it): `make orchestration-check`, and CI's job "orchestration". The deployment is
made up (example.invalid): no name of the project enters a test.

What it checks in the compiled spec: every task is a custom job with the config's machine,
time limit, image, account, environment and labels, no restart; the graph of the config (the
loop and its limit, the two conditions, the failure task that ignores its upstream failure);
caching off and no retry anywhere; and the bodies of a run and of a schedule.
"""

import json
import unittest
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml
from compile_request import (
    FAIL_SLOW,
    compiled_spec,
    pipeline_job_body,
    request_parts,
    run_labels,
    schedule_body,
    spec_sha256,
)
from trial import build_trial_pipeline, deployment_from

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = REPO_ROOT / "configs" / "v2" / "orchestrator_trial.yaml"
RUNTIME_FILE = REPO_ROOT / "configs" / "v2" / "runtime.yaml"
CPU_DIGEST = "sha256:" + "1" * 64
GPU_DIGEST = "sha256:" + "2" * 64
DEPLOYMENT = {
    "region": "us-central1",
    "state": "scratch/s6m0-trial-hand",
    "state_root": "/gcs/bucket.example.invalid/scratch/s6m0-trial-hand",
    "inputs_root": "/gcs/bucket.example.invalid/inputs",
    "images": {
        "pipeline": f"registry.example.invalid/image@{CPU_DIGEST}",
        "gpu": f"registry.example.invalid/image-gpu@{GPU_DIGEST}",
    },
    "digests": {"pipeline": CPU_DIGEST, "gpu": GPU_DIGEST},
    "runtime_service_account": "runtime@example.invalid",
    "driver_library_path": "/usr/local/nvidia/lib64",
    "milestone": "v2-s6-m0",
}
RUN = {
    "name": "s6m0-trial-hand-fail",
    "pipeline_root": "gs" + "://bucket.example.invalid/pipelines/s6m0-trial-hand",
    "pipeline_service_account": "pipeline@example.invalid",
    "parameters": {"fail": "true"},
    "project": "project-example",
    "schedule_at": "",
    "commit": "0123456789ab",
}


def load_trial() -> dict[str, Any]:
    """configs/v2/orchestrator_trial.yaml as parsed."""
    return yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))


def all_dag_tasks(spec: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Every task of the root's DAG and of every nested DAG (loops, conditions)."""
    yield from spec["root"]["dag"]["tasks"].items()
    for component in spec["components"].values():
        yield from component.get("dag", {}).get("tasks", {}).items()


def task_by_display_name(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Display name ("cpu", "item", ...) -> its DAG task, for the trial's custom-job tasks."""
    tasks = {}
    for _, task in all_dag_tasks(spec):
        name = task["taskInfo"]["name"]
        if not name.startswith(("for-loop", "condition")):
            tasks[name] = task
    return tasks


def display_names(spec: dict[str, Any]) -> dict[str, str]:
    """A DAG task's key ("plain-2") -> its display name ("branch-a"); groups keep their key."""
    return {key: task["taskInfo"]["name"] for key, task in all_dag_tasks(spec)}


def custom_job_inputs(spec: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    """The custom job's settings of a task: its component's input defaults and task arguments."""
    component = spec["components"][task["componentRef"]["name"]]
    defaults = {
        name: parameter.get("defaultValue")
        for name, parameter in component["inputDefinitions"]["parameters"].items()
    }
    return defaults


class TrialCompileTest(unittest.TestCase):
    """The trial's compiled spec and request bodies."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.trial = load_trial()
        cls.spec = compiled_spec(build_trial_pipeline(cls.trial, deployment_from(DEPLOYMENT)))
        cls.tasks = task_by_display_name(cls.spec)
        cls.names = display_names(cls.spec)

    def waits_for(self, name: str) -> list[str]:
        """The display names of the tasks a task waits for."""
        return sorted(self.names[key] for key in self.tasks[name].get("dependentTasks", []))

    def test_every_task_of_the_config_is_in_the_spec(self) -> None:
        self.assertEqual(set(self.tasks), set(self.trial["tasks"]))

    def test_every_task_is_a_custom_job_with_the_configs_machine_and_limit(self) -> None:
        runtime = yaml.safe_load(RUNTIME_FILE.read_text(encoding="utf-8"))
        for name, task in self.tasks.items():
            settings = self.trial["tasks"][name]
            machine = self.trial["machines"][settings["machine"]]
            inputs = custom_job_inputs(self.spec, task)
            pool = inputs["worker_pool_specs"][0]
            self.assertEqual(pool["machine_spec"]["machine_type"], machine["machine_type"], name)
            self.assertEqual(pool["replica_count"], 1, name)
            # A C4 machine takes only hyperdisk-balanced; the config names type and size per
            # machine.
            self.assertEqual(pool["disk_spec"]["boot_disk_type"], machine["boot_disk"], name)
            self.assertEqual(pool["disk_spec"]["boot_disk_size_gb"], machine["boot_disk_gb"], name)
            self.assertEqual(inputs["timeout"], f"{settings['timeout_minutes'] * 60}s", name)
            self.assertIs(inputs["restart_job_on_worker_restart"], False, name)
            self.assertEqual(inputs["service_account"], "runtime@example.invalid", name)
            self.assertEqual(inputs["strategy"], "STANDARD", name)
            image = DEPLOYMENT["images"][machine["image"]]
            self.assertEqual(pool["container_spec"]["image_uri"], image, name)
            accelerator = runtime["machine_types"][machine["machine_type"]].get("accelerator")
            if accelerator is None:
                self.assertNotIn("accelerator_type", pool["machine_spec"], name)
            else:
                self.assertEqual(pool["machine_spec"]["accelerator_type"], accelerator["type"])
                self.assertEqual(pool["machine_spec"]["accelerator_count"], accelerator["count"])

    def test_every_task_runs_the_trial_script_with_the_v2_environment(self) -> None:
        for name, task in self.tasks.items():
            pool = custom_job_inputs(self.spec, task)["worker_pool_specs"][0]
            container = pool["container_spec"]
            self.assertEqual(container["command"], ["python", "scripts/v2_pipeline_trial.py"])
            self.assertIn("{{$.pipeline_task_uuid}}", container["args"], name)
            environment = {pair["name"]: pair["value"] for pair in container["env"]}
            self.assertEqual(environment["HMREC_PIPELINE_STATE_ROOT"], DEPLOYMENT["state_root"])
            self.assertEqual(environment["HMREC_V2_MILESTONE"], "v2-s6-m0")
            self.assertEqual(environment["HMREC_V2_THREADS"], "all")
            gpu = name == "gpu"
            self.assertEqual(environment["HMREC_IMAGE_DIGEST"], GPU_DIGEST if gpu else CPU_DIGEST)
            self.assertEqual(environment.get("HMREC_V2_DEVICE"), "cuda" if gpu else None, name)

    def test_every_task_carries_the_labels_operate_sh_filters_on(self) -> None:
        for name, task in self.tasks.items():
            labels = custom_job_inputs(self.spec, task)["labels"]
            self.assertEqual(labels["milestone"], "v2-s6-m0")
            self.assertEqual(labels["state"], "s6m0-trial-hand")
            self.assertEqual(labels["folder"], "scratch")
            self.assertEqual(labels["pipeline"], "trial")
            self.assertEqual(labels["task"], name)

    def test_every_task_boots_from_the_disk_v2_submits_jobs_got(self) -> None:
        # Read back on 2026-12-17 from stage 5's jobs, where Vertex AI picked the disk: a C4
        # job got hyperdisk-balanced of 100 GB (the only type a C4 machine takes), a T4 job
        # pd-ssd of 100 GB. The same disk keeps a task's times and costs like stage 5's.
        machines = self.trial["machines"]
        self.assertEqual(machines["cpu"]["machine_type"], "c4-highcpu-16")
        self.assertEqual(machines["cpu"]["boot_disk"], "hyperdisk-balanced")
        self.assertEqual(machines["cpu"]["boot_disk_gb"], 100)
        self.assertEqual(machines["gpu"]["machine_type"], "n1-standard-8")
        self.assertEqual(machines["gpu"]["boot_disk"], "pd-ssd")
        self.assertEqual(machines["gpu"]["boot_disk_gb"], 100)

    def test_the_run_names_every_task_by_its_task(self) -> None:
        # Vertex AI names a run's task by its DAG key: every key outside the loop and the
        # conditions is the task's own name.
        keys = set(self.spec["root"]["dag"]["tasks"])
        self.assertTrue({"cpu", "gpu", "items", "decide", "fail", "after-failure"} <= keys, keys)

    def test_caching_is_off_and_no_task_has_a_retry(self) -> None:
        for name, task in all_dag_tasks(self.spec):
            self.assertFalse(task.get("cachingOptions", {}).get("enableCache", False), name)
            self.assertNotIn("retryPolicy", task, name)

    def test_the_graph_is_the_configs(self) -> None:
        root = self.spec["root"]["dag"]["tasks"]
        loop = next(task for name, task in root.items() if name.startswith("for-loop"))
        self.assertEqual(
            loop["iteratorPolicy"]["parallelismLimit"], self.trial["loop"]["parallelism"]
        )
        self.assertEqual(self.waits_for("items"), ["cpu"])
        decide = self.waits_for("decide")
        self.assertEqual(len(decide), 2)
        self.assertEqual(decide[1], "gpu")
        self.assertTrue(decide[0].startswith("for-loop"))
        conditions = [task for name, task in root.items() if name.startswith("condition")]
        texts = sorted(task["triggerPolicy"]["condition"] for task in conditions)
        self.assertEqual(len(texts), 2)
        self.assertTrue(texts[0].endswith("== 'a'") and texts[1].endswith("== 'b'"))
        self.assertEqual(self.waits_for("fail"), ["decide"])
        self.assertEqual(self.waits_for("after-failure"), ["fail"])
        after = self.tasks["after-failure"]
        self.assertEqual(after["triggerPolicy"]["strategy"], "ALL_UPSTREAM_TASKS_COMPLETED")
        # The config's dependencies, as the spec holds them (the loop stands for "item").
        for name, settings in self.trial["tasks"].items():
            if "after" in settings:
                expected = sorted(
                    "for-loop" if task == "item" else task for task in settings["after"]
                )
                found = sorted(
                    "for-loop" if task.startswith("for-loop") else task
                    for task in self.waits_for(name)
                )
                self.assertEqual(found, expected, name)

    def test_the_run_body_fails_slow_as_the_pipeline_account(self) -> None:
        deployment, run = request_parts({"deployment": DEPLOYMENT, "run": RUN})
        body = pipeline_job_body(self.spec, self.trial, deployment, run)
        self.assertEqual(body["runtimeConfig"]["failurePolicy"], FAIL_SLOW)
        self.assertEqual(body["runtimeConfig"]["parameterValues"], {"fail": "true"})
        self.assertEqual(body["runtimeConfig"]["gcsOutputDirectory"], RUN["pipeline_root"])
        self.assertEqual(body["serviceAccount"], "pipeline@example.invalid")
        self.assertEqual(
            body["labels"],
            {
                "milestone": "v2-s6-m0",
                "state": "s6m0-trial-hand",
                "folder": "scratch",
                "pipeline": "trial",
                "commit": "0123456789ab",
            },
        )
        self.assertEqual(len(spec_sha256(self.spec)), 64)
        json.dumps(body)  # the body is JSON as it is sent

    def test_the_schedule_body_starts_one_run_at_its_time(self) -> None:
        deployment, run = request_parts(
            {"deployment": DEPLOYMENT, "run": {**RUN, "schedule_at": "2999-01-02T03:04:00+00:00"}}
        )
        body = schedule_body(pipeline_job_body(self.spec, self.trial, deployment, run), run)
        # The minute of every hour, and a window of 30 minutes either side: one firing only.
        self.assertEqual(body["cron"], "TZ=UTC 4 * * * *")
        self.assertEqual(body["startTime"], "2999-01-02T02:34:00Z")
        self.assertEqual(body["endTime"], "2999-01-02T03:34:00Z")
        self.assertEqual(body["maxRunCount"], "1")
        self.assertEqual(body["maxConcurrentRunCount"], "1")
        self.assertEqual(
            body["createPipelineJobRequest"]["parent"],
            "projects/project-example/locations/us-central1",
        )
        self.assertEqual(
            body["createPipelineJobRequest"]["pipelineJob"]["displayName"], RUN["name"]
        )

    def test_a_schedule_in_the_past_is_refused(self) -> None:
        _, run = request_parts(
            {"deployment": DEPLOYMENT, "run": {**RUN, "schedule_at": "2020-01-01T00:00:00+00:00"}}
        )
        with self.assertRaises(ValueError):
            schedule_body({}, run)

    def test_a_draft_config_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            build_trial_pipeline({**self.trial, "status": "draft"}, deployment_from(DEPLOYMENT))

    def test_a_deployment_with_an_unknown_key_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            deployment_from({**DEPLOYMENT, "project": "project-example"})


class RunLabelsTest(unittest.TestCase):
    def test_a_commit_label_that_is_not_12_hex_characters_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            run_labels({"pipeline": "trial"}, "scratch/s6m0-trial-hand", "v2-s6-m0", "HEAD")


if __name__ == "__main__":
    unittest.main()
