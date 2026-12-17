"""The pipeline of the orchestrator's trial (v2-s6-m0; docs/mlops_v2.md §17).

A toy pipeline on Vertex AI Pipelines. Its graph comes from configs/v2/orchestrator_trial.yaml:

    cpu ─> items ─> loop over items (parallelism 3) ─┐
    gpu ─────────────────────────────────────────────┴─> decide ─> branch-a  (if decide == "a")
                                                                ├> branch-b  (if decide == "b")
                                                                └> fail ─> after-failure
                                                                           (ignores the failure)

Every task is a Vertex AI custom job (google-cloud-pipeline-components'
create_custom_training_job_from_component): a named machine type, the image by its digest,
the runtime account of v2 jobs, a time limit, no restart, the v2 environment and the labels.
Every task runs `python scripts/v2_pipeline_trial.py --task <task> ...` in the project's image;
caching is off and no task gets a retry.

What the deployment names (the images, the accounts, the bucket's paths) is given at compile
time by infra/operate.sh and is never written into the repository: the compiled spec stays in
a temporary folder outside it (the advisor's answer 7 of 2026-12-17).

This module imports nothing of hmrec (it runs in orchestration/'s own environment).
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from google_cloud_pipeline_components.v1.custom_job import utils as custom_job_utils
from kfp import dsl
from kfp.dsl.base_component import BaseComponent
from kfp.dsl.placeholders import CommandLineElement

SCRIPT = "scripts/v2_pipeline_trial.py"
TASK_FAIL = "fail"
TASK_AFTER_FAILURE = "after-failure"


@dataclass(frozen=True)
class Deployment:
    """What a compiled run names in the cloud; given by infra/operate.sh, never committed.

    Attributes:
        region: The region of the run and its custom jobs.
        state: The state below the v2 bucket, "<folder>/<name>" (scratch/s6m0-trial-hand).
        state_root: The state's path in a container (/gcs/<bucket>/<state>).
        inputs_root: The inputs' path in a container (/gcs/<bucket>/inputs).
        images: Image kind ("pipeline", "gpu") -> image URI with its digest.
        digests: Image kind -> its digest (sha256:...), for HMREC_IMAGE_DIGEST.
        runtime_service_account: The account every task's custom job runs as.
        driver_library_path: The NVIDIA driver's library folders in a GPU container.
        milestone: The milestone of the run (v2-s6-m0).
    """

    region: str
    state: str
    state_root: str
    inputs_root: str
    images: Mapping[str, str]
    digests: Mapping[str, str]
    runtime_service_account: str
    driver_library_path: str
    milestone: str

    @property
    def state_folder(self) -> str:
        """The state's folder below the bucket ("scratch")."""
        return self.state.split("/", 1)[0]

    @property
    def state_name(self) -> str:
        """The state's name ("s6m0-trial-hand")."""
        return self.state.split("/", 1)[1]


def deployment_from(raw: Mapping[str, Any]) -> Deployment:
    """Build the deployment from its JSON object; fail on a missing or unknown key."""
    expected = set(Deployment.__dataclass_fields__)
    if set(raw) != expected:
        raise ValueError(f"the deployment holds exactly {sorted(expected)}, got {sorted(raw)}")
    return Deployment(**raw)


def task_environment(
    deployment: Deployment, machine: Mapping[str, Any], image_kind: str
) -> list[dict[str, str]]:
    """The environment of a task's container: that of infra/operate.sh v2-submit.

    The roots below the v2 bucket, the image digest, the machine type, the threads and the
    milestone; for a GPU task also the device and the driver's environment.
    """
    environment = {
        "HMREC_PIPELINE_INPUTS_ROOT": deployment.inputs_root,
        "HMREC_PIPELINE_STATE_ROOT": deployment.state_root,
        "HMREC_IMAGE_DIGEST": deployment.digests[image_kind],
        "HMREC_V2_MACHINE_TYPE": str(machine["machine_type"]),
        "HMREC_V2_THREADS": str(machine["threads"]),
        "HMREC_V2_MILESTONE": deployment.milestone,
    }
    if image_kind == "gpu":
        environment.update(
            {
                "HMREC_V2_DEVICE": "cuda",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "LD_LIBRARY_PATH": deployment.driver_library_path,
                "NVIDIA_VISIBLE_DEVICES": "all",
                "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
            }
        )
    return [{"name": name, "value": value} for name, value in environment.items()]


def container_component(kind: str, image: str, task_name: str) -> Callable[..., Any]:
    """The container component of one kind of task, on `image`, named after its task.

    Kinds: "plain" (a marker task, named by its `task` input), "items" (an output list),
    "item" (a loop item), "decide" (an output string), "fail" (the run's `fail` parameter).
    Vertex AI names a run's task by its component, so every component carries its task's
    name (a plain task's, e.g. "branch-a", too): the run's task list then names the tasks.
    """
    command: list[CommandLineElement] = ["python", SCRIPT]
    ids = [
        "--run-id",
        dsl.PIPELINE_JOB_ID_PLACEHOLDER,
        "--task-id",
        dsl.PIPELINE_TASK_ID_PLACEHOLDER,
    ]
    if kind == "plain":

        def plain(task: str):
            return dsl.ContainerSpec(image=image, command=command, args=["--task", task, *ids])

        # The decorator takes the component's name from the function's name.
        plain.__name__ = task_name.replace("-", "_")
        return dsl.container_component(plain)
    if kind == "items":

        @dsl.container_component
        def items(items: dsl.OutputPath(list)):
            return dsl.ContainerSpec(
                image=image, command=command, args=["--task", "items", *ids, "--output", items]
            )

        return items
    if kind == "item":

        @dsl.container_component
        def item(item: str):
            return dsl.ContainerSpec(
                image=image, command=command, args=["--task", "item", *ids, "--item", item]
            )

        return item
    if kind == "decide":

        @dsl.container_component
        def decide(choice: dsl.OutputPath(str)):
            return dsl.ContainerSpec(
                image=image, command=command, args=["--task", "decide", *ids, "--output", choice]
            )

        return decide
    if kind == "fail":

        @dsl.container_component
        def fail(fail: str):
            return dsl.ContainerSpec(
                image=image, command=command, args=["--task", TASK_FAIL, *ids, "--fail", fail]
            )

        return fail
    raise ValueError(f"unknown kind of task: {kind}")


def kind_of(task: str) -> str:
    """The container kind of a task of the trial."""
    kinds = {"items": "items", "item": "item", "decide": "decide", TASK_FAIL: "fail"}
    return kinds.get(task, "plain")


def custom_job_task(trial: Mapping[str, Any], deployment: Deployment, task: str) -> BaseComponent:
    """A task of the trial as a Vertex AI custom job (machine, image, account, limit, labels)."""
    settings = trial["tasks"][task]
    machine = trial["machines"][settings["machine"]]
    image_kind = str(machine["image"])
    accelerator: dict[str, Any] = {}
    if "accelerator" in machine:
        accelerator = {"accelerator_type": machine["accelerator"], "accelerator_count": 1}
    labels = {
        "milestone": deployment.milestone,
        "state": deployment.state_name,
        "folder": deployment.state_folder,
        "machine": str(machine["machine_type"]),
        "threads": str(machine["threads"]),
        "pipeline": str(trial["pipeline"]),
        "task": task,
    }
    component = custom_job_utils.create_custom_training_job_from_component(
        container_component(kind_of(task), deployment.images[image_kind], task),
        display_name=f"{trial['pipeline']}-{task}",
        machine_type=str(machine["machine_type"]),
        # The component always writes a disk spec (pd-ssd of 100 GB by default); a C4 machine
        # refuses any boot disk but hyperdisk-balanced (the trial's run of 2026-12-17). The
        # config names type and size per machine: what Vertex AI gave v2-submit's jobs.
        boot_disk_type=str(machine["boot_disk"]),
        boot_disk_size_gb=int(machine["boot_disk_gb"]),
        timeout=f"{int(settings['timeout_minutes']) * 60}s",
        # No restart: a task that stopped is looked at before anything runs again.
        restart_job_on_worker_restart=False,
        service_account=deployment.runtime_service_account,
        labels=labels,
        env=task_environment(deployment, machine, image_kind),
        strategy="STANDARD",
        **accelerator,
    )
    if not isinstance(component, BaseComponent):
        raise TypeError(f"the custom-job wrapper returned {type(component).__name__}")
    return component


def every_input(component: BaseComponent, given: Mapping[str, Any]) -> dict[str, Any]:
    """`given` plus every other optional input of a custom-job task, at its default.

    kfp 2.18.3's ignore_upstream_failure() reads EVERY input of the task and fails with a
    KeyError on one that was left at its default (found on 2026-12-17). The custom-job
    component drops empty values before it creates the job, so an empty dict or list stands
    for a default of None.
    """
    arguments = dict(given)
    inputs = component.component_spec.inputs or {}
    for name, spec in inputs.items():
        if name in arguments or not spec.optional:
            continue
        if spec.default is not None:
            arguments[name] = spec.default
        else:
            arguments[name] = {} if spec.type == "Dict" else []
    return arguments


def build_trial_pipeline(trial: Mapping[str, Any], deployment: Deployment) -> Callable[..., Any]:
    """The trial's pipeline: the graph of the config, every task a custom job.

    Args:
        trial: configs/v2/orchestrator_trial.yaml as parsed.
        deployment: What the compiled run names in the cloud.

    Returns:
        The pipeline, with one parameter, `fail` ("true" or "false").
    """
    if trial.get("status") != "final":
        raise ValueError("the trial is compiled only from its final config")
    jobs = {task: custom_job_task(trial, deployment, task) for task in trial["tasks"]}
    location = {"location": deployment.region}
    loop = trial["loop"]

    @dsl.pipeline(name=str(trial["pipeline"]), description="v2-s6-m0: the orchestrator's trial")
    def trial_pipeline(fail: str = "false"):
        cpu = jobs["cpu"](task="cpu", **location).set_display_name("cpu")
        gpu = jobs["gpu"](task="gpu", **location).set_display_name("gpu")
        items = jobs["items"](**location).set_display_name("items").after(cpu)
        with dsl.ParallelFor(items.outputs["items"], parallelism=int(loop["parallelism"])) as name:
            item = jobs["item"](item=name, **location).set_display_name("item")
        decide = jobs["decide"](**location).set_display_name("decide").after(gpu, item)
        choice = decide.outputs["choice"]
        with dsl.If(choice == "a"):
            branch_a = jobs["branch-a"](task="branch-a", **location).set_display_name("branch-a")
        with dsl.If(choice == "b"):
            branch_b = jobs["branch-b"](task="branch-b", **location).set_display_name("branch-b")
        failing = jobs[TASK_FAIL](fail=fail, **location).set_display_name(TASK_FAIL).after(decide)
        after_arguments = every_input(
            jobs[TASK_AFTER_FAILURE], {"task": TASK_AFTER_FAILURE, **location}
        )
        after = jobs[TASK_AFTER_FAILURE](**after_arguments).set_display_name(TASK_AFTER_FAILURE)
        after.after(failing).ignore_upstream_failure()
        # Caching off for every task: the project's state decides what is finished (§6.3).
        for task in (cpu, gpu, items, item, decide, branch_a, branch_b, failing, after):
            task.set_caching_options(False)

    return trial_pipeline
