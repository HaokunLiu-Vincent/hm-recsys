"""The probe for m2's loop as a Vertex AI pipeline (v2-s6-m1; configs/v2/quota_probe.yaml).

Four custom jobs of c4-highcpu-16 in one loop at parallelism 4, one more than the region's
quota of C4 CPUs fits. Each runs `python scripts/v2_tick.py --probe --item <item>` in the
pipeline image and holds its machine; whether the fourth waits or fails is read from the run.
Compiled like the trial (compile_request.py), never in an image.
"""

from collections.abc import Callable, Mapping
from typing import Any

from google_cloud_pipeline_components.v1.custom_job import utils as custom_job_utils
from kfp import dsl
from kfp.dsl.base_component import BaseComponent
from kfp.dsl.placeholders import CommandLineElement
from trial import Deployment, task_environment

SCRIPT = "scripts/v2_tick.py"
PIPELINE = "probe"
TASK = "hold"


def hold_component(image: str) -> Callable[..., Any]:
    """The container component of one item: hold the machine, write one record."""
    command: list[CommandLineElement] = ["python", SCRIPT]

    @dsl.container_component
    def hold(item: str):
        return dsl.ContainerSpec(
            image=image,
            command=command,
            args=[
                "--probe",
                "--item",
                item,
                "--run",
                dsl.PIPELINE_JOB_ID_PLACEHOLDER,
                "--task-id",
                dsl.PIPELINE_TASK_ID_PLACEHOLDER,
            ],
        )

    return hold


def custom_job_task(probe: Mapping[str, Any], deployment: Deployment) -> BaseComponent:
    """The probe's task as a Vertex AI custom job (machine, image, account, limit, labels)."""
    settings = probe["tasks"][TASK]
    machine = probe["machines"][settings["machine"]]
    component = custom_job_utils.create_custom_training_job_from_component(
        hold_component(deployment.images[str(machine["image"])]),
        display_name=f"{PIPELINE}-{TASK}",
        machine_type=str(machine["machine_type"]),
        boot_disk_type=str(machine["boot_disk"]),
        boot_disk_size_gb=int(machine["boot_disk_gb"]),
        timeout=f"{int(settings['timeout_minutes']) * 60}s",
        restart_job_on_worker_restart=False,
        service_account=deployment.runtime_service_account,
        labels={
            "milestone": deployment.milestone,
            "state": deployment.state_name,
            "folder": deployment.state_folder,
            "machine": str(machine["machine_type"]),
            "threads": str(machine["threads"]),
            "pipeline": PIPELINE,
            "task": TASK,
        },
        env=task_environment(deployment, machine, str(machine["image"])),
        strategy="STANDARD",
    )
    if not isinstance(component, BaseComponent):
        raise TypeError(f"the custom-job wrapper returned {type(component).__name__}")
    return component


def build_probe_pipeline(probe: Mapping[str, Any], deployment: Deployment) -> Callable[..., Any]:
    """The probe's pipeline: one loop of the config's items at its parallelism."""
    if probe.get("status") != "final":
        raise ValueError("the probe is compiled only from its final config")
    job = custom_job_task(probe, deployment)
    # kfp types a loop's items as a list of int, float, str or dict (kfp.dsl.for_loop.ItemList).
    items: list[int | float | str | dict[str, Any]] = [str(item) for item in probe["items"]]

    @dsl.pipeline(name=PIPELINE, description="v2-s6-m1: does a fourth C4 job wait or fail?")
    def probe_pipeline():
        with dsl.ParallelFor(items, parallelism=int(probe["parallelism"])) as item:
            task = job(item=item, location=deployment.region).set_display_name(TASK)
            task.set_caching_options(False)

    return probe_pipeline
