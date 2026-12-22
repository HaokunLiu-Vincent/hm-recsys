"""The tick of v2 as a Vertex AI pipeline (v2-s6-m1; docs/mlops_v2.md §4).

Compiled on the laptop from committed code and configs/v2/tick.yaml by compile_request.py, in a
temporary folder outside the repository; never in an image. Every task is a Vertex AI custom job
(Google Cloud Pipeline Components' create_custom_training_job_from_component) that runs
`python scripts/v2_tick.py --task <task> ...` in the project's image: a named machine type, the
image by its digest, the runtime account of v2 jobs, the task's time limit, no restart, the boot
disk v2-submit's jobs get, the v2 environment, the labels. The pipeline itself decides nothing:

    guard          decides the tick from the state; its outputs are the plan (passed to every
                   task), the shards still to run (the loop), whether the tick opens a week, and
                   whether there is a tick at all
    the close      c1-ingest, then c3-samples, c4-chain-r6, c4-chain-r12; c2-evaluate after
                   c3-samples (in full-customer mode c3-samples moves the closed week's buyers'
                   rows from the shards, and c2-evaluate reads them; docs/mlops_v2.md §7)
    the open       only when guard says the tick opens a week: o1-base after c1-ingest; o2, o3 and
                   o4 after c3-samples; o4-ready after o4-dcn, even after its failure; the loop over
                   the shards (o5-shard, then o6-dcn if o4-ready says "yes") at the config's
                   parallelism; o7-decide after the loop, even after a failure
                   (ignore_upstream_failure, with the trial's workaround); o8-publish after
                   o7-decide and c2-evaluate, only when the answer is not "stop"

kfp lifts a dependency of a task INSIDE a loop or a condition on a task OUTSIDE it to the whole
group. So nothing inside the loop may wait for o4-dcn itself: its failure would stop every shard,
also the LightGBM scores a degraded release is served from (docs/mlops_v2.md §10; v2-s6-m3).

Caching is off for every task: the project's state decides what is finished (§6.3). The run's
one parameter is fail_task, a failure injected on purpose, which guard refuses outside the states
the config allows.

build_chains_pipeline is the small pipeline of one drill of v2-s6-m4 (the chains' recovery after a
withdrawn release, §9.4): guard, c1-ingest and the two chains' tasks, the same components, on a
drill state only. What a drill's run may ask for beyond the tick is orchestration/drills.py.
"""

from collections.abc import Callable, Mapping
from typing import Any

from drills import alert_note, is_drill
from google_cloud_pipeline_components.v1.custom_job import utils as custom_job_utils
from kfp import dsl
from kfp.dsl.base_component import BaseComponent
from kfp.dsl.placeholders import CommandLineElement
from trial import Deployment, every_input, task_environment

SCRIPT = "scripts/v2_tick.py"
PIPELINE = "tick"
GUARD, READY, DECIDE, PUBLISH = "guard", "o4-ready", "o7-decide", "o8-publish"
# The tasks that run after a failure and answer from the state (one output, "decision").
ANSWERS = (READY, DECIDE)
SHARD_TASKS = ("o5-shard", "o6-dcn")
INGEST = "c1-ingest"
CHAIN_TASKS = ("c4-chain-r6", "c4-chain-r12")


def task_arguments(task: str, deployment: Deployment) -> list[CommandLineElement]:
    """The arguments every task gets: its name, the run, its id, the two digests."""
    return [
        "--task",
        task,
        "--run",
        dsl.PIPELINE_JOB_ID_PLACEHOLDER,
        "--task-id",
        dsl.PIPELINE_TASK_ID_PLACEHOLDER,
        "--pipeline-digest",
        deployment.digests["pipeline"],
        "--gpu-digest",
        deployment.digests["gpu"],
    ]


def container_component(task: str, image: str, deployment: Deployment) -> Callable[..., Any]:
    """The container component of a task, on `image`, named after the task.

    Kinds: guard (four outputs), a loop task (a shard), o4-ready and o7-decide (one output),
    o8-publish (the answer), and every other task (the plan only). Vertex AI names a run's task by
    its component, so each component carries its task's name.
    """
    command: list[CommandLineElement] = ["python", SCRIPT]
    fixed = task_arguments(task, deployment)
    if task == GUARD:

        @dsl.container_component
        def guard(
            fail_task: str,
            plan: dsl.OutputPath(str),
            shards: dsl.OutputPath(list),
            opens: dsl.OutputPath(str),
            ticks: dsl.OutputPath(str),
        ):
            return dsl.ContainerSpec(
                image=image,
                command=command,
                args=[
                    *fixed,
                    "--fail-task",
                    fail_task,
                    "--output",
                    plan,
                    "--shards-output",
                    shards,
                    "--opens-output",
                    opens,
                    "--ticks-output",
                    ticks,
                ],
            )

        return guard
    if task in SHARD_TASKS:

        def shard_task(plan: str, shard: str, fail_task: str):
            return dsl.ContainerSpec(
                image=image,
                command=command,
                args=[*fixed, "--plan", plan, "--shard", shard, "--fail-task", fail_task],
            )

        shard_task.__name__ = task.replace("-", "_")
        return dsl.container_component(shard_task)
    if task in ANSWERS:
        # kfp gives ignore_upstream_failure() only to a task whose inputs from upstream tasks
        # have a default: both run inside guard's conditions, so their plan is always set.
        def answer(fail_task: str, decision: dsl.OutputPath(str), plan: str = ""):
            return dsl.ContainerSpec(
                image=image,
                command=command,
                args=[*fixed, "--plan", plan, "--fail-task", fail_task, "--output", decision],
            )

        answer.__name__ = task.replace("-", "_")
        return dsl.container_component(answer)
    if task == PUBLISH:

        @dsl.container_component
        def o8_publish(plan: str, served: str, fail_task: str):
            return dsl.ContainerSpec(
                image=image,
                command=command,
                args=[*fixed, "--plan", plan, "--served", served, "--fail-task", fail_task],
            )

        return o8_publish

    def plain(plan: str, fail_task: str):
        return dsl.ContainerSpec(
            image=image, command=command, args=[*fixed, "--plan", plan, "--fail-task", fail_task]
        )

    # The decorator takes the component's name from the function's name.
    plain.__name__ = task.replace("-", "_")
    return dsl.container_component(plain)


def custom_job_task(tick: Mapping[str, Any], deployment: Deployment, task: str) -> BaseComponent:
    """A task of the tick as a Vertex AI custom job (machine, image, account, limit, labels)."""
    settings = tick["tasks"][task]
    machine = tick["machines"][settings["machine"]]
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
        "pipeline": PIPELINE,
        "task": task,
    }
    component = custom_job_utils.create_custom_training_job_from_component(
        container_component(task, deployment.images[image_kind], deployment),
        display_name=f"{PIPELINE}-{task}",
        machine_type=str(machine["machine_type"]),
        # The boot disk v2-submit's jobs get (docs/mlops_v2.md §17.4): a C4 machine takes only
        # hyperdisk-balanced.
        boot_disk_type=str(machine["boot_disk"]),
        boot_disk_size_gb=int(machine["boot_disk_gb"]),
        timeout=f"{int(settings['timeout_minutes']) * 60}s",
        # No restart: a task that stopped is looked at before anything runs again.
        restart_job_on_worker_restart=False,
        service_account=deployment.runtime_service_account,
        labels=labels,
        env=[
            *task_environment(deployment, machine, image_kind),
            *alert_note(tick, deployment.state_name),
        ],
        strategy="STANDARD",
        **accelerator,
    )
    if not isinstance(component, BaseComponent):
        raise TypeError(f"the custom-job wrapper returned {type(component).__name__}")
    return component


def build_tick_pipeline(tick: Mapping[str, Any], deployment: Deployment) -> Callable[..., Any]:
    """The tick's pipeline: the graph of configs/v2/tick.yaml, every task a custom job.

    Args:
        tick: configs/v2/tick.yaml as parsed.
        deployment: What the compiled run names in the cloud.

    Returns:
        The pipeline, with one parameter, fail_task ("" or "<task>:<step>").
    """
    if tick.get("status") != "final":
        raise ValueError("the tick is compiled only from its final config")
    jobs = {task: custom_job_task(tick, deployment, task) for task in tick["tasks"]}
    location = {"location": deployment.region}
    parallelism = int(tick["loop"]["parallelism"])

    @dsl.pipeline(name=PIPELINE, description="v2-s6: the weekly tick of v2")
    def tick_pipeline(fail_task: str = ""):
        common = {"fail_task": fail_task, **location}
        guard = jobs[GUARD](**common).set_display_name(GUARD)
        plan = guard.outputs["plan"]
        tasks = [guard]
        with dsl.If(guard.outputs["ticks"] == "yes"):
            ingest = jobs["c1-ingest"](plan=plan, **common).set_display_name("c1-ingest")
            close = {
                name: jobs[name](plan=plan, **common).set_display_name(name).after(ingest)
                for name in ("c3-samples", "c4-chain-r6", "c4-chain-r12")
            }
            evaluate = jobs["c2-evaluate"](plan=plan, **common).set_display_name("c2-evaluate")
            close["c2-evaluate"] = evaluate.after(close["c3-samples"])
            tasks += [ingest, *close.values()]
            with dsl.If(guard.outputs["opens"] == "yes"):
                base = jobs["o1-base"](plan=plan, **common).set_display_name("o1-base")
                base.after(ingest)
                trained = {
                    name: jobs[name](plan=plan, **common)
                    .set_display_name(name)
                    .after(close["c3-samples"])
                    for name in ("o2-prerank", "o3-lgb", "o4-dcn")
                }
                ready_arguments = every_input(jobs[READY], {"plan": plan, **common})
                ready = jobs[READY](**ready_arguments).set_display_name(READY)
                ready.after(trained["o4-dcn"]).ignore_upstream_failure()
                with dsl.ParallelFor(guard.outputs["shards"], parallelism=parallelism) as shard:
                    o5 = jobs["o5-shard"](plan=plan, shard=shard, **common)
                    o5.set_display_name("o5-shard").after(
                        base,
                        trained["o2-prerank"],
                        trained["o3-lgb"],
                        close["c4-chain-r6"],
                        close["c4-chain-r12"],
                    )
                    with dsl.If(ready.outputs["decision"] == "yes"):
                        o6 = jobs["o6-dcn"](plan=plan, shard=shard, **common)
                        o6.set_display_name("o6-dcn").after(o5)
                decide_arguments = every_input(jobs[DECIDE], {"plan": plan, **common})
                decide = jobs[DECIDE](**decide_arguments).set_display_name(DECIDE)
                # After o5 is after the whole loop, o6-dcn in it too (see the module docstring).
                decide.after(o5).ignore_upstream_failure()
                served = decide.outputs["decision"]
                with dsl.If(served != "stop"):
                    publish = jobs[PUBLISH](plan=plan, served=served, **common)
                    publish.set_display_name(PUBLISH).after(decide, close["c2-evaluate"])
                tasks += [base, *trained.values(), ready, o5, o6, decide, publish]
        # Caching off for every task: the project's state decides what is finished (§6.3).
        for task in tasks:
            task.set_caching_options(False)

    return tick_pipeline


def build_chains_pipeline(tick: Mapping[str, Any], deployment: Deployment) -> Callable[..., Any]:
    """Drill 7's pipeline: guard, c1-ingest and the two chains' tasks of the tick (§9.4, §15).

    After the release of a week is withdrawn, guard opens the next attempt of its tick; its chain
    tasks start from the release before it. The rest of that tick would read the closed week's
    labels, which stage 6's door gives no drill, so only the chains' tasks run.

    Args:
        tick: configs/v2/tick.yaml as parsed.
        deployment: What the compiled run names in the cloud; its state is a drill state.

    Returns:
        The pipeline, with one parameter, fail_task.

    Raises:
        ValueError: If the state is no drill's, or the config is not final.
    """
    if tick.get("status") != "final":
        raise ValueError("the tick is compiled only from its final config")
    if not is_drill(tick, deployment.state_name):
        raise ValueError(f"the chains run alone only in a drill, not on {deployment.state_name}")
    jobs = {task: custom_job_task(tick, deployment, task) for task in (GUARD, INGEST, *CHAIN_TASKS)}
    location = {"location": deployment.region}

    @dsl.pipeline(name="tick-chains", description="v2-s6-m4, drill 7: the chains' recovery")
    def chains_pipeline(fail_task: str = ""):
        common = {"fail_task": fail_task, **location}
        guard = jobs[GUARD](**common).set_display_name(GUARD)
        tasks = [guard]
        with dsl.If(guard.outputs["ticks"] == "yes"):
            plan = guard.outputs["plan"]
            ingest = jobs[INGEST](plan=plan, **common).set_display_name(INGEST)
            tasks.append(ingest)
            for name in CHAIN_TASKS:
                chain = jobs[name](plan=plan, **common).set_display_name(name)
                tasks.append(chain.after(ingest))
        for task in tasks:
            task.set_caching_options(False)

    return chains_pipeline
