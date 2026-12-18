"""What one task of the tick does, from its arguments (scripts/v2_tick.py; docs/mlops_v2.md §4.2).

A pipeline task's process has the pipeline state as its state root (HMREC_PIPELINE_STATE_ROOT) and
the bucket's inputs as its inputs root. It builds what its task needs:

    the pipeline state     records, tables, the pointer, the releases
    the work state         the attempt's own v2 state next to it, where stage 5's code runs
    the local inputs       the inputs copied to the local disk with the TICK's transactions file
                           (hmrec.tick_v2.inputs.tick_view): no row on or after the anchor
    the view               stage 5 m0's context on the work state (hmrec.tick_v2.view)

and runs its unit through hmrec.tick_v2.task.run_unit. A side's steps are imported inside the
function that runs them, so a process imports torch or lightgbm, never both; o5-shard runs every
step in its own process (step_kinds). guard and o7-decide decide again in every run: they write
rows, not a task record.

This module imports neither torch nor lightgbm at the top.
"""

import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

from hmrec.frozen_candidates.job import committed_stamp
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.logging_utils import get_logger
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id
from hmrec.tick_v2.guard import (
    CLOSE_ONLY,
    OPEN,
    RunIdentity,
    TickPlan,
    decide,
    decode_plan,
    encode_plan,
    previous_release,
    release_work_state,
)
from hmrec.tick_v2.layout import PipelineState, StateNames
from hmrec.tick_v2.records import FileEntry, append_tick_row, folder_entries
from hmrec.tick_v2.settings import BUYERS, TickSettings, check_frozen_files, load_tick_settings
from hmrec.tick_v2.task import UnitContext, check_injection, run_unit, try_key
from hmrec.tick_v2.view import TickView, TickWeek, is_full_shard, shard_view, tick_view
from hmrec.v2_runtime import read_v2_milestone

LOGGER = get_logger("tick_v2.job")

# o5-shard's steps, kind by kind, each in its own process (torch: candidates, week, wide;
# LightGBM: panel, lgb; plain: lgb_order).
SHARD_KINDS = ("candidates", "week", "panel", "wide", "lgb", "lgb_order")


@dataclass(frozen=True)
class TaskArgs:
    """A task's arguments.

    Attributes:
        task: The task's name.
        plan: guard's plan, as JSON ("" for guard).
        run: The pipeline run's number.
        task_id: The pipeline task's id ({{$.pipeline_task_uuid}}).
        shard: The shard of a loop task ("").
        fail_task: The injected failure ("").
        digests: (the pipeline image's, the GPU image's).
        output: Where guard writes its plan and o7-decide its answer ("").
        served: o8-publish's input: o7-decide's answer ("blend" or "lightgbm"; "" otherwise).
        guard_outputs: guard's other outputs: (the shards' list, "opens" yes/no, "ticks" yes/no).
    """

    task: str
    plan: str
    run: str
    task_id: str
    shard: str
    fail_task: str
    digests: tuple[str, str]
    output: str
    served: str
    guard_outputs: tuple[str, str, str] = ("", "", "")


@dataclass(frozen=True)
class TaskContext:
    """What a task's process holds.

    Attributes:
        project: The repository's paths.
        process: The v2 process (its state root is the pipeline state).
        settings: configs/v2/tick.yaml.
        state_name: The pipeline state's name.
        state: The pipeline state.
        bucket_root: The bucket's mount.
        identity: The run and its code.
    """

    project: ProjectPaths
    process: V2Process
    settings: TickSettings
    state_name: str
    state: PipelineState
    bucket_root: Path
    identity: RunIdentity


def task_context(
    project: ProjectPaths, environment: Mapping[str, str], args: TaskArgs
) -> TaskContext:
    """The context of a pipeline task.

    Raises:
        ValueError: If the process is not a v2 process on a pipeline state of the config, or a
            lock or a frozen config changed.
    """
    process = load_v2_process(project, environment)
    settings = load_tick_settings(project.tick_config_file)
    check_frozen_files(project.project_root, settings)
    root = process.paths.state_root
    settings.state(root.name)
    stamp = committed_stamp(project)
    identity = RunIdentity(args.run, stamp.git_commit, *args.digests)
    return TaskContext(
        project, process, settings, root.name, PipelineState(root), root.parent.parent, identity
    )


def work_paths(context: TaskContext, plan: TickPlan) -> RecallDiagnosisPaths:
    """The process's paths on the attempt's work state (the inputs still the bucket's)."""
    return replace(context.process.paths, state_root=context.bucket_root / plan.work_state)


def tick_week(context: TaskContext, plan: TickPlan) -> TickWeek:
    """What the view needs to know of this tick (see hmrec.tick_v2.view)."""
    if plan.anchor is None:
        raise ValueError("a view exists only inside a tick")
    names = StateNames(context.settings.state_folder, context.state_name)
    previous = previous_release(context.state, plan.anchor)
    previous_state = ""
    if previous is not None:
        previous_state = release_work_state(context.state, previous)
    return TickWeek(
        plan.week,
        plan.anchor,
        read_v2_milestone(),
        plan.work_state,
        names.bootstrap_key(),
        previous_state,
        week_states(context.settings, plan.week),
    )


def week_states(settings: TickSettings, week: str) -> dict[str, str]:
    """Where each training week's samples and wide table are.

    The bootstrap's window is in the bootstrap state; the week this tick closes (the config's
    week before it) is in its own work state, where its c3-samples writes them.
    """
    states = {name: "boot" for name in settings.window}
    names = list(settings.weeks)
    position = names.index(week)
    if position > 0:
        states[names[position - 1]] = "own"
    return states


def local_view(context: TaskContext, plan: TickPlan, run_id: str, script: str) -> TickView:
    """The view of the work state with the tick's local inputs (c1-ingest has run)."""
    from hmrec.tick_v2.inputs import tick_view as inputs_view  # noqa: PLC0415  (polars)

    paths = work_paths(context, plan)
    folder = load_gpu_compute_settings(context.project.gpu_compute_config_file).local_inputs_folder
    local = inputs_view(paths, paths.state_root, folder)
    stamp = committed_stamp(context.project)
    return tick_view(
        context.process, local, context.settings, tick_week(context, plan), (stamp, run_id, script)
    )


def unit_name(task: str, shard: str) -> str:
    """The unit: the task, or "<task>-<shard>" in lower case for a loop task."""
    return f"{task}-{shard.lower()}" if shard else task


def runtime_fields(environment: Mapping[str, str]) -> dict[str, str]:
    """The machine type and the thread setting of this process (for the records)."""
    return {
        "machine_type": environment.get("HMREC_V2_MACHINE_TYPE", ""),
        "threads": environment.get("HMREC_V2_THREADS", ""),
    }


def run_guard(context: TaskContext, args: TaskArgs) -> TickPlan:
    """guard: the plan of this run (written to the output path and to ticks.csv)."""
    from hmrec.tick_v2.bootstrap import bootstrap_complete  # noqa: PLC0415

    names = StateNames(context.settings.state_folder, context.state_name)
    if not bootstrap_complete(context.bucket_root / names.bootstrap_key()):
        raise ValueError(f"{names.bootstrap_key()} is not complete: run the bootstrap first")
    check_injection(args.fail_task, context.state_name, context.settings.injection_states)
    plan = decide(context.settings, context.state_name, context.state, context.identity)
    decision = plan.decision()
    append_tick_row(
        context.state.results,
        {
            "run": context.identity.run,
            "anchor": plan.plain()["anchor"],
            "week": plan.week,
            "attempt": str(plan.attempt),
            "kind": plan.kind,
            "decision": decision,
            "work_state": plan.work_state,
            "git_commit": context.identity.git_commit,
            "pipeline_digest": context.identity.pipeline_digest,
            "gpu_digest": context.identity.gpu_digest,
        },
    )
    write_output(args.output, encode_plan(plan))
    shards, opens, ticks = args.guard_outputs
    write_output(shards, json.dumps(list(plan.shards)))
    write_output(opens, "yes" if plan.kind == "open" else "no")
    write_output(ticks, "no" if plan.anchor is None else "yes")
    return plan


def write_output(path: str, value: str) -> None:
    """A task's output parameter (the orchestrator reads the file)."""
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(value, encoding="utf-8")


def unit_context(
    context: TaskContext, args: TaskArgs, plan: TickPlan, environment: Mapping[str, str]
) -> UnitContext:
    """The unit's context."""
    unit = unit_name(args.task, args.shard)
    return UnitContext(
        context.state,
        plan,
        context.identity,
        unit,
        try_key(unit, args.task_id),
        runtime_fields(environment),
        args.fail_task,
    )


def run_task(
    project: ProjectPaths, environment: Mapping[str, str], args: TaskArgs, script: Path
) -> int:
    """One pipeline task (see the module docstring); 0 when it finished or was finished before.

    Raises:
        Exception: Whatever the task's work raised (the run then ends FAILED).
    """
    context = task_context(project, environment, args)
    if args.task == "guard":
        run_guard(context, args)
        return 0
    plan = decode_plan(args.plan)
    if plan.anchor is None:
        return 0
    check_injection(args.fail_task, context.state_name, context.settings.injection_states)
    if args.task == "o7-decide":
        return run_decide(context, args, plan, script)
    unit = unit_context(context, args, plan, environment)
    work = task_work(context, args, plan, unit, script)
    run_unit(unit, work, time.perf_counter)
    return 0


def run_decide(context: TaskContext, args: TaskArgs, plan: TickPlan, script: Path) -> int:
    """o7-decide: the answer from the state, written to the output path (every run)."""
    from hmrec.tick_v2.steps_plain import decide as decide_ranker  # noqa: PLC0415

    view = local_view(context, plan, new_run_id(args.task), script.name)
    # Every shard of the tick, not only the ones this run started: a resumed run's plan names
    # only the shards whose o6-dcn had not finished.
    answer = decide_ranker(view, context.settings.shards_of(context.state_name, plan.week))
    write_output(args.output, answer)
    return 0


def task_work(
    context: TaskContext, args: TaskArgs, plan: TickPlan, unit: UnitContext, script: Path
) -> Callable[[], tuple[list[FileEntry], dict[str, Any]]]:
    """The unit's work, as a function run_unit calls."""
    from hmrec.tick_v2 import job_tasks  # noqa: PLC0415  (imports a side only when it runs)

    return lambda: job_tasks.run(context, args, plan, unit, script)


def environment_for_steps(
    context: TaskContext, plan: TickPlan, local_inputs: Path, environment: Mapping[str, str]
) -> dict[str, str]:
    """The environment of o5-shard's step processes.

    The work state and the local inputs; no job key (a step is not a job).
    """
    from hmrec.job_once import without_job_key  # noqa: PLC0415
    from hmrec.paths import PIPELINE_INPUTS_ROOT_VARIABLE  # noqa: PLC0415

    state_variable = "HMREC_PIPELINE_STATE_ROOT"
    return {
        **without_job_key(environment),
        state_variable: str(context.bucket_root / plan.work_state),
        PIPELINE_INPUTS_ROOT_VARIABLE: str(local_inputs),
    }


def folder_files(folders: list[Path], bucket_root: Path) -> list[FileEntry]:
    """The files of committed folders (with their records), as a task's record names them."""
    return [entry for folder in folders for entry in folder_entries(folder, bucket_root)]


def plan_argument(plan: TickPlan) -> str:
    """The plan as one command-line argument (base64url, as guard passes it to the tasks)."""
    return encode_plan(plan)


def step_view(
    project: ProjectPaths,
    environment: Mapping[str, str],
    plan: TickPlan,
    unit: tuple[str, str],
    ids: tuple[str, str],
) -> TickView:
    """The shard's view in an o5-shard step process (unit: the state's name, the shard).

    Its state root is the work state, its inputs the task's local copy. In full-customer mode the
    shard is a week of its own in the view (hmrec.tick_v2.view.shard_view).
    """
    state_name, shard = unit
    process = load_v2_process(project, environment)
    settings = load_tick_settings(project.tick_config_file)
    root = process.paths.state_root
    pipeline = root.parent / state_name
    context = TaskContext(
        project,
        process,
        settings,
        state_name,
        PipelineState(pipeline),
        root.parent.parent,
        RunIdentity("", "", "", ""),
    )
    stamp = committed_stamp(project)
    run_id, script = ids
    view = tick_view(
        process, process.paths, settings, tick_week(context, plan), (stamp, run_id, script)
    )
    return shard_view(view, shard, settings.full.shard_phase)


def environment_value(name: str) -> str:
    """A variable of this process's environment ("" if unset)."""
    return os.environ.get(name, "")


def run_shard_step(view: TickView, kind: str, shard: str, step: str) -> None:
    """One step of o5-shard in THIS process; its side is imported here only.

    `view` is the shard's view (shard_step_view). In buyers mode the shard is the tick's week and
    the steps are stage 5's for a week; in full-customer mode a shard is a week of its own, and its
    candidates, table and LightGBM scores name the tick's models (hmrec.tick_v2.shards_torch,
    steps_lgb.full_lgb_scores).

    Raises:
        ValueError: For an unknown kind.
    """
    full = is_full_shard(view, shard)
    if kind == "candidates" and full:
        from hmrec.tick_v2.shards_torch import full_candidate_step  # noqa: PLC0415

        full_candidate_step(view, shard, step)
    elif kind == "candidates":
        from hmrec.tick_v2.steps_torch import candidates_step  # noqa: PLC0415

        candidates_step(view, shard, step)
    elif kind == "week" and full:
        from hmrec.tick_v2.shards_torch import full_week_step  # noqa: PLC0415

        full_week_step(view, shard, step)
    elif kind == "week":
        from hmrec.tick_v2.steps_torch import week_step  # noqa: PLC0415

        week_step(view, shard, step)
    elif kind == "lgb" and full:
        from hmrec.tick_v2.steps_lgb import full_lgb_scores  # noqa: PLC0415

        full_lgb_scores(view, shard)
    elif kind == "wide":
        from hmrec.tick_v2.steps_torch import wide_step  # noqa: PLC0415

        wide_step(view, shard)
    elif kind == "panel":
        from hmrec.tick_v2.steps_lgb import shard_panel  # noqa: PLC0415

        shard_panel(view, shard)
    elif kind == "lgb":
        from hmrec.tick_v2.steps_lgb import shard_lgb_scores  # noqa: PLC0415

        shard_lgb_scores(view, shard)
    elif kind == "lgb_order":
        from hmrec.tick_v2.steps_plain import lgb_alone_order  # noqa: PLC0415

        lgb_alone_order(view, shard)
    else:
        raise ValueError(f"o5-shard has no step kind {kind!r}; the kinds are {SHARD_KINDS}")


def run_bootstrap(
    project: ProjectPaths, environment: Mapping[str, str], script: str
) -> dict[str, Any]:
    """The bootstrap state of the process's pipeline state, copied once; its record.

    A job of its own, before the state's first tick.

    Raises:
        FileExistsError: If the bootstrap is complete already.
    """
    from hmrec.tick_v2.bootstrap import build_bootstrap  # noqa: PLC0415

    process = load_v2_process(project, environment)
    settings = load_tick_settings(project.tick_config_file)
    check_frozen_files(project.project_root, settings)
    root = process.paths.state_root
    state = settings.state(root.name)
    names = StateNames(settings.state_folder, state.name)
    entries = list(settings.bootstrap)
    if state.mode == BUYERS:
        entries += list(settings.rehearsal_inputs)
    stamp = committed_stamp(project)
    return build_bootstrap(
        entries,
        root.parent.parent,
        root.parent.parent / names.bootstrap_key(),
        {
            "state": names.pipeline_key(),
            "git_commit": stamp.git_commit,
            "script": script,
            "milestone": read_v2_milestone(),
        },
    )


def run_probe(project: ProjectPaths, environment: Mapping[str, str], item: str, run: str) -> int:
    """One item of the probe for m2's loop (configs/v2/quota_probe.yaml); 0 when it held."""
    import yaml  # noqa: PLC0415

    from hmrec.tick_v2.probe import hold  # noqa: PLC0415

    process = load_v2_process(project, environment)
    probe = yaml.safe_load(project.quota_probe_config_file.read_text(encoding="utf-8"))
    if f"{process.paths.state_root.parent.name}/{process.paths.state_root.name}" != probe["state"]:
        raise ValueError(f"the probe runs on {probe['state']}, not on {process.paths.state_root}")
    if item not in probe["items"]:
        raise ValueError(f"the probe has no item {item!r}")
    fields = {
        "run": run,
        **runtime_fields(environment),
        "git_commit": committed_stamp(project).git_commit,
    }
    hold(process.paths.state_root, item, float(probe["hold_seconds"]), fields, time.sleep)
    return 0


def run_compare(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> int:
    """One part of m1's or m2's acceptance, a job of its own; 0 if every rule held.

    m1's parts are hmrec.tick_v2.compare's; m2's are compare_full's, full-chains (m1's chain rule on
    the full-customer K tick), and check7 (the exact check of docs/mlops_v2.md §7).

    The table acceptance_<part>.csv of the pipeline state is written first, every row with its
    outcome; then a row that failed stops the job with an error (and the milestone).

    Raises:
        RuntimeError: If a row of the part failed its rule.
    """
    from hmrec.tick_v2.compare import (  # noqa: PLC0415  (polars)
        closed_attempt,
        load_acceptance,
        plain_part_rows,
        rehearsal_anchors,
        write_acceptance,
    )

    args = TaskArgs("compare", "", f"compare-{part}", "", "", "", ("", ""), "", "")
    context = task_context(project, environment, args)
    acceptance = load_acceptance(project.tick_config_file)
    if part in ("chains", "full-chains"):
        from hmrec.tick_v2.compare_chains import chain_rows  # noqa: PLC0415  (torch)

        if part == "chains":
            closing, kind = rehearsal_anchors(context.settings, context.state)[1], CLOSE_ONLY
        else:
            closing, kind = context.settings.replay_anchors[1], OPEN
        close = closed_attempt(context.settings, context.state, closing)
        work_state = close.work_root.relative_to(context.bucket_root).as_posix()
        week = context.settings.week_at(closing).name
        plan = TickPlan(closing, week, close.attempt, kind, work_state, False, ())
        view = local_view(context, plan, new_run_id(f"compare-{part}"), Path(script).name)
        rows = chain_rows(view, acceptance, context.state)
    elif part == "check7":
        from hmrec.tick_v2.check7 import run_check7  # noqa: PLC0415  (torch)
        from hmrec.tick_v2.compare_full import load_m2  # noqa: PLC0415

        rows = run_check7(context, load_m2(project.tick_config_file), Path(script))
    elif part.startswith("full-") or part == "releases":
        from hmrec.tick_v2.compare_full import full_part_rows, load_m2  # noqa: PLC0415

        m2 = load_m2(project.tick_config_file)
        rows = full_part_rows(part, context.settings, context.state, m2, context.process.paths)
    else:
        rows = plain_part_rows(part, context.settings, context.state, acceptance)
    failed = write_acceptance(context.state, part, rows)
    if failed:
        raise RuntimeError(f"{failed} rows of acceptance_{part}.csv failed their rule: stop")
    return 0


def run_supersede(
    project: ProjectPaths, environment: Mapping[str, str], anchor: str, attempt: int, reason: str
) -> int:
    """Supersede one open attempt of the process's pipeline state (hmrec.tick_v2.supersede); 0.

    A recorded job of its own (a person's decision): the commit that supersedes is the image's,
    the job its key.

    Raises:
        ValueError: If the attempt may not be superseded (nothing is written).
    """
    from hmrec.tick_v2.supersede import SupersedeRequest, supersede_attempt  # noqa: PLC0415

    run = environment.get("HMREC_V2_JOB_KEY", "supersede")
    digest = environment.get("HMREC_IMAGE_DIGEST", "")
    context = task_context(
        project, environment, TaskArgs("supersede", "", run, "", "", "", (digest, ""), "", "")
    )
    request = SupersedeRequest(date.fromisoformat(anchor), attempt, reason)
    record = supersede_attempt(context.settings, context.state, request, context.identity)
    LOGGER.info("superseded attempt %s at %s: %s", attempt, anchor, record["reason"])
    return 0


def run_release(
    project: ProjectPaths, environment: Mapping[str, str], command: str, what: tuple[str, str]
) -> int:
    """A rollback or a withdrawal of a release of the process's pipeline state; 0.

    A recorded job of its own (a person's decision; docs/mlops_v2.md §9.2, §9.3). A state whose
    releases are not served (the smoke) rolls back between its rehearsal releases.

    Args:
        project: The repository's paths.
        environment: The process's environment.
        command: "rollback" or "withdraw".
        what: (the target: previous, next or a release id; the reason of a withdrawal).

    Raises:
        ValueError: If the command is refused (nothing is moved or written).
    """
    from hmrec.tick_v2.pointer import ROLLBACK, Who, rollback, withdraw  # noqa: PLC0415

    run = environment.get("HMREC_V2_JOB_KEY", command)
    context = task_context(
        project, environment, TaskArgs(command, "", run, "", "", "", ("", ""), "", "")
    )
    who = Who(run, context.identity.git_commit, not context.settings.serves(context.state_name))
    target, reason = what
    if command == ROLLBACK:
        done = rollback(context.state, target, who)
    else:
        done = withdraw(context.state, target, reason, who)
    LOGGER.info("%s on %s: %s", command, context.state_name, done)
    return 0


def run_retention(
    project: ProjectPaths, environment: Mapping[str, str], anchor: str, delete_files: bool
) -> int:
    """Retention of a closed week of the process's pipeline state (hmrec.tick_v2.retention); 0.

    It lists by default; it deletes only with `delete_files`, which the agent passes only after
    the user's word (AGENTS.md §13). Every run writes its own table.
    """
    from hmrec.tick_v2 import retention as kept  # noqa: PLC0415

    run = environment.get("HMREC_V2_JOB_KEY", "retention")
    process = load_v2_process(project, environment)
    settings = load_tick_settings(project.tick_config_file)
    plan = kept.retention(settings, process.paths, date.fromisoformat(anchor), run)
    action = kept.DELETED if delete_files else kept.LISTED
    kept.record(plan.table, date.fromisoformat(anchor), plan.release, plan.files, action)
    total = sum(file.size for file in plan.files)
    if delete_files:
        kept.delete(plan.files)
    LOGGER.info("retention of %s: %d files, %d bytes, %s", anchor, len(plan.files), total, action)
    return 0
