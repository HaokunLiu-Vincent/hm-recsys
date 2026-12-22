"""The exact check of docs/mlops_v2.md §7, one job after the K tick (v2-s6-m2; torch side).

c3-samples of the K tick took T4's buyers' rows from the full-customer T4 tick's shards
(hmrec.tick_v2.buyers_view) and drew T4's samples from them. This check builds the same week in
BUYERS MODE, from the T4 tick's own R5 factors and models, and compares the two value for value:

    1. place     on the check state <pipeline>-check: stage 5 m0's frozen T4 query list (T4's
                 buyers, a file), the buyers' rows of the T4 tick's ONE R5 fit (no refit), the
                 bootstrap's chain checkpoints that predict T4 (the T4 tick used them), and the T4
                 tick's pre-ranker (hmrec.tick_v2.shards_torch.place_check_inputs)
    2. the week  m1's buyers-mode steps of o5-shard for T4, each in its own process: the
                 candidates, the table's steps (no samples), the panel (LightGBM side), the wide
                 table, with the T4 tick's inputs (every row before T4's anchor)
    3. samples   T4's samples by the same functions as c3-samples', with T4's label sets read
                 through stage 6's door as "c3-check", recorded first (close_samples.check_samples),
                 on a view whose inputs are the K tick's (T4's purchases lie before K's anchor)
    4. compare   the query list, the six channels, the table, the panel, the wide table and the two
                 sample folders against the K tick's buyers' view, by the check's corrected rule
                 (hmrec.tick_v2.compare_check7: exact, but seq_dot within v2-s5-m2's tolerance)

m2 judged point 4 by a first rule, "exact" for every value; two of the pipeline's buyers failed it
in R12's last float32 step, and the advisor corrected the rule on 2026-12-22 (docs/mlops_v2.md §7).
m2's table of the first rule stays as it was recorded; the code of that rule is gone with it.

It writes only into the check state (and the pipeline state's acceptance_check7.csv). It loads
torch and never lightgbm: the panel's step runs in a process of its own.
"""

import os
from dataclasses import replace
from pathlib import Path

from hmrec.frozen_candidates.steps import week_steps
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.recall_diagnosis.context import new_run_id, run_steps_in_processes
from hmrec.tick_v2.answers import ClosedTarget
from hmrec.tick_v2.close_samples import check_samples
from hmrec.tick_v2.compare_full import M2Acceptance, full_check7_rows, replay_attempt
from hmrec.tick_v2.guard import OPEN, TickPlan, encode_plan
from hmrec.tick_v2.inputs import tick_view as inputs_view
from hmrec.tick_v2.job import TaskContext, environment_for_steps, tick_week
from hmrec.tick_v2.shards import TABLE_STEPS
from hmrec.tick_v2.shards_torch import place_check_inputs
from hmrec.tick_v2.view import TickView, tick_manifest, tick_view

PART = "check7"
CHECKED_WEEK = "T4"


def check_plan(context: TaskContext) -> TickPlan:
    """The plan of the check's view: T4 on the check state, as a state's first tick."""
    anchor = context.settings.replay_anchors[0]
    check_key = context.settings.names(context.state_name).check_key()
    return TickPlan(anchor, CHECKED_WEEK, 1, OPEN, check_key, True, (CHECKED_WEEK,))


def check_view(context: TaskContext, plan: TickPlan, t4_work_root: Path) -> tuple[TickView, Path]:
    """The view of T4 on the check state, with the T4 tick's inputs on the local disk."""
    from hmrec.frozen_candidates.job import committed_stamp  # noqa: PLC0415

    folder = load_gpu_compute_settings(context.project.gpu_compute_config_file).local_inputs_folder
    paths = replace(context.process.paths, state_root=context.bucket_root / plan.work_state)
    local = inputs_view(paths, t4_work_root, folder)
    stamp = committed_stamp(context.project)
    ids = (stamp, new_run_id("check7"), "v2_tick.py")
    view = tick_view(context.process, local, context.settings, tick_week(context, plan), ids)
    return view, folder


def check_steps(view: TickView) -> list[tuple[str, list[str]]]:
    """The week's buyers-mode steps, kind by kind (the query list and R5's rows are placed)."""
    return [
        ("candidates", week_steps(view.m0.stage3.lock)),
        ("week", list(TABLE_STEPS)),
        ("panel", ["panel"]),
        ("wide", ["wide"]),
    ]


def run_check7(
    context: TaskContext, acceptance: M2Acceptance, script: Path
) -> list[dict[str, str]]:
    """The check (see the module docstring); its rows of acceptance_check7.csv.

    Raises:
        RuntimeError: If a step of the week stopped.
    """
    t4 = replay_attempt(context.settings, context.state, 0)
    k = replay_attempt(context.settings, context.state, 1)
    plan = check_plan(context)
    view, folder = check_view(context, plan, t4.work_root)
    frozen = acceptance.raw["frozen_t4_queries"]
    t4_key = t4.work_root.relative_to(context.bucket_root).as_posix()
    place_check_inputs(view, t4_key, (str(frozen["state"]), str(frozen["file"])))
    environment = environment_for_steps(context, plan, folder, dict(os.environ))
    extra = ["--plan", encode_plan(plan), "--state", context.state_name]
    for kind, steps in check_steps(view):
        if not run_steps_in_processes(script.resolve(), view.run_id, [CHECKED_WEEK], steps,
                                      environment, ["--kind", kind, *extra]):  # fmt: skip
            raise RuntimeError(f"the check of §7: a {kind} step of {CHECKED_WEEK} stopped")
    k_week = context.settings.week_at(context.settings.replay_anchors[1]).name
    manifest = tick_manifest(context.settings, view.manifest, k_week)
    target = ClosedTarget(CHECKED_WEEK, context.settings.replay_anchors[1], manifest)
    # T4's samples need T4's purchases, which only the K tick's file holds (every row before K's
    # anchor): the week's steps above read the T4 tick's (every row before T4's anchor). The
    # smoke's first check read the T4 tick's file, found no purchase of T4 and stopped.
    samples_view, _ = check_view(context, plan, k.work_root)
    check_samples(samples_view, target)
    rows = full_check7_rows(context.settings, context.state, acceptance)
    return [{**row, "part": PART} for row in rows]
