"""The work of each task of the tick (docs/mlops_v2.md §4.2), as run_unit runs it.

Each function returns the files the unit committed (by key below the bucket, with sha256) and its
facts. A side's module is imported inside the function that needs it: torch (hmrec.tick_v2.
steps_torch) and lightgbm (hmrec.tick_v2.steps_lgb) never share a process, and o5-shard runs each
of its steps in a process of its own (scripts/v2_tick.py --one). On the state's first tick the
close tasks find nothing to close: they record that and commit nothing.

This module imports neither torch nor lightgbm at the top.
"""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hmrec.config import load_preprocess_config
from hmrec.csv_records import read_rows
from hmrec.data.metadata import scan_processed_parquet
from hmrec.final_test.context import frozen_view
from hmrec.frozen_candidates.steps import trained_week, week_steps
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import RecallDiagnosisPaths
from hmrec.ranking.steps import V_STEPS
from hmrec.recall_diagnosis.context import new_run_id, run_steps_in_processes
from hmrec.structured_logs import INPUT_CHECK_FAILED, emit_alert
from hmrec.tick_v2.chain_weeks import require_own
from hmrec.tick_v2.guard import TickPlan
from hmrec.tick_v2.job import (
    CHAIN_TASKS,
    TaskArgs,
    TaskContext,
    environment_for_steps,
    folder_files,
    local_view,
    plan_argument,
)
from hmrec.tick_v2.layout import StateNames
from hmrec.tick_v2.records import FileEntry
from hmrec.tick_v2.settings import BUYERS
from hmrec.tick_v2.shards import TABLE_STEPS, shard_candidate_steps
from hmrec.tick_v2.task import UnitContext, inject_after
from hmrec.tick_v2.view import TickView

Work = tuple[list[FileEntry], dict[str, Any]]
NOTHING_TO_CLOSE = "nothing to close: the state's first tick starts from the bootstrap"


def run(
    context: TaskContext, args: TaskArgs, plan: TickPlan, unit: UnitContext, script: Path
) -> Work:
    """The task's work (see the module docstring).

    Raises:
        ValueError: For an unknown task.
    """
    task = args.task
    # Every unit can fail on purpose before it does anything ("o4-dcn:start": drill 2 of m4).
    inject_after(unit, task, "start")
    if task == "c1-ingest":
        return ingest(context, plan, unit)
    if task in ("c2-evaluate", "c3-samples") and plan.first:
        return [], {"closed": NOTHING_TO_CLOSE}
    if task == "o1-base":
        return base(context, plan, unit, script)
    view = local_view(context, plan, new_run_id(unit.unit), script.name)
    if task == "c2-evaluate":
        return evaluate(context, view, unit)
    if task == "c3-samples":
        return samples(context, view)
    if task in CHAIN_TASKS:
        return chain(context, view, CHAIN_TASKS[task], plan)
    if task in ("o2-prerank", "o3-lgb"):
        return trained_lgb(context, view, task)
    if task == "o4-dcn":
        return trained_dcn(context, view)
    if task == "o5-shard":
        return shard(context, view, args, plan, unit, script)
    if task == "o6-dcn":
        return shard_dcn(context, view, args.shard, unit)
    if task == "o8-publish":
        return publish(context, view, args, plan)
    raise ValueError(f"configs/v2/tick.yaml names no task {task!r} for run_unit")


# ---------------------------------------------------------------- the close half


def ingest(context: TaskContext, plan: TickPlan, unit: UnitContext) -> Work:
    """c1-ingest: v1's input check, then the tick's own transactions file (hmrec.tick_v2.inputs)."""
    from hmrec.tick_v2.inputs import (  # noqa: PLC0415  (polars only)
        INPUTS_RECORD,
        all_before,
        input_check,
        tick_inputs_dir,
        write_tick_transactions,
    )

    if plan.anchor is None:
        raise ValueError("c1-ingest runs only inside a tick")
    paths = context.process.paths
    preprocess = load_preprocess_config(context.project.preprocess_config_file)
    transactions = scan_processed_parquet(
        paths.transactions_file, paths.processed_metadata_file, preprocess
    )
    rule = yaml.safe_load(context.project.tick_monitoring_config_file.read_text(encoding="utf-8"))
    band = rule["same_week"]["transactions"]
    check = input_check(
        transactions,
        plan.anchor,
        preprocess.day_zero,
        (float(band["min_ratio"]), float(band["max_ratio"])),
    )
    facts = {
        "new_week_rows": check.rows,
        "previous_mean": check.previous_mean,
        "ratio": check.ratio,
        "first_day_rows": check.first_day_rows,
        "last_day_rows": check.last_day_rows,
    }
    if not check.passed:
        emit_alert(
            INPUT_CHECK_FAILED,
            f"c1-ingest's input check failed: {check.detail}",
            {"anchor": plan.anchor.isoformat(), "attempt": plan.attempt},
        )
        raise ValueError(f"c1-ingest's input check failed: {check.detail}")
    inject_after(unit, "c1-ingest", "check")
    work_root = context.bucket_root / plan.work_state
    if not (tick_inputs_dir(work_root) / INPUTS_RECORD).exists():
        rows = all_before(transactions, plan.anchor, preprocess.day_zero)
        record = write_tick_transactions(
            rows,
            paths.processed_metadata_file,
            work_root,
            {"anchor": plan.anchor.isoformat(), "run": context.identity.run},
        )
        facts["rows_before_anchor"] = record["transactions"]["rows"]
    files = [path for path in sorted(tick_inputs_dir(work_root).rglob("*")) if path.is_file()]
    from hmrec.tick_v2.settings import file_sha256  # noqa: PLC0415

    entries = [
        FileEntry(
            path.relative_to(context.bucket_root).as_posix(), file_sha256(path), path.stat().st_size
        )
        for path in files
    ]
    return entries, facts


def evaluate(context: TaskContext, view: TickView, unit: UnitContext) -> Work:
    """c2-evaluate: the closed week's values, then its labelled monitoring rows.

    The values are written once, in one write. A try that stopped after writing them does not
    evaluate again: the next one reads them, so the closed week's labels are read once.
    """
    from hmrec.csv_records import append_rows  # noqa: PLC0415
    from hmrec.tick_v2.close import evaluate_closed_week  # noqa: PLC0415
    from hmrec.tick_v2.job_signals import closed_week_signals, values_file  # noqa: PLC0415
    from hmrec.tick_v2.recall_sums import VALUE_COLUMNS  # noqa: PLC0415
    from hmrec.tick_v2.release import PUBLISHED  # noqa: PLC0415
    from hmrec.tick_v2.score_sources import read_definitions  # noqa: PLC0415

    full = context.settings.state(context.state_name).mode != BUYERS
    release = closed_release(context, unit.plan)
    served = str(release["ranker_served"])
    table = values_file(view.paths.state_root)
    rows = committed_values(table)
    if not rows:
        definitions = read_definitions(context.project)
        strength = (list(definitions.columns.values()), definitions.strength_k)
        rows = evaluate_closed_week(view, full, served, strength)
        append_rows(table, VALUE_COLUMNS, rows)
    inject_after(unit, "c2-evaluate", "values")
    signals = closed_week_signals(context, unit.plan, rows, (served, release["state"] == PUBLISHED))
    return file_entries([table], context), {
        "rows": len(rows),
        "signals": [signal.name for signal in signals],
    }


def committed_values(table: Path) -> list[dict[str, str]]:
    """The values an earlier try of c2-evaluate wrote, or [] before the first.

    Raises:
        ValueError: If the table is there and incomplete (its last row is the hit value).
    """
    from hmrec.tick_v2.recall_sums import VALUE_COLUMNS  # noqa: PLC0415

    if not table.exists():
        return []
    rows = read_rows(table, VALUE_COLUMNS)
    if not rows or rows[-1]["kind"] != "hit_value":
        raise ValueError(f"{table.name} of an earlier try is incomplete; nothing is replaced")
    return rows


def closed_release(context: TaskContext, plan: TickPlan) -> dict[str, Any]:
    """The manifest of the closed week's release (ranker_served, state).

    Raises:
        ValueError: If the closed week has no release (the state's first tick closes nothing).
    """
    from hmrec.tick_v2.guard import previous_release  # noqa: PLC0415
    from hmrec.tick_v2.records import read_json  # noqa: PLC0415

    if plan.anchor is None:
        raise ValueError("c2-evaluate runs only inside a tick")
    release = previous_release(context.state, plan.anchor)
    if release is None:
        raise ValueError(f"the week before {plan.anchor} has no release to evaluate")
    return read_json(context.state.manifest_file(release))


def samples(context: TaskContext, view: TickView) -> Work:
    """c3-samples: the closed week's pre-ranker and ranker samples in the work state.

    In full-customer mode the buyers' rows are first moved from the closed week's shards
    (hmrec.tick_v2.buyers_view): its query list and folders are recorded with the samples.
    """
    from hmrec.tick_v2.close_samples import (  # noqa: PLC0415  (torch side)
        closed_week_samples,
        full_closed_week_samples,
    )

    week = view.settings.windows[view.tick.week][-1]
    if context.settings.state(context.state_name).mode == BUYERS:
        folders = list(closed_week_samples(view))
        return folder_files(folders, context.bucket_root), {"week": week}
    shards = closed_shards(view)
    base = context.settings.full.query_id_base[week]
    written = full_closed_week_samples(view, shards, base, context.settings.buyers_view_readers)
    queries, folders = written[0], written[1:]
    entries = file_entries([queries], context) + folder_files(folders, context.bucket_root)
    return entries, {"week": week, "shards": len(shards), "moved_folders": len(folders) - 2}


def closed_shards(view: TickView) -> list[tuple[str, int]]:
    """(shard, last query id) of the closed week, from its shards' table (o1-base's).

    Raises:
        ValueError: If the closed week's work state has no shards' table.
    """
    from hmrec.tick_v2.close import closed_state  # noqa: PLC0415
    from hmrec.tick_v2.shards import SHARD_COLUMNS, shards_table_file  # noqa: PLC0415

    table = shards_table_file(closed_state(view).state_root)
    if not table.exists():
        raise ValueError(f"the closed week's work state has no {table.name}")
    return [(row["shard"], int(row["query_id_last"])) for row in read_rows(table, SHARD_COLUMNS)]


def chain(context: TaskContext, view: TickView, name: str, plan: TickPlan) -> Work:
    """c4-chain-<name>: the checkpoint that predicts the tick's week (torch side)."""
    from hmrec.tick_v2.steps_torch import chain_step  # noqa: PLC0415

    file = chain_step(view, name, plan.first, context.settings.r12_deterministic)
    return folder_files([file.parent], context.bucket_root), {
        "first": plan.first,
        "checkpoint": file.name,
    }


# ---------------------------------------------------------------- the open half


def base(context: TaskContext, plan: TickPlan, unit: UnitContext, script: Path) -> Work:
    """o1-base.

    Buyers mode places the frozen query list and R5 fit (hmrec.tick_v2.steps_plain); full-customer
    mode writes every shard's query list and R5's one fit (hmrec.tick_v2.shards_torch).
    """
    from hmrec.tick_v2.steps_plain import place_rehearsal_inputs  # noqa: PLC0415

    if context.settings.state(context.state_name).mode != BUYERS:
        return full_base_work(context, plan, unit, script)
    names = StateNames(context.settings.state_folder, context.state_name)
    placed = place_rehearsal_inputs(
        context.settings.rehearsal_inputs,
        context.bucket_root / names.bootstrap_key(),
        context.bucket_root / plan.work_state,
        context.bucket_root,
    )
    inject_after(unit, "o1-base", "placed")
    return placed, {"r5_source": "frozen", "queries": "frozen"}


def state_customers(context: TaskContext, view: TickView) -> np.ndarray:
    """The state's customer list, int32 [n] sorted (hmrec.tick_v2.shards).

    The customer map is read through the processed tables' check (scan_processed_parquet); a
    frozen query list through its record's sha256.
    """
    from hmrec.tick_v2.shards import frozen_customers, map_customers  # noqa: PLC0415

    listed = context.settings.customer_list(context.state_name)
    if listed.frozen is not None:
        state, file = listed.frozen
        return frozen_customers(context.bucket_root / state / file, listed.customers)
    paths = view.paths
    preprocess = load_preprocess_config(context.project.preprocess_config_file)
    table = scan_processed_parquet(
        paths.customer_id_map_file, paths.processed_metadata_file, preprocess
    )
    indexes = table.select("customer_idx").collect()["customer_idx"].to_numpy()
    return map_customers(indexes, listed.customers)


def full_base_work(context: TaskContext, plan: TickPlan, unit: UnitContext, script: Path) -> Work:
    """o1-base in full-customer mode: the query lists, R5's one fit, the shards' table."""
    from hmrec.tick_v2.shards import shard_customers  # noqa: PLC0415
    from hmrec.tick_v2.shards_torch import full_base  # noqa: PLC0415  (torch side)

    view = local_view(context, plan, new_run_id(unit.unit), script.name)
    customers = state_customers(context, view)
    listed = context.settings.customer_list(context.state_name)
    names = context.settings.shards_of(context.state_name, plan.week)
    shards = shard_customers(customers, listed, names)
    full = context.settings.full
    table = full_base(view, customers, shards, (full.query_id_base[plan.week], full.shard_phase))
    inject_after(unit, "o1-base", "base")
    paths = view.paths
    weeks = [plan.week, *names]
    folders = [paths.search_week_dir(week) / "r5_factors" for week in weeks]
    files = [verified_step(paths, week) for week in weeks]
    entries = folder_files(folders, context.bucket_root) + file_entries([*files, table], context)
    facts = {"customers": int(customers.size), "shards": len(names), "list": listed.name}
    return entries, facts


def verified_step(paths: RecallDiagnosisPaths, week: str) -> Path:
    """A week's committed query list (checked against its record)."""
    from hmrec.frozen_candidates.steps import QUERIES_STEP  # noqa: PLC0415
    from hmrec.recall_diagnosis.records import verified_step_file  # noqa: PLC0415

    return verified_step_file(paths, week, QUERIES_STEP)


def file_entries(files: list[Path], context: TaskContext) -> list[FileEntry]:
    """Single files a task wrote, by key below the bucket, with sha256 and size."""
    from hmrec.tick_v2.settings import file_sha256  # noqa: PLC0415

    return [
        FileEntry(
            path.relative_to(context.bucket_root).as_posix(), file_sha256(path), path.stat().st_size
        )
        for path in files
    ]


def trained_lgb(context: TaskContext, view: TickView, task: str) -> Work:
    """o2-prerank or o3-lgb (LightGBM side), and the score columns' shares of the model's gain."""
    from hmrec.tick_v2.gains import gain_shares  # noqa: PLC0415
    from hmrec.tick_v2.score_signals import GAIN_SHARES  # noqa: PLC0415
    from hmrec.tick_v2.score_sources import read_definitions  # noqa: PLC0415
    from hmrec.tick_v2.steps_lgb import lgb_model, prerank_model, served_trees  # noqa: PLC0415

    folder = prerank_model(view) if task == "o2-prerank" else lgb_model(view)
    columns = list(read_definitions(context.project).columns.values())
    return folder_files([folder], context.bucket_root), {
        "window": list(view.settings.windows[view.tick.week]),
        GAIN_SHARES: gain_shares(folder / "model.txt", served_trees(view, task), columns),
    }


def trained_dcn(context: TaskContext, view: TickView) -> Work:
    """o4-dcn (torch side)."""
    from hmrec.tick_v2.steps_torch import dcn_model  # noqa: PLC0415

    folder = dcn_model(view)
    return folder_files([folder], context.bucket_root), {
        "window": list(view.settings.windows[view.tick.week])
    }


def shard_steps(view: TickView, shard: str) -> list[tuple[str, list[str]]]:
    """o5-shard's steps kind by kind, each kind's steps in order (each runs in its own process).

    `view` is the shard's view. In full-customer mode the query list and R5's rows are o1-base's,
    and the table's steps take no samples (a shard has no label); a shard's steps are v2-s5-m2's.
    """
    if shard not in view.manifest.names:
        return [
            ("candidates", shard_candidate_steps(view.m0.stage3.lock)),
            ("week", list(TABLE_STEPS)),
            ("histograms", ["histograms"]),
            ("panel", ["panel"]),
            ("wide", ["wide"]),
            ("lgb", ["lgb"]),
            ("lgb_order", ["lgb_order"]),
        ]
    frozen = frozen_view(view, (shard,), trained_week(view.manifest, shard))
    with_samples = shard in view.settings.weeks_with_samples()
    week = [step for step in V_STEPS if step != "samples" or with_samples]
    return [
        ("candidates", week_steps(frozen.lock)),
        ("week", week),
        ("histograms", ["histograms"]),
        ("panel", ["panel"]),
        ("wide", ["wide"]),
        ("lgb", ["lgb"]),
        ("lgb_order", ["lgb_order"]),
    ]


def shard(
    context: TaskContext,
    view: TickView,
    args: TaskArgs,
    plan: TickPlan,
    unit: UnitContext,
    script: Path,
) -> Work:
    """o5-shard: every step of the shard in its own process, kind by kind.

    Both chains' checkpoints must name their week first (v2-s6-m5). The steps that open them check
    again; they are processes of their own, and their messages do not reach this task's record.
    """
    from hmrec.tick_v2.steps_plain import LGB_ALONE  # noqa: PLC0415

    for name in CHAIN_TASKS.values():
        require_own(view, name)
    folder = load_gpu_compute_settings(context.project.gpu_compute_config_file).local_inputs_folder
    environment = environment_for_steps(context, plan, folder, dict(os.environ))
    extra = ["--plan", plan_argument(plan), "--state", context.state_name]
    for kind, steps in shard_steps(view, args.shard):
        if not run_steps_in_processes(
            script.resolve(),
            view.run_id,
            [args.shard],
            steps,
            environment,
            ["--kind", kind, *extra],
        ):
            raise RuntimeError(f"o5-shard {args.shard}: a {kind} step stopped")
        inject_after(unit, "o5-shard", kind)
    paths = view.paths
    folders = [
        paths.prerank_output_dir(args.shard, "table"),
        paths.prerank_search_dir("m0-panels", args.shard),
        paths.ranking_output_dir(args.shard, "wide"),
        paths.final_test_dir("lgb_scores", args.shard),
        paths.final_test_dir(LGB_ALONE, args.shard),
    ]
    return folder_files(folders, context.bucket_root), {"shard": args.shard}


def shard_dcn(context: TaskContext, view: TickView, shard_name: str, unit: UnitContext) -> Work:
    """o6-dcn: the shard's DCNv2 scores, then its five Top-12 (torch side)."""
    from hmrec.tick_v2.steps_torch import dcn_scores, shard_predictions  # noqa: PLC0415

    scores = dcn_scores(view, shard_name)
    inject_after(unit, "o6-dcn", "scores")
    orders = shard_predictions(view, shard_name)
    return folder_files([scores, *orders.values()], context.bucket_root), {"shard": shard_name}


def publish(context: TaskContext, view: TickView, args: TaskArgs, plan: TickPlan) -> Work:
    """o8-publish: the checks, the manifest, the pointer, the same-week monitoring rows."""
    from hmrec.tick_v2.job_signals import open_week_signals, record  # noqa: PLC0415
    from hmrec.tick_v2.publish import PublishInputs  # noqa: PLC0415
    from hmrec.tick_v2.publish import publish as publish_release  # noqa: PLC0415
    from hmrec.tick_v2.release import served_rows  # noqa: PLC0415
    from hmrec.tick_v2.rules import counts  # noqa: PLC0415

    served = args.served
    inputs = PublishInputs(
        context.settings,
        context.state_name,
        context.state,
        plan,
        context.identity,
        served,
        context.bucket_root,
        context.project.project_root,
    )
    # The same-week signals come first: the manifest names their counts (docs/mlops_v2.md §8.1).
    shards = list(inputs.shards())
    signals = open_week_signals(context, view, plan, shards, served_rows(view, served, shards))
    outcome = publish_release(inputs, view, counts(signals))
    record(context, plan, context.settings.state(context.state_name).mode, signals)
    if not outcome["published"]:
        raise RuntimeError(f"the release {outcome['release']} was refused: {outcome['failed']}")
    manifest = context.state.manifest_file(str(outcome["release"]))
    entry = FileEntry(
        manifest.relative_to(context.bucket_root).as_posix(),
        str(outcome["manifest_sha256"]),
        manifest.stat().st_size,
    )
    return [entry], {
        "release": outcome["release"],
        "state": outcome["state"],
        "outcome": json.dumps(outcome),
    }
