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
from hmrec.csv_records import append_row, read_rows
from hmrec.data.metadata import scan_processed_parquet
from hmrec.final_test.context import frozen_view
from hmrec.frozen_candidates.steps import trained_week, week_steps
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import RecallDiagnosisPaths
from hmrec.ranking.steps import V_STEPS
from hmrec.recall_diagnosis.context import new_run_id, run_steps_in_processes
from hmrec.structured_logs import INPUT_CHECK_FAILED, emit_alert
from hmrec.tick_v2.alerts import TICK_COST, emit_tick_alert
from hmrec.tick_v2.guard import TickPlan
from hmrec.tick_v2.job import (
    TaskArgs,
    TaskContext,
    environment_for_steps,
    folder_files,
    local_view,
    plan_argument,
)
from hmrec.tick_v2.layout import StateNames
from hmrec.tick_v2.records import FileEntry, utc_now
from hmrec.tick_v2.settings import BUYERS
from hmrec.tick_v2.shards import TABLE_STEPS, shard_candidate_steps
from hmrec.tick_v2.task import UnitContext, inject_after
from hmrec.tick_v2.view import TickView

Work = tuple[list[FileEntry], dict[str, Any]]
NOTHING_TO_CLOSE = "nothing to close: the state's first tick starts from the bootstrap"
VALUES_TABLE = "tick_values.csv"


def run(
    context: TaskContext, args: TaskArgs, plan: TickPlan, unit: UnitContext, script: Path
) -> Work:
    """The task's work (see the module docstring).

    Raises:
        ValueError: For an unknown task.
    """
    task = args.task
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
    if task in ("c4-chain-r6", "c4-chain-r12"):
        return chain(context, view, task.removeprefix("c4-chain-"), plan)
    if task in ("o2-prerank", "o3-lgb"):
        return trained_lgb(context, view, task)
    if task == "o4-dcn":
        return trained_dcn(context, view)
    if task == "o5-shard":
        return shard(context, view, args, plan, unit, script)
    if task == "o6-dcn":
        return shard_dcn(context, view, args.shard)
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
    """c2-evaluate: the closed week's values, then its labelled monitoring rows."""
    from hmrec.tick_v2.close import VALUE_COLUMNS, evaluate_closed_week  # noqa: PLC0415
    from hmrec.tick_v2.monitoring import labelled_signals, write_signals  # noqa: PLC0415

    full = context.settings.state(context.state_name).mode != BUYERS
    rows = evaluate_closed_week(view, full, served_of_closed_week(context, unit.plan))
    table = view.paths.state_root / "results" / VALUES_TABLE
    if table.exists():
        raise FileExistsError(f"{VALUES_TABLE} is written once; it exists")
    for row in rows:
        append_row(table, VALUE_COLUMNS, row)
    inject_after(unit, "c2-evaluate", "values")
    history = context.project.project_root / str(
        yaml.safe_load(context.project.tick_monitoring_config_file.read_text(encoding="utf-8"))[
            "history_sources"
        ]["orders_and_stages"]["table"]
    )
    signals = labelled_signals(rows, history, ("T1", "T2", "T3"), published=False)
    plan = unit.plan
    write_signals(
        context.state.results,
        {"anchor": plan.plain()["anchor"], "week": plan.week, "mode": BUYERS},
        signals,
        utc_now(),
    )
    from hmrec.tick_v2.settings import file_sha256  # noqa: PLC0415

    entry = FileEntry(
        table.relative_to(context.bucket_root).as_posix(), file_sha256(table), table.stat().st_size
    )
    return [entry], {"rows": len(rows), "signals": [signal.name for signal in signals]}


def served_of_closed_week(context: TaskContext, plan: TickPlan) -> str:
    """The order the closed week's release served (its manifest's ranker_served).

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
    return str(read_json(context.state.manifest_file(release))["ranker_served"])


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
    written = full_closed_week_samples(view, shards, context.settings.full.query_id_base[week])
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

    file = chain_step(view, name, plan.first)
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
    """o2-prerank or o3-lgb (LightGBM side)."""
    from hmrec.tick_v2.steps_lgb import lgb_model, prerank_model  # noqa: PLC0415

    folder = prerank_model(view) if task == "o2-prerank" else lgb_model(view)
    return folder_files([folder], context.bucket_root), {
        "window": list(view.settings.windows[view.tick.week])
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
    """o5-shard: every step of the shard in its own process, kind by kind."""
    from hmrec.tick_v2.steps_plain import LGB_ALONE  # noqa: PLC0415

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


def shard_dcn(context: TaskContext, view: TickView, shard_name: str) -> Work:
    """o6-dcn: the shard's DCNv2 scores, then its five Top-12 (torch side)."""
    from hmrec.tick_v2.steps_torch import dcn_scores, shard_predictions  # noqa: PLC0415

    scores = dcn_scores(view, shard_name)
    orders = shard_predictions(view, shard_name)
    return folder_files([scores, *orders.values()], context.bucket_root), {"shard": shard_name}


def machine_prices(context: TaskContext, view: TickView) -> dict[str, float]:
    """USD per hour of the tick's two machines ("cpu", "gpu"; configs/v2/cloud.yaml).

    The GPU machine is the n1 machine type plus its accelerator.

    Raises:
        ValueError: If a price is not read.
    """
    machines = context.settings.raw["machines"]
    cpu = view.prices.prices[str(machines["cpu"]["machine_type"])].usd_per_hour
    gpu = view.prices.prices[str(machines["gpu"]["machine_type"])].usd_per_hour
    accelerator = view.prices.accelerators[str(machines["gpu"]["accelerator"])].usd_per_hour
    if cpu is None or gpu is None or accelerator is None:
        raise ValueError("configs/v2/cloud.yaml holds no price of the tick's machines")
    return {"cpu": cpu, "gpu": gpu + accelerator}


def week_signals(
    context: TaskContext, view: TickView, plan: TickPlan, shards: list[str], served: Any
) -> list[Any]:
    """o8-publish's signals beyond m1's (hmrec.tick_v2.signals; v2-s6-m2).

    Both modes: candidates per query and each channel's rows per query, from the generation
    tables. Full-customer mode also: the wide columns, the popularity, the new articles', the
    customers without history, and the cost flags; the alert tick_cost when the tick's computed
    cost passes its worst case.
    """
    import yaml as monitoring_yaml  # noqa: PLC0415

    from hmrec.tick_v2.records import task_rows  # noqa: PLC0415
    from hmrec.tick_v2.signals import (  # noqa: PLC0415
        cost_signals,
        full_week_signals,
        generation_signals,
        plan_of,
    )

    queries = served["query_id"].n_unique()
    if context.settings.state(context.state_name).mode == BUYERS:
        return generation_signals(view, shards, queries)
    rules = monitoring_yaml.safe_load(
        context.project.tick_monitoring_config_file.read_text(encoding="utf-8")
    )
    popular = rules["same_week"]["popularity"]
    signals = full_week_signals(view, shards, served, (int(popular["days"]), int(popular["top"])))
    machines = {name: task.machine for name, task in context.settings.tasks.items()}
    list_name = context.settings.state(context.state_name).customers
    cost_plan = plan_of(context.settings.raw, list_name, plan.week, machine_prices(context, view),
                        machines)  # fmt: skip
    attempt = (plan.plain()["anchor"], plan.attempt)
    costs, alert = cost_signals(task_rows(context.state.results), attempt, cost_plan)
    if alert:
        emit_tick_alert(
            TICK_COST,
            f"the tick at {attempt[0]} costs more than its worst case so far",
            {"anchor": attempt[0], "attempt": plan.attempt, "run": context.identity.run},
        )
    return [*signals, *costs]


def publish(context: TaskContext, view: TickView, args: TaskArgs, plan: TickPlan) -> Work:
    """o8-publish: the checks, the manifest, the pointer, the same-week monitoring rows."""
    from hmrec.tick_v2.monitoring import (  # noqa: PLC0415
        NOTHING,
        same_week_signals,
        write_signals,
    )
    from hmrec.tick_v2.publish import PublishInputs  # noqa: PLC0415
    from hmrec.tick_v2.publish import publish as publish_release  # noqa: PLC0415
    from hmrec.tick_v2.release import served_rows  # noqa: PLC0415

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
    served_frame = served_rows(view, served, shards)
    signals = same_week_signals(view, shards, served_frame)
    signals += week_signals(context, view, plan, shards, served_frame)
    raised = [signal for signal in signals if signal.raised != NOTHING]
    counts = {
        "signals": len(signals),
        "flags": sum(signal.raised.startswith("flag") for signal in raised),
        "alerts": sum(signal.raised.startswith("alert") for signal in raised),
    }
    outcome = publish_release(inputs, view, counts)
    mode = context.settings.state(context.state_name).mode
    write_signals(
        context.state.results,
        {"anchor": plan.plain()["anchor"], "week": plan.week, "mode": mode},
        signals,
        utc_now(),
    )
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
