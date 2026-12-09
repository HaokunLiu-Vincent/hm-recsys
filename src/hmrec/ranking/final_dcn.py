"""The DCNv2 parts of v2-s4-m3 (docs/proposal.md §5.13; torch side).

configs/v2/ranking_final.yaml. A job runs one part that the walk (hmrec.ranking.final_plan) names
as runnable, on n1-standard-8 with one T4.

    cid-*, catt-*   the two added runs (C-id, C-attention: C's training with phase B's item ID and
                    attention), through phase B's code unchanged
                    (hmrec.ranking.dcn_search_job.run_target_configs and write_part_tables) and
                    phase B's context on m3's state (FinalRun.dcn_view). Each target's vocabulary
                    must equal phase B's A2's of the same target (the same rows, the same
                    function): its sha256 is read from m2's records
    lock-dcn        the lock's check of the DCNv2 arm: for each target, C seed 42's kept model
                    (m2's state, its folder checked against its record and its sha256 against the
                    lock) loaded with its moments and layout, the target's panel scored on the T4,
                    measured (the read recorded first), and its sums compared with C seed 42's
                    record at its last epoch: the queries exactly, each sum within the lock's
                    tolerance (1e-5 relative). The largest difference of a new score from the kept
                    score is recorded. The scores are kept in m3's state
                    (ranking_final/lock-dcn/{target}/), the record last; then final_*_lock-dcn

Torch side; no lightgbm.
"""

import time
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
import torch

from hmrec.gpu_compute.device import gpu_peak_memory_gb
from hmrec.memory import read_process_peak_memory
from hmrec.preranking.search_job import local_copies
from hmrec.r6_search.records import commit_folder, output_is_done, output_record, verified_folder
from hmrec.ranking.dcn_inputs import Layout, local_target_parts, model_inputs
from hmrec.ranking.dcn_job import MODEL_FILE, eval_model
from hmrec.ranking.dcn_score import Scored, score_panel
from hmrec.ranking.dcn_search_job import committed, run_target_configs, write_part_tables
from hmrec.ranking.dcn_search_records import training_run
from hmrec.ranking.dcn_search_settings import SearchPart
from hmrec.ranking.dcn_train import ModelShape
from hmrec.ranking.final_context import (
    FinalRun,
    final_answers,
    final_book,
    final_status,
    require_machine,
    write_models_and_part,
)
from hmrec.ranking.final_lock import lock_model, read_lock
from hmrec.ranking.final_plan import require_runnable
from hmrec.ranking.final_records import (
    CHECK_COLUMNS,
    CHECKS,
    SUM_COLUMNS,
    SUMS,
    sum_rows,
    table_file,
)
from hmrec.ranking.final_settings import LOCK_DCN
from hmrec.ranking.records import write_once
from hmrec.ranking.search_inputs import Features
from hmrec.ranking.search_measure import (
    PRERANK,
    SCORE,
    Sums,
    check_all_queries,
    point_sums,
    prerank_check,
    week_labels,
)
from hmrec.union_search.parts import part_files

LOCK_RUN = "lock-dcnv2"
DCN_TIMING = "final_dcn_timing"
DCN_TIMING_COLUMNS = (
    "run", "target", "copy_seconds", "table_read_seconds", "transform_seconds", "score_seconds",
    "measure_seconds", "score_rows", "largest_score_difference", "process_max_rss_gb",
    "gpu_peak_memory_gb", "machine_type", "device", "num_threads", "usd_per_hour", "cost_usd",
    "git_commit", "finished_at_utc",
)  # fmt: skip


# ---------------------------------------------------------------------- the added runs
def run_dcnv2_part(run: FinalRun, name: str) -> None:
    """An added DCNv2 run part through phase B's code (see the module docstring).

    Raises:
        ValueError: If the part is not a DCNv2 run part, is not runnable now, the job runs
            elsewhere, or a target's vocabulary is not phase B's A2's.
    """
    if name not in run.settings.parts_of("dcnv2"):
        raise ValueError(f"{name} is not a DCNv2 run part")
    part = run.settings.part(name)
    require_runnable(final_status(run), name)
    require_machine(run, part)
    torch.set_num_threads(run.m0.base.num_threads)
    view = run.dcn_view()
    search_part = SearchPart(name, part.machine, part.device, part.targets, part.runs, part.seeds)
    configs = {candidate: run.settings.dcn_config(candidate) for candidate in part.runs}
    a2 = run.phase_b.of_stage("A2")[0].name
    book = final_book(run)
    for target in part.targets:
        todo = [(candidate, configs[candidate],
                 [seed for seed in part.seeds if not committed(view, candidate, seed, target)])
                for candidate in part.runs]  # fmt: skip
        expected = book.ids[(a2, target)]["vocabulary_sha256"]
        pending = [item for item in todo if item[2]]
        run_target_configs(view, search_part, target, (pending, lambda sha=expected: sha))
    write_part_tables(view, search_part, configs)


# ---------------------------------------------------------------------- lock-dcn
def locked_model(run: FinalRun, target: str, lock: Mapping[str, Any]) -> tuple[Any, Layout, Any]:
    """C seed 42's kept model of the target: (its payload, its layout, the model on the device).

    Raises:
        ValueError: If the model's sha256 is not the lock's, or it reads the ID or other columns.
    """
    settings = run.settings.lock
    folder = verified_folder(run.m2_paths.ranking_dcn_search_dir(
        training_run(settings.dcnv2_run, settings.dcnv2_seed), target))  # fmt: skip
    key, sha256 = lock_model(lock, "dcnv2", target)
    if output_record(folder)["files"][MODEL_FILE] != sha256:
        raise ValueError(f"{target}: the model's sha256 is not the lock's ({key})")
    payload = torch.load(folder / MODEL_FILE, map_location="cpu", weights_only=True)
    config = payload["config"]
    if config["item_id"] or config["attention"]:
        raise ValueError(f"{target}: the locked DCNv2 arm reads no item ID")
    phase_a = run.phase_b.phase_a
    columns = run.m0.columns.of_groups(phase_a.inputs.groups)
    if tuple(payload["features"]) != tuple(columns):
        raise ValueError(
            f"{target}: the model's columns are not the groups' {phase_a.inputs.groups}"
        )
    layout = Layout(Features(tuple(payload["features"]), (), ""), payload["values"].numpy(),
                    payload["categories"].numpy(), tuple(payload["cardinalities"]))  # fmt: skip
    model_settings = replace(phase_a.model, cross_layers=int(config["cross_layers"]))
    shape = ModelShape(int(layout.values.size), layout.cardinalities,
                       phase_a.inputs.embedding_dim, model_settings)  # fmt: skip
    model = eval_model(
        shape, payload["state_dict"], torch.device(run.settings.part(LOCK_DCN).device)
    )
    return payload, layout, model


def largest_difference(new_folder: Any, kept_folder: Any) -> float:
    """The largest absolute difference between the new scores and the kept ones, part by part.

    Raises:
        ValueError: If the parts' keys differ.
    """
    largest = 0.0
    for new, kept in zip(part_files(new_folder), part_files(kept_folder), strict=True):
        first, second = pl.read_parquet(new), pl.read_parquet(kept)
        if not first.select("query_id", "article_idx").equals(
            second.select("query_id", "article_idx")
        ):
            raise ValueError(f"{new.name}: the new and kept scores' keys differ")
        difference = np.abs(first[SCORE].to_numpy().astype(np.float64)
                            - second[SCORE].to_numpy().astype(np.float64))  # fmt: skip
        largest = max(largest, float(difference.max()) if difference.size else 0.0)
    return largest


def within_record(run: FinalRun, target: str, sums: Sums, epoch: int) -> str:
    """The sums equal C seed 42's record: the queries exactly, each sum within the tolerance.

    Raises:
        ValueError: If a slice's queries differ, or its sum is further than the tolerance.
    """
    book = final_book(run)
    name = training_run(run.settings.lock.dcnv2_run, run.settings.lock.dcnv2_seed)
    tolerance = run.settings.lock.dcn_sum_tolerance
    worst = 0.0
    for (point, slice_name), (queries, total) in point_sums(sums).items():
        recorded = book.sums.get((name, target, point, slice_name))
        if point != epoch or recorded is None or queries != recorded[0]:
            raise ValueError(f"{target} {slice_name}: {queries} queries, the record {recorded}")
        difference = abs(total - recorded[1]) / max(abs(recorded[1]), 1e-300)
        if difference > tolerance:
            raise ValueError(f"{target} {slice_name}: {total} against the record {recorded[1]}, "
                             f"{difference:.3g} relative, above {tolerance:g}")  # fmt: skip
        worst = max(worst, difference)
    return f"within {worst:.3g} of {name}'s record (tolerance {tolerance:g}); the queries equal"


def lock_dcn_target(run: FinalRun, target: str, lock: Mapping[str, Any]) -> None:
    """Score one target with the locked DCNv2 arm, check it against the record, commit it."""
    payload, layout, model = locked_model(run, target, lock)
    device = torch.device(run.settings.part(LOCK_DCN).device)
    epoch = int(payload["config"]["epochs"])
    staging = run.paths.ranking_final_staging_dir(run.m0.run_id) / LOCK_DCN / target
    staging.mkdir(parents=True, exist_ok=False)
    measure = run.phase_b.phase_a.measure
    inputs = model_inputs(layout, (payload["means"].numpy(), payload["scales"].numpy()),
                          run.phase_b.phase_a.inputs.clip)  # fmt: skip
    scored = Scored(int(payload["seed"]), epoch, model, staging)
    started = time.perf_counter()
    with local_copies() as copies:
        parts = local_target_parts(run.m0, target, copies)
        copy_seconds = copies.seconds
        labels = week_labels(final_answers(run, LOCK_DCN, target), target, run.slices)
        prerank, clock = score_panel(parts, [scored], (layout.features, inputs, device,
                                                       measure.score_batch_rows, measure.k),
                                     labels)  # fmt: skip
    check_all_queries(scored.sums, labels, epoch)
    locked = run.settings.lock
    kept = run.m2_paths.ranking_dcn_search_dir(training_run(locked.dcnv2_run, locked.dcnv2_seed),
                                               target)  # fmt: skip
    largest = largest_difference(staging, kept)
    checks = {
        "record": within_record(run, target, scored.sums, epoch),
        PRERANK: prerank_check(prerank, table_file(run.m0_results, "baselines", "labels"), target,
                               measure.prerank_check_tolerance),
        "scores": f"the largest difference from the kept scores {largest:.3g}",
    }  # fmt: skip
    cost = (copy_seconds + clock.table_read + clock.transform + scored.seconds) / 3600
    timing = {
        "run": LOCK_RUN, "target": target, "copy_seconds": repr(copy_seconds),
        "table_read_seconds": repr(clock.table_read), "transform_seconds": repr(clock.transform),
        "score_seconds": repr(scored.seconds), "measure_seconds": repr(clock.measure),
        "score_rows": str(clock.rows), "largest_score_difference": repr(largest),
        "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
        "gpu_peak_memory_gb": repr(gpu_peak_memory_gb(device)),
        "machine_type": run.m0.runtime.machine_type, "device": str(device),
        "num_threads": str(run.m0.base.num_threads), "usd_per_hour": repr(run.usd_per_hour),
        "cost_usd": repr(cost * run.usd_per_hour), "git_commit": run.m0.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip
    record = {
        "sums": sum_rows(LOCK_RUN, target, point_sums(scored.sums)), "timing": [timing],
        "checks": [{"run": LOCK_RUN, "target": target, "check": name, "passed": "True",
                    "detail": detail} for name, detail in checks.items()],
        "model": lock_model(lock, "dcnv2", target)[0], "seconds": time.perf_counter() - started,
    }  # fmt: skip
    fields = {**record, "run": LOCK_RUN, "target": target, "run_id": run.m0.run_id}
    commit_folder(staging, run.paths.ranking_final_dir(LOCK_DCN, target), fields)


def run_lock_dcn(run: FinalRun) -> None:
    """lock-dcn (see the module docstring); its tables, each once, the parts row last.

    Raises:
        ValueError: If the part is not runnable now, the job runs elsewhere, or a check fails.
    """
    part = run.settings.part(LOCK_DCN)
    require_runnable(final_status(run), LOCK_DCN)
    require_machine(run, part)
    torch.set_num_threads(run.m0.base.num_threads)
    lock = read_lock(run.paths.project_root, run.lock_file)
    for target in part.targets:
        if not output_is_done(run.paths.ranking_final_dir(LOCK_DCN, target)):
            lock_dcn_target(run, target, lock)
    records = [output_record(run.paths.ranking_final_dir(LOCK_DCN, target))
               for target in part.targets]  # fmt: skip
    tables = ((SUMS, "sums", SUM_COLUMNS), (CHECKS, "checks", CHECK_COLUMNS),
              (DCN_TIMING, "timing", DCN_TIMING_COLUMNS))  # fmt: skip
    for table, key, columns in tables:
        write_once(table_file(run.results, table, LOCK_DCN), columns,
                   [row for record in records for row in record[key]])  # fmt: skip
    write_models_and_part(run, LOCK_DCN, LOCK_RUN)
