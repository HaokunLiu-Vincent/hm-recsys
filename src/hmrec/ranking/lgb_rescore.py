"""lgb600: the LightGBM arm S2-f1 scored again at 600 trees (v2-s4-m2; LightGBM side).

docs/proposal.md §5.12; configs/v2/ranking_dcnv2.yaml (lightgbm_arm, parts.lgb600). The user's
decision 1 of 2026-12-09 reads S2-f1 at 600 trees (m1's rule read it at 400), a choice made after
m1's results. For each target V1-V4:

    model     m1's kept model of S2-f1 for the target (states/s4m1-lgb, read only), its folder
              checked against its record first; it was trained to 1,000 trees
    score     every row of the target's panel, part by part (m1's raw reader), by v1's staged
              scoring up to 600 trees in m1's blocks of read_every trees (lgb_search.staged):
              the float64 sum of the same blocks m1's run summed at its reading point 600
    measure   m1's measure; the sums at 600 must EQUAL m1's record of S2-f1 at 600, exactly, in
              every slice (the job stops otherwise); the pre-ranker's order against m0's record
    keep      the scores, one parquet file per wide part: query_id, article_idx, score (float64)

Each target is committed to {state}/ranking_dcn/S2-f1-600/{target}/, its record last; then the
part's tables (hmrec.ranking.dcn_records), each once, and its parts row last.

LightGBM side: this module never imports torch (AGENTS.md §5).
"""

import json
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from hmrec.memory import read_process_peak_memory
from hmrec.preranking.training_rows import MEMORY_COLUMNS, tracked_step
from hmrec.r6_search.records import commit_folder, output_is_done, output_record, verified_folder
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.dcn_context import DcnRun, require_machine, target_answers
from hmrec.ranking.dcn_plan import require_runnable
from hmrec.ranking.dcn_records import (
    CHECK_COLUMNS,
    CHECKS,
    MEMORY,
    MODEL_COLUMNS,
    MODELS,
    PART_COLUMNS,
    PARTS,
    SUM_COLUMNS,
    SUMS,
    finished_parts,
    lgb_run_name,
    sum_rows,
    table_file,
)
from hmrec.ranking.dcn_settings import LGB600
from hmrec.ranking.lgb_search import MODEL_FILE, staged
from hmrec.ranking.records import write_once
from hmrec.ranking.search_inputs import Features, read_target_part, target_parts
from hmrec.ranking.search_measure import (
    PRERANK,
    SCORE,
    Sums,
    add_prerank,
    add_sums,
    check_all_queries,
    order_by_score,
    part_labels,
    point_sums,
    prerank_check,
    week_labels,
)
from hmrec.ranking.search_records import load_book
from hmrec.ranking.search_settings import WHOLE_PANEL, RunConfig
from hmrec.union_search.parts import part_name

ARM = "lgb600"
LGB_TIMING = "dcn_lgb_timing"
LGB_TIMING_COLUMNS = (
    "run", "target", "trees", "table_read_seconds", "score_seconds", "measure_seconds",
    "write_seconds", "score_rows", "process_max_rss_gb", "machine_type", "num_threads",
    "usd_per_hour", "cost_usd", "git_commit", "finished_at_utc",
)  # fmt: skip


def arm_config(plain: Mapping[str, Any], trees: int) -> RunConfig:
    """m1's recorded configuration of the run, read to `trees` trees.

    Raises:
        ValueError: If the run was trained with z-scores, or `trees` is beyond its trees or not
            one of its reading points.
    """
    if bool(plain["zscore"]):
        raise ValueError("lgb600 reads a run without z-scores (S2-f1)")
    read_every, max_trees = int(plain["read_every"]), int(plain["max_trees"])
    if trees > max_trees or trees % read_every:
        raise ValueError(f"{trees} trees is not a reading point of the run ({read_every} to "
                         f"{max_trees})")  # fmt: skip
    negatives = plain["negatives"]
    return RunConfig(
        learning_rate=float(plain["learning_rate"]), max_trees=trees, read_every=read_every,
        num_leaves=int(plain["num_leaves"]), min_data_in_leaf=int(plain["min_data_in_leaf"]),
        negatives=None if negatives == WHOLE_PANEL else int(negatives),
        groups=tuple(str(group) for group in plain["groups"]), zscore=False,
        seed=int(plain["seed"]),
    )  # fmt: skip


def model_key(run: DcnRun, folder: Path) -> str:
    """The model's place within the v2 bucket, "states/s4m1-lgb/ranking_search/S2-f1/V1/model.txt".

    A record names a file by its path relative to the bucket, never by the mount's absolute path,
    which holds the bucket's name (AGENTS.md §12: names of the project are in no tracked file,
    and records are copied into results/).
    """
    return f"{run.settings.lgb_state}/{(folder / MODEL_FILE).relative_to(run.m1_paths.state_root)}"


def same_as_m1(
    sums: Sums, record: Mapping[tuple[str, str, int, str], tuple[int, float]],
    key: tuple[str, str, int],
) -> str:  # fmt: skip
    """The sums at the point equal m1's record of the run, exactly, in every slice.

    Raises:
        ValueError: If a slice's (queries, ap_sum) differs or is missing.
    """
    run, target, point = key
    mine = point_sums(sums)
    names = sorted(name for (at, name) in mine if at == point)
    for name in names:
        theirs = record.get((run, target, point, name))
        if theirs is None or mine[(point, name)] != theirs:
            raise ValueError(f"{run} {target} {point} {name}: {mine[(point, name)]} differs from "
                             f"m1's record {theirs}")  # fmt: skip
    return f"equal to m1's record of {run} at {point} trees in {len(names)} slices"


def rescore_target(
    run: DcnRun, target: str, model: tuple[lgb.Booster, RunConfig, Features],
    memory: list[dict[str, str]], part: str = LGB600,
) -> tuple[Sums, Sums, dict[str, float], int]:  # fmt: skip
    """Score and keep the target's panel; return (sums, pre-ranker's sums, seconds, rows).

    The scores are written into the run's staging folder of the target; the label read is
    recorded under `part` (lgb600, or v2-s4-m3's lock-lgb).
    """
    booster, config, features = model
    k, threads = run.settings.measure.k, run.m0.base.num_threads
    labels = week_labels(target_answers(run, part, target), target, run.slices)
    staging = run.paths.ranking_dcn_staging_dir(run.m0.run_id) / target
    staging.mkdir(parents=True, exist_ok=False)
    sums: Sums = {}
    prerank: Sums = {}
    seconds = {"table_read": 0.0, "score": 0.0, "measure": 0.0, "write": 0.0}
    rows = 0
    with tracked_step(run.m0.stage3, ARM, f"{target} score", memory) as note:
        for chunk, path in enumerate(target_parts(run.m0, target)):
            started = time.perf_counter()
            keys, values = read_target_part(path, features)
            seconds["table_read"] += time.perf_counter() - started
            scores = np.zeros(0)
            for _, block, block_seconds in staged(booster, values, config, threads):
                scores = block
                seconds["score"] += block_seconds
            started = time.perf_counter()
            labels_part = part_labels(labels, keys)
            add_prerank(prerank, keys, labels_part, k)
            add_sums(sums, config.max_trees, order_by_score(keys, scores, k), labels_part, k)
            seconds["measure"] += time.perf_counter() - started
            started = time.perf_counter()
            frame = keys.select(QUERY_ID, ARTICLE_IDX).with_columns(pl.Series(SCORE, scores))
            frame.write_parquet(staging / part_name(chunk))
            seconds["write"] += time.perf_counter() - started
            rows += keys.height
        note.rows = rows
    check_all_queries(sums, labels, config.max_trees)
    return sums, prerank, seconds, rows


def timing_row(
    run: DcnRun, name: str, target: str, data: tuple[int, dict[str, float], int]
) -> dict[str, str]:
    """The row of dcn_lgb_timing of a target (its cost: reading, scoring, writing)."""
    trees, seconds, rows = data
    cost = (seconds["table_read"] + seconds["score"] + seconds["write"]) / 3600 * run.usd_per_hour
    return {
        "run": name, "target": target, "trees": str(trees),
        "table_read_seconds": repr(seconds["table_read"]),
        "score_seconds": repr(seconds["score"]), "measure_seconds": repr(seconds["measure"]),
        "write_seconds": repr(seconds["write"]), "score_rows": str(rows),
        "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
        "machine_type": run.m0.runtime.machine_type, "num_threads": str(run.m0.base.num_threads),
        "usd_per_hour": repr(run.usd_per_hour), "cost_usd": repr(cost),
        "git_commit": run.m0.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip


def run_lgb600(run: DcnRun) -> None:
    """lgb600 (see the module docstring).

    Raises:
        ValueError: If the part is not runnable now, the job runs elsewhere, or a check fails.
    """
    part = run.settings.part(LGB600)
    require_runnable(run.settings, finished_parts(run.results), LGB600)
    require_machine(run, part)
    arm = run.settings.lightgbm_arm
    name = lgb_run_name(arm.run, arm.trees)
    book = load_book(run.m1_results)
    config = arm_config(book.configs[arm.run], arm.trees)
    features = Features(run.m0.columns.of_groups(config.groups), (), "")
    for target in part.targets:
        destination = run.paths.ranking_dcn_dir(name, target)
        if output_is_done(destination):
            continue
        memory: list[dict[str, str]] = []
        folder = verified_folder(run.m1_paths.ranking_search_dir(arm.run, target))
        booster = lgb.Booster(model_file=str(folder / MODEL_FILE))
        sums, prerank, seconds, rows = rescore_target(run, target, (booster, config, features),
                                                      memory)  # fmt: skip
        tolerance = run.settings.measure.prerank_check_tolerance
        checks = {
            "m1_record": same_as_m1(sums, book.sums, (arm.run, target, arm.trees)),
            PRERANK: prerank_check(prerank, table_file(run.m0_results, "baselines", "labels"),
                                   target, tolerance),
        }  # fmt: skip
        record = {
            "sums": sum_rows(name, target, point_sums(sums)), "memory": memory,
            "timing": [timing_row(run, name, target, (arm.trees, seconds, rows))],
            "checks": [{"run": name, "target": target, "check": check, "passed": "True",
                        "detail": detail} for check, detail in checks.items()],
            "config": config.plain(), "model": model_key(run, folder),
        }  # fmt: skip
        staging = run.paths.ranking_dcn_staging_dir(run.m0.run_id) / target
        commit_folder(staging, destination, {**record, "run": name, "target": target,
                                             "run_id": run.m0.run_id})  # fmt: skip
    write_tables(run, name)


def write_tables(run: DcnRun, name: str) -> None:
    """lgb600's tables from its committed records, each once; the parts row last."""
    part = run.settings.part(LGB600)
    folders = [run.paths.ranking_dcn_dir(name, target) for target in part.targets]
    records = [output_record(folder) for folder in folders]
    tables = ((SUMS, "sums", SUM_COLUMNS), (LGB_TIMING, "timing", LGB_TIMING_COLUMNS),
              (MEMORY, "memory", MEMORY_COLUMNS), (CHECKS, "checks", CHECK_COLUMNS))  # fmt: skip
    for table, key, columns in tables:
        rows = [row for record in records for row in record[key]]
        write_once(table_file(run.results, table, LGB600), columns, rows)
    models = []
    for target, folder in zip(part.targets, folders, strict=True):
        for file, sha256 in sorted(output_record(folder)["files"].items()):
            size = (folder / file).stat().st_size
            models.append({"run": name, "target": target,
                           "folder": str(folder.relative_to(run.paths.state_root)), "file": file,
                           "sha256": sha256, "bytes": str(size)})  # fmt: skip
    write_once(table_file(run.results, MODELS, LGB600), MODEL_COLUMNS, models)
    runtime = run.m0.runtime
    row = {
        "part": LGB600, "runs": name, "targets": " ".join(part.targets),
        "configs": json.dumps({name: records[0]["config"]}, sort_keys=True),
        "machine_type": runtime.machine_type, "device": runtime.device,
        "num_threads": str(run.m0.base.num_threads), "image_digest": runtime.image_digest,
        "git_commit": run.m0.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip
    write_once(table_file(run.results, PARTS, LGB600), PART_COLUMNS, [row])
