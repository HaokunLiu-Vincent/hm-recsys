"""o8-publish's checks: the consistency checks and the publish checks (docs/mlops_v2.md §8, §12.2).

A release binds one attempt's models and predictions. o8-publish builds the manifest from the
records of the attempt and REFUSES the release if any check that stops fails; a refused release
is never published, the pointer does not move, and the attempt is closed (refused.json). Every
check is a row (name, passed, detail) of {pipeline state}/results/release_checks.csv.

The checks of a buyers-mode release (m1's rehearsal). The serving form and its checks are
v2-s6-m2's (a buyers-mode release is never served):

    one_tick           every task record of the attempt names its anchor and attempt, one commit
                       and the two image digests
    one_configuration  the locks and the frozen configs are the files of configs/v2/tick.yaml
    chains             each checkpoint predicts the tick's week; its parent is the previous
                       release's checkpoint (or, on the first tick, the checkpoint IS the
                       bootstrap's)
    trace              every shard's table and wide table name the release's checkpoints and R5
                       fit; the closed week's samples, the previous release's (v2-s6-m3,
                       hmrec.tick_v2.release_trace)
    r5                 the work state's R5 fit is the one the tick placed or fitted
    models             the pre-ranker, S2-f1 and C record the tick's window; the panel, the
                       LightGBM scores and the DCNv2 scores name these models' sha256
    shards             the shards' Top-12 cover the query list: one row per query and no other
    rows               every row holds 12 distinct article ids of the article map
    ranker             the served order is the lock's serve (blend) or, degraded, its alternative
    files              every file the manifest names has the sha256 of its record
    next_week          the release is the next tick after the latest release of the state

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from hmrec.data.metadata import scan_processed_parquet
from hmrec.r6_search.records import output_record, verified_folder
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.steps import MODELS_RUN, PANELS_RUN
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.tick_v2.guard import TickPlan
from hmrec.tick_v2.layout import (
    DCN_MODEL_DIR,
    LGB_MODEL_DIR,
    PipelineState,
    release_attempt,
    release_id,
)
from hmrec.tick_v2.layout import DCN_SCORES_DIR as DCN_SCORES
from hmrec.tick_v2.layout import LGB_SCORES_DIR as LGB_SCORES
from hmrec.tick_v2.records import FileEntry, folder_entries, read_json
from hmrec.tick_v2.steps_plain import BLEND, LGB_ALONE, LIGHTGBM
from hmrec.tick_v2.view import TickView
from hmrec.union_search.parts import part_files

PUBLISHED, DEGRADED, REHEARSAL = "published", "degraded", "rehearsal"
CHECK_COLUMNS = ("release", "check", "passed", "detail")


@dataclass(frozen=True)
class Check:
    """One check of a release.

    Attributes:
        name: Its name (see the module docstring).
        passed: True if it held.
        detail: What was compared.
    """

    name: str
    passed: bool
    detail: str


def check_one_tick(
    records: Sequence[Mapping[str, Any]], plan: TickPlan, code: tuple[str, str, str]
) -> Check:
    """Every task record names the attempt, one commit and the two digests."""
    expected = (plan.anchor.isoformat() if plan.anchor else "", plan.attempt, *code)
    differing = [
        str(record.get("unit"))
        for record in records
        if (
            record.get("anchor"),
            record.get("attempt"),
            record.get("git_commit"),
            record.get("pipeline_digest"),
            record.get("gpu_digest"),
        )
        != expected
    ]
    return Check("one_tick", not differing, f"{len(records)} task records; differing: {differing}")


def check_files(entries: Sequence[FileEntry], bucket_root: Path) -> Check:
    """Every file the manifest names has its recorded sha256 (each read again)."""
    from hmrec.tick_v2.settings import file_sha256  # noqa: PLC0415  (a plain helper)

    differing = [
        entry.key
        for entry in entries
        if not (bucket_root / entry.key).exists()
        or file_sha256(bucket_root / entry.key) != entry.sha256
    ]
    return Check("files", not differing, f"{len(entries)} files; differing: {differing[:5]}")


def model_sha256(folder: Path, name: str) -> str:
    """A committed model folder's file sha256, from its record."""
    return str(output_record(verified_folder(folder))["files"][name])


def check_models(view: TickView, shards: Sequence[str], served: str) -> Check:
    """The three models record the tick's window; every shard's outputs name their sha256."""
    week = view.tick.week
    window = list(view.settings.windows[week])
    prerank = verified_folder(view.paths.prerank_search_dir(MODELS_RUN, week))
    lgb = verified_folder(view.paths.final_test_dir(LGB_MODEL_DIR, week))
    problems = []
    if output_record(prerank).get("training_weeks") != window:
        problems.append("the pre-ranker's window")
    if output_record(lgb).get("window") != window:
        problems.append("S2-f1's window")
    prerank_sha = model_sha256(prerank, "model.txt")
    lgb_sha = model_sha256(lgb, "model.txt")
    dcn_sha = ""
    if served == BLEND:
        dcn = verified_folder(view.paths.final_test_dir(DCN_MODEL_DIR, week))
        if output_record(dcn).get("window") != window:
            problems.append("C's window")
        dcn_sha = model_sha256(dcn, "model.pt")
    for shard in shards:
        panel = output_record(view.paths.prerank_search_dir(PANELS_RUN, shard))
        scores = output_record(view.paths.final_test_dir(LGB_SCORES, shard))
        if panel.get("model_sha256") != prerank_sha:
            problems.append(f"{shard}'s panel")
        if scores.get("model_sha256") != lgb_sha:
            problems.append(f"{shard}'s LightGBM scores")
        if served == BLEND:
            dcn_scores = output_record(view.paths.final_test_dir(DCN_SCORES, shard))
            if dcn_scores.get("model_sha256") != dcn_sha:
                problems.append(f"{shard}'s DCNv2 scores")
    return Check("models", not problems, f"window {window}; problems: {problems}")


def served_folder(view: TickView, served: str, shard: str) -> Path:
    """The folder of the served order's Top-12 of a shard."""
    if served == BLEND:
        return view.paths.final_test_dir(f"top12-{BLEND}", shard)
    return view.paths.final_test_dir(LGB_ALONE, shard)


def served_rows(view: TickView, served: str, shards: Sequence[str]) -> pl.DataFrame:
    """Every row of the served order's Top-12 (query_id, article_idx, rank)."""
    frames = [
        pl.read_parquet(path)
        for shard in shards
        for path in part_files(verified_folder(served_folder(view, served, shard)))
    ]
    return pl.concat(frames)


def article_count(view: TickView) -> int:
    """The articles of the article map (article_idx is 0 .. count - 1)."""
    paths = view.paths
    table = scan_processed_parquet(
        paths.article_id_map_file, paths.processed_metadata_file, view.m0.stage3.preprocess
    )
    return int(table.select(pl.len()).collect().item())


def check_coverage(view: TickView, rows: pl.DataFrame, k: int) -> list[Check]:
    """The served Top-12 cover the query list exactly, 12 distinct valid articles a row."""
    queries = read_week_queries(view.paths, view.tick.week)[QUERY_ID]
    per_query = rows.group_by(QUERY_ID).agg(
        pl.len().alias("rows"), pl.col(ARTICLE_IDX).n_unique().alias("distinct")
    )
    covered = set(per_query[QUERY_ID].to_list()) == set(queries.to_list())
    full = bool((per_query["rows"] == k).all() and (per_query["distinct"] == k).all())
    articles = article_count(view)
    valid = bool((rows[ARTICLE_IDX] >= 0).all()) and bool((rows[ARTICLE_IDX] < articles).all())
    return [
        Check("shards", covered, f"{per_query.height} queries of {queries.len()} in the list"),
        Check("rows", full and valid, f"{k} distinct article ids a row: {full}; valid: {valid}"),
    ]


def check_ranker(served: str, lock: Mapping[str, Any]) -> Check:
    """The served order is the lock's serve or, degraded, its alternative; nothing else."""
    serve = str(lock["serve"])
    alternative = str(lock["alternative"]["serve"])
    expected = {BLEND: serve, LIGHTGBM: alternative}.get(served)
    return Check(
        "ranker",
        expected == served,
        f"served {served}; the lock: {serve}, alternative {alternative}",
    )


def check_next_week(state: PipelineState, plan: TickPlan) -> Check:
    """The release is the next tick of the state.

    No later release exists, and the attempt's own release does not exist yet.
    """
    release = release_id(plan.anchor, plan.attempt) if plan.anchor else ""
    later = [
        name
        for name in state.releases()
        if plan.anchor and release_attempt(name) >= (plan.anchor, plan.attempt)
    ]
    return Check("next_week", not later, f"releases at or after {release}: {later}")


def attempt_records(state: PipelineState, plan: TickPlan) -> list[dict[str, Any]]:
    """Every task record of the attempt."""
    if plan.anchor is None:
        return []
    folder = state.attempt_dir(plan.anchor, plan.attempt)
    return [read_json(path) for path in sorted(folder.glob("*/task.json"))]


def release_files(
    view: TickView, served: str, shards: Sequence[str], bucket_root: Path
) -> list[FileEntry]:
    """The files a release names, each with its record.

    The three models and, per shard, the served Top-12 and the LightGBM order.
    """
    week = view.tick.week
    folders = [
        view.paths.prerank_search_dir(MODELS_RUN, week),
        view.paths.final_test_dir(LGB_MODEL_DIR, week),
    ]
    if served == BLEND:
        folders.append(view.paths.final_test_dir(DCN_MODEL_DIR, week))
    for shard in shards:
        folders.append(served_folder(view, served, shard))
        if served == BLEND:
            folders.append(view.paths.final_test_dir(LGB_ALONE, shard))
    return [entry for folder in folders for entry in folder_entries(folder, bucket_root)]
