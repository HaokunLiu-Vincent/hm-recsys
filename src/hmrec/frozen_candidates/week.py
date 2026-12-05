"""The frozen candidates of one week (v2-s2-m3, part C; docs/proposal.md §5.6; torch side).

One CPU job per week (scripts/v2_frozen_week.py --folds W, --part W; up to three side by side
on the candidates' state, each writing only its own week's files and tables). Each step runs in
its own process.

A generated week (F1-F4, V1-V4), its steps in order:

    queries        who buys in the week: hmrec.data.queries.build_fold_queries, the function
                   of stage 1, as v2-s1-m1 built the D weeks' lists. Its label sets are
                   dropped; the read is recorded first ("who buys, label sets dropped"). The
                   list decides only FOR WHOM candidates are computed, never what they are.
    r6v2_vectors   v2's R6 vectors of the week (the query customers and every article) from
                   the chain model that predicts the week (hmrec.frozen_candidates.chains)
    r12_vectors    R12's vectors of the week from its chain model (only if R12 is in the union;
                   it is not in the lock of 2026-12-06)
    r5_factors     R5's fit of the week with v1's locked configuration: the article factors and
                   the factors of the week's query customers. They are kept so that deeper rows
                   of R5 can later be read from the same fit (the user's choice of 2026-12-06).
    <channel>      every channel of the lock at its locked quota, from the history before the
                   week's anchor only:
                     R1-R3    v1's lock (its sha256 checked), only the quota changed, generated
                              chunk by chunk by the stage-1 code
                     R5       the week's factors on A(a), by the torch path on the CPU
                     R6, R12  the week's vectors on A(a), by the torch path on the CPU
                     R7-R11   the lock's configuration through each channel's own batches (R7
                              with v2's R6 vectors of the week)
                   written as one part per chunk of the week's queries
                   (hmrec.union_search.parts.AlignedPartWriter), as part A's second run wrote
                   the D weeks.

A copied week (D1-D4), its steps in order:

    queries        the stage-2 state's query list of the week, checked by its record
    <channel>      every channel of the lock cut from part A's second run (the lock's
                   ceiling_state, each folder checked against its record): the rows with
                   rank <= the locked quota, part by part. A locked quota is a rank prefix of
                   the channel's list, so these are exactly the rows of the channel at its
                   quota. Nothing is generated again and no label is read.

Outputs, each committed with its record last and never replaced (a step whose record exists is
skipped; an output without its record stops the run, nothing is deleted):

    recall/{week}/queries.parquet, queries.json
    search/{week}/r6v2_vectors/, r12_vectors/, r5_factors/   (folders with their records)
    search/{week}/{channel}/part-*.parquet, search/{week}/{channel}.json
    results/frozen_generation_{week}.csv, label_access_{week}.csv

Torch side; no lightgbm.
"""

import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hmrec.config import load_catalog_config, load_queries_config
from hmrec.csv_records import append_row
from hmrec.data.catalog import build_catalog
from hmrec.data.folds import Fold
from hmrec.data.metadata import scan_processed_parquet
from hmrec.data.queries import build_fold_queries, check_fold_queries
from hmrec.data_manifest import read_data_manifest
from hmrec.eval.label_access import FV_QUERY_LIST_PURPOSE, record_label_access
from hmrec.frozen_candidates.context import FrozenRun, ceiling_paths
from hmrec.frozen_candidates.lock import NEW_CHANNELS, R6, R12, V1_CHANNELS
from hmrec.frozen_candidates.models import (
    load_r6_model,
    load_r12_model,
    r6_setup,
    r12_config,
    r12_tables,
)
from hmrec.frozen_candidates.steps import (
    QUERIES_STEP,
    R5_FACTORS_STEP,
    R6_VECTORS_STEP,
    R12_VECTORS_STEP,
    week_model,
    week_steps,
)
from hmrec.gpu_compute.scoring import candidates_from_vectors_torch
from hmrec.locks import check_file_sha256, file_sha256
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.r6_search.models import week_vectors as r6_week_vectors
from hmrec.r6_search.records import commit_folder, output_is_done, part_table_file, verified_folder
from hmrec.recall.base import CUSTOMER_IDX, QUERY_ID, RANK, OutputSpec, RecallChannel, RecallInputs
from hmrec.recall.build import build_statistical_channel, twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall.locked import load_locked_recall
from hmrec.recall.r1_popularity import POP_SPEC
from hmrec.recall.r2_repurchase import REP_SPEC
from hmrec.recall.r3_sibling import SIB_SPEC
from hmrec.recall.r4_itemcf import ICF_SPEC
from hmrec.recall.r5_wals import WALS_SPEC, WalsChannel
from hmrec.recall.twotower.data import items_to_device
from hmrec.recall.twotower.infer import TWOTOWER_SPEC
from hmrec.recall_diagnosis.records import move_into_place, read_week_queries
from hmrec.recall_search.records import write_record
from hmrec.recall_v2.content import ContentEmbeddings, load_content_embeddings
from hmrec.recall_v2.inputs import load_v2_tables, week_inputs
from hmrec.recall_v2.r7_coldstart import R7_SPEC, R7ColdStartChannel
from hmrec.recall_v2.r8_category_pop import R8_SPEC, R8CategoryPopChannel
from hmrec.recall_v2.r9_content_active import R9_SPEC, R9ContentActiveChannel
from hmrec.recall_v2.r10_transition import R10_SPEC, TransitionChannel
from hmrec.recall_v2.r11_trending import R11_SPEC, R11TrendingChannel
from hmrec.recall_v2.sequential.infer import R12_SPEC, load_sequence_vectors, save_sequence_vectors
from hmrec.recall_v2.sequential.infer import week_vectors as r12_week_vectors
from hmrec.recall_v2.settings import (
    R7Config,
    R8Config,
    R9Config,
    R10Config,
    R11Config,
    parse_channel_config,
)
from hmrec.union_search.parts import (
    AlignedPartWriter,
    PartStats,
    chunk_count,
    chunk_rows,
    part_files,
)
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS
from hmrec.vectors import UserItemVectors, load_vectors, save_vectors

LOGGER = get_logger("frozen_candidates.week")

TWOTOWER_SOURCE = "twotower"
WALS_SOURCE = "wals"
CPU = "cpu"
R4, R5 = "r4_itemcf", "r5_wals"
GENERATION_TABLE = "frozen_generation"  # frozen_generation_{week}.csv
LABEL_ACCESS_TABLE = "label_access"  # label_access_{week}.csv
GENERATION_COLUMNS = (
    "run_id", "fold", "step", "quota", "rows", "queries_with_rows", "seconds",
    "process_max_rss_gb", "detail", *RUNTIME_COLUMNS, *DEVICE_COLUMNS, "git_commit",
    "finished_at_utc",
)  # fmt: skip
# Each channel's output declaration: every part is validated against it before it is written.
CHANNEL_SPECS: dict[str, OutputSpec] = {
    "r1_popularity": POP_SPEC, "r2_repurchase": REP_SPEC, "r3_sibling": SIB_SPEC,
    R4: ICF_SPEC, R5: WALS_SPEC, R6: TWOTOWER_SPEC, "r7_coldstart": R7_SPEC,
    "r8_category_pop": R8_SPEC, "r9_content_active": R9_SPEC, "r10_transition": R10_SPEC,
    "r11_trending": R11_SPEC, R12: R12_SPEC,
}  # fmt: skip


@dataclass(frozen=True)
class StepOutput:
    """What one step wrote (already in place) and what its row says of it."""

    output: Path
    quota: int | None
    rows: int
    queries_with_rows: int
    detail: str


def require_week(run: FrozenRun, name: str) -> Fold:
    """The fold of a week of part C: a generated week or a copied D week.

    Raises:
        ValueError: If it is not a week of the settings.
    """
    if name in run.settings.d_weeks:
        run.settings.check_d_weeks(run.manifest)
    elif name not in run.settings.weeks:
        weeks = (*run.settings.weeks, *run.settings.d_weeks)
        raise ValueError(f"part C works on {weeks}, not {name}")
    return run.manifest.get(name)


def is_copied(run: FrozenRun, name: str) -> bool:
    """True for a D week copied from part A's second run."""
    return name in run.settings.d_weeks


def query_chunks(run: FrozenRun, queries: pl.DataFrame) -> Iterator[pl.DataFrame]:
    """The week's queries (sorted by query_id) in the parts' chunks."""
    size = run.settings.query_chunk_size
    for chunk in range(chunk_count(queries.height, size)):
        first, last = chunk_rows(queries.height, size, chunk)
        yield queries.slice(first, last - first)


def sorted_queries(run: FrozenRun, fold: str) -> tuple[pl.DataFrame, np.ndarray]:
    """The week's committed query list sorted by query_id, and its ids (int32 [Q])."""
    queries = read_week_queries(run.paths, fold).sort(QUERY_ID)
    return queries, queries[QUERY_ID].to_numpy().astype(np.int32)


# ---------------------------------------------------------------- the query list


def queries_step(run: FrozenRun, fold: Fold, staged: Path) -> StepOutput:
    """The week's query list; the label sets that come with it are dropped (read recorded)."""
    paths = run.paths
    record_label_access(part_table_file(paths, LABEL_ACCESS_TABLE, fold.name), {
        "run_id": run.run_id, "week": fold.name, "phase": fold.phase,
        "purpose": FV_QUERY_LIST_PURPOSE, "script": run.script,
        "git_commit": run.stamp.git_commit,
    })  # fmt: skip
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, run.preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, run.preprocess))
    offset = load_queries_config(paths.queries_config_file).query_id_fold_offset
    built = build_fold_queries(
        transactions, catalog, fold, run.manifest, run.preprocess.day_zero, offset
    )
    check_fold_queries(built)
    queries = built.queries
    del built  # the label sets go no further than here
    return write_queries(run, fold, queries, staged, "")


def copied_queries_step(run: FrozenRun, fold: Fold, staged: Path) -> StepOutput:
    """A D week's query list: the stage-2 state's, checked by its record (no label is read)."""
    queries = read_week_queries(run.stage2, fold.name)
    return write_queries(run, fold, queries, staged, f"copied from {run.lock.stage2_state}")


def write_queries(
    run: FrozenRun, fold: Fold, queries: pl.DataFrame, staged: Path, detail: str
) -> StepOutput:
    """Write the query list (sorted by query_id) into place."""
    staged_file = staged / "queries.parquet"
    queries.sort(QUERY_ID).write_parquet(staged_file)
    target = run.paths.diagnosis_queries_file(fold.name)
    move_into_place(staged_file, target)
    return StepOutput(target, None, queries.height, queries.height, detail)


# ---------------------------------------------------------------- the vectors and the factors


def v1_inputs(run: FrozenRun, fold: Fold) -> RecallInputs:
    """The week's inputs exactly as v1's channels read them (hmrec.recall.inputs)."""
    tables = load_shared_tables(run.paths, run.preprocess)
    catalog = load_catalog_config(run.paths.catalog_config_file)
    return build_recall_inputs(tables, fold, run.preprocess, catalog)


def r6_vectors_step(run: FrozenRun, fold: Fold, staged: Path) -> StepOutput:
    """v2's R6 vectors of the week from the chain model that predicts it."""
    file, sha256 = week_model(run, "r6", fold.name)
    setup = r6_setup(run, run.lock.chains["r6"])
    resources = load_r6_model(run, setup, file, sha256)
    queries = read_week_queries(run.paths, fold.name)
    chunk = twotower_chunks(run.base).encode_queries
    vectors = r6_week_vectors(resources, setup.config, queries, v1_inputs(run, fold), chunk)
    folder = staged / R6_VECTORS_STEP
    save_vectors(vectors, folder, TWOTOWER_SOURCE, fold.name, None, overwrite=False)
    return commit_vectors(run, fold, (folder, R6_VECTORS_STEP), vectors, (file, sha256))


def r12_vectors_step(run: FrozenRun, fold: Fold, staged: Path) -> StepOutput:
    """R12's vectors of the week from the chain model that predicts it."""
    file, sha256 = week_model(run, "r12", fold.name)
    config = r12_config(run, run.lock.chains["r12"])
    tables = r12_tables(run)
    model = load_r12_model(run, config, tables, file, sha256)
    features = items_to_device(tables.items, torch.device(CPU))
    queries = read_week_queries(run.paths, fold.name)
    chunk = twotower_chunks(run.base).encode_queries
    with torch.no_grad():
        vectors = r12_week_vectors(model, features, queries, v1_inputs(run, fold), chunk)
    folder = staged / R12_VECTORS_STEP
    save_sequence_vectors(vectors, folder, fold.name)
    return commit_vectors(run, fold, (folder, R12_VECTORS_STEP), vectors, (file, sha256))


def commit_vectors(
    run: FrozenRun,
    fold: Fold,
    folder_and_step: tuple[Path, str],
    vectors: UserItemVectors,
    model: tuple[Path, str],
) -> StepOutput:
    """Commit a vectors folder into search/{week}/ with its record (the model and its sha256)."""
    folder, step = folder_and_step
    target = run.paths.search_week_dir(fold.name) / step
    fields = {"fold": fold.name, "model": model[0].name, "model_sha256": model[1],
              "model_folder": model[0].parent.name, "run_id": run.run_id}  # fmt: skip
    commit_folder(folder, target, fields)
    users, items = vectors.user_vectors.shape[0], vectors.item_vectors.shape[0]
    detail = f"{users} users, {items} items; {model[0].parent.name}/{model[0].name}"
    return StepOutput(target, None, items, users, detail)


def v1_channel(run: FrozenRun, channel: str) -> RecallChannel:
    """A channel of R1-R5 from v1's lock (sha256 checked) with only the quota changed."""
    entry = run.lock.entries[channel]
    check_file_sha256(run.paths.project_root / entry["lock_file"], entry["lock_sha256"])
    raw = {
        **load_locked_recall(run.paths).channel(channel).config,
        "quota": run.lock.quotas[channel],
    }
    return build_statistical_channel(channel, raw, run.base)


def r5_factors_step(run: FrozenRun, fold: Fold, staged: Path) -> StepOutput:
    """R5's fit of the week: every article's factors and the week's query customers' factors.

    The fit reads the week's inputs only (the history before the anchor, hmrec.recall.r5_wals);
    the customers kept are the week's queries, the only ones part C scores.
    """
    recall = v1_channel(run, R5)
    if not isinstance(recall, WalsChannel):
        raise TypeError(f"{R5} must build a WalsChannel, got {type(recall).__name__}")
    vectors = recall.fit(v1_inputs(run, fold))
    queries = read_week_queries(run.paths, fold.name)
    folder = staged / R5_FACTORS_STEP
    customers = queries[CUSTOMER_IDX].to_numpy()
    save_vectors(vectors, folder, WALS_SOURCE, fold.name, customers, overwrite=False)
    target = run.paths.search_week_dir(fold.name) / R5_FACTORS_STEP
    kept = load_vectors(folder, WALS_SOURCE, fold.name)
    users, items = kept.user_vectors.shape[0], kept.item_vectors.shape[0]
    fields = {"fold": fold.name, "users": users, "items": items,
              "lock_sha256": run.lock.entries[R5]["lock_sha256"], "run_id": run.run_id}  # fmt: skip
    commit_folder(folder, target, fields)
    detail = f"{users} of {queries.height} query customers, {items} items"
    return StepOutput(target, None, items, users, detail)


def week_vectors_of(run: FrozenRun, fold: str, step: str) -> UserItemVectors:
    """A committed vectors or factors folder of the week, after every file's sha256 is checked."""
    folder = verified_folder(run.paths.search_week_dir(fold) / step)
    if step == R6_VECTORS_STEP:
        return load_vectors(folder, TWOTOWER_SOURCE, fold)
    if step == R5_FACTORS_STEP:
        return load_vectors(folder, WALS_SOURCE, fold)
    return load_sequence_vectors(folder, fold)


# ---------------------------------------------------------------- the channels' batches


def vector_batches(
    run: FrozenRun,
    queries: pl.DataFrame,
    source: tuple[UserItemVectors, pl.DataFrame],
    channel: str,
) -> Iterator[pl.DataFrame]:
    """R5, R6 or R12 over A(a) at its locked quota by the torch path on the CPU, chunk by chunk.

    R5 scores with the dense scoring chunk, R6 and R12 with the two-tower chunk, as in part
    A's second run (hmrec.union_search.ceiling_generate.vector_batches).
    """
    vectors, pool = source
    chunks = twotower_chunks(run.base)
    dense = channel == R5
    score_chunk = run.base.chunking.dense_score_query_chunk_size if dense else chunks.score_queries
    for chunk in query_chunks(run, queries):
        yield candidates_from_vectors_torch(
            chunk, vectors, pool, run.lock.quotas[channel], score_chunk, chunks.pairs,
            CHANNEL_SPECS[channel], torch.device(CPU),
        )  # fmt: skip


def content_embeddings(run: FrozenRun, n_articles: int) -> ContentEmbeddings:
    """The CLIP and MiniLM vectors of the processed data."""
    paths = run.paths
    return load_content_embeddings(
        paths.image_embeddings_by_idx_file, paths.text_embeddings_by_idx_file,
        paths.image_embedding_mask_file, run.preprocess.embeddings, n_articles,
    )  # fmt: skip


def departments_file(run: FrozenRun) -> Path:
    """The departments table of the inputs (configs/v2/article_departments_manifest.json)."""
    entries = read_data_manifest(run.paths.article_departments_manifest_file)
    if len(entries) != 1:
        raise ValueError("the departments manifest must list one file")
    return run.paths.inputs_file(entries[0].path)


def v2_inputs(run: FrozenRun, fold: Fold) -> RecallInputs:
    """The week's inputs with the taxonomy and the departments (hmrec.recall_v2.inputs)."""
    tables = load_v2_tables(run.paths, run.preprocess, departments_file(run))
    catalog = load_catalog_config(run.paths.catalog_config_file)
    return week_inputs(tables, fold, run.preprocess, catalog)


def new_batches(
    run: FrozenRun, fold: Fold, queries: pl.DataFrame, channel: str
) -> Iterator[pl.DataFrame]:
    """R7-R11 with the lock's configuration (its quota included), in each channel's batches.

    The channels are built as part A's second run built them (the query chunk of the settings
    as their scoring chunk), so that a generated week and a copied D week come from the same
    code path.
    """
    config = parse_channel_config(channel, run.lock.configs[channel], f"the lock's {channel}")
    inputs = v2_inputs(run, fold)
    size, pairs = run.settings.query_chunk_size, run.base.chunking.pair_chunk_size
    if isinstance(config, R7Config):
        needs_r6 = config.scorer in ("tt_new", "hybrid")
        vectors = week_vectors_of(run, fold.name, R6_VECTORS_STEP) if needs_r6 else None
        embeddings = content_embeddings(run, inputs.articles.height)
        r7 = R7ColdStartChannel(config, embeddings, vectors, size, CPU, pairs)
        return r7.generate_batches(queries, inputs)
    if isinstance(config, R8Config):
        return R8CategoryPopChannel(config, size, pairs).generate_batches(queries, inputs)
    if isinstance(config, R9Config):
        embeddings = content_embeddings(run, inputs.articles.height)
        r9 = R9ContentActiveChannel(config, embeddings, size, CPU, pairs)
        return r9.generate_batches(queries, inputs)
    if isinstance(config, R10Config):
        r10 = TransitionChannel(config, run.base.chunking.item_chunk_size, size, pairs)
        return r10.generate_batches(queries, inputs)
    if not isinstance(config, R11Config):
        raise ValueError(f"{channel} is not a channel of R7-R11")
    return R11TrendingChannel(config, size).generate_batches(queries, inputs)


def channel_batches(
    run: FrozenRun, fold: Fold, queries: pl.DataFrame, channel: str
) -> Iterator[pl.DataFrame]:
    """One channel of the lock for the week at its locked quota, in batches of whole queries.

    Raises:
        ValueError: For R4 (its neighbour tables would be built once per week, as part A's
            second run did; it is not in the lock) or a channel outside the twelve.
    """
    if channel == R5:
        factors = week_vectors_of(run, fold.name, R5_FACTORS_STEP)
        return vector_batches(run, queries, (factors, v1_inputs(run, fold).active_pool), channel)
    if channel in (R6, R12):
        step = R6_VECTORS_STEP if channel == R6 else R12_VECTORS_STEP
        vectors = week_vectors_of(run, fold.name, step)
        return vector_batches(run, queries, (vectors, v1_inputs(run, fold).active_pool), channel)
    if channel == R4:
        raise ValueError("part C does not generate R4: it is not a channel of the lock")
    if channel in V1_CHANNELS:
        recall = v1_channel(run, channel)
        inputs = v1_inputs(run, fold)
        return (recall.generate(chunk, inputs) for chunk in query_chunks(run, queries))
    if channel not in NEW_CHANNELS:
        raise ValueError(f"{channel} is not a channel of the twelve")
    return new_batches(run, fold, queries, channel)


# ---------------------------------------------------------------- the channels' parts


def commit_parts(
    run: FrozenRun, fold: Fold, channel: str, written: tuple[Path, PartStats], detail: str
) -> StepOutput:
    """Commit a channel's parts into search/{week}/{channel}/ with the folder's record last."""
    folder, stats = written
    target = run.paths.search_week_dir(fold.name) / channel
    quota = run.lock.quotas[channel]
    fields = {"fold": fold.name, "channel": channel, "quota": quota, "parts": len(stats.rows),
              "rows": stats.total_rows, "queries_with_rows": stats.total_queries_with_rows,
              "max_rows": stats.max_rows, "detail": detail, "run_id": run.run_id,
              "git_commit": run.stamp.git_commit}  # fmt: skip
    commit_folder(folder, target, fields)
    return StepOutput(target, quota, stats.total_rows, stats.total_queries_with_rows, detail)


def channel_writer(run: FrozenRun, fold: str, channel: str, staged: Path) -> AlignedPartWriter:
    """The writer of one channel's parts over the week's committed query list."""
    _, query_ids = sorted_queries(run, fold)
    return AlignedPartWriter(
        query_ids, run.settings.query_chunk_size, staged / channel, CHANNEL_SPECS[channel],
        run.lock.quotas[channel],
    )  # fmt: skip


def channel_step(run: FrozenRun, fold: Fold, channel: str, staged: Path) -> StepOutput:
    """Generate one channel at its locked quota, part by part, and commit it."""
    queries, _ = sorted_queries(run, fold.name)
    writer = channel_writer(run, fold.name, channel, staged)
    for batch in channel_batches(run, fold, queries, channel):
        writer.add(batch)
    return commit_parts(run, fold, channel, (writer.folder, writer.close()), "")


def copy_step(run: FrozenRun, fold: Fold, channel: str, staged: Path) -> StepOutput:
    """A D week's channel: part A's second run's parts cut at the locked quota, and commit it.

    Each source part holds whole queries in ascending query_id, so the parts are fed to the
    writer in order and each written part is validated again (columns, one row per pair,
    ranks 1..n, at most the quota).
    """
    source = verified_folder(ceiling_paths(run).ceiling_channel_dir(fold.name, channel))
    quota = run.lock.quotas[channel]
    writer = channel_writer(run, fold.name, channel, staged)
    for part in part_files(source):
        writer.add(pl.read_parquet(part).filter(pl.col(RANK) <= quota))
    detail = f"rank <= {quota} of {run.lock.ceiling_state}"
    return commit_parts(run, fold, channel, (writer.folder, writer.close()), detail)


# ---------------------------------------------------------------- the step and its record


def step_is_done(run: FrozenRun, fold: str, step: str) -> bool:
    """True if the step's record exists.

    Raises:
        FileExistsError: If its output exists without its record (a half-finished step).
    """
    paths = run.paths
    if step != QUERIES_STEP:
        return output_is_done(paths.search_week_dir(fold) / step)
    record, output = paths.diagnosis_record_file(fold, step), paths.diagnosis_queries_file(fold)
    if record.exists():
        return True
    if output.exists():
        raise FileExistsError(f"{output} exists without its record; nothing is deleted")
    return False


def generation_row(
    run: FrozenRun, fold: str, step: str, output: StepOutput, cost: tuple[float, float]
) -> dict[str, str]:
    """One row of frozen_generation_{week}.csv (cost: seconds, true peak in GB)."""
    return {
        "run_id": run.run_id, "fold": fold, "step": step,
        "quota": "" if output.quota is None else str(output.quota), "rows": str(output.rows),
        "queries_with_rows": str(output.queries_with_rows), "seconds": repr(cost[0]),
        "process_max_rss_gb": repr(cost[1]), "detail": output.detail,
        **run.runtime.columns(), **run.runtime.device_columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip


def record_step(run: FrozenRun, fold: str, step: str, row: dict[str, str], output: Path) -> None:
    """The query list's record (folders have theirs already), then the table's row."""
    if step == QUERIES_STEP:
        record = run.paths.diagnosis_record_file(fold, step)
        write_record(record, {**row, "sha256": file_sha256(output)})
    append_row(run.paths.search_week_table_file(GENERATION_TABLE, fold), GENERATION_COLUMNS, row)


def run_step_output(run: FrozenRun, fold: Fold, step: str, staged: Path) -> StepOutput:
    """Run one step's work."""
    copied = is_copied(run, fold.name)
    if step == QUERIES_STEP:
        if copied:
            return copied_queries_step(run, fold, staged)
        return queries_step(run, fold, staged)
    if copied:
        return copy_step(run, fold, step, staged)
    if step == R6_VECTORS_STEP:
        return r6_vectors_step(run, fold, staged)
    if step == R12_VECTORS_STEP:
        return r12_vectors_step(run, fold, staged)
    if step == R5_FACTORS_STEP:
        return r5_factors_step(run, fold, staged)
    return channel_step(run, fold, step, staged)


def run_week_step(run: FrozenRun, fold_name: str, step: str) -> dict[str, str] | None:
    """Run one step of one week in THIS process (scripts/v2_frozen_week.py --one).

    Returns:
        The step's row, or None if its record already existed (skipped).

    Raises:
        ValueError: If the week or the step is not one of part C.
        RuntimeError: If the step's true peak passed the memory line (after its record).
    """
    fold = require_week(run, fold_name)
    steps = week_steps(run.lock, copied=is_copied(run, fold.name))
    if step not in steps:
        raise ValueError(f"{step!r} is not a step of {fold.name}: {steps}")
    if step_is_done(run, fold.name, step):
        LOGGER.info("%s %s: recorded by an earlier run; skipped", fold.name, step)
        return None
    torch.set_num_threads(run.base.num_threads)
    staged = run.paths.search_staging_dir(run.run_id) / fold.name / step
    staged.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    output = run_step_output(run, fold, step, staged)
    seconds = time.perf_counter() - started
    peak_gb = read_process_peak_memory().process_max_rss_gb
    row = generation_row(run, fold.name, step, output, (seconds, peak_gb))
    record_step(run, fold.name, step, row, output.output)
    LOGGER.info(
        "%s %s: %d rows in %.1f s, peak %.2f GB", fold.name, step, output.rows, seconds, peak_gb
    )
    if peak_gb > run.runtime.memory_limit_gb:
        raise RuntimeError(
            f"{fold.name} {step}: true peak {peak_gb:.2f} GB is above the memory line "
            f"{run.runtime.memory_limit_gb} GB of the runtime; the run stops for the user"
        )
    return row
