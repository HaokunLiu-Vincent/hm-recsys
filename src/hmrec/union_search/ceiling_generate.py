"""The twelve channels of a D week at the ceiling, chunk by chunk (v2-s2-m3; torch side).

docs/proposal.md §5.6, the second run of part A. One step per channel, each in its own process
(scripts/v2_ceiling_week.py): the channel with its selected configuration, only the number of
rows changed to the ceiling (1,500), for every query of the week (the stage-2 state's query
list, checked by its record), from the history before the week's anchor only:

    R1-R5     v1's lock (configs/locks/channels.lock.yaml), quota = the ceiling. R4's
              neighbour tables and R5's fit are built once for the week; R1-R3 are generated
              per chunk of queries (their statistics do not depend on the queries).
    R6, R12   the week's vectors of the stage-2 state (search/{fold}/r6v2_vectors/,
              r12_vectors/, checked by their records) over A(a), by the torch path on the CPU
    R7-R11    configs/v2/recall_selected.yaml, quota = the ceiling (R7 with v2's R6 vectors),
              through each channel's own batches of whole queries

A channel's batches go to hmrec.union_search.parts.AlignedPartWriter: one validated part per
chunk of queries, written as soon as the chunk is complete. Then the new file's first rows are
compared with the channel's old file of the stage-2 state at its depth, chunk by chunk (as
union_r6_deep.csv did for R6); a difference at a near-tie is reported, not fixed.

Outputs, never replaced: {state}/ceiling/{fold}/{channel}/part-*.parquet with the folder's
record written last, and one row per channel in {state}/results/ceiling_generation_{fold}.csv
(a table only this week's job writes). A step whose true peak passes the memory line is
recorded and stops the run. Reads no label. Torch side; no lightgbm.
"""

import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from hmrec.config import load_catalog_config
from hmrec.csv_records import append_row
from hmrec.data.asof import history_window
from hmrec.data.folds import Fold
from hmrec.data_manifest import read_data_manifest
from hmrec.gpu_compute.scoring import candidates_from_vectors_torch
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.r6_search.records import commit_folder, output_is_done, part_table_file, verified_folder
from hmrec.recall.base import ARTICLE_IDX, QUERY_ID, OutputSpec, RecallInputs
from hmrec.recall.build import build_statistical_channel, twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall.locked import load_locked_recall
from hmrec.recall.r4_itemcf import ItemCFChannel, score_queries, similarity_matrix
from hmrec.recall.r5_wals import WALS_SPEC, WalsChannel
from hmrec.recall.twotower.infer import TWOTOWER_SPEC
from hmrec.recall_diagnosis.records import read_week_queries, verified_step_file
from hmrec.recall_search.records import verified_output
from hmrec.recall_v2.content import ContentEmbeddings, load_content_embeddings
from hmrec.recall_v2.inputs import load_v2_tables, week_inputs
from hmrec.recall_v2.r7_coldstart import R7ColdStartChannel, article_pool
from hmrec.recall_v2.r8_category_pop import R8CategoryPopChannel
from hmrec.recall_v2.r9_content_active import R9ContentActiveChannel
from hmrec.recall_v2.r10_transition import TransitionChannel
from hmrec.recall_v2.r11_trending import R11TrendingChannel
from hmrec.recall_v2.sequential.infer import R12_SPEC, load_sequence_vectors
from hmrec.recall_v2.settings import (
    R7Config,
    R8Config,
    R9Config,
    R10Config,
    R11Config,
    parse_channel_config,
)
from hmrec.union_search.ceiling_context import CeilingRun, require_ceiling_week
from hmrec.union_search.ceiling_settings import (
    GENERATION_TABLE,
    SELECTED,
    V1_LOCK,
    CeilingChannel,
)
from hmrec.union_search.parts import (
    AlignedPartWriter,
    PartStats,
    PrefixCheck,
    chunk_count,
    chunk_rows,
    part_name,
    prefix_differences,
)
from hmrec.union_search.settings import STEP_SOURCE
from hmrec.v2_runtime import RUNTIME_COLUMNS
from hmrec.vectors import UserItemVectors, load_vectors

LOGGER = get_logger("union_search.ceiling_generate")

CPU = "cpu"
TWOTOWER_SOURCE = "twotower"
R4, R5, R6, R7, R11, R12 = (
    "r4_itemcf", "r5_wals", "r6_twotower", "r7_coldstart", "r11_trending", "r12_sequential",
)  # fmt: skip
GENERATION_COLUMNS = (
    "run_id", "fold", "channel", "ceiling", "parts", "queries", "rows", "queries_with_rows",
    "rows_per_query", "max_rows", "compared_rank", "queries_differing", "rows_differing",
    "old_rows", "old_rows_kept", "old_query_share_sum", "queries_with_old_rows", "pool",
    "pool_size", "seconds", "process_max_rss_gb", *RUNTIME_COLUMNS, "git_commit",
    "finished_at_utc",
)  # fmt: skip


@dataclass(frozen=True)
class ChannelPlan:
    """How one channel's week is produced.

    Attributes:
        spec: The channel's output declaration.
        batches: Its candidates in batches of whole queries, in ascending query_id.
        pool: What its pool is ("" if it scores no fixed pool).
        pool_size: The pool's articles this week (0 if none).
    """

    spec: OutputSpec
    batches: Iterator[pl.DataFrame]
    pool: str
    pool_size: int


# ---------------------------------------------------------------- inputs


def v1_inputs(run: CeilingRun, fold: Fold) -> RecallInputs:
    """The week's inputs exactly as v1's channels read them (hmrec.recall.inputs)."""
    tables = load_shared_tables(run.paths, run.preprocess)
    catalog = load_catalog_config(run.paths.catalog_config_file)
    return build_recall_inputs(tables, fold, run.preprocess, catalog)


def departments_file(run: CeilingRun) -> Path:
    """The departments table of the inputs (configs/v2/article_departments_manifest.json)."""
    entries = read_data_manifest(run.paths.article_departments_manifest_file)
    if len(entries) != 1:
        raise ValueError("the departments manifest must list one file")
    return run.paths.inputs_file(entries[0].path)


def v2_inputs(run: CeilingRun, fold: Fold) -> RecallInputs:
    """The week's inputs with the taxonomy and the departments (hmrec.recall_v2.inputs)."""
    tables = load_v2_tables(run.paths, run.preprocess, departments_file(run))
    catalog = load_catalog_config(run.paths.catalog_config_file)
    return week_inputs(tables, fold, run.preprocess, catalog)


def week_vectors(run: CeilingRun, fold: str, folder_name: str) -> UserItemVectors:
    """A vectors folder of the stage-2 state, after every file's sha256 is checked."""
    folder = verified_folder(run.stage2.search_week_dir(fold) / folder_name)
    if folder_name == "r12_vectors":
        return load_sequence_vectors(folder, fold)
    return load_vectors(folder, TWOTOWER_SOURCE, fold)


def content_embeddings(run: CeilingRun, n_articles: int) -> ContentEmbeddings:
    """The CLIP and MiniLM vectors of the processed data."""
    paths = run.paths
    return load_content_embeddings(
        paths.image_embeddings_by_idx_file, paths.text_embeddings_by_idx_file,
        paths.image_embedding_mask_file, run.preprocess.embeddings, n_articles,
    )  # fmt: skip


def query_chunks(run: CeilingRun, queries: pl.DataFrame) -> Iterator[pl.DataFrame]:
    """The week's queries (sorted by query_id) in the run's chunks."""
    size = run.ceiling.query_chunk_size
    for chunk in range(chunk_count(queries.height, size)):
        first, last = chunk_rows(queries.height, size, chunk)
        yield queries.slice(first, last - first)


# ---------------------------------------------------------------- R1-R5


def v1_plan(run: CeilingRun, fold: Fold, queries: pl.DataFrame, channel: str) -> ChannelPlan:
    """R1-R5 from v1's lock with only the quota changed to the ceiling."""
    raw = {**load_locked_recall(run.paths).channel(channel).config, "quota": run.ceiling.ceiling}
    recall = build_statistical_channel(channel, raw, run.base)
    inputs = v1_inputs(run, fold)
    if isinstance(recall, ItemCFChannel):
        return ChannelPlan(recall.output_spec, itemcf_batches(run, recall, queries, inputs), "", 0)
    if isinstance(recall, WalsChannel):
        vectors = recall.fit(inputs)
        batches = vector_batches(run, queries, (vectors, inputs.active_pool), WALS_SPEC, True)
        return ChannelPlan(WALS_SPEC, batches, "", 0)
    batches = (recall.generate(chunk, inputs) for chunk in query_chunks(run, queries))
    pool, size = ("active", inputs.active_pool.height) if channel == "r1_popularity" else ("", 0)
    return ChannelPlan(recall.output_spec, batches, pool, size)


def itemcf_batches(
    run: CeilingRun, recall: ItemCFChannel, queries: pl.DataFrame, inputs: RecallInputs
) -> Iterator[pl.DataFrame]:
    """R4: the neighbour tables once for the week's seeds, then each chunk scored."""
    alpha = recall.config.alpha
    neighbors = recall.build_neighbors(queries, inputs, [alpha])
    similarity = similarity_matrix(neighbors.tables[alpha], neighbors.n_articles)
    seeds = neighbors.query_seeds
    for chunk in query_chunks(run, queries):
        low, high = int(chunk[QUERY_ID][0]), int(chunk[QUERY_ID][-1])
        chunk_seeds = seeds.filter(pl.col(QUERY_ID).is_between(low, high))
        if chunk_seeds.is_empty():
            continue
        yield score_queries(
            chunk_seeds, similarity, neighbors.n_articles, run.ceiling.ceiling,
            run.ceiling.query_chunk_size,
        )  # fmt: skip


def vector_batches(
    run: CeilingRun,
    queries: pl.DataFrame,
    source: tuple[UserItemVectors, pl.DataFrame],
    spec: OutputSpec,
    dense: bool,
) -> Iterator[pl.DataFrame]:
    """A vector channel over its pool by the torch path on the CPU, chunk by chunk.

    Args:
        run: The run.
        queries: The week's queries, sorted by query_id.
        source: (the vectors, the pool A(a)).
        spec: The channel's output declaration.
        dense: R5's scoring chunk (dense_score_query_chunk_size), else R6's.
    """
    vectors, pool = source
    chunks = twotower_chunks(run.base)
    score_chunk = run.base.chunking.dense_score_query_chunk_size if dense else chunks.score_queries
    for chunk in query_chunks(run, queries):
        yield candidates_from_vectors_torch(
            chunk, vectors, pool, run.ceiling.ceiling, score_chunk, chunks.pairs, spec,
            torch.device(CPU),
        )  # fmt: skip


# ---------------------------------------------------------------- R6, R12 and R7-R11


def vectors_plan(
    run: CeilingRun, fold: Fold, queries: pl.DataFrame, item: CeilingChannel
) -> ChannelPlan:
    """R6 or R12 from the week's vectors over A(a)."""
    spec = TWOTOWER_SPEC if item.channel == R6 else R12_SPEC
    pool = v1_inputs(run, fold).active_pool
    vectors = week_vectors(run, fold.name, item.vectors)
    batches = vector_batches(run, queries, (vectors, pool), spec, False)
    return ChannelPlan(spec, batches, "active", pool.height)


def selected_config(
    run: CeilingRun, channel: str
) -> R7Config | R8Config | R9Config | R10Config | (R11Config):
    """The selected configuration (configs/v2/recall_selected.yaml) with quota = the ceiling."""
    selected = yaml.safe_load(run.paths.recall_selected_file.read_text(encoding="utf-8"))
    raw = {**selected["channels"][channel]["config"], "quota": run.ceiling.ceiling}
    config = parse_channel_config(channel, raw, f"the selected {channel} at the ceiling")
    if not isinstance(config, R7Config | R8Config | R9Config | R10Config | R11Config):
        raise ValueError(f"{channel} is not a channel of R7-R11")
    return config


def sold_in_window(inputs: RecallInputs, days: int) -> int:
    """Articles sold in [a - days, a): R11's pool."""
    lines = history_window(inputs.transactions, inputs.anchor, inputs.day_zero, days, [ARTICLE_IDX])
    return int(lines[ARTICLE_IDX].n_unique())


def selected_plan(
    run: CeilingRun, fold: Fold, queries: pl.DataFrame, item: CeilingChannel
) -> ChannelPlan:
    """R7-R11 through each channel's own batches (whole queries, ascending query_id)."""
    config = selected_config(run, item.channel)
    inputs = v2_inputs(run, fold)
    size, pairs = run.ceiling.query_chunk_size, run.base.chunking.pair_chunk_size
    if isinstance(config, R7Config):
        vectors = week_vectors(run, fold.name, item.vectors)
        embeddings = content_embeddings(run, inputs.articles.height)
        r7 = R7ColdStartChannel(config, embeddings, vectors, size, CPU, pairs)
        pool = article_pool(inputs, config).height
        return ChannelPlan(r7.output_spec, r7.generate_batches(queries, inputs), "fresh", pool)
    if isinstance(config, R8Config):
        r8 = R8CategoryPopChannel(config, size, pairs)
        return ChannelPlan(r8.output_spec, r8.generate_batches(queries, inputs), "", 0)
    if isinstance(config, R9Config):
        embeddings = content_embeddings(run, inputs.articles.height)
        r9 = R9ContentActiveChannel(config, embeddings, size, CPU, pairs)
        batches = r9.generate_batches(queries, inputs)
        return ChannelPlan(r9.output_spec, batches, "active", inputs.active_pool.height)
    if isinstance(config, R10Config):
        r10 = TransitionChannel(config, run.base.chunking.item_chunk_size, size, pairs)
        return ChannelPlan(r10.output_spec, r10.generate_batches(queries, inputs), "", 0)
    r11 = R11TrendingChannel(config, size)
    pool = sold_in_window(inputs, config.window_days)
    return ChannelPlan(r11.output_spec, r11.generate_batches(queries, inputs), "sold_28d", pool)


def channel_plan(run: CeilingRun, fold: Fold, queries: pl.DataFrame, channel: str) -> ChannelPlan:
    """The plan of one channel of the twelve."""
    item = run.ceiling.channel(channel)
    if item.how == V1_LOCK:
        return v1_plan(run, fold, queries, channel)
    if item.how == SELECTED:
        return selected_plan(run, fold, queries, item)
    return vectors_plan(run, fold, queries, item)


# ---------------------------------------------------------------- the step


def old_file(run: CeilingRun, fold: str, item: CeilingChannel) -> Path:
    """The channel's old file of the stage-2 state, after its sha256 was checked."""
    if item.compare.source == STEP_SOURCE:
        return verified_step_file(run.stage2, fold, item.compare.name)
    return verified_output(run.stage2, fold, item.compare.name)


def compare_with_old(
    run: CeilingRun, fold: str, item: CeilingChannel, staged: Path, query_ids: np.ndarray
) -> PrefixCheck:
    """The first compare_max rows against the old file, chunk by chunk (see PrefixCheck)."""
    old = old_file(run, fold, item)
    size = run.ceiling.query_chunk_size
    total = PrefixCheck()
    for chunk in range(chunk_count(query_ids.size, size)):
        first, last = chunk_rows(query_ids.size, size, chunk)
        if last <= first:
            continue
        bounds = (int(query_ids[first]), int(query_ids[last - 1]))
        total = total + prefix_differences(staged / part_name(chunk), old, item.compare_max, bounds)
    return total


def write_parts(
    plan: ChannelPlan, query_ids: np.ndarray, staged: Path, run: CeilingRun
) -> PartStats:
    """Every batch of the plan into its part; returns what was written."""
    writer = AlignedPartWriter(
        query_ids, run.ceiling.query_chunk_size, staged, plan.spec, run.ceiling.ceiling
    )
    for batch in plan.batches:
        writer.add(batch)
    return writer.close()


def generation_row(
    run: CeilingRun,
    fold: str,
    item: CeilingChannel,
    measured: tuple[PartStats, int, PrefixCheck],
) -> dict[str, str]:
    """The step's row of ceiling_generation_{fold}.csv (measured: stats, queries, the check)."""
    stats, n_queries, check = measured
    return {
        "run_id": run.run_id, "fold": fold, "channel": item.channel,
        "ceiling": str(run.ceiling.ceiling), "parts": str(len(stats.rows)),
        "queries": str(n_queries), "rows": str(stats.total_rows),
        "queries_with_rows": str(stats.total_queries_with_rows),
        "rows_per_query": repr(stats.total_rows / max(n_queries, 1)),
        "max_rows": str(stats.max_rows), "compared_rank": str(item.compare_max),
        "queries_differing": str(check.queries_differing),
        "rows_differing": str(check.rows_differing), "old_rows": str(check.old_rows),
        "old_rows_kept": str(check.old_rows_kept),
        "old_query_share_sum": repr(check.query_share_sum),
        "queries_with_old_rows": str(check.queries_with_old),
    }  # fmt: skip


def generate_step(run: CeilingRun, fold_name: str, channel: str) -> dict[str, str] | None:
    """One channel of one D week at the ceiling (see the module docstring).

    Returns:
        The step's row, or None if the channel's folder was committed by an earlier run.

    Raises:
        RuntimeError: If the step's true peak passed the memory line (after its record).
    """
    fold = require_ceiling_week(run, fold_name)
    target = run.paths.ceiling_channel_dir(fold.name, channel)
    if output_is_done(target):
        LOGGER.info("%s %s: committed by an earlier run; skipped", fold.name, channel)
        return None
    torch.set_num_threads(run.base.num_threads)
    started = time.perf_counter()
    queries = read_week_queries(run.stage2, fold.name).sort(QUERY_ID)
    query_ids = queries[QUERY_ID].to_numpy().astype(np.int32)
    staged = run.paths.ceiling_staging_dir(run.run_id) / fold.name / channel
    plan = channel_plan(run, fold, queries, channel)
    stats = write_parts(plan, query_ids, staged, run)
    item = run.ceiling.channel(channel)
    differing = compare_with_old(run, fold.name, item, staged, query_ids)
    row = generation_row(run, fold.name, item, (stats, queries.height, differing))
    peak = read_process_peak_memory().process_max_rss_gb
    row.update({
        "pool": plan.pool, "pool_size": str(plan.pool_size) if plan.pool else "",
        "seconds": repr(time.perf_counter() - started), "process_max_rss_gb": repr(peak),
        **run.runtime.columns(), "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    })  # fmt: skip
    commit_folder(staged, target, {key: row[key] for key in GENERATION_COLUMNS})
    append_row(part_table_file(run.paths, GENERATION_TABLE, fold.name), GENERATION_COLUMNS, row)
    LOGGER.info(
        "%s %s: %d rows, %d queries with rows, %d differing near the old depth; peak %.2f GB",
        fold.name, channel, stats.total_rows, stats.total_queries_with_rows,
        differing.queries_differing, peak,
    )  # fmt: skip
    if peak > run.runtime.memory_limit_gb:
        raise RuntimeError(
            f"{fold.name} {channel}: true peak {peak:.2f} GB is above the memory line "
            f"{run.runtime.memory_limit_gb} GB of the runtime; the run stops for the user"
        )
    return row
