"""The generation steps of the recall search for one D week (v2-s2-m0; torch side).

docs/proposal.md §5.3. One CPU job per D week (scripts/v2_search_generate.py) runs these
steps in order, each in its own process, so every step has its own true peak:

    r6_vectors      R6's user vectors of the week's query customers and item vectors of the
                    whole catalog, with the model v1's chain predicted the week with
                    (hmrec.recall_diagnosis.generate.twotower_for_week; checked by sha256)
    r1_popularity   R1 with v1's locked hyperparameters at its new maximum cutoff (300)
    r6_twotower.*   R6 at 700 on its two pools, scored by the torch path on the CPU
                    (hmrec.gpu_compute.scoring; docs/decisions.md 2026-12-03, decision 7)
    r7 ... r11      every configuration of configs/v2/recall_search.yaml at its maximum
                    cutoff (hmrec.recall_v2)

The week's query list is the one v2-s1-m1 wrote (recall/{fold}/queries.parquet of the state,
read after its sha256 is checked). No step reads a label.

Outputs (RecallDiagnosisPaths.search_*), never replaced: {state}/search/{fold}/{name}.parquet,
or the folder r6_vectors/ moved in file by file, then the record {name}.json LAST; and one row
per step in {state}/results/search_generation_{fold}.csv, a table only this week's job
writes. A step whose true peak passes the memory line is recorded and stops the run.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import torch

from hmrec.config import (
    BaseConfig,
    PreprocessConfig,
    load_catalog_config,
)
from hmrec.csv_records import append_row
from hmrec.data.folds import Fold, FoldManifest
from hmrec.data_manifest import read_data_manifest
from hmrec.gpu_compute.scoring import candidates_from_vectors_torch
from hmrec.locks import R6_CHANNEL
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.paths import RecallDiagnosisPaths
from hmrec.recall.base import QUERY_ID, OutputSpec, RecallInputs, write_candidates
from hmrec.recall.build import build_statistical_channel, twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall.locked import load_locked_recall
from hmrec.recall.twotower.infer import TWOTOWER_SPEC, add_other_catalog_articles
from hmrec.recall_diagnosis.generate import GenerationRun, require_d_week, twotower_for_week
from hmrec.recall_diagnosis.records import move_into_place, read_week_queries
from hmrec.recall_diagnosis.settings import load_recall_diagnosis_settings
from hmrec.recall_search.records import (
    GENERATION_COLUMNS,
    GENERATION_TABLE,
    file_hashes,
    step_is_done,
    verified_output,
    write_record,
)
from hmrec.recall_search.settings import (
    R1,
    R1_STEP,
    R6_VECTORS_STEP,
    Configuration,
    SearchSettings,
    kept_steps,
    search_configurations,
    week_steps,
)
from hmrec.recall_v2.content import ContentEmbeddings, load_content_embeddings
from hmrec.recall_v2.inputs import load_v2_tables, sold_pool, week_inputs
from hmrec.recall_v2.r7_coldstart import R7ColdStartChannel
from hmrec.recall_v2.r8_category_pop import R8CategoryPopChannel
from hmrec.recall_v2.r9_content_active import R9ContentActiveChannel
from hmrec.recall_v2.r10_transition import TransitionChannel
from hmrec.recall_v2.r11_trending import R11TrendingChannel
from hmrec.recall_v2.settings import R7Config, R8Config, R9Config, R10Config, R11Config
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import V2Runtime
from hmrec.vectors import UserItemVectors, load_vectors, save_vectors

LOGGER = get_logger("recall_search.generate")

TWOTOWER_SOURCE = "twotower"
CPU = "cpu"


@dataclass(frozen=True)
class SearchRun:
    """What every step process of one week's job shares.

    Attributes:
        paths: The inputs, the kept stage-2 state root and the configs.
        scratch_paths: The same with the scratch state root of the configurations that are
            not defaults (hmrec.recall_search.settings.kept_steps).
        base: configs/base.yaml with the thread count and memory line of the runtime.
        runtime: The v2 runtime of the process.
        preprocess: configs/preprocess.yaml.
        settings: configs/v2/recall_search.yaml.
        manifest: The fold manifest.
        departments_file: The departments table (checked against its manifest).
        stamp: The commit of the code (never dirty: the script refuses that).
        run_id: The run, e.g. "search-D1-20261204T101500Z".
    """

    paths: RecallDiagnosisPaths
    scratch_paths: RecallDiagnosisPaths
    base: BaseConfig
    runtime: V2Runtime
    preprocess: PreprocessConfig
    settings: SearchSettings
    manifest: FoldManifest
    departments_file: Path
    stamp: RunStamp
    run_id: str


@dataclass(frozen=True)
class StepOutput:
    """What one step wrote (already in place) and what its record says of it."""

    output: Path
    channel: str
    cutoff: int | None
    rows: int
    queries_with_rows: int
    detail: str


def step_paths(run: SearchRun, step: str) -> RecallDiagnosisPaths:
    """The paths of the state a step writes into: the kept state or the scratch state."""
    return run.paths if step in kept_steps(run.settings) else run.scratch_paths


def departments_key(paths: RecallDiagnosisPaths) -> str:
    """The departments table's key below the inputs root (its manifest holds one file)."""
    entries = read_data_manifest(paths.article_departments_manifest_file)
    if len(entries) != 1:
        raise ValueError(f"{paths.article_departments_manifest_file} must list one file")
    return entries[0].path


# ---------------------------------------------------------------- R6 vectors and R1


def week_vectors(
    run: SearchRun, fold: Fold, queries: pl.DataFrame, inputs: RecallInputs
) -> tuple[UserItemVectors, str]:
    """R6's vectors of the week over the whole catalog, and a description of the model."""
    paths = run.paths
    generation = GenerationRun(
        paths=paths,
        base=run.base,
        runtime=run.runtime,
        preprocess=run.preprocess,
        settings=load_recall_diagnosis_settings(paths.recall_diagnosis_config_file),
        manifest=run.manifest,
        stamp=run.stamp,
        run_id=run.run_id,
        script="v2_search_generate.py",
    )
    channel, model = twotower_for_week(generation, load_locked_recall(paths), fold)
    vectors = channel.vectors(queries, inputs)
    chunk = channel.chunks.encode_queries
    return add_other_catalog_articles(vectors, channel.resources, chunk), model


def r6_vectors_step(run: SearchRun, fold: Fold, staged: Path) -> StepOutput:
    """R6's vectors of the week, saved and moved into place file by file."""
    queries = read_week_queries(run.paths, fold.name)
    vectors, model = week_vectors(run, fold, queries, v1_inputs(run, fold))
    save_vectors(vectors, staged, TWOTOWER_SOURCE, fold.name, None, overwrite=False)
    target = run.paths.search_vectors_dir(fold.name)
    for file in sorted(staged.iterdir()):
        move_into_place(file, target / file.name)
    users, items = vectors.user_vectors.shape[0], vectors.item_vectors.shape[0]
    detail = f"{users} users, {items} items; {model}"
    return StepOutput(target, R6_CHANNEL, None, items, users, detail)


def v1_inputs(run: SearchRun, fold: Fold) -> RecallInputs:
    """The week's inputs exactly as v1's channels read them (hmrec.recall.inputs)."""
    tables = load_shared_tables(run.paths, run.preprocess)
    catalog = load_catalog_config(run.paths.catalog_config_file)
    return build_recall_inputs(tables, fold, run.preprocess, catalog)


def r1_candidates(
    run: SearchRun, fold: Fold, queries: pl.DataFrame
) -> tuple[pl.DataFrame, OutputSpec]:
    """R1 from its lock with only the quota changed to its new maximum cutoff."""
    locked = load_locked_recall(run.paths)
    raw = {**locked.channel(R1).config, "quota": run.settings.max_cutoffs[R1]}
    channel = build_statistical_channel(R1, raw, run.base)
    return channel.generate(queries, v1_inputs(run, fold)), channel.output_spec


def week_r6_vectors(run: SearchRun, fold: Fold) -> UserItemVectors:
    """The week's R6 vectors, read after their sha256 is checked against the record."""
    folder = verified_output(run.paths, fold.name, R6_VECTORS_STEP)
    return load_vectors(folder, TWOTOWER_SOURCE, fold.name)


def r6_candidates(
    run: SearchRun, fold: Fold, queries: pl.DataFrame, pool_name: str
) -> tuple[pl.DataFrame, OutputSpec]:
    """R6 at its maximum cutoff on one pool, by the torch path on the CPU."""
    inputs = v2_inputs(run, fold)
    pool = inputs.active_pool if pool_name == "active" else sold_pool(inputs)
    chunks = twotower_chunks(run.base)
    candidates = candidates_from_vectors_torch(
        queries,
        week_r6_vectors(run, fold),
        pool,
        run.settings.max_cutoffs[R6_CHANNEL],
        chunks.score_queries,
        chunks.pairs,
        TWOTOWER_SPEC,
        torch.device(CPU),
    )
    return candidates, TWOTOWER_SPEC


def v2_inputs(run: SearchRun, fold: Fold) -> RecallInputs:
    """The week's inputs with the taxonomy and the departments (hmrec.recall_v2.inputs)."""
    tables = load_v2_tables(run.paths, run.preprocess, run.departments_file)
    catalog = load_catalog_config(run.paths.catalog_config_file)
    return week_inputs(tables, fold, run.preprocess, catalog)


def content_embeddings(run: SearchRun, n_articles: int) -> ContentEmbeddings:
    """The CLIP and MiniLM vectors of the processed data (in the inputs' data manifest)."""
    paths = run.paths
    return load_content_embeddings(
        paths.image_embeddings_by_idx_file,
        paths.text_embeddings_by_idx_file,
        paths.image_embedding_mask_file,
        run.preprocess.embeddings,
        n_articles,
    )


# ---------------------------------------------------------------- R7-R11

Generator = Callable[[pl.DataFrame, RecallInputs], pl.DataFrame]


def new_channel(
    run: SearchRun, fold: Fold, inputs: RecallInputs, configuration: Configuration
) -> tuple[Generator, OutputSpec]:
    """The channel of one configuration of R7-R11, ready to generate the week.

    Raises:
        ValueError: If the configuration is not one of R7-R11.
    """
    config = configuration.config
    chunking = run.base.chunking
    if isinstance(config, R7Config):
        embeddings = content_embeddings(run, inputs.articles.height)
        needs_r6 = config.scorer in ("tt_new", "hybrid")
        vectors = week_r6_vectors(run, fold) if needs_r6 else None
        r7 = R7ColdStartChannel(
            config, embeddings, vectors, chunking.dense_score_query_chunk_size, CPU,
            chunking.pair_chunk_size,
        )  # fmt: skip
        return r7.generate, r7.output_spec
    if isinstance(config, R8Config):
        r8 = R8CategoryPopChannel(config, chunking.query_chunk_size, chunking.pair_chunk_size)
        return r8.generate, r8.output_spec
    if isinstance(config, R9Config):
        embeddings = content_embeddings(run, inputs.articles.height)
        r9 = R9ContentActiveChannel(
            config, embeddings, chunking.dense_score_query_chunk_size, CPU,
            chunking.pair_chunk_size,
        )  # fmt: skip
        return r9.generate, r9.output_spec
    if isinstance(config, R10Config):
        r10 = TransitionChannel(
            config, chunking.item_chunk_size, chunking.query_chunk_size, chunking.pair_chunk_size
        )
        return r10.generate, r10.output_spec
    if isinstance(config, R11Config):
        r11 = R11TrendingChannel(config, chunking.query_chunk_size)
        return r11.generate, r11.output_spec
    raise ValueError(f"{configuration.name} is not a configuration of R7-R11")


def configuration_of(run: SearchRun, step: str) -> Configuration:
    """The configuration a step name refers to.

    Raises:
        ValueError: If no configuration has that name.
    """
    for configuration in search_configurations(run.settings):
        if configuration.name == step:
            return configuration
    raise ValueError(f"unknown step {step!r}")


def candidates_of(
    run: SearchRun, fold: Fold, queries: pl.DataFrame, step: str
) -> tuple[pl.DataFrame, OutputSpec, str, int]:
    """The candidates of one file step, its spec, its channel and its maximum cutoff."""
    if step == R1_STEP:
        candidates, spec = r1_candidates(run, fold, queries)
        return candidates, spec, R1, run.settings.max_cutoffs[R1]
    configuration = configuration_of(run, step)
    channel = configuration.channel
    cutoff = run.settings.max_cutoffs[channel]
    if channel == R6_CHANNEL:
        candidates, spec = r6_candidates(run, fold, queries, str(configuration.config))
        return candidates, spec, channel, cutoff
    inputs = v2_inputs(run, fold)
    generate, spec = new_channel(run, fold, inputs, configuration)
    return generate(queries, inputs), spec, channel, cutoff


def file_step(run: SearchRun, fold: Fold, step: str, staged: Path) -> StepOutput:
    """Generate one file at its maximum cutoff, validate it and move it into place."""
    torch.set_num_threads(run.base.num_threads)
    queries = read_week_queries(run.paths, fold.name)
    candidates, spec, channel, cutoff = candidates_of(run, fold, queries, step)
    staged_file = staged / f"{step}.parquet"
    # write_candidates validates (columns, dtypes, no repeated article within a query,
    # rank 1.. consecutive, at most `cutoff` rows per query) before anything is written.
    write_candidates(candidates, spec, cutoff, staged_file, overwrite=False)
    target = step_paths(run, step).search_output_file(fold.name, step)
    move_into_place(staged_file, target)
    queries_with_rows = candidates[QUERY_ID].n_unique()
    return StepOutput(target, channel, cutoff, candidates.height, queries_with_rows, "")


# ---------------------------------------------------------------- the step and its record


def record_step(
    run: SearchRun, fold: str, step: str, output: StepOutput, seconds: float, peak_gb: float
) -> dict[str, str]:
    """Write the step's record (last) and its row of search_generation_{fold}.csv."""
    row = {
        "run_id": run.run_id,
        "fold": fold,
        "step": step,
        "channel": output.channel,
        "cutoff": "" if output.cutoff is None else str(output.cutoff),
        "rows": str(output.rows),
        "queries_with_rows": str(output.queries_with_rows),
        "seconds": repr(seconds),
        "process_max_rss_gb": repr(peak_gb),
        "detail": output.detail,
        **run.runtime.columns(),
        **run.runtime.device_columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    record = {**row, "files": file_hashes(output.output)}
    write_record(step_paths(run, step).search_record_file(fold, step), record)
    append_row(run.paths.search_week_table_file(GENERATION_TABLE, fold), GENERATION_COLUMNS, row)
    return row


def run_search_step(run: SearchRun, fold_name: str, step: str) -> dict[str, str] | None:
    """Run one step of one D week in THIS process (scripts/v2_search_generate.py --one).

    Returns:
        The step's row, or None if its record already existed (skipped).

    Raises:
        ValueError: If the week is not a D week of the search or the step is unknown.
        RuntimeError: If the step's true peak passed the memory line (after its record).
    """
    fold = require_d_week(run.manifest, fold_name)
    if fold.name not in run.settings.folds or step not in week_steps(run.settings):
        raise ValueError(f"{fold.name} {step}: not a week and step of the search")
    if step_is_done(step_paths(run, step), fold.name, step):
        LOGGER.info("%s %s: recorded by an earlier run; skipped", fold.name, step)
        return None
    staged = step_paths(run, step).search_staging_dir(run.run_id) / fold.name / step
    staged.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    if step == R6_VECTORS_STEP:
        output = r6_vectors_step(run, fold, staged)
    else:
        output = file_step(run, fold, step, staged)
    seconds = time.perf_counter() - started
    peak_gb = read_process_peak_memory().process_max_rss_gb
    row = record_step(run, fold.name, step, output, seconds, peak_gb)
    LOGGER.info(
        "%s %s: %d rows in %.1f s, peak %.2f GB", fold.name, step, output.rows, seconds, peak_gb
    )
    if peak_gb > run.runtime.memory_limit_gb:
        raise RuntimeError(
            f"{fold.name} {step}: true peak {peak_gb:.2f} GB is above the memory line "
            f"{run.runtime.memory_limit_gb} GB of the runtime; the run stops for the user"
        )
    return row
