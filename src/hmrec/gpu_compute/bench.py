"""The benchmark steps of v2-s1-m2, part B (docs/proposal.md §5.2; torch side).

Real data, the D weeks, the batch path of v2-s1-m1. Every step scores the queries of
the reference state (states/s1m1-d-recall, read only; configs/v2/gpu_compute.yaml) and
writes into its own scratch state root (hmrec.gpu_compute.records). One step per
process, so that the peaks of memory and GPU memory belong to one step.

Steps (StepItem):
    r5_fit       fit R5 (locked settings) with implicit on the job's device; source
                 "cpu" (c4-highcpu-16), "repeat" (a second CPU fit of the same week:
                 how far two Linux fits differ) or "cuda" (implicit's GPU model)
    r6_vectors   the user and item vectors of R6 with the model v1's chain predicted
                 the week with, computed on the job's device
    score        top-k scoring at the maximum cutoff of a channel's saved vectors with
                 an arm: "numpy" (hmrec.recall.vector_scoring, the current path) or
                 "torch" (hmrec.gpu_compute.scoring) on the job's device. The GPU job
                 reads the vectors the CPU job wrote (--vectors-state), so every arm
                 scores the same vectors.
    fine_tune    one weekly R6 fine-tune as the weekly pipeline does it (the locked
                 chain, step C4): from the model that predicted fine_tune_week, on that
                 week's purchases; then the new model predicts evaluate_week
    e2e          R5 and R6 of one week end to end on the job's device: fit, vectors and
                 scoring (torch on CUDA, the numpy path on the CPU)

Times: "seconds" is the work the benchmark compares (a fit, a scoring, a fine-tune,
the whole of e2e), after the device was synchronised; "load_seconds" the reading of
tables and vectors; "step_seconds" the whole step.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from hmrec.config import load_catalog_config
from hmrec.data.folds import Fold
from hmrec.eval.label_access import record_label_access
from hmrec.gpu_compute.device import gpu_peak_memory_gb, reset_gpu_peak, synchronize
from hmrec.gpu_compute.plan import (
    ARM_NUMPY,
    ARM_TORCH,
    CANDIDATES_FILE,
    MODEL_FILE,
    R5,
    R6,
    SOURCE_CPU,
    SOURCE_CUDA,
    STEP_E2E,
    STEP_FINE_TUNE,
    STEP_R5_FIT,
    STEP_R6_VECTORS,
    STEP_SCORE,
    StepItem,
    output_name,
    vectors_name,
)
from hmrec.gpu_compute.records import (
    BENCH_TABLE,
    append_bench_row,
    commit_output,
    output_is_done,
    runtime_fields,
    utc_now,
    verified_output_dir,
)
from hmrec.gpu_compute.scoring import candidates_from_vectors_torch
from hmrec.gpu_compute.settings import GpuComputeSettings
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.paths import RecallDiagnosisPaths
from hmrec.recall.base import OutputSpec, RecallInputs, write_candidates
from hmrec.recall.build import twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall.locked import load_locked_alarm_users, load_locked_recall
from hmrec.recall.r5_wals import WALS_SPEC, ConfidenceMatrix, WalsChannel
from hmrec.recall.twotower.chain import TwoTowerChainChannel
from hmrec.recall.twotower.infer import TWOTOWER_SPEC, TwoTowerChannel, twotower_candidates
from hmrec.recall.vector_scoring import candidates_from_vectors
from hmrec.recall_diagnosis.generate import (
    GenerationRun,
    channel_at_max_cutoff,
    twotower_for_week,
)
from hmrec.recall_diagnosis.records import LABEL_ACCESS_TABLE, read_week_queries
from hmrec.vectors import UserItemVectors, load_vectors, save_vectors

LOGGER = get_logger("gpu_compute.bench")

FINE_TUNE_PURPOSE = "training rows of the D week: one weekly R6 fine-tune (v2-s1-m2)"
VECTOR_SOURCE = {R5: "wals", R6: "twotower"}


# ---------------------------------------------------------------- the run


@dataclass(frozen=True)
class BenchRun:
    """Everything a benchmark step needs.

    Attributes:
        generation: The run of the batch path (paths with the local inputs, base
            config with the v2 runtime, settings of v2-s1-m1, the stamp ...).
        settings: configs/v2/gpu_compute.yaml.
        device: The job's torch device (hmrec.gpu_compute.device.torch_device).
        vectors_state: The state root whose vectors a score step reads, e.g.
            "scratch/s1m2-cpu"; "" means this state.
    """

    generation: GenerationRun
    settings: GpuComputeSettings
    device: torch.device
    vectors_state: str

    @property
    def paths(self) -> RecallDiagnosisPaths:
        """The paths of this state (inputs on the local disk)."""
        return self.generation.paths


def paths_of_state(paths: RecallDiagnosisPaths, key: str) -> RecallDiagnosisPaths:
    """The same paths with another state root of the bucket (read only); "" = this one."""
    return paths if key == "" else replace(paths, state_root=paths.other_state_root(key))


@dataclass(frozen=True)
class Week:
    """One D week ready to be scored.

    Attributes:
        fold: The week.
        queries: Its query list (the reference state's, sha256 checked).
        inputs: Its recall inputs (tables loaded, A(a) built).
        load_seconds: How long reading them took.
    """

    fold: Fold
    queries: pl.DataFrame
    inputs: RecallInputs
    load_seconds: float


def load_week(run: BenchRun, fold_name: str) -> Week:
    """The query list of the reference state and the recall inputs of one D week."""
    started = time.perf_counter()
    generation = run.generation
    fold = generation.manifest.get(fold_name)
    reference = paths_of_state(run.paths, run.settings.reference_state)
    queries = read_week_queries(reference, fold.name)
    tables = load_shared_tables(run.paths, generation.preprocess)
    catalog = load_catalog_config(run.paths.catalog_config_file)
    inputs = build_recall_inputs(tables, fold, generation.preprocess, catalog)
    return Week(fold, queries, inputs, time.perf_counter() - started)


def timed(device: torch.device, work: Callable[[], Any]) -> tuple[Any, float]:
    """Run `work` and return (its result, its seconds after the device synchronised)."""
    synchronize(device)
    started = time.perf_counter()
    result = work()
    synchronize(device)
    return result, time.perf_counter() - started


# ---------------------------------------------------------------- R5 and R6 pieces


def wals_channel(run: BenchRun, fold: Fold) -> WalsChannel:
    """R5 from its lock with only the quota changed to its maximum cutoff."""
    channel, _ = channel_at_max_cutoff(run.generation, load_locked_recall(run.paths), R5, fold)
    if not isinstance(channel, WalsChannel):
        raise TypeError(f"R5 should be a WalsChannel, got {type(channel).__name__}")
    return channel


def fit_wals_on_gpu(confidence: ConfidenceMatrix, channel: WalsChannel) -> UserItemVectors:
    """Fit R5 with implicit's GPU model: the settings of build_als_model, on CUDA.

    Raises:
        RuntimeError: If implicit's GPU module cannot run here (implicit.gpu.HAS_CUDA).
    """
    import implicit.gpu  # noqa: PLC0415  (only a GPU job loads implicit's GPU module)
    from implicit.gpu.als import AlternatingLeastSquares  # noqa: PLC0415

    if not implicit.gpu.HAS_CUDA:
        raise RuntimeError("implicit's GPU module cannot run here (implicit.gpu.HAS_CUDA is False)")
    config = channel.config
    # The settings of hmrec.recall.r5_wals.build_als_model; num_threads has no meaning on
    # the GPU. alpha=1.0: the CSR values already are c_ui = 1 + alpha_conf * r_ui.
    model = AlternatingLeastSquares(
        factors=config.factors,
        regularization=config.regularization,
        alpha=1.0,
        dtype=np.float32,
        iterations=config.iterations,
        calculate_training_loss=False,
        random_state=config.random_seed,
    )
    model.fit(confidence.matrix, show_progress=False)
    on_cpu = model.to_cpu()
    return UserItemVectors(
        user_customer_idx=confidence.user_customer_idx,
        user_vectors=np.ascontiguousarray(on_cpu.user_factors, dtype=np.float32),
        item_article_idx=confidence.item_article_idx,
        item_vectors=np.ascontiguousarray(on_cpu.item_factors, dtype=np.float32),
    )


def fit_r5(channel: WalsChannel, inputs: RecallInputs, source: str) -> UserItemVectors:
    """The R5 fit of a source: implicit on the CPU, or its GPU model for "cuda"."""
    if source == SOURCE_CUDA:
        return fit_wals_on_gpu(channel.build_confidence(inputs), channel)
    return channel.fit(inputs)


def r6_channel(run: BenchRun, fold: Fold) -> TwoTowerChannel:
    """R6 at its maximum cutoff with v1's model of the week, on the job's device."""
    channel, _ = twotower_for_week(
        run.generation, load_locked_recall(run.paths), fold, run.device.type
    )
    return channel


def score_vectors(
    vectors: UserItemVectors,
    week: Week,
    quota: int,
    chunks: tuple[int, int],
    spec: OutputSpec,
    arm: str,
    device: torch.device,
) -> pl.DataFrame:
    """Top-quota scoring of the week's queries with an arm (numpy on the CPU, or torch)."""
    query_chunk, pair_chunk = chunks
    pool = week.inputs.active_pool
    if arm == ARM_NUMPY:
        return candidates_from_vectors(
            week.queries, vectors, pool, quota, query_chunk, pair_chunk, spec
        )
    if arm == ARM_TORCH:
        return candidates_from_vectors_torch(
            week.queries, vectors, pool, quota, query_chunk, pair_chunk, spec, device
        )
    raise ValueError(f"arm must be numpy or torch, got {arm!r}")


def channel_scoring(
    run: BenchRun, fold: Fold, channel: str
) -> tuple[int, tuple[int, int], OutputSpec]:
    """The quota (maximum cutoff), the chunk sizes and the output declaration of a channel."""
    quota = run.generation.settings.max_cutoffs[channel]
    if channel == R5:
        wals = wals_channel(run, fold)
        return quota, (wals.query_chunk_size, wals.pair_chunk_size), WALS_SPEC
    # R6 scores with its own chunk sizes (hmrec.recall.build.twotower_chunks).
    chunks = twotower_chunks(run.generation.base)
    return quota, (chunks.score_queries, chunks.pairs), TWOTOWER_SPEC


# ---------------------------------------------------------------- the steps


@dataclass
class StepResult:
    """What a step reports for its row of gpu_bench.csv."""

    seconds: float
    load_seconds: float
    rows: int
    detail: str
    device: str


def step_r5_fit(run: BenchRun, item: StepItem, staged: Path) -> StepResult:
    """Fit R5 on one D week and save the vectors."""
    week = load_week(run, item.fold)
    channel = wals_channel(run, week.fold)
    vectors, seconds = timed(run.device, lambda: fit_r5(channel, week.inputs, item.source))
    save_vectors(vectors, staged, VECTOR_SOURCE[R5], item.fold, None, overwrite=False)
    rows = vectors.user_vectors.shape[0] + vectors.item_vectors.shape[0]
    device = "cuda" if item.source == SOURCE_CUDA else "cpu"
    detail = f"{vectors.user_vectors.shape[0]} users, {vectors.item_vectors.shape[0]} items"
    return StepResult(seconds, week.load_seconds, rows, detail, device)


def step_r6_vectors(run: BenchRun, item: StepItem, staged: Path) -> StepResult:
    """The R6 vectors of one D week's queries and A(a), on the job's device."""
    week = load_week(run, item.fold)
    channel = r6_channel(run, week.fold)
    vectors, seconds = timed(run.device, lambda: channel.vectors(week.queries, week.inputs))
    save_vectors(vectors, staged, VECTOR_SOURCE[R6], item.fold, None, overwrite=False)
    rows = vectors.user_vectors.shape[0] + vectors.item_vectors.shape[0]
    detail = f"{vectors.user_vectors.shape[0]} users, {vectors.item_vectors.shape[0]} items"
    return StepResult(seconds, week.load_seconds, rows, detail, run.device.type)


def vectors_state_of(run: BenchRun, item: StepItem) -> str:
    """The state whose vectors a score step reads ("" is the job's own state).

    A GPU job reads the vectors of its own GPU fit ("cuda") from its own state and every
    other source from --vectors-state. A CPU job reads every source from --vectors-state
    when one is given: the fit-score job scores the GPU fit job's "cuda" vectors.
    """
    if item.source == SOURCE_CUDA and run.device.type == "cuda":
        return ""
    return run.vectors_state


def step_score(run: BenchRun, item: StepItem, staged: Path) -> StepResult:
    """Score saved vectors with an arm and write the candidates."""
    week = load_week(run, item.fold)
    started = time.perf_counter()
    state = paths_of_state(run.paths, vectors_state_of(run, item))
    folder = verified_output_dir(
        state.bench_output_dir(vectors_name(item.fold, item.channel, item.source))
    )
    vectors = load_vectors(folder, VECTOR_SOURCE[item.channel], item.fold)
    quota, chunks, spec = channel_scoring(run, week.fold, item.channel)
    load_seconds = week.load_seconds + time.perf_counter() - started
    device = run.device if item.arm == ARM_TORCH else torch.device("cpu")
    candidates, seconds = timed(
        device, lambda: score_vectors(vectors, week, quota, chunks, spec, item.arm, device)
    )
    write_candidates(candidates, spec, quota, staged / CANDIDATES_FILE, overwrite=False)
    detail = f"vectors of {folder.parent.parent.name}/{folder.name}"
    return StepResult(seconds, load_seconds, candidates.height, detail, device.type)


def step_fine_tune(run: BenchRun, item: StepItem, staged: Path) -> StepResult:
    """One weekly R6 fine-tune as step C4 does it, then the new model predicts a week.

    The start is the model v1's chain predicted fine_tune_week with; the fine-tune
    trains on that week's purchases (the read is recorded first, as a label read);
    the new model predicts evaluate_week at R6's maximum cutoff.
    """
    generation, settings = run.generation, run.settings
    week = load_week(run, settings.fine_tune_week)
    start = r6_channel(run, week.fold)
    lock = load_locked_recall(run.paths).twotower
    chain = TwoTowerChainChannel(
        start.config,
        start.resources,
        start.chunks,
        lambda _fold: staged / MODEL_FILE,
        load_locked_alarm_users(run.paths, lock),
        generation.base.memory,
        {"trial_id": lock.channel.trial_id, "benchmark": "v2-s1-m2", "device": run.device.type},
    )
    fields = {
        "run_id": generation.run_id,
        "week": week.fold.name,
        "phase": week.fold.phase,
        "purpose": FINE_TUNE_PURPOSE,
        "script": generation.script,
        "git_commit": generation.stamp.git_commit,
    }
    record_label_access(run.paths.diagnosis_table_file(LABEL_ACCESS_TABLE), fields)
    result, seconds = timed(
        run.device, lambda: chain.fine_tune_on_week(week.fold.name, week.inputs)
    )
    evaluate = load_week(run, settings.evaluate_week)
    candidates = twotower_candidates(
        start.config, chain.resources, evaluate.queries, evaluate.inputs, start.chunks
    )
    quota = generation.settings.max_cutoffs[R6]
    write_candidates(candidates, TWOTOWER_SPEC, quota, staged / CANDIDATES_FILE, overwrite=False)
    detail = (
        f"from the model of {week.fold.name}, {result.epochs} epoch(s), train loss "
        f"{result.mean_train_loss:.4f}, alarm loss {result.alarm_loss:.4f}, runtime setting "
        f"{chain.fine_tune_runtime_settings[week.fold.name]}; predicts {evaluate.fold.name}"
    )
    return StepResult(
        seconds,
        week.load_seconds + evaluate.load_seconds,
        candidates.height,
        detail,
        run.device.type,
    )


def step_e2e(run: BenchRun, item: StepItem, staged: Path) -> StepResult:
    """R5 and R6 of one week end to end on the job's device; writes both channels' files."""
    week = load_week(run, item.fold)
    on_gpu = run.device.type == "cuda"
    arm = ARM_TORCH if on_gpu else ARM_NUMPY
    # The R5 fit uses implicit's GPU model only where it can run (r5_fit_on_gpu).
    gpu_fit = on_gpu and run.settings.r5_fit_on_gpu

    def both_channels() -> tuple[pl.DataFrame, pl.DataFrame]:
        wals = wals_channel(run, week.fold)
        r5_vectors = fit_r5(wals, week.inputs, SOURCE_CUDA if gpu_fit else SOURCE_CPU)
        quota, chunks, spec = channel_scoring(run, week.fold, R5)
        r5 = score_vectors(r5_vectors, week, quota, chunks, spec, arm, run.device)
        twotower = r6_channel(run, week.fold)
        r6_vectors = twotower.vectors(week.queries, week.inputs)
        quota6, chunks6, spec6 = channel_scoring(run, week.fold, R6)
        r6 = score_vectors(r6_vectors, week, quota6, chunks6, spec6, arm, run.device)
        return r5, r6

    (r5, r6), seconds = timed(run.device, both_channels)
    settings = run.generation.settings
    write_candidates(r5, WALS_SPEC, settings.max_cutoffs[R5], staged / f"{R5}.parquet", False)
    write_candidates(r6, TWOTOWER_SPEC, settings.max_cutoffs[R6], staged / f"{R6}.parquet", False)
    detail = f"R5 fit on {'implicit GPU' if gpu_fit else 'implicit CPU'}, scoring {arm}"
    return StepResult(seconds, week.load_seconds, r5.height + r6.height, detail, run.device.type)


STEP_FUNCTIONS: dict[str, Callable[[BenchRun, StepItem, Path], StepResult]] = {
    STEP_R5_FIT: step_r5_fit,
    STEP_R6_VECTORS: step_r6_vectors,
    STEP_SCORE: step_score,
    STEP_FINE_TUNE: step_fine_tune,
    STEP_E2E: step_e2e,
}


def run_bench_step(run: BenchRun, item: StepItem) -> dict[str, str] | None:
    """Run one step unless its output exists; record it in gpu_bench.csv.

    Returns:
        The row written, or None if the output was complete already (a resumed run).

    Raises:
        RuntimeError: If the step's true peak is above the memory line (after it was
            recorded), as in the batch path of v2-s1-m1.
    """
    paths, generation = run.paths, run.generation
    name = output_name(item, run.settings, run.device.type)
    output = paths.bench_output_dir(name)
    if output_is_done(output):
        LOGGER.info("%s: complete already, skipped", name)
        return None
    staged = paths.bench_staging_dir(generation.run_id) / name
    staged.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    reset_gpu_peak(run.device)
    result = STEP_FUNCTIONS[item.step](run, item, staged)
    gpu_peak = gpu_peak_memory_gb(run.device)
    step_seconds = time.perf_counter() - started
    commit_output(staged, output, {"step": item.text(), "run_id": generation.run_id})
    peak = read_process_peak_memory().process_max_rss_gb
    row = {
        "run_id": generation.run_id,
        "benchmark": item.step,
        "step": item.text(),
        "fold": item.fold,
        "channel": item.channel,
        "arm": item.arm or item.source,
        "device": result.device,
        "seconds": repr(result.seconds),
        "step_seconds": repr(step_seconds),
        "load_seconds": repr(result.load_seconds),
        "process_max_rss_gb": repr(peak),
        "gpu_peak_memory_gb": repr(gpu_peak),
        "rows": str(result.rows),
        "output": name,
        "sha256": "",
        "detail": result.detail,
        **runtime_fields(generation.runtime),
        "git_commit": generation.stamp.git_commit,
        "finished_at_utc": utc_now(),
    }
    append_bench_row(paths.diagnosis_table_file(BENCH_TABLE), row)
    LOGGER.info(
        "%s: %.1f s (step %.1f s), peak %.2f GB, GPU %.2f GB",
        name,
        result.seconds,
        step_seconds,
        peak,
        gpu_peak,
    )
    if peak > generation.runtime.memory_limit_gb:
        raise RuntimeError(f"{name}: true peak {peak:.2f} GB is above the memory line")
    return row
