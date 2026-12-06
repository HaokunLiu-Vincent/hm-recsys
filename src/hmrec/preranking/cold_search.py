"""The COLD-MLP and linear runs of v2-s3-m1's search (docs/proposal.md §5.8; torch side).

A run (hmrec.preranking.search_plan.NeuralConfig) trains one model per target F1-F4 on the
target's training rows, keeps every epoch's model, and measures each of them on the target's
whole table. The model, its inputs, loss, batches and optimiser are m0's
(hmrec.preranking.cold_mlp, hmrec.preranking.cold_timing); C0 changes only where the work is
done (the user's design of 2026-12-06, engineering only):

    prepared inputs   the moments in float64 over blocks of the same rows as m0's
                      (streaming_moments: the same sums, bit for bit), then every training row
                      transformed once by m0's transform into arrays allocated once: the
                      standardised values float32 [N, V], the missing flags uint8 [N, V], the
                      codes int16 [N, C], the labels float32 [N]; the raw rows are never held
                      whole (the memory change of docs/proposal.md §5.7)
    prepared batches  m0's whole-query batches and the loss's padded group indices
                      (cold_mlp.bucket_gathers) made once before the first epoch
    the loop          per batch it only slices, transfers and concatenates [values, flags]
                      (equal to m0's float32 inputs), then m0's forward, loss, step
    one scoring pass  every epoch's model kept; the table read and transformed once, each
                      model's logits per block (m0's blocks), each epoch measured

tests/unit/test_preranking_cold_search.py shows on a small example that the losses and the
scores are those of m0's code. The linear model (cold_mlp.LinearModel) runs the same way.

Torch side; no lightgbm.
"""

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn

from hmrec.gpu_compute.device import gpu_peak_memory_gb, reset_gpu_peak
from hmrec.preranking.cold_mlp import ColdMlp, LinearModel, bucket_gathers, ranking_loss_from
from hmrec.preranking.cold_timing import (
    Inputs,
    add_moments,
    finish_moments,
    query_batches,
    transform,
)
from hmrec.preranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.preranking.context import CATEGORY_CODES_KEY
from hmrec.preranking.lookups import read_category_codes
from hmrec.preranking.measure import WeekSums, start_sums
from hmrec.preranking.search_context import SearchRun
from hmrec.preranking.search_inputs import TrainingIndex, value_parts
from hmrec.preranking.search_job import (
    LocalCopies,
    TargetClock,
    answers_labels,
    commit_target,
    committed_target,
    finish_run,
    local_copies,
    require_machine,
    run_finished,
    run_targets,
    score_table,
    search_sum_rows,
    staged_folder,
    target_folder,
    timing_rows,
    training_index,
)
from hmrec.preranking.search_measure import PartRows, add_scored, add_union
from hmrec.preranking.search_plan import LINEAR, FinalConfig, NeuralConfig, RunSpec
from hmrec.preranking.search_records import usd_per_hour
from hmrec.preranking.settings import ColdMlpSettings
from hmrec.preranking.training_rows import tracked_step
from hmrec.r6_search.records import verified_folder
from hmrec.union_search.parts import part_name

INPUTS_FILE = "inputs.npz"
INT16_LIMIT = 32767


def epoch_file(epoch: int) -> str:
    """The file of an epoch's model in a target's folder."""
    return f"epoch_{epoch}.pt"


# ---------------------------------------------------------------- C0: prepared inputs


def streaming_moments(
    index: TrainingIndex, names: Sequence[str], value_columns: np.ndarray, block: int
) -> tuple[np.ndarray, np.ndarray]:
    """m0's finite moments of the value columns, the rows streamed file by file.

    The rows are cut into blocks of exactly `block` rows across the files, so every block is
    the block m0's finite_moments adds over the concatenated rows: the same sums.
    """
    sums = np.zeros((3, value_columns.size), dtype=np.float64)
    pending: list[np.ndarray] = []
    waiting = 0
    for values in value_parts(index, names):
        pending.append(values[:, value_columns])
        waiting += values.shape[0]
        while waiting >= block:
            buffer = np.concatenate(pending) if len(pending) > 1 else pending[0]
            add_moments(sums, buffer[:block])
            rest = buffer[block:]
            pending, waiting = ([rest] if rest.shape[0] else []), rest.shape[0]
    if waiting:
        add_moments(sums, np.concatenate(pending) if len(pending) > 1 else pending[0])
    return finish_moments(sums)


def fit_layout(
    run: SearchRun, index: TrainingIndex, names: Sequence[str], settings: ColdMlpSettings
) -> Inputs:
    """m0's Inputs (hmrec.preranking.cold_timing.fit_inputs) from the streamed training rows.

    Raises:
        ValueError: If a category table is too large for int16 codes.
    """
    columns = list(names)
    categories = np.array([columns.index(name) for name in settings.category_columns])
    values = np.array([i for i, name in enumerate(columns)
                       if name not in settings.category_columns])  # fmt: skip
    means, scales = streaming_moments(index, names, values, settings.read_block_rows)
    codes = read_category_codes(run.prerank.paths.inputs_file(CATEGORY_CODES_KEY))
    cardinalities = tuple(len(codes.values[name]) + 1 for name in settings.category_columns)
    if max(cardinalities) > INT16_LIMIT:
        raise ValueError(f"a category table of {max(cardinalities)} rows does not fit int16")
    return Inputs(values, categories, means, scales, cardinalities, settings.clip)


@dataclass(frozen=True)
class Prepared:
    """The training rows transformed once (see the module docstring)."""

    standard: np.ndarray
    flags: np.ndarray
    codes: np.ndarray
    labels: np.ndarray


def prepare(index: TrainingIndex, names: Sequence[str], inputs: Inputs, block: int) -> Prepared:
    """Every training row through m0's transform, into arrays allocated once."""
    rows, width = index.rows, inputs.value_columns.size
    standard = np.empty((rows, width), dtype=np.float32)
    flags = np.empty((rows, width), dtype=np.uint8)
    codes = np.empty((rows, inputs.category_columns.size), dtype=np.int16)
    row = 0
    for values in value_parts(index, names):
        for start in range(0, values.shape[0], block):
            numeric, code = transform(values[start : start + block], inputs)
            stop = row + numeric.shape[0]
            standard[row:stop] = numeric[:, :width]
            flags[row:stop] = numeric[:, width:]
            codes[row:stop] = code
            row = stop
    return Prepared(standard, flags, codes, index.labels.astype(np.float32))


@dataclass(frozen=True)
class Batch:
    """A training batch: its rows, its query groups and their padded gather indices (int32)."""

    start: int
    stop: int
    groups: int
    gathers: tuple[np.ndarray, ...]


def week_batches(index: TrainingIndex, rows: int) -> dict[str, list[Batch]]:
    """Week -> its batches in file order (m0's query_batches) with their gathers."""
    batches = {}
    for week, (first, end) in index.week_rows.items():
        batches[week] = [
            Batch(start, stop, sizes.size,
                  tuple(gather.astype(np.int32) for gather in bucket_gathers(sizes)))
            for start, stop, sizes in query_batches(index.query_ids, first, end, rows)
        ]  # fmt: skip
    return batches


# ---------------------------------------------------------------- training


def neural_settings(run: SearchRun, config: NeuralConfig) -> ColdMlpSettings:
    """m0's COLD-MLP settings with the run's learning rate, layers, weight, epochs and seed."""
    return replace(run.prerank.settings.timing.cold_mlp, learning_rate=config.learning_rate,
                   hidden_dims=config.hidden_dims, listwise_weight=config.listwise_weight,
                   epochs=config.epochs, seed=config.seed)  # fmt: skip


def make_model(model: str, inputs: Inputs, settings: ColdMlpSettings) -> nn.Module:
    """A new COLD-MLP, or the linear model, for the inputs."""
    width = 2 * inputs.value_columns.size
    if model == LINEAR:
        return LinearModel(width, inputs.cardinalities)
    return ColdMlp(width, inputs.cardinalities, settings)


def batch_tensors(
    prepared: Prepared, batch: Batch, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """The batch on the device: [values, flags] float32, codes int64, labels, the gathers."""
    rows = slice(batch.start, batch.stop)
    numeric = torch.cat((torch.from_numpy(prepared.standard[rows]).to(device),
                         torch.from_numpy(prepared.flags[rows]).to(device).to(torch.float32)),
                        dim=1)  # fmt: skip
    codes = torch.from_numpy(prepared.codes[rows]).to(device).long()
    labels = torch.from_numpy(prepared.labels[rows]).to(device)
    gathers = [torch.from_numpy(gather).to(device).long() for gather in batch.gathers]
    return numeric, codes, labels, gathers


@dataclass(frozen=True)
class Trained:
    """A training's models after each epoch (on the CPU), seconds per epoch and mean losses."""

    snapshots: list[dict[str, torch.Tensor]]
    seconds: list[float]
    losses: list[float]


def train_epochs(
    model_name: str,
    data: tuple[Prepared, dict[str, list[Batch]], Inputs],
    settings: ColdMlpSettings,
    device: torch.device,
) -> Trained:
    """Train for settings.epochs epochs as m0's train_model does, keeping every epoch's model."""
    prepared, batches, inputs = data
    torch.manual_seed(settings.seed)
    generator = np.random.default_rng(settings.seed)
    reset_gpu_peak(device)
    model = make_model(model_name, inputs, settings).to(device)
    model.train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate,
                                  weight_decay=settings.weight_decay)  # fmt: skip
    weeks = list(batches)
    trained = Trained([], [], [])
    for _ in range(settings.epochs):
        started = time.perf_counter()
        order = [weeks[i] for i in generator.permutation(len(weeks))]
        losses = []
        for week in order:
            for batch in batches[week]:
                numeric, codes, labels, gathers = batch_tensors(prepared, batch, device)
                optimiser.zero_grad(set_to_none=True)
                logits = model(numeric, codes)
                loss = ranking_loss_from(logits, labels, (batch.groups, gathers),
                                         settings.listwise_weight)  # fmt: skip
                loss.backward()
                optimiser.step()
                losses.append(loss.detach())
        mean = float(torch.stack(losses).mean().item())
        if not np.isfinite(mean):
            raise ValueError("a non-finite training loss")
        trained.losses.append(mean)
        trained.snapshots.append({key: value.detach().cpu().clone()
                                  for key, value in model.state_dict().items()})  # fmt: skip
        trained.seconds.append(time.perf_counter() - started)
    return trained


# ---------------------------------------------------------------- scoring


class SnapshotScorer:
    """Scores a table's parts with several models in one pass and adds each one's sums."""

    def __init__(
        self, models: list[tuple[int, nn.Module]], setup: tuple[Inputs, torch.device, int],
        cuts: tuple[Sequence[int], Sequence[int]], keep: bool,
    ) -> None:  # fmt: skip
        """Hold the models and what to measure.

        Args:
            models: (point, model in eval mode on the device), each measured under its point.
            setup: (the inputs, the device, the rows per scoring block).
            cuts: (the depths, the Ks) measured.
            keep: Keep each part's keys and the last model's scores.
        """
        self.models = models
        self.inputs, self.device, self.block = setup
        self.cuts = cuts
        self.keep = keep
        self.kept: list[tuple[pl.DataFrame, np.ndarray]] = []
        self.transform_seconds = 0.0

    def logits(self, values: np.ndarray, clock: TargetClock) -> list[np.ndarray]:
        """float32 [rows] logits of each model, in m0's blocks."""
        out = [np.empty(values.shape[0], dtype=np.float32) for _ in self.models]
        with torch.inference_mode():
            for start in range(0, values.shape[0], self.block):
                began = time.perf_counter()
                numeric, codes = transform(values[start : start + self.block], self.inputs)
                tensors = (torch.from_numpy(numeric).to(self.device),
                           torch.from_numpy(codes).to(self.device))  # fmt: skip
                self.transform_seconds += time.perf_counter() - began
                for position, (point, model) in enumerate(self.models):
                    began = time.perf_counter()
                    logits = model(*tensors).float().cpu().numpy()
                    out[position][start : start + logits.size] = logits
                    clock.score[point] = clock.score.get(point, 0.0) + time.perf_counter() - began
        return out

    def __call__(
        self, values: np.ndarray, keys: pl.DataFrame, rows: PartRows, sums: WeekSums,
        clock: TargetClock,
    ) -> None:  # fmt: skip
        """Score one part with every model and add the sums under each model's point."""
        logits = self.logits(values, clock)
        started = time.perf_counter()
        for (point, _), scores in zip(self.models, logits, strict=True):
            add_scored(sums, rows, (str(point), scores), self.cuts)
        clock.measure += time.perf_counter() - started
        if self.keep:
            self.kept.append((keys, logits[-1]))


def eval_models(
    model_name: str, inputs: Inputs, settings: ColdMlpSettings, snapshots: dict[int, Any],
    device: torch.device,
) -> list[tuple[int, nn.Module]]:  # fmt: skip
    """(point, model) in eval mode on the device, one per kept epoch."""
    models = []
    for point, state in snapshots.items():
        model = make_model(model_name, inputs, settings)
        model.load_state_dict(state)
        models.append((point, model.to(device).eval()))
    return models


def save_inputs(folder: Path, inputs: Inputs) -> None:
    """Keep the inputs (moments and tables) next to the models: a final scoring needs them."""
    np.savez(folder / INPUTS_FILE, value_columns=inputs.value_columns,
             category_columns=inputs.category_columns, means=inputs.means, scales=inputs.scales,
             cardinalities=np.array(inputs.cardinalities), clip=np.array(inputs.clip))  # fmt: skip


def load_inputs(folder: Path) -> Inputs:
    """The inputs a run kept (save_inputs)."""
    saved = np.load(folder / INPUTS_FILE)
    return Inputs(saved["value_columns"], saved["category_columns"], saved["means"],
                  saved["scales"], tuple(int(v) for v in saved["cardinalities"]),
                  float(saved["clip"]))  # fmt: skip


# ---------------------------------------------------------------- a run


def train_target(
    run: SearchRun, config: NeuralConfig, where: tuple[str, LocalCopies],
    memory: list[dict[str, str]],
) -> tuple[Trained, Inputs, TrainingIndex, TargetClock]:  # fmt: skip
    """Read, prepare and train one target's model (the epochs kept); target: (week, copies)."""
    target, copies = where
    settings = neural_settings(run, config)
    names = run.prerank.columns.of_groups(config.groups)
    device = torch.device(run.prerank.runtime.device)
    clock = TargetClock()
    started = time.perf_counter()
    with tracked_step(run.prerank, config.model, f"{target} read_index", memory) as note:
        index = training_index(run, target, (config.negatives, config.depth), copies)
        note.rows = index.rows
    clock.read = time.perf_counter() - started
    started = time.perf_counter()
    with tracked_step(run.prerank, config.model, f"{target} prepare", memory) as note:
        inputs = fit_layout(run, index, names, settings)
        prepared = prepare(index, names, inputs, settings.read_block_rows)
        batches = week_batches(index, settings.batch_rows)
        note.rows = index.rows
        note.array_bytes = sum(array.nbytes for array in vars(prepared).values())
    clock.prepare = time.perf_counter() - started
    with tracked_step(run.prerank, config.model, f"{target} train", memory) as note:
        trained = train_epochs(config.model, (prepared, batches, inputs), settings, device)
        note.rows = index.rows
    total = 0.0
    for epoch, seconds in enumerate(trained.seconds, start=1):
        total += seconds
        clock.train[epoch] = total
    return trained, inputs, index, clock


def neural_target(
    run: SearchRun, spec: RunSpec, target: str, copies: LocalCopies
) -> tuple[Path, dict[str, Any]]:
    """Train, keep and measure one target's model at every epoch (see the module docstring)."""
    config = spec.config
    assert isinstance(config, NeuralConfig)
    memory: list[dict[str, str]] = []
    labels = answers_labels(run, spec, target)
    trained, inputs, index, clock = train_target(run, config, (target, copies), memory)
    staged = staged_folder(run, spec, target)
    save_inputs(staged, inputs)
    snapshots = dict(enumerate(trained.snapshots, start=1))
    for epoch, state in snapshots.items():
        torch.save(state, staged / epoch_file(epoch))
    settings = neural_settings(run, config)
    device = torch.device(run.prerank.runtime.device)
    models = eval_models(config.model, inputs, settings, snapshots, device)
    scorer = SnapshotScorer(models, (inputs, device, settings.score_batch_rows),
                            ([config.depth], [run.settings.measure.k]), keep=False)  # fmt: skip
    names = run.prerank.columns.of_groups(config.groups)
    with tracked_step(run.prerank, config.model, f"{target} score", memory) as note:
        table = score_table(run, target, labels, scorer, (names, clock, copies))
        note.rows = table.rows
    clock.score = {point: seconds + scorer.transform_seconds
                   for point, seconds in clock.score.items()}  # fmt: skip
    record = {"sums": search_sum_rows(spec, target, table.sums, config.model),
              "timing": timing_rows(run, spec, target, neural_extra(run, index, table.rows, clock)),
              "memory": memory, "check": table.check, "losses": trained.losses,
              "config": asdict(config)}  # fmt: skip
    return staged, record


def neural_extra(
    run: SearchRun, index: TrainingIndex, score_rows: int, clock: TargetClock
) -> dict[str, Any]:
    """The fields of a neural target's timing rows besides the run's."""
    device = torch.device(run.prerank.runtime.device)
    return {"clock": clock, "train_rows": index.rows,
            "train_queries": int(np.count_nonzero(np.r_[True, np.diff(index.query_ids) != 0])),
            "score_rows": score_rows, "gpu_peak_memory_gb": repr(gpu_peak_memory_gb(device)),
            "library": f"torch {torch.__version__}",
            "usd_per_hour": usd_per_hour(run.prices, run.prerank.runtime)}  # fmt: skip


def check_device(run: SearchRun, machine: str) -> None:
    """A neural run runs on its machine type with the accelerator (search_job.require_machine)."""
    require_machine(run, machine, "cuda")


def run_neural(run: SearchRun, spec: RunSpec) -> None:
    """Every target of a COLD-MLP or linear run, then the run's tables."""
    check_device(run, run.settings.cold_mlp.machine)
    torch.set_num_threads(run.prerank.base.num_threads)
    records = run_targets(
        run, spec, lambda target, copies: neural_target(run, spec, target, copies)
    )
    finish_run(run, spec, records)


# ---------------------------------------------------------------- the final scoring


def write_scores(folder: Path, parts: Sequence[tuple[pl.DataFrame, np.ndarray]]) -> None:
    """Write each part's keys and final scores (query_id, article_idx, score float32).

    The parts sit next to the record of the target's folder (an output folder holds files).
    """
    for chunk, (keys, scores) in enumerate(parts):
        frame = keys.select(QUERY_ID, ARTICLE_IDX).with_columns(pl.Series("score", scores))
        frame.write_parquet(folder / part_name(chunk))


def final_target(
    run: SearchRun, spec: RunSpec, source: RunSpec, where: tuple[str, LocalCopies]
) -> tuple[Path, dict[str, Any]]:
    """Score every candidate of a target with the source run's model of the final epoch.

    Args:
        run: The job.
        spec: The final scoring.
        source: The run whose model is scored.
        where: (the F week, its local copies).
    """
    target, copies = where
    final, config = spec.config, source.config
    assert isinstance(final, FinalConfig) and isinstance(config, NeuralConfig)
    memory: list[dict[str, str]] = []
    labels = answers_labels(run, spec, target)
    folder = verified_folder(target_folder(run, source, target))
    inputs = load_inputs(folder)
    settings = neural_settings(run, config)
    device = torch.device(run.prerank.runtime.device)
    state = torch.load(folder / epoch_file(final.point), map_location="cpu")
    models = eval_models(config.model, inputs, settings, {final.point: state}, device)
    measure = run.settings.measure
    scorer = SnapshotScorer(models, (inputs, device, settings.score_batch_rows),
                            (measure.final_depths, measure.final_ks), keep=True)  # fmt: skip
    clock = TargetClock(train={final.point: 0.0})
    names = run.prerank.columns.of_groups(config.groups)
    with tracked_step(run.prerank, config.model, f"{target} score", memory) as note:
        table = score_table(run, target, labels, scorer, (names, clock, copies))
        note.rows = table.rows
    clock.score = {final.point: clock.score[final.point] + scorer.transform_seconds}
    staged = staged_folder(run, spec, target)
    write_scores(staged, scorer.kept)
    extra = neural_extra(run, training_index_stub(), table.rows, clock)
    record = {"sums": search_sum_rows(spec, target, table.sums, config.model),
              "timing": timing_rows(run, spec, target, extra), "memory": memory,
              "check": table.check, "source": source.name}  # fmt: skip
    return staged, record


def training_index_stub() -> TrainingIndex:
    """An empty index for the timing rows of a scoring (it trains nothing)."""
    empty = np.zeros(0, dtype=np.int32)
    return TrainingIndex((), (), 0, 0, {}, empty, empty.astype(np.int8))


def run_final_neural(run: SearchRun, spec: RunSpec, source: RunSpec) -> None:
    """The final scoring of the COLD-MLP (or the linear model): every target, then the tables."""
    check_device(run, run.settings.cold_mlp.machine)
    torch.set_num_threads(run.prerank.base.num_threads)
    records = run_targets(
        run, spec, lambda target, copies: final_target(run, spec, source, (target, copies))
    )
    finish_run(run, spec, records)


# ---------------------------------------------------------------- C1: one job per target week


class GroupScorer:
    """Scores a table's parts with several runs' models in one pass.

    One transform per block serves every model; each run's sums get its points.
    """

    def __init__(
        self, models: list[list[tuple[int, nn.Module]]], setup: tuple[Inputs, torch.device, int],
        sums: list[WeekSums], cuts: tuple[Sequence[int], Sequence[int]],
    ) -> None:  # fmt: skip
        """Hold the models of each run (point, model) and each run's sums.

        Args:
            models: Per run, its (epoch, model in eval mode on the device).
            setup: (the inputs, the device, the rows per scoring block).
            sums: Per run, its week's sums (the union sums are added here too).
            cuts: (the depths, the Ks) measured.
        """
        self.models = models
        self.inputs, self.device, self.block = setup
        self.sums = sums
        self.cuts = cuts
        self.transform_seconds = 0.0
        self.forward: list[dict[int, float]] = [{} for _ in models]

    def logits(self, values: np.ndarray) -> list[list[np.ndarray]]:
        """Per run, per point: float32 [rows] logits, in m0's blocks (one transform a block)."""
        out = [[np.empty(values.shape[0], dtype=np.float32) for _ in run] for run in self.models]
        with torch.inference_mode():
            for start in range(0, values.shape[0], self.block):
                began = time.perf_counter()
                numeric, codes = transform(values[start : start + self.block], self.inputs)
                tensors = (torch.from_numpy(numeric).to(self.device),
                           torch.from_numpy(codes).to(self.device))  # fmt: skip
                self.transform_seconds += time.perf_counter() - began
                for run, models in enumerate(self.models):
                    for position, (point, model) in enumerate(models):
                        began = time.perf_counter()
                        logits = model(*tensors).float().cpu().numpy()
                        out[run][position][start : start + logits.size] = logits
                        spent = time.perf_counter() - began
                        self.forward[run][point] = self.forward[run].get(point, 0.0) + spent
        return out

    def __call__(
        self, values: np.ndarray, keys: pl.DataFrame, rows: PartRows, sums: WeekSums,
        clock: TargetClock,
    ) -> None:  # fmt: skip
        """Score one part with every run's models and add each run's sums.

        score_table's own sums are left to its R6 check.
        """
        del keys, sums
        logits = self.logits(values)
        started = time.perf_counter()
        for run, models in enumerate(self.models):
            add_union(self.sums[run], rows, self.cuts[0])
            for (point, _), scores in zip(models, logits[run], strict=True):
                add_scored(self.sums[run], rows, (str(point), scores), self.cuts)
        clock.measure += time.perf_counter() - started


def shared_inputs(
    run: SearchRun, config: NeuralConfig, where: tuple[str, LocalCopies],
    memory: list[dict[str, str]],
) -> tuple[TrainingIndex, Inputs, Prepared, dict[str, list[Batch]], TargetClock]:  # fmt: skip
    """The target's training rows copied, read and prepared once for every run of the group."""
    target, copies = where
    settings = neural_settings(run, config)
    names = run.prerank.columns.of_groups(config.groups)
    clock = TargetClock()
    started = time.perf_counter()
    with tracked_step(run.prerank, config.model, f"{target} read_index", memory) as note:
        index = training_index(run, target, (config.negatives, config.depth), copies)
        note.rows = index.rows
    clock.read = time.perf_counter() - started
    started = time.perf_counter()
    with tracked_step(run.prerank, config.model, f"{target} prepare", memory) as note:
        inputs = fit_layout(run, index, names, settings)
        prepared = prepare(index, names, inputs, settings.read_block_rows)
        batches = week_batches(index, settings.batch_rows)
        note.rows = index.rows
        note.array_bytes = sum(array.nbytes for array in vars(prepared).values())
    clock.prepare = time.perf_counter() - started
    return index, inputs, prepared, batches, clock


def check_group(specs: Sequence[RunSpec]) -> list[NeuralConfig]:
    """The group's configurations; they must share what the inputs depend on.

    Raises:
        ValueError: If a run is not neural or the runs differ in model, groups, negatives or
            depth.
    """
    configs = [spec.config for spec in specs]
    neural = [config for config in configs if isinstance(config, NeuralConfig)]
    shared = {(c.model, c.groups, c.negatives, c.depth) for c in neural}
    if len(neural) != len(configs) or len(shared) != 1:
        raise ValueError("the runs of a group job must share their model, groups, negatives, depth")
    return neural


def group_target(
    run: SearchRun, specs: Sequence[RunSpec], where: tuple[str, str, LocalCopies]
) -> list[tuple[Path, dict[str, Any]]]:
    """One target of every run of the group: shared inputs and scoring, a training per run.

    Args:
        run: The job.
        specs: The group's runs (C1's seeds).
        where: (the group job's name, the F week, its local copies).
    """
    configs = check_group(specs)
    group, target, copies = where
    memory: list[dict[str, str]] = []
    labels = answers_labels(run, RunSpec(group, specs[0].stage, configs[0]), target)
    index, inputs, prepared, batches, shared = shared_inputs(run, configs[0], (target, copies),
                                                             memory)  # fmt: skip
    device = torch.device(run.prerank.runtime.device)
    trained, staged = [], []
    for spec, config in zip(specs, configs, strict=True):
        with tracked_step(run.prerank, config.model, f"{target} train {spec.name}", memory):
            trained.append(train_epochs(config.model, (prepared, batches, inputs),
                                        neural_settings(run, config), device))  # fmt: skip
        staged.append(keep_models(run, spec, target, (inputs, trained[-1])))
    del prepared, batches
    models = [eval_models(config.model, inputs, neural_settings(run, config),
                          dict(enumerate(result.snapshots, start=1)), device)
              for config, result in zip(configs, trained, strict=True)]  # fmt: skip
    measure = run.settings.measure
    sums = [start_sums(labels) for _ in specs]
    block = neural_settings(run, configs[0]).score_batch_rows
    scorer = GroupScorer(models, (inputs, device, block), sums,
                         ([configs[0].depth], [measure.k]))  # fmt: skip
    names = run.prerank.columns.of_groups(configs[0].groups)
    with tracked_step(run.prerank, configs[0].model, f"{target} score", memory) as note:
        table = score_table(run, target, labels, scorer, (names, shared, copies))
        note.rows = table.rows
    return [
        (folder, group_record(run, (spec, config, target), (result, sums[i], scorer, i),
                              (index, table.rows, shared, memory, table.check)))
        for i, (spec, config, result, folder) in enumerate(
            zip(specs, configs, trained, staged, strict=True))
    ]  # fmt: skip


def keep_models(run: SearchRun, spec: RunSpec, target: str, kept: tuple[Inputs, Trained]) -> Path:
    """Stage a run's inputs and every epoch's model for the target; return the folder."""
    inputs, trained = kept
    folder = staged_folder(run, spec, target)
    save_inputs(folder, inputs)
    for epoch, state in enumerate(trained.snapshots, start=1):
        torch.save(state, folder / epoch_file(epoch))
    return folder


def group_record(
    run: SearchRun,
    what: tuple[RunSpec, NeuralConfig, str],
    scored: tuple[Trained, WeekSums, GroupScorer, int],
    shared: tuple[TrainingIndex, int, TargetClock, list[dict[str, str]], str],
) -> dict[str, Any]:
    """A run's record of the target: its sums, timing, memory rows and losses.

    Its timing holds the shared phases' seconds and its own training and forward passes.
    """
    spec, config, target = what
    trained, sums, scorer, position = scored
    index, score_rows, clock, memory, check = shared
    own = TargetClock(read=clock.read, prepare=clock.prepare, table_read=clock.table_read,
                      measure=clock.measure)  # fmt: skip
    total = 0.0
    for epoch, seconds in enumerate(trained.seconds, start=1):
        total += seconds
        own.train[epoch] = total
        own.score[epoch] = scorer.transform_seconds + scorer.forward[position].get(epoch, 0.0)
    return {"sums": search_sum_rows(spec, target, sums, config.model),
            "timing": timing_rows(run, spec, target, neural_extra(run, index, score_rows, own)),
            "memory": memory, "check": check, "losses": trained.losses,
            "config": asdict(config), "group": True}  # fmt: skip


def run_neural_group(run: SearchRun, specs: Sequence[RunSpec], where: tuple[str, str]) -> None:
    """A group job (C1-<week>): the week's target for every run not committed yet.

    Then the tables of every run whose four targets are committed are written.

    Args:
        run: The job.
        specs: The group's runs.
        where: (the group job's name, the F week).
    """
    check_device(run, run.settings.cold_mlp.machine)
    torch.set_num_threads(run.prerank.base.num_threads)
    group, target = where
    todo = [spec for spec in specs if committed_target(run, spec, target) is None]
    if todo:
        with local_copies() as copies:
            outputs = group_target(run, todo, (group, target, copies))
        for spec, output in zip(todo, outputs, strict=True):
            commit_target(run, spec, target, output)
    for spec in specs:
        records = [committed_target(run, spec, week) for week in run.settings.targets]
        if all(record is not None for record in records) and not run_finished(run, spec):
            finish_run(run, spec, [record for record in records if record is not None])
