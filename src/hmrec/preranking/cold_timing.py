"""The unit times of the COLD-MLP arm (v2-s3-m0; docs/proposal.md §5.7, item 5; torch side).

Two runs, timed only (no recall is computed, no F label is read, the model is not kept):

    cold_mlp_gpu   on the T4: the reference's 5 epochs for the target F1 on D1-D4's samples
                   (80 negatives per positive), then F1's full table scored part by part
    cold_mlp_cpu   on the CPU of c4-highcpu-16: one epoch, for speed only (as R12's CPU epoch
                   in v2-s2-m2)

The inputs, ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/neural_preranker/preprocess.py, batches.py, train.py, scoring.py):

    values      the base group's numeric columns, standardised with the training rows'
                finite-only float64 moments (population scale; scale 1 for a constant or empty
                column), missing values 0 after centring, clipped to [-clip, clip], followed by
                their missing flags: float32 [B, 2V]
    categories  the three codes as embedding rows; a missing (0) or unknown code is row 0
    batches     whole queries packed in file order up to about batch_rows rows (a larger
                query is a batch of its own); each epoch visits the weeks in a seeded order
    optimiser   AdamW (learning rate, weight decay of the settings), constant rate

Torch side; no lightgbm.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from hmrec.gpu_compute.device import gpu_peak_memory_gb, reset_gpu_peak
from hmrec.logging_utils import get_logger
from hmrec.preranking.cold_mlp import ColdMlp, ranking_loss
from hmrec.preranking.context import CATEGORY_CODES_KEY, PrerankRun
from hmrec.preranking.lookups import read_category_codes
from hmrec.preranking.settings import ColdMlpSettings
from hmrec.preranking.training_rows import (
    Clock,
    TrainingRows,
    query_count,
    read_training_rows,
    record_memory,
    record_timing,
    rows_bytes,
    table_parts,
    timing_row,
    tracked_step,
)

LOGGER = get_logger("preranking.cold_timing")
GPU_ARM, CPU_ARM = "cold_mlp_gpu", "cold_mlp_cpu"


@dataclass(frozen=True)
class Inputs:
    """How rows become the model's inputs: the value columns' moments and the code tables.

    Attributes:
        value_columns: Positions of the value columns in a row of `names`.
        category_columns: Positions of the category columns.
        means: float64 [V]; scales: float64 [V] (> 0).
        cardinalities: Rows of each category embedding (row 0 included).
        clip: The z-scores are clipped to [-clip, clip].
    """

    value_columns: np.ndarray
    category_columns: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    cardinalities: tuple[int, ...]
    clip: float


def finite_moments(values: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Per column: the mean and population scale of the finite values, in float64, by blocks.

    A column without a finite value gets mean 0 and scale 1; a constant column scale 1.
    """
    sums = np.zeros((3, values.shape[1]), dtype=np.float64)
    for start in range(0, values.shape[0], block):
        add_moments(sums, values[start : start + block])
    return finish_moments(sums)


def add_moments(sums: np.ndarray, rows: np.ndarray) -> None:
    """Add one block of float32 [B, V] rows to the sums [count, total, squares] (float64 [3, V]).

    The blocks must be the same rows in the same order for the same sums: v2-s3-m1 streams the
    rows in blocks of the same size (hmrec.preranking.cold_search.streaming_moments).
    """
    part = rows.astype(np.float64)
    finite = np.isfinite(part)
    part[~finite] = 0.0
    sums[0] += finite.sum(axis=0)
    sums[1] += part.sum(axis=0)
    sums[2] += (part * part).sum(axis=0)


def finish_moments(sums: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The means and population scales from the sums [count, total, squares] (float64 [3, V])."""
    count, total, squares = sums[0], sums[1], sums[2]
    means = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    variance = np.divide(squares, count, out=np.zeros_like(total), where=count > 0) - means**2
    scales = np.sqrt(np.maximum(variance, 0.0))
    scales[scales == 0] = 1.0
    return means, scales


def fit_inputs(run: PrerankRun, rows: TrainingRows, settings: ColdMlpSettings) -> Inputs:
    """The inputs fitted on the training rows only (no row of the target week)."""
    names = list(rows.names)
    categories = np.array([names.index(name) for name in settings.category_columns])
    values = np.array([i for i, name in enumerate(names) if name not in settings.category_columns])
    means, scales = finite_moments(rows.values[:, values], settings.read_block_rows)
    codes = read_category_codes(run.paths.inputs_file(CATEGORY_CODES_KEY))
    cardinalities = tuple(len(codes.values[name]) + 1 for name in settings.category_columns)
    return Inputs(values, categories, means, scales, cardinalities, settings.clip)


def transform(block: np.ndarray, inputs: Inputs) -> tuple[np.ndarray, np.ndarray]:
    """float32 [B, 2V] values and flags, int64 [B, C] embedding rows, from float32 [B, F]."""
    raw = block[:, inputs.value_columns].astype(np.float64)
    missing = ~np.isfinite(raw)
    raw[missing] = 0.0
    standard = (raw - inputs.means) / inputs.scales
    standard[missing] = 0.0
    np.clip(standard, -inputs.clip, inputs.clip, out=standard)
    numeric = np.concatenate([standard, missing], axis=1).astype(np.float32)
    codes = np.nan_to_num(block[:, inputs.category_columns], nan=0.0).astype(np.int64)
    limits = np.array(inputs.cardinalities)
    codes[(codes < 0) | (codes >= limits)] = 0
    return numeric, codes


def query_batches(
    query_ids: np.ndarray, first: int, end: int, rows: int
) -> list[tuple[int, int, np.ndarray]]:
    """Whole-query batches of rows first..end-1: (start, stop, the group sizes) each.

    Consecutive queries are packed while the batch stays within `rows` rows; a query longer
    than `rows` is a batch of its own.
    """
    ids = query_ids[first:end]
    starts = first + np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    bounds = np.r_[starts, end]
    batches, group = [], 0
    while group < starts.size:
        stop_group = group + 1
        while stop_group < starts.size and bounds[stop_group + 1] - bounds[group] <= rows:
            stop_group += 1
        sizes = np.diff(bounds[group : stop_group + 1]).astype(np.int64)
        batches.append((int(bounds[group]), int(bounds[stop_group]), sizes))
        group = stop_group
    return batches


@dataclass(frozen=True)
class TrainSetup:
    """What every training batch uses: the inputs, the optimiser, the device, the settings."""

    inputs: Inputs
    optimiser: torch.optim.Optimizer
    device: torch.device
    settings: ColdMlpSettings


def train_epoch(
    model: ColdMlp, rows: TrainingRows, order: Sequence[str], setup: TrainSetup
) -> float:
    """One epoch over the weeks in `order`; return the mean batch loss.

    Args:
        model: The model, in train mode, on the device.
        rows: The training rows.
        order: The weeks' order of this epoch.
        setup: The inputs, the optimiser, the device and the settings.
    """
    inputs, optimiser, device, settings = (
        setup.inputs,
        setup.optimiser,
        setup.device,
        setup.settings,
    )
    losses = []
    for week in order:
        first, end = rows.week_rows[week]
        for start, stop, sizes in query_batches(rows.query_ids, first, end, settings.batch_rows):
            numeric, codes = transform(rows.values[start:stop], inputs)
            labels = torch.from_numpy(rows.labels[start:stop].astype(np.float32)).to(device)
            optimiser.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(numeric).to(device), torch.from_numpy(codes).to(device))
            loss = ranking_loss(logits, labels, sizes, settings.listwise_weight)
            loss.backward()
            optimiser.step()
            losses.append(loss.detach())
    mean = float(torch.stack(losses).mean().item())
    if not np.isfinite(mean):
        raise ValueError("a non-finite training loss")
    return mean


def score_blocks(
    model: ColdMlp, parts: Iterator[np.ndarray], inputs: Inputs, device: torch.device, block: int
) -> tuple[int, float]:
    """Score every row of the parts in blocks of `block` rows; return (rows, seconds of reading).

    The scores are dropped: the run times the work only.
    """
    clock = Clock()
    rows, reading = 0, 0.0
    model.eval()
    with torch.inference_mode():
        while True:
            clock.start()
            values = next(parts, None)
            reading += clock.lap()
            if values is None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                return rows, reading
            for start in range(0, values.shape[0], block):
                numeric, codes = transform(values[start : start + block], inputs)
                model(torch.from_numpy(numeric).to(device), torch.from_numpy(codes).to(device))
            rows += values.shape[0]


def check_device(run: PrerankRun, arm: str) -> torch.device:
    """The arm's device, which must be the job's.

    Raises:
        ValueError: If the arm is not cold_mlp_gpu or cold_mlp_cpu, or its device is not the
            job's.
    """
    expected = {GPU_ARM: "cuda", CPU_ARM: "cpu"}
    if expected.get(arm) != run.runtime.device:
        raise ValueError(
            f"{arm} runs on {expected.get(arm)}, the job's device is {run.runtime.device}"
        )
    return torch.device(run.runtime.device)


def read_and_fit(
    run: PrerankRun, arm: str, clock: Clock, memory: list[dict[str, str]]
) -> tuple[TrainingRows, Inputs]:
    """Steps read_samples and inputs: the training rows in memory, then their moments."""
    timing = run.settings.timing
    names = run.columns.of_groups(timing.groups)
    clock.start()
    with tracked_step(run, arm, "read_samples", memory) as note:
        rows = read_training_rows(run, timing.train_weeks, names, timing.negatives_per_positive)
        note.rows, note.array_bytes = int(rows.labels.size), rows_bytes(rows)
    clock.read = clock.lap()
    clock.start()
    with tracked_step(run, arm, "inputs", memory) as note:
        inputs = fit_inputs(run, rows, timing.cold_mlp)
        note.rows = int(rows.labels.size)
    clock.prepare = clock.lap()
    return rows, inputs


def run_cold_timing(run: PrerankRun, arm: str) -> dict[str, str]:
    """Train (and, on the GPU, score) once; record its times and memory; return its row.

    The rows go to timing_{arm}.csv and timing_memory_{arm}.csv (read_samples, inputs, train,
    and score on the GPU).

    Raises:
        ValueError: If the arm is not cold_mlp_gpu or cold_mlp_cpu, or its device is not the
            job's.
    """
    device = check_device(run, arm)
    timing, settings = run.settings.timing, run.settings.timing.cold_mlp
    torch.set_num_threads(run.base.num_threads)
    clock, memory = Clock(), []
    rows, inputs = read_and_fit(run, arm, clock, memory)
    epochs = settings.epochs if arm == GPU_ARM else timing.cpu_epochs
    with tracked_step(run, arm, "train", memory) as note:
        model = train_model(rows, inputs, (device, settings), epochs, clock)
        note.rows = int(rows.labels.size)
    score_rows = 0
    if arm == GPU_ARM:
        clock.start()
        with tracked_step(run, arm, "score", memory) as note:
            parts = table_parts(run, timing.target, rows.names)
            score_rows, reading = score_blocks(
                model, parts, inputs, device, settings.score_batch_rows
            )
            note.rows = score_rows
        clock.score = clock.lap() - reading
        clock.read += reading
    counts = {"features": len(rows.names), "train_rows": int(rows.labels.size),
              "train_queries": query_count(rows.query_ids), "epochs": epochs,
              "score_rows": score_rows}  # fmt: skip
    extra = {
        "gpu_peak_memory_gb": repr(gpu_peak_memory_gb(device)),
        "library": f"torch {torch.__version__}",
    }
    row = timing_row(run, arm, counts, clock, extra)
    record_timing(run, arm, row)
    record_memory(run, arm, memory)
    return row


def train_model(
    rows: TrainingRows,
    inputs: Inputs,
    target: tuple[torch.device, ColdMlpSettings],
    epochs: int,
    clock: Clock,
) -> ColdMlp:
    """Train a new model for `epochs` epochs on the device of `target` with its settings.

    The training's seconds go into clock.train.
    """
    device, settings = target
    torch.manual_seed(settings.seed)
    generator = np.random.default_rng(settings.seed)
    reset_gpu_peak(device)
    model = ColdMlp(2 * inputs.value_columns.size, inputs.cardinalities, settings).to(device)
    model.train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate,
                                  weight_decay=settings.weight_decay)  # fmt: skip
    clock.start()
    weeks = list(rows.week_rows)
    for epoch in range(epochs):
        order = [weeks[i] for i in generator.permutation(len(weeks))]
        loss = train_epoch(model, rows, order, TrainSetup(inputs, optimiser, device, settings))
        LOGGER.info("epoch %d/%d: mean batch loss %.6f", epoch + 1, epochs, loss)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    clock.train = clock.lap()
    return model
