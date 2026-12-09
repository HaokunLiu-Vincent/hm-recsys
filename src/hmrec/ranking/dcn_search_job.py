"""The training parts of phase B of DCNv2 (v2-s4-m2; docs/proposal.md §5.12; torch side).

configs/v2/ranking_dcnv2_search.yaml. A job runs one part that the walk
(hmrec.ranking.dcn_search_plan) names as runnable, on the part's machine and device. For each
target of the part:

    copies      the training weeks' wide parts and samples and the target's wide parts, copied
                to the local disk, each file's sha256 checked (phase A's LocalCopies)
    inputs      the training rows of S2-f1's columns, transformed with the training rows'
                moments (hmrec.ranking.dcn_inputs, phase A's), each week's rows kept apart
    the ID      (if a candidate reads it) the vocabulary of the training rows' articles and each
                training row's table row (hmrec.ranking.dcn_ids); A3's and C's vocabulary must
                equal A2's of the same target
    histories   (if a candidate reads them) each training week's and the target's histories,
                each before its own week's anchor (hmrec.ranking.dcn_history)
    labels      the target's V labels, the read recorded first
    candidates  one after another, each with its configuration from the walk's decisions: its
                seeds trained (hmrec.ranking.dcn_train), every epoch's weights kept; one pass
                over the panel scores every epoch's model of its seeds (hmrec.ranking.dcn_score);
                each seed committed to {state}/ranking_dcn_search/{candidate}-seed{n}/{target}/
                with its record last: epochs.json, model.pt, the vocabulary, the last epoch's
                scores of every panel row
    checks      the pre-ranker's order against m0's record, every query measured at every epoch,
                the codes outside their vocabulary, the vocabulary, the histories

A committed seed is not trained again when a stopped job runs again. Once every target is
committed, the part's tables are written, each once, and its parts row last
(hmrec.ranking.dcn_search_records). A step whose process passes the memory line stops the job.

The labels, the query lists, the transactions and the anchors are read through
hmrec.ranking.dcn_search_context (as `context.<function>`, so a test can give fakes).

Torch side; no lightgbm.
"""

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from hmrec.gpu_compute.device import gpu_peak_memory_gb
from hmrec.memory import read_process_peak_memory
from hmrec.preranking.search_job import LocalCopies, local_copies
from hmrec.preranking.training_rows import MEMORY_COLUMNS, tracked_step
from hmrec.r6_search.records import commit_folder, output_is_done, output_record
from hmrec.ranking import dcn_search_context as context
from hmrec.ranking.columns import ARTICLE_IDX, KEYS, QUERY_ID
from hmrec.ranking.dcn_history import (
    RowHistories,
    WeekHistories,
    positions,
    row_histories,
    week_histories,
)
from hmrec.ranking.dcn_history import table_rows as history_table_rows
from hmrec.ranking.dcn_ids import (
    UNKNOWN_ROW,
    IdCounts,
    Vocabulary,
    build_vocabulary,
    panel_counts,
    training_articles,
    write_vocabulary,
)
from hmrec.ranking.dcn_inputs import (
    Layout,
    Training,
    layout_of,
    local_target_parts,
    local_week_parts,
    model_inputs,
    prepare_training,
)
from hmrec.ranking.dcn_job import eval_model, require_memory, unique_rows
from hmrec.ranking.dcn_model import ModelExtras, parameter_count
from hmrec.ranking.dcn_order import queries_of
from hmrec.ranking.dcn_score import PanelClock, PartExtras, Scored, score_panel
from hmrec.ranking.dcn_search_context import DcnSearchRun, require_machine
from hmrec.ranking.dcn_search_plan import Decisions, candidate_config, require_runnable
from hmrec.ranking.dcn_search_records import (
    CHECK_COLUMNS,
    CHECKS,
    COST_SECONDS,
    HISTORY,
    HISTORY_COLUMNS,
    IDS,
    IDS_COLUMNS,
    MEMORY,
    MODEL_COLUMNS,
    MODELS,
    PART_COLUMNS,
    PARTS,
    SUM_COLUMNS,
    SUMS,
    TIMING,
    TIMING_COLUMNS,
    sum_rows,
    table_file,
    training_run,
)
from hmrec.ranking.dcn_search_settings import DcnConfig, SearchPart
from hmrec.ranking.dcn_settings import DcnTraining
from hmrec.ranking.dcn_train import ModelShape, Trained, TrainExtras, train_seed
from hmrec.ranking.records import write_once
from hmrec.ranking.search_inputs import TrainingIndex, index_of
from hmrec.ranking.search_measure import (
    PRERANK,
    Sums,
    check_all_queries,
    point_sums,
    prerank_check,
    week_labels,
)

ARM = "dcnv2"
MODEL_FILE, EPOCHS_FILE, VOCABULARY_FILE = "model.pt", "epochs.json", "vocabulary.parquet"
A2_STAGE = "A2"


# ---------------------------------------------------------------------- the target's inputs
@dataclass
class InputClock:
    """The shared seconds of a target (copy, index, inputs, ID, histories) and its counts."""

    copy: float = 0.0
    index: float = 0.0
    prepare: float = 0.0
    ids: float = 0.0
    history: float = 0.0
    copied_bytes: int = 0
    train_rows: int = 0
    train_queries: int = 0


@dataclass
class TargetInputs:
    """A target's prepared training rows and, where a candidate reads them, the ID and histories.

    Attributes:
        layout: The model's columns.
        training: The prepared rows and the moments (phase A's).
        week_queries: (week, the query_id of each of its training rows), in the rows' order.
        clock: The shared seconds.
        vocabulary: The ID's vocabulary (None: no candidate reads the ID).
        train_ids: int64 [N]: each training row's table row (before the dropout).
        train_history: The training rows' histories (None: no candidate reads them).
        target_history: The target week's histories, as table rows (int64 [Q, L]), with the week.
        history_rows: The rows of dcn_search_history.
    """

    layout: Layout
    training: Training
    week_queries: list[tuple[str, np.ndarray]]
    clock: InputClock
    vocabulary: Vocabulary | None = None
    train_ids: np.ndarray | None = None
    train_history: RowHistories | None = None
    target_history: tuple[WeekHistories, np.ndarray] | None = None
    history_rows: list[dict[str, str]] = field(default_factory=list)


def split_queries(
    index: TrainingIndex, weeks: Sequence[tuple[str, int]]
) -> list[tuple[str, np.ndarray]]:
    """The training rows' query ids, week by week (each week's parts are consecutive).

    Args:
        index: The training rows (its parts week by week).
        weeks: (week, its number of parts), in the index's order.
    """
    out, part, row = [], 0, 0
    for week, count in weeks:
        rows = sum(item.rows for item in index.parts[part : part + count])
        out.append((week, index.query_ids[row : row + rows]))
        part, row = part + count, row + rows
    return out


def read_training(
    run: DcnSearchRun, target: str, copies: LocalCopies, memory: list[dict[str, str]]
) -> tuple[TargetInputs, TrainingIndex]:
    """The target's training rows, prepared (phase A's inputs), each week's rows kept apart."""
    inputs, m0 = run.settings.phase_a.inputs, run.dcn.m0
    layout = layout_of(m0, inputs)
    clock = InputClock()
    started, copied = time.perf_counter(), copies.seconds
    with tracked_step(m0.stage3, ARM, f"{target} index", memory) as note:
        weeks = [(week, local_week_parts(m0, week, copies))
                 for week in run.settings.phase_a.targets[target]]  # fmt: skip
        index = index_of(weeks, inputs.negatives)
        note.rows = index.rows
    clock.index = time.perf_counter() - started - (copies.seconds - copied)
    started = time.perf_counter()
    with tracked_step(m0.stage3, ARM, f"{target} inputs", memory) as note:
        training = prepare_training(index, layout, inputs)
        note.rows = index.rows
    clock.prepare = time.perf_counter() - started
    clock.train_rows, clock.train_queries = index.rows, int(index.groups().size)
    week_queries = split_queries(index, [(week, len(pairs)) for week, pairs in weeks])
    return TargetInputs(layout, training, week_queries, clock), index


def add_ids(run: DcnSearchRun, inputs: TargetInputs, index: TrainingIndex) -> None:
    """The vocabulary of the training rows' articles and each training row's table row."""
    started = time.perf_counter()
    articles = training_articles(index)
    vocabulary = build_vocabulary(articles, run.settings.item_id.min_rows)
    inputs.vocabulary = vocabulary
    inputs.train_ids = vocabulary.rows_of(articles)
    inputs.clock.ids = time.perf_counter() - started


def history_row(target: str, histories: WeekHistories) -> dict[str, str]:
    """One row of dcn_search_history."""
    queries, without, mean = histories.stats()
    return {"target": target, "week": histories.week, "anchor": histories.anchor.isoformat(),
            "queries": str(queries), "without_history": str(without),
            "without_history_share": repr(without / max(queries, 1)),
            "mean_filled_slots": repr(mean)}  # fmt: skip


def add_histories(run: DcnSearchRun, target: str, inputs: TargetInputs) -> None:
    """Each training week's and the target's histories, each before its own week's anchor.

    Raises:
        ValueError: If the vocabulary is not built yet.
    """
    if inputs.vocabulary is None:
        raise ValueError("the histories are mapped to the ID's table: build the vocabulary first")
    started = time.perf_counter()
    transactions, padding, day_zero = context.history_sources(run)
    shape = (run.settings.history_length, padding)

    def of_week(week: str) -> WeekHistories:
        queries = context.week_query_customers(run, week)
        return week_histories(transactions, queries, (week, context.week_anchor(run, week),
                                                      day_zero), shape)  # fmt: skip

    weeks = [(of_week(week), query_ids) for week, query_ids in inputs.week_queries]
    inputs.train_history = row_histories(weeks, inputs.vocabulary)
    target_week = of_week(target)
    inputs.target_history = (target_week, history_table_rows(target_week, inputs.vocabulary))
    inputs.history_rows = [history_row(target, item) for item, _ in [*weeks, (target_week, None)]]
    inputs.clock.history = time.perf_counter() - started


# ---------------------------------------------------------------------- one candidate
def training_of(run: DcnSearchRun, config: DcnConfig) -> DcnTraining:
    """Phase A's training with the configuration's epochs and rate."""
    return replace(run.settings.phase_a.training, epochs=config.epochs,
                   learning_rate=config.learning_rate)  # fmt: skip


def shape_of(run: DcnSearchRun, inputs: TargetInputs, config: DcnConfig) -> ModelShape:
    """The model's shape: phase A's with the configuration's cross layers, ID and attention."""
    phase_a = run.settings.phase_a
    model = replace(phase_a.model, cross_layers=config.cross_layers)
    extras = None
    if config.item_id:
        if inputs.vocabulary is None:
            raise ValueError("a model with the item ID needs the target's vocabulary")
        extras = ModelExtras(inputs.vocabulary.table_rows, run.settings.item_id.width,
                             config.attention)  # fmt: skip
    return ModelShape(int(inputs.layout.values.size), inputs.layout.cardinalities,
                      phase_a.inputs.embedding_dim, model, extras)  # fmt: skip


def train_extras(run: DcnSearchRun, inputs: TargetInputs, config: DcnConfig) -> TrainExtras | None:
    """The training rows' ID and histories for a configuration that reads them."""
    if not config.item_id:
        return None
    if inputs.train_ids is None or (config.attention and inputs.train_history is None):
        raise ValueError("the configuration reads the ID (or the histories), which are not built")
    item = run.settings.item_id
    history = inputs.train_history if config.attention else None
    return TrainExtras(inputs.train_ids, history, item.dropout, item.unknown_row,
                       item.dropout_stream)  # fmt: skip


def panel_extras(
    inputs: TargetInputs, config: DcnConfig
) -> Callable[[pl.DataFrame], PartExtras] | None:
    """A target part's candidate rows (and history rows) from its keys; None without the ID."""
    vocabulary, target = inputs.vocabulary, inputs.target_history
    if not config.item_id or vocabulary is None:
        return None

    def extras_of(keys: pl.DataFrame) -> PartExtras:
        ids = vocabulary.rows_of(keys[ARTICLE_IDX].to_numpy())
        if not config.attention or target is None:
            return ids, None
        histories, rows = target
        return ids, rows[positions(histories, keys[QUERY_ID].to_numpy().astype(np.int32))]

    return extras_of


@dataclass(frozen=True)
class CandidateResult:
    """What one candidate's training and scoring hand to its records."""

    candidate: str
    config: DcnConfig
    trained: dict[int, Trained]
    scored: list[Scored]
    panel: PanelClock
    prerank: Sums
    gpu_peak_gb: float


def scored_of(
    shape: ModelShape, trained: Mapping[int, Trained], names: tuple[str, Path, torch.device]
) -> list[Scored]:
    """Every epoch's model of every seed; the last epoch's keeps its scores."""
    candidate, staging, device = names
    scored = []
    for seed, training in trained.items():
        folder = staging / training_run(candidate, seed)
        folder.mkdir(parents=True, exist_ok=True)
        for epoch, snapshot in enumerate(training.snapshots, start=1):
            keep = folder if epoch == len(training.snapshots) else None
            scored.append(Scored(seed, epoch, eval_model(shape, snapshot, device), keep))
    return scored


def run_candidate(
    run: DcnSearchRun, target: str, job: tuple[TargetInputs, Any, list[Path], torch.device, Path],
    item: tuple[str, DcnConfig, Sequence[int]], memory: list[dict[str, str]],
) -> CandidateResult:  # fmt: skip
    """Train the candidate's seeds, then score every epoch's model on the panel."""
    inputs, labels, parts, device, staging = job
    candidate, config, seeds = item
    shape, settings = shape_of(run, inputs, config), training_of(run, config)
    extras = train_extras(run, inputs, config)
    queries = queries_of(inputs.training.query_ids)
    trained: dict[int, Trained] = {}
    for seed in seeds:
        with tracked_step(run.dcn.m0.stage3, ARM, f"{candidate} seed{seed} train", memory) as note:
            trained[seed] = train_seed((inputs.training.prepared, queries), shape, settings,
                                       (seed, config.epochs, device), extras)  # fmt: skip
            note.rows = int(inputs.training.prepared.labels.size)
    scored = scored_of(shape, trained, (candidate, staging, device))
    measure = run.settings.phase_a.measure
    transform = model_inputs(inputs.layout, inputs.training.moments,
                             run.settings.phase_a.inputs.clip)  # fmt: skip
    with tracked_step(run.dcn.m0.stage3, ARM, f"{target} {candidate} score", memory) as note:
        prerank, panel = score_panel(
            parts, scored, (inputs.layout.features, transform, device, measure.score_batch_rows,
                            measure.k), labels, panel_extras(inputs, config),
        )  # fmt: skip
        note.rows = panel.rows
    peak = max([gpu_peak_memory_gb(device), *(item.gpu_peak_gb for item in trained.values())])
    return CandidateResult(candidate, config, trained, scored, panel, prerank, peak)


# ---------------------------------------------------------------------- the records
def id_counts(inputs: TargetInputs, parts: Sequence[Path], labels: Mapping[str, Any]) -> IdCounts:
    """The ID's counts of a target.

    The training rows on the unknown row, and the panel's rows and positives whose article is
    unknown.

    Raises:
        ValueError: If the vocabulary is not built.
    """
    vocabulary, train_ids = inputs.vocabulary, inputs.train_ids
    if vocabulary is None or train_ids is None:
        raise ValueError("the ID's counts need the vocabulary")
    bought = labels["all"].select(QUERY_ID, ARTICLE_IDX).unique().with_columns(
        pl.lit(True).alias("bought")
    )  # fmt: skip
    totals = [0, 0, 0, 0]
    for path in parts:
        keys = pl.read_parquet(path, columns=list(KEYS))
        hit = keys.join(bought, on=list(KEYS), how="left", maintain_order="left")["bought"]
        counts = panel_counts(vocabulary, keys[ARTICLE_IDX].to_numpy(),
                              hit.fill_null(False).to_numpy())  # fmt: skip
        totals = [total + count for total, count in zip(totals, counts, strict=True)]
    rare = int((train_ids == UNKNOWN_ROW).sum())
    return IdCounts(vocabulary.size, int(train_ids.size), rare, *totals)


def ids_row(
    candidate: str, target: str, vocabulary: Vocabulary, counts: IdCounts
) -> dict[str, str]:
    """One row of dcn_search_ids."""
    rare, unknown, unknown_positives = counts.shares()
    return {
        "candidate": candidate, "target": target, "vocabulary_size": str(counts.vocabulary_size),
        "vocabulary_sha256": vocabulary.sha256(), "min_rows": str(vocabulary.min_rows),
        "train_rows": str(counts.train_rows), "rare_train_rows": str(counts.rare_train_rows),
        "rare_train_share": repr(rare), "panel_rows": str(counts.panel_rows),
        "unknown_panel_rows": str(counts.unknown_panel_rows), "unknown_panel_share": repr(unknown),
        "panel_positives": str(counts.panel_positives),
        "unknown_positives": str(counts.unknown_positives),
        "unknown_positive_share": repr(unknown_positives),
    }  # fmt: skip


def timing_rows(
    run: DcnSearchRun, part: SearchPart, target: str, seed: int,
    data: tuple[CandidateResult, InputClock],
) -> list[dict[str, str]]:  # fmt: skip
    """One row of dcn_search_timing per epoch of a seed (the cost of one model up to the epoch)."""
    result, clock = data
    trained, panel = result.trained[seed], result.panel
    own = sorted((item for item in result.scored if item.seed == seed), key=lambda x: x.epoch)
    now = datetime.now(UTC).replace(microsecond=0).isoformat()
    runtime, price = run.dcn.m0.runtime, run.dcn.usd_per_hour
    rows, train_total, score_total = [], 0.0, 0.0
    for item in own:
        train_total += trained.seconds[item.epoch - 1]
        score_total += item.seconds
        seconds = {
            "copy_seconds": clock.copy, "index_seconds": clock.index,
            "prepare_seconds": clock.prepare, "ids_seconds": clock.ids,
            "history_seconds": clock.history, "train_seconds": train_total,
            "table_read_seconds": panel.table_read, "transform_seconds": panel.transform,
            "score_seconds": score_total,
        }  # fmt: skip
        cost = sum(seconds[name] for name in COST_SECONDS) / 3600.0 * price
        rows.append({
            "candidate": result.candidate, "config": json.dumps(result.config.as_dict()),
            "run": training_run(result.candidate, seed), "part": part.name, "target": target,
            "seed": str(seed), "epoch": str(item.epoch),
            "learning_rate": repr(trained.rates[item.epoch - 1]),
            "mean_loss": repr(trained.losses[item.epoch - 1]),
            "epoch_seconds": repr(trained.seconds[item.epoch - 1]),
            **{name: repr(value) for name, value in seconds.items()},
            "measure_seconds": repr(panel.measure), "train_rows": str(clock.train_rows),
            "train_queries": str(clock.train_queries), "batches": str(trained.batches),
            "score_rows": str(panel.rows), "copied_bytes": str(clock.copied_bytes),
            "parameters": str(parameter_count(own[0].model)),
            "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
            "gpu_peak_memory_gb": repr(result.gpu_peak_gb),
            "machine_type": runtime.machine_type, "device": part.device,
            "num_threads": str(run.dcn.m0.base.num_threads), "usd_per_hour": repr(price),
            "cost_usd": repr(cost), "git_commit": run.dcn.m0.stamp.git_commit,
            "finished_at_utc": now,
        })  # fmt: skip
    return [{column: row[column] for column in TIMING_COLUMNS} for row in rows]


def seed_checks(
    run: DcnSearchRun, target: str, data: tuple[CandidateResult, TargetInputs, Any], seed: int
) -> list[dict[str, str]]:
    """The checks of a seed's target (they raise if they fail; the details are recorded)."""
    result, inputs, labels = data
    record = table_file(run.dcn.m0_results, "baselines", "labels")
    tolerance = run.settings.phase_a.measure.prerank_check_tolerance
    checks = {
        "unknown_codes": f"{inputs.training.unknown_codes} codes outside their vocabulary "
                         "(mapped to the padding row)",
        PRERANK: prerank_check(result.prerank, record, target, tolerance),
    }  # fmt: skip
    for item in result.scored:
        if item.seed == seed:
            check_all_queries(item.sums, labels, item.epoch)
    checks["all_queries"] = f"{target}: every query of the week measured at every epoch"
    if result.config.item_id and inputs.vocabulary is not None:
        checks["vocabulary"] = (f"{inputs.vocabulary.size} articles with at least "
                                f"{inputs.vocabulary.min_rows} training rows (the target week's "
                                f"rows not read); sha256 {inputs.vocabulary.sha256()}")  # fmt: skip
    if result.config.attention:
        without = ", ".join(f"{row['week']} {row['without_history']}/{row['queries']}"
                            for row in inputs.history_rows)  # fmt: skip
        checks["histories"] = (
            "each week's histories end before its own anchor (R6's function "
            f"raises otherwise); without a purchase: {without}"
        )
    name = training_run(result.candidate, seed)
    return [{"run": name, "target": target, "check": check, "passed": "True", "detail": detail}
            for check, detail in checks.items()]  # fmt: skip


def save_model(folder: Path, seed: int, result: CandidateResult, inputs: TargetInputs) -> None:
    """model.pt: the last epoch's weights, the configuration, the moments and the layout."""
    means, scales = inputs.training.moments
    vocabulary = inputs.vocabulary if result.config.item_id else None
    payload = {
        "state_dict": result.trained[seed].snapshots[-1], "seed": seed,
        "config": result.config.as_dict(),
        "means": torch.from_numpy(means), "scales": torch.from_numpy(scales),
        "features": list(inputs.layout.features.raw),
        "values": torch.from_numpy(inputs.layout.values),
        "categories": torch.from_numpy(inputs.layout.categories),
        "cardinalities": list(inputs.layout.cardinalities),
        "vocabulary_sha256": None if vocabulary is None else vocabulary.sha256(),
    }  # fmt: skip
    torch.save(payload, folder / MODEL_FILE)


def seed_record(
    run: DcnSearchRun, part: SearchPart, target: str, seed: int,
    data: tuple[CandidateResult, TargetInputs, list[dict[str, str]], Any, IdCounts | None],
) -> tuple[Path, dict[str, Any]]:  # fmt: skip
    """Write the seed's staged files and return (folder, record)."""
    result, inputs, memory, labels, counts = data
    name = training_run(result.candidate, seed)
    folder = run.paths.ranking_dcn_search_staging_dir(run.dcn.m0.run_id) / target / name
    folder.mkdir(parents=True, exist_ok=True)
    trained = result.trained[seed]
    epochs = {"rates": trained.rates, "losses": trained.losses, "seconds": trained.seconds,
              "batches": trained.batches}  # fmt: skip
    (folder / EPOCHS_FILE).write_text(json.dumps(epochs, indent=1), encoding="utf-8")
    save_model(folder, seed, result, inputs)
    ids: list[dict[str, str]] = []
    if result.config.item_id and inputs.vocabulary is not None and counts is not None:
        write_vocabulary(folder / VOCABULARY_FILE, inputs.vocabulary)
        ids = [ids_row(result.candidate, target, inputs.vocabulary, counts)]
    sums: Sums = {}
    for item in result.scored:
        if item.seed == seed:
            sums.update(item.sums)
    record = {
        "sums": sum_rows(name, target, point_sums(sums)),
        "timing": timing_rows(run, part, target, seed, (result, inputs.clock)), "memory": memory,
        "checks": seed_checks(run, target, (result, inputs, labels), seed), "ids": ids,
        "history": inputs.history_rows if result.config.attention else [],
        "config": result.config.as_dict(),
    }  # fmt: skip
    return folder, record


# ---------------------------------------------------------------------- a target and a part
def committed(run: DcnSearchRun, candidate: str, seed: int, target: str) -> bool:
    """True if the seed's target is committed."""
    return output_is_done(run.paths.ranking_dcn_search_dir(training_run(candidate, seed), target))


def a2_vocabulary(run: DcnSearchRun, target: str, todo: Sequence[Any]) -> str | None:
    """The sha256 of A2's vocabulary of the target, if a later candidate with the ID needs it.

    A3's and C's vocabulary must equal A2's of the same target (the same rows, the same function).

    Raises:
        ValueError: If a later candidate needs it and A2's record of the target is missing.
    """
    a2 = run.settings.of_stage(A2_STAGE)[0].name
    later = [name for name, config, _ in todo if config.item_id and name != a2]
    if not later:
        return None
    row = context.search_book(run).ids.get((a2, target))
    if row is None:
        raise ValueError(f"{target}: {later} need A2's record of the vocabulary, which is missing")
    return row["vocabulary_sha256"]


def check_vocabulary(target: str, inputs: TargetInputs, expected: str | None) -> None:
    """The target's vocabulary has the expected sha256 (None: nothing to compare with).

    Raises:
        ValueError: If it differs.
    """
    if expected is None or inputs.vocabulary is None:
        return
    if inputs.vocabulary.sha256() != expected:
        raise ValueError(f"{target}: the vocabulary {inputs.vocabulary.sha256()} differs from the "
                         f"recorded {expected}")  # fmt: skip


def pending(
    run: DcnSearchRun, part: SearchPart, target: str, decisions: Decisions
) -> list[tuple[str, DcnConfig, list[int]]]:
    """The part's candidates with their configurations and their seeds not committed yet."""
    todo = []
    for name in part.candidates:
        config = candidate_config(run.settings, decisions, name)
        seeds = [seed for seed in part.seeds if not committed(run, name, seed, target)]
        if seeds:
            todo.append((name, config, seeds))
    return todo


def run_target(run: DcnSearchRun, part: SearchPart, target: str, decisions: Decisions) -> None:
    """Every candidate of the part on one target, configured by the walk's decisions."""
    todo = pending(run, part, target, decisions)
    run_target_configs(run, part, target, (todo, lambda: a2_vocabulary(run, target, todo)))


def run_target_configs(
    run: DcnSearchRun, part: SearchPart, target: str,
    work: tuple[Sequence[tuple[str, DcnConfig, list[int]]], Callable[[], str | None]],
) -> None:  # fmt: skip
    """Candidates with their configurations and seeds on one target (see the module docstring).

    Args:
        run: The context (phase B's, or a view of it on another state: v2-s4-m3).
        part: The part.
        target: The V week.
        work: (the candidates to train: name, configuration, seeds not committed; a function
            giving the sha256 the target's vocabulary must have, or None).
    """
    todo, expected_vocabulary = work
    if not todo:
        return
    device, memory = torch.device(part.device), []
    staging = run.paths.ranking_dcn_search_staging_dir(run.dcn.m0.run_id) / target
    with local_copies() as copies:
        inputs, index = read_training(run, target, copies, memory)
        if any(config.item_id for _, config, _ in todo):
            add_ids(run, inputs, index)
            check_vocabulary(target, inputs, expected_vocabulary())
        if any(config.attention for _, config, _ in todo):
            add_histories(run, target, inputs)
        answers = context.search_answers(run, part.name, target)
        labels = week_labels(answers, target, run.dcn.slices)
        parts = local_target_parts(run.dcn.m0, target, copies)
        inputs.clock.copy, inputs.clock.copied_bytes = copies.seconds, copies.bytes
        counts = id_counts(inputs, parts, labels) if inputs.vocabulary is not None else None
        for name, config, seeds in todo:
            result = run_candidate(run, target, (inputs, labels, parts, device, staging),
                                   (name, config, seeds), memory)  # fmt: skip
            require_memory(run.dcn, memory)
            for seed in seeds:
                folder, record = seed_record(run, part, target, seed,
                                             (result, inputs, memory, labels, counts))  # fmt: skip
                commit_folder(folder, run.paths.ranking_dcn_search_dir(training_run(name, seed),
                                                                       target),
                              {**record, "run": training_run(name, seed), "target": target,
                               "run_id": run.dcn.m0.run_id})  # fmt: skip


def model_rows(run: DcnSearchRun, part: SearchPart) -> list[dict[str, str]]:
    """dcn_search_models: every committed file of the part with its sha256 and size."""
    rows = []
    for target in part.targets:
        for name in part.candidates:
            for seed in part.seeds:
                folder = run.paths.ranking_dcn_search_dir(training_run(name, seed), target)
                for file, sha256 in sorted(output_record(folder)["files"].items()):
                    rows.append({"run": training_run(name, seed), "target": target,
                                 "folder": str(folder.relative_to(run.paths.state_root)),
                                 "file": file, "sha256": sha256,
                                 "bytes": str((folder / file).stat().st_size)})  # fmt: skip
    return rows


def write_part_tables(
    run: DcnSearchRun, part: SearchPart, configs_of: Mapping[str, DcnConfig]
) -> None:
    """The part's tables from its committed records, each once; the parts row last.

    Args:
        run: The context.
        part: The part.
        configs_of: Each candidate's configuration (for the parts row).
    """
    records = [output_record(run.paths.ranking_dcn_search_dir(training_run(name, seed), target))
               for target in part.targets for name in part.candidates
               for seed in part.seeds]  # fmt: skip
    tables = [(SUMS, "sums", SUM_COLUMNS), (TIMING, "timing", TIMING_COLUMNS),
              (MEMORY, "memory", MEMORY_COLUMNS), (CHECKS, "checks", CHECK_COLUMNS),
              (IDS, "ids", IDS_COLUMNS), (HISTORY, "history", HISTORY_COLUMNS)]  # fmt: skip
    for table, key, columns in tables:
        rows = unique_rows([row for record in records for row in record[key]])
        if rows or table not in (IDS, HISTORY):
            write_once(table_file(run.results, table, part.name), columns, rows)
    write_once(table_file(run.results, MODELS, part.name), MODEL_COLUMNS, model_rows(run, part))
    configs = {training_run(name, seed): configs_of[name].as_dict()
               for name in part.candidates for seed in part.seeds}  # fmt: skip
    runtime = run.dcn.m0.runtime
    row = {
        "part": part.name, "runs": " ".join(sorted(configs)), "targets": " ".join(part.targets),
        "configs": json.dumps(configs, sort_keys=True), "machine_type": runtime.machine_type,
        "device": runtime.device, "num_threads": str(run.dcn.m0.base.num_threads),
        "image_digest": runtime.image_digest, "git_commit": run.dcn.m0.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip
    write_once(table_file(run.results, PARTS, part.name), PART_COLUMNS, [row])


def run_search_part(run: DcnSearchRun, name: str) -> None:
    """Every target of a training part (committed seeds are not trained again), then its tables.

    Raises:
        ValueError: If the part trains nothing, is not runnable now, or the job runs on another
            machine or device.
    """
    part = run.settings.part(name)
    if not part.trains:
        raise ValueError(f"{name} trains no DCNv2 model")
    status = require_runnable(run.settings, context.search_book(run), run.rule, name)
    require_machine(run, part)
    torch.set_num_threads(run.dcn.m0.base.num_threads)
    for target in part.targets:
        run_target(run, part, target, status.decisions)
    configs = {name: candidate_config(run.settings, status.decisions, name)
               for name in part.candidates}  # fmt: skip
    write_part_tables(run, part, configs)
