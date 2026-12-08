"""The LightGBM jobs of v2-s4-m1's search (docs/proposal.md §5.11; LightGBM side).

A job runs one part that hmrec.ranking.search_plan names as runnable: one run on its four
targets, or (S0) one target with the three seeds' runs. For each target of the part:

    labels    the target's V labels (hmrec.ranking.answers, the read recorded first)
    index     the training rows of the four weeks before it (hmrec.ranking.search_inputs)
    Dataset   built from the files one at a time (lightgbm.Sequence): the raw rows are never
              held whole. Its parameters are v1's lock's Dataset parameters with
              data_random_seed (configs/v2/ranking_search.yaml), so it equals the Dataset of one
              array (checked once, in S0-V1: reader_check)
    train     each run's model, to its max_trees, with v1's locked training parameters and the
              run's values (learning rate, leaves, min_data_in_leaf, seed); the parameters
              always carry data_random_seed, so a seed changes only the bagging and feature
              sampling draws (the Dataset is shared)
    score     every row of the target's panel, part by part, by v1's staged scoring
              (hmrec.ranker.predict.staged_raw_scores: the float64 sum of blocks of read_every
              trees), measured at every reading point (hmrec.ranking.search_measure)
    checks    the pre-ranker's order against m0's record; every query of the week measured; an
              extension's sums at the points it shares with its first run equal to them

Each target's model and record (its sums, timing, memory and checks) are committed to
{state}/ranking_search/{run}/{target}/, the record last, so a stopped job is resumed by running
it again. Once every target is committed, the part's tables are written, each once, and its
parts row last (hmrec.ranking.search_records).

The final job scores the reference and the final incumbent again at k* from their models, checks
the sums against their runs', keeps their scores of every V1-V4 panel row, and writes the gain
importance, the comparison and the decision table.

A step whose process passes the memory line stops the job (the user's section E).

LightGBM side: this module never imports torch (AGENTS.md §5).
"""

import hashlib
import json
import numbers
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import yaml

from hmrec.csv_records import read_rows
from hmrec.memory import read_process_peak_memory
from hmrec.preranking.search_records import usd_per_hour
from hmrec.preranking.training_rows import MEMORY_COLUMNS, tracked_step
from hmrec.r6_search.records import commit_folder, output_is_done, output_record, verified_folder
from hmrec.ranker.predict import staged_raw_scores
from hmrec.ranker.runtime import read_lightgbm_runtime
from hmrec.ranker.train import dataset_params, gain_importance, training_params
from hmrec.ranker.v2_entry import V2LockedRanker, load_locked_ranker_for_v2_batch
from hmrec.ranking.baselines import BASELINE_COLUMNS
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.records import write_once
from hmrec.ranking.search_context import SearchRun, search_status, target_answers
from hmrec.ranking.search_inputs import (
    Features,
    TrainingIndex,
    categorical_positions,
    features_of,
    part_values,
    read_index,
    read_target_part,
    target_parts,
)
from hmrec.ranking.search_measure import (
    ALL,
    PRERANK,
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
from hmrec.ranking.search_plan import (
    DECISION_COLUMNS,
    FINAL,
    JobPart,
    Reading,
    RunSpec,
    SearchStatus,
)
from hmrec.ranking.search_records import (
    CHECK_COLUMNS,
    CHECKS,
    COST_SECONDS,
    MEMORY,
    PART_COLUMNS,
    PARTS,
    SUM_COLUMNS,
    SUMS,
    TIMING,
    TIMING_COLUMNS,
    Book,
    load_book,
    sum_rows,
    table_file,
)
from hmrec.ranking.search_settings import RunConfig
from hmrec.ranking.timing import training_arrays
from hmrec.union_search.parts import part_name

ARM = "ranker"
MODEL_FILE = "model.txt"
SCORE = "score"
IMPORTANCE_COLUMNS = ("label", "run", "target", "trees", "column", "group", "gain")
COMPARISON_COLUMNS = (
    "slice", "week", "queries", "final", "reference", "prerank_order", "v1_v2_runtime",
    "final_minus_reference", "final_minus_prerank_order", "final_minus_v1_v2_runtime",
)  # fmt: skip
READER_CHECK_COLUMNS = ("target", "rows", "one_array_sha256", "parts_sha256", "equal")


# ---------------------------------------------------------------------- parameters
def locked_entry(run: SearchRun) -> V2LockedRanker:
    """v1's locked Ranker configuration with the v2 runtime's threads."""
    m0 = run.m0
    return load_locked_ranker_for_v2_batch(run.paths, m0.base, read_lightgbm_runtime(),
                                           m0.runtime)  # fmt: skip


def lgb_params(
    run: SearchRun, entry: V2LockedRanker, config: RunConfig
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the Dataset's parameters, the training parameters) of a configuration.

    Both are v1's lock's (hmrec.ranker.train) with the run's values, and both carry
    data_random_seed, so the Dataset of a seed's training is the shared one.
    """
    locked = entry.locked
    seed = {"data_random_seed": run.settings.lightgbm.data_random_seed}
    dataset = {**dataset_params(locked.config, locked.num_threads), **seed}
    tuned = replace(locked.tuned, num_leaves=config.num_leaves,
                    min_data_in_leaf=config.min_data_in_leaf)  # fmt: skip
    train = training_params(locked.config, tuned, locked.histogram_mode, locked.num_threads)
    train |= {"learning_rate": config.learning_rate, "seed": config.seed, **seed}
    return dataset, train


# ---------------------------------------------------------------------- the Dataset
class PartCache:
    """The training values of one part at a time (the previous one is released first)."""

    def __init__(self, index: TrainingIndex, features: Features) -> None:
        """Hold nothing yet."""
        self.index = index
        self.features = features
        self.position = -1
        self.values = np.zeros((0, len(features.names)), dtype=np.float32)

    def part(self, position: int) -> np.ndarray:
        """float32 [rows, F] of the part at `position` of the index."""
        if position != self.position:
            self.release()
            part = self.index.parts[position]
            self.values = part_values(part, self.features, self.index.negatives)
            self.position = position
        return self.values

    def release(self) -> None:
        """Drop the held values."""
        self.values = np.zeros((0, len(self.features.names)), dtype=np.float32)
        self.position = -1


class PartSequence(lgb.Sequence):
    """One part's training rows as a lightgbm.Sequence.

    A row (float64, for the bin sample) or a slice of rows (float32, to push them).
    """

    def __init__(self, cache: PartCache, position: int, rows: int, batch_size: int) -> None:
        """The part at `position` of the cache's index, with `rows` kept rows."""
        self.cache = cache
        self.position = position
        self.rows = rows
        self.batch_size = batch_size

    def __len__(self) -> int:
        """The part's kept rows."""
        return self.rows

    def __getitem__(self, idx: int | slice | list[int]) -> np.ndarray:
        """A row or a slice of rows.

        Raises:
            TypeError: For a list of rows (Dataset.subset is not used).
        """
        values = self.cache.part(self.position)
        if isinstance(idx, numbers.Integral):
            return values[int(idx)].astype(np.float64)
        if isinstance(idx, slice):
            return values[idx]
        raise TypeError("a PartSequence is read by a row or a slice")


def build_dataset(
    index: TrainingIndex, features: Features, setup: tuple[list[int], dict[str, Any], int]
) -> lgb.Dataset:
    """The binned Dataset of the training rows, built part by part.

    Args:
        index: The training rows.
        features: The model's columns.
        setup: (the categorical positions, the Dataset's parameters, the rows pushed per call).
    """
    categorical, params, push_rows = setup
    cache = PartCache(index, features)
    sequences = [PartSequence(cache, position, part.rows, push_rows)
                 for position, part in enumerate(index.parts) if part.rows]  # fmt: skip
    dataset = lgb.Dataset(
        sequences, label=index.labels, group=index.groups(), feature_name=list(features.names),
        categorical_feature=categorical, params=params, free_raw_data=True,
    )  # fmt: skip
    dataset.construct()
    cache.release()
    return dataset


def train_timed(
    params: dict[str, Any], dataset: lgb.Dataset, trees: int
) -> tuple[lgb.Booster, list[float]]:
    """Train `trees` trees; return the model and the seconds at the end of each tree."""
    ends: list[float] = []

    def record(env: Any) -> None:  # lightgbm.callback.CallbackEnv; only the call matters
        del env
        ends.append(time.perf_counter())

    started = time.perf_counter()
    booster = lgb.train(params, dataset, num_boost_round=trees, callbacks=[record])
    return booster, [end - started for end in ends]


# ---------------------------------------------------------------------- one target
@dataclass
class Clock:
    """The seconds of a target's steps (train and score cumulative to each point)."""

    read: float = 0.0
    dataset: float = 0.0
    table_read: float = 0.0
    measure: float = 0.0
    train: dict[int, float] = field(default_factory=dict)
    score: dict[int, float] = field(default_factory=dict)


@dataclass
class Model:
    """One run's model of a target and what its scoring adds up."""

    spec: RunSpec
    booster: lgb.Booster
    clock: Clock
    sums: Sums = field(default_factory=dict)


def staged(
    booster: lgb.Booster, values: np.ndarray, config: RunConfig, threads: int
) -> Iterator[tuple[int, np.ndarray, float]]:
    """(point, float64 scores, the block's seconds) at every reading point (v1's staging)."""
    blocks = staged_raw_scores(booster, values, config.max_trees, config.read_every, threads)
    while True:
        started = time.perf_counter()
        item = next(blocks, None)
        if item is None:
            return
        point, scores = item
        yield point, scores, time.perf_counter() - started


def score_target(
    run: SearchRun, target: str, models: Sequence[Model], setup: tuple[Features, Mapping]
) -> tuple[Sums, int]:
    """Score every part of the target's panel with every model.

    Args:
        run: The job.
        target: The V week.
        models: The models; each one's sums and clock are added to.
        setup: (the features, the week's labels by slice).

    Returns:
        The pre-ranker's sums (its check) and the rows scored.
    """
    features, labels = setup
    k, threads = run.settings.measure.k, run.m0.base.num_threads
    prerank: Sums = {}
    rows = 0
    for path in target_parts(run.m0, target):
        started = time.perf_counter()
        keys, values = read_target_part(path, features)
        for model in models:
            model.clock.table_read += time.perf_counter() - started
        labels_part = part_labels(labels, keys)
        add_prerank(prerank, keys, labels_part, k)
        for model in models:
            for point, scores, seconds in staged(model.booster, values, model.spec.config, threads):
                model.clock.score[point] = model.clock.score.get(point, 0.0) + seconds
                started_measure = time.perf_counter()
                add_sums(model.sums, point, order_by_score(keys, scores, k), labels_part, k)
                model.clock.measure += time.perf_counter() - started_measure
        rows += keys.height
    return prerank, rows


def cumulative(seconds: Mapping[int, float]) -> dict[int, float]:
    """Point -> the seconds of the blocks up to it."""
    total, out = 0.0, {}
    for point in sorted(seconds):
        total += seconds[point]
        out[point] = total
    return out


def timing_rows(
    run: SearchRun, model: Model, target: str, counts: Mapping[str, int]
) -> list[dict[str, str]]:
    """One row of search_timing per reading point of a model.

    Args:
        run: The job.
        model: The model, with its clock.
        target: The V week.
        counts: train_rows, train_queries, columns, score_rows.
    """
    clock, price = model.clock, usd_per_hour(run.prices, run.m0.runtime)
    score = cumulative(clock.score)
    now = datetime.now(UTC).replace(microsecond=0).isoformat()
    rows = []
    for point in model.spec.config.points():
        seconds = {"read_seconds": clock.read, "dataset_seconds": clock.dataset,
                   "train_seconds": clock.train[point], "table_read_seconds": clock.table_read,
                   "score_seconds": score[point]}  # fmt: skip
        cost = sum(seconds[name] for name in COST_SECONDS) / 3600.0 * price
        rows.append({
            "run": model.spec.name, "target": target, "point": str(point),
            **{name: repr(value) for name, value in seconds.items()},
            "measure_seconds": repr(clock.measure),
            **{name: str(counts[name]) for name in ("train_rows", "train_queries", "columns",
                                                     "score_rows")},
            "process_max_rss_gb": repr(peak_gb()), "machine_type": run.m0.runtime.machine_type,
            "num_threads": str(run.m0.base.num_threads), "usd_per_hour": repr(price),
            "cost_usd": repr(cost), "git_commit": run.m0.stamp.git_commit,
            "finished_at_utc": now,
        })  # fmt: skip
    return rows


def peak_gb() -> float:
    """The process's true peak of resident memory (GB)."""
    return read_process_peak_memory().process_max_rss_gb


def require_memory(run: SearchRun, memory: Sequence[Mapping[str, str]]) -> None:
    """Stop the job if a step's process passed the memory line (the user's section E).

    Raises:
        MemoryError: If a step's true peak is above the line.
    """
    limit = run.m0.base.memory.limit_gb
    for row in memory:
        if float(row["process_max_rss_gb"]) > limit:
            raise MemoryError(f"{row['step']}: {row['process_max_rss_gb']} GB, above {limit} GB")


def extension_check(run: SearchRun, spec: RunSpec, target: str, sums: Sums) -> str:
    """An extension's sums at the points of its first run equal the first run's (rule B).

    Raises:
        ValueError: If the first run's target is not committed or a sum differs.
    """
    if spec.extends is None:
        return ""
    folder = run.paths.ranking_search_dir(spec.extends, target)
    if not output_is_done(folder):
        raise ValueError(f"{spec.extends} {target} is not committed: nothing to compare with")
    first = {(int(row["point"]), row["slice"]): (row["queries"], row["ap_sum"])
             for row in output_record(folder)["sums"]}  # fmt: skip
    mine = point_sums(sums)
    for key, (queries, total) in first.items():
        if key not in mine or (str(mine[key][0]), repr(mine[key][1])) != (queries, total):
            raise ValueError(f"{spec.name} {target} {key}: {mine.get(key)} differs from "
                             f"{spec.extends}'s ({queries}, {total})")  # fmt: skip
    return f"equal to {spec.extends} at its {len(first)} sums"


def check_rows(spec: RunSpec, target: str, checks: Mapping[str, str]) -> list[dict[str, str]]:
    """The rows of search_checks of one run and target."""
    return [{"run": spec.name, "target": target, "check": name, "passed": "True", "detail": text}
            for name, text in checks.items() if text]  # fmt: skip


def train_models(
    run: SearchRun, specs: Sequence[RunSpec], data: tuple[lgb.Dataset, V2LockedRanker, Path],
    memory: list[dict[str, str]],
) -> list[Model]:  # fmt: skip
    """Train each run's model on the shared Dataset and save it to its staged folder."""
    dataset, entry, staging = data
    models = []
    for spec in specs:
        _, params = lgb_params(run, entry, spec.config)
        with tracked_step(run.m0.stage3, ARM, f"{spec.name} train", memory) as note:
            booster, ends = train_timed(params, dataset, spec.config.max_trees)
            note.rows = dataset.num_data()
        clock = Clock(train={point: ends[point - 1] for point in spec.config.points()})
        folder = staging / spec.name
        folder.mkdir(parents=True, exist_ok=False)
        booster.save_model(str(folder / MODEL_FILE))
        models.append(Model(spec, booster, clock))
    return models


def compute_target(
    run: SearchRun, part: JobPart, target: str, specs: Sequence[RunSpec]
) -> list[tuple[Path, dict[str, Any]]]:
    """Train, keep and measure the target's models of the runs `specs` (see the docstring)."""
    entry, config = locked_entry(run), specs[0].config
    features = features_of(run.m0.columns, config, run.settings)
    labels = week_labels(target_answers(run, part.name, target), target,
                         run.settings.measure.slices)  # fmt: skip
    memory: list[dict[str, str]] = []
    started = time.perf_counter()
    with tracked_step(run.m0.stage3, ARM, f"{target} index", memory) as note:
        index = read_index(run.m0, run.settings.targets[target], config.negatives)
        note.rows = index.rows
    read = time.perf_counter() - started
    dataset_parameters, _ = lgb_params(run, entry, config)
    setup = (categorical_positions(features, run.settings.lightgbm.categorical),
             dataset_parameters, run.settings.lightgbm.push_rows)  # fmt: skip
    started = time.perf_counter()
    with tracked_step(run.m0.stage3, ARM, f"{target} dataset", memory) as note:
        dataset = build_dataset(index, features, setup)
        note.rows = index.rows
    built = time.perf_counter() - started
    staging = run.paths.ranking_search_staging_dir(run.m0.run_id) / target
    models = train_models(run, specs, (dataset, entry, staging), memory)
    del dataset
    for model in models:
        model.clock.read, model.clock.dataset = read, built
    with tracked_step(run.m0.stage3, ARM, f"{target} score", memory) as note:
        prerank, rows = score_target(run, target, models, (features, labels))
        note.rows = rows
    require_memory(run, memory)
    check = prerank_check(prerank, table_file(run.m0_results, "baselines", "labels"), target,
                          run.settings.measure.prerank_check_tolerance)  # fmt: skip
    counts = {"train_rows": index.rows, "train_queries": int(index.groups().size),
              "columns": len(features.names), "score_rows": rows}  # fmt: skip
    outputs = []
    for model in models:
        check_all_queries(model.sums, labels, model.spec.config.points()[0])
        checks = {PRERANK: check, "extension": extension_check(run, model.spec, target, model.sums)}
        record = {
            "sums": sum_rows(model.spec.name, target, point_sums(model.sums)),
            "timing": timing_rows(run, model, target, counts), "memory": memory,
            "checks": check_rows(model.spec, target, checks), "config": model.spec.config.plain(),
            "features": list(features.names),
        }  # fmt: skip
        outputs.append((staging / model.spec.name, record))
    return outputs


# ---------------------------------------------------------------------- a part
def committed(run: SearchRun, spec: RunSpec, target: str) -> bool:
    """True if the run's target is committed."""
    return output_is_done(run.paths.ranking_search_dir(spec.name, target))


def commit(
    run: SearchRun, spec: RunSpec, target: str, outputs: tuple[Path, dict[str, Any]]
) -> None:
    """Commit a run's target: its model, then its record (written last)."""
    staged, record = outputs
    commit_folder(staged, run.paths.ranking_search_dir(spec.name, target),
                  {**record, "run": spec.name, "target": target,
                   "run_id": run.m0.run_id})  # fmt: skip


def run_part(run: SearchRun, part: JobPart) -> None:
    """Every target of the part (committed ones are not computed again), then its tables.

    Raises:
        ValueError: If the job is not on the search's machine type, or the part has no run.
    """
    require_cpu(run)
    if not part.runs:
        raise ValueError(f"{part.name} has no run: use run_final")
    if part.name.startswith("S0-") and part.targets == ("V1",):
        reader_check(run, part)
    for target in part.targets:
        specs = [spec for spec in part.runs if not committed(run, spec, target)]
        if specs:
            for spec, outputs in zip(specs, compute_target(run, part, target, specs), strict=True):
                commit(run, spec, target, outputs)
    write_part_tables(run, part)


def require_cpu(run: SearchRun) -> None:
    """A job of the search runs on its machine type, on the CPU.

    Raises:
        ValueError: If the job runs elsewhere.
    """
    runtime = run.m0.runtime
    machine = run.settings.lightgbm.machine
    if runtime.machine_type != machine or runtime.device != "cpu":
        raise ValueError(f"the search runs on {machine} (cpu), not on {runtime.machine_type} "
                         f"({runtime.device})")  # fmt: skip


def write_part_tables(run: SearchRun, part: JobPart) -> None:
    """The part's tables from its committed records, each once; the parts row last."""
    records = [output_record(run.paths.ranking_search_dir(spec.name, target))
               for target in part.targets for spec in part.runs]  # fmt: skip
    tables = ((SUMS, "sums", SUM_COLUMNS), (TIMING, "timing", TIMING_COLUMNS),
              (MEMORY, "memory", MEMORY_COLUMNS), (CHECKS, "checks", CHECK_COLUMNS))  # fmt: skip
    for table, key, columns in tables:
        rows = unique_rows(row for record in records for row in record[key])
        write_once(table_file(run.results, table, part.name), columns, rows)
    configs = {spec.name: spec.config.plain() for spec in part.runs}
    write_once(
        table_file(run.results, PARTS, part.name), PART_COLUMNS, [part_row(run, part, configs)]
    )


def unique_rows(rows: Iterator[Mapping[str, str]]) -> list[dict[str, str]]:
    """The rows without repeats (the seeds of one S0 target share their memory rows)."""
    seen, out = set(), []
    for row in rows:
        key = tuple(row.items())
        if key not in seen:
            seen.add(key)
            out.append(dict(row))
    return out


def part_row(run: SearchRun, part: JobPart, configs: Mapping[str, Any]) -> dict[str, str]:
    """The parts row of a finished part."""
    runtime = run.m0.runtime
    return {
        "part": part.name, "runs": " ".join(spec.name for spec in part.runs),
        "targets": " ".join(part.targets), "configs": json.dumps(configs, sort_keys=True),
        "machine_type": runtime.machine_type, "num_threads": str(run.m0.base.num_threads),
        "image_digest": runtime.image_digest, "git_commit": run.m0.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip


def reader_check(run: SearchRun, part: JobPart) -> None:
    """S0-V1 once: the Dataset built from the files equals the Dataset of one array.

    The one-array Dataset is built as m0's unit time built it (hmrec.ranking.timing:
    training_arrays), with the same parameters; both binary files are compared by sha256.

    Raises:
        ValueError: If they differ (the job stops before training).
    """
    path = table_file(run.results, "reader_check", part.name)
    if path.exists():
        return
    entry, config = locked_entry(run), part.runs[0].config
    features = features_of(run.m0.columns, config, run.settings)
    params, _ = lgb_params(run, entry, config)
    categorical = categorical_positions(features, run.settings.lightgbm.categorical)
    values, labels, groups = training_arrays(run.m0, features.names, int(config.negatives or 0))
    one = lgb.Dataset(values, label=labels, group=groups, feature_name=list(features.names),
                      categorical_feature=categorical, params=params,
                      free_raw_data=True)  # fmt: skip
    del values
    index = read_index(run.m0, run.settings.targets["V1"], config.negatives)
    parts = build_dataset(index, features, (categorical, params, run.settings.lightgbm.push_rows))
    hashes = []
    with tempfile.TemporaryDirectory() as folder:
        for name, dataset in (("one", one), ("parts", parts)):
            target = Path(folder) / f"{name}.bin"
            dataset.construct().save_binary(str(target))
            hashes.append(hashlib.sha256(target.read_bytes()).hexdigest())
            target.unlink()
    row = {"target": "V1", "rows": str(index.rows), "one_array_sha256": hashes[0],
           "parts_sha256": hashes[1], "equal": str(hashes[0] == hashes[1])}  # fmt: skip
    write_once(path, READER_CHECK_COLUMNS, [row])
    if hashes[0] != hashes[1]:
        raise ValueError(f"the Dataset from the files differs from the one-array Dataset: {row}")


# ---------------------------------------------------------------------- the final job
def final_readings(status: SearchStatus) -> dict[str, Reading]:
    """The configurations the final job scores: the reference, and the final incumbent.

    Raises:
        ValueError: If the search has not reached the final job.
    """
    if status.reference is None or status.final is None:
        raise ValueError("the final job runs only once S5 is decided")
    readings = {"reference": status.reference}
    if status.final.spec.name != status.reference.spec.name:
        readings["final"] = status.final
    return readings


def load_model(run: SearchRun, reading: Reading, target: str) -> lgb.Booster:
    """The model of the run read (the extension's if extended), its files checked first."""
    folder = verified_folder(run.paths.ranking_search_dir(reading.spec.name, target))
    return lgb.Booster(model_file=str(folder / MODEL_FILE))


def score_at(
    run: SearchRun, reading: Reading, booster: lgb.Booster, values: np.ndarray
) -> np.ndarray:
    """float64 scores at k*, by the same blocks as the run's scoring (so the same numbers)."""
    config = replace(reading.spec.config, max_trees=reading.trees.trees)
    scores = np.zeros(0)
    for _, block, _ in staged(booster, values, config, run.m0.base.num_threads):
        scores = block
    return scores


def final_target(
    run: SearchRun, readings: Mapping[str, Reading], target: str, staging: Path
) -> dict[str, Any]:
    """Score one target with every final configuration at k*: sums, kept scores, importance."""
    labels = week_labels(target_answers(run, FINAL, target), target, run.settings.measure.slices)
    book = load_book(run.results)
    out: dict[str, Any] = {"importance": [], "sums": []}
    for label, reading in readings.items():
        config = reading.spec.config
        features = features_of(run.m0.columns, config, run.settings)
        booster = load_model(run, reading, target)
        folder = staging / label / target
        folder.mkdir(parents=True, exist_ok=False)
        sums: Sums = {}
        for chunk, path in enumerate(target_parts(run.m0, target)):
            keys, values = read_target_part(path, features)
            scores = score_at(run, reading, booster, values)
            top = order_by_score(keys, scores, run.settings.measure.k)
            add_sums(sums, reading.trees.trees, top,
                     part_labels(labels, keys), run.settings.measure.k)  # fmt: skip
            keys.select(QUERY_ID, ARTICLE_IDX).with_columns(pl.Series(SCORE, scores)).write_parquet(
                folder / part_name(chunk)
            )
        same_as_run(book, reading, target, sums)
        out["sums"] += sum_rows(f"{FINAL}-{label}", target, point_sums(sums))
        gains = gain_importance(booster, reading.trees.trees)
        out["importance"] += [{"label": label, "run": reading.spec.name, "target": target,
                               "trees": str(reading.trees.trees), "column": name,
                               "group": "", "gain": repr(gain)}
                              for name, gain in gains.items()]  # fmt: skip
    return out


def same_as_run(book: Book, reading: Reading, target: str, sums: Sums) -> None:
    """The final scoring's sums at k* equal the run's record exactly.

    Raises:
        ValueError: If a sum differs.
    """
    for (point, name), (queries, total) in point_sums(sums).items():
        recorded = book.sums[(reading.spec.name, target, point, name)]
        if (queries, total) != recorded:
            raise ValueError(f"{reading.spec.name} {target} {point} {name}: ({queries}, {total}) "
                             f"differs from the run's record {recorded}")  # fmt: skip


def v1_groups(path: Path) -> dict[str, str]:
    """F0's columns -> v1's group (A-E) of configs/features.yaml."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {str(item["name"]): str(item["group"]) for item in raw["features"]}


def group_of(run: SearchRun, name: str, groups: Mapping[str, str]) -> str:
    """The importance group of a column: F0's v1 group, F1, F2, F3, or S2b (a z-score)."""
    if name.endswith(run.settings.zscore_suffix):
        return "S2b"
    group = {spec.name: spec.group for spec in run.m0.columns.specs}[name]
    if group == "f0":
        return f"F0-{groups[name]}"
    return group.upper()


def comparison_rows(run: SearchRun, sums_rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """The final incumbent next to the reference, the pre-ranker's order and v1's record."""
    weeks = list(run.settings.targets)
    totals: dict[tuple[str, str, str], tuple[float, float]] = {}
    for row in sums_rows:
        key = (row["run"].removeprefix(f"{FINAL}-"), row["slice"], row["target"])
        totals[key] = (float(row["queries"]), float(row["ap_sum"]))
    baselines = {
        (row["order"], row["slice"], row["week"]): float(row["map_at_k"])
        for row in read_rows(table_file(run.m0_results, "baselines", "labels"), BASELINE_COLUMNS)
    }
    labels = sorted({key[0] for key in totals})
    rows = []
    for name in (ALL, *run.settings.measure.slices):
        for week in [*weeks, "+".join(weeks)]:
            parts = weeks if "+" in week else [week]
            value = {label: ratio([totals[(label, name, w)] for w in parts]) for label in labels}
            prerank = baselines[(PRERANK, name, week)]
            # v1's record exists for the slice "all" only.
            v1 = baselines.get(("v1_record_v2_runtime", name, week), float("nan"))
            final = value.get("final", value["reference"])
            queries = sum(totals[("reference", name, w)][0] for w in parts)
            rows.append({
                "slice": name, "week": week, "queries": str(int(queries)), "final": repr(final),
                "reference": repr(value["reference"]), "prerank_order": repr(prerank),
                "v1_v2_runtime": repr(v1),
                "final_minus_reference": repr(final - value["reference"]),
                "final_minus_prerank_order": repr(final - prerank),
                "final_minus_v1_v2_runtime": repr(final - v1),
            })  # fmt: skip
    return rows


def ratio(pairs: Sequence[tuple[float, float]]) -> float:
    """The sum of AP@12 over the queries, from (queries, ap_sum) pairs."""
    return sum(pair[1] for pair in pairs) / sum(pair[0] for pair in pairs)


def run_final(run: SearchRun, status: SearchStatus) -> None:
    """The final job (see the module docstring); its tables, each once, the parts row last."""
    require_cpu(run)
    readings = final_readings(status)
    staging = run.paths.ranking_search_staging_dir(run.m0.run_id)
    groups = v1_groups(run.paths.features_config_file)
    sums_rows, importance = [], []
    for target in run.settings.targets:
        out = final_target(run, readings, target, staging)
        sums_rows += out["sums"]
        importance += [{**row, "group": group_of(run, row["column"], groups)}
                       for row in out["importance"]]  # fmt: skip
    for label, reading in readings.items():
        for target in run.settings.targets:
            fields = {"label": label, "run": reading.spec.name, "trees": reading.trees.trees,
                      "run_id": run.m0.run_id}  # fmt: skip
            commit_folder(staging / label / target,
                          run.paths.ranking_search_dir(f"{FINAL}-{label}", target),
                          fields)  # fmt: skip
    write_once(table_file(run.results, "final_importance", FINAL), IMPORTANCE_COLUMNS, importance)
    write_once(table_file(run.results, "final_comparison", FINAL), COMPARISON_COLUMNS,
               comparison_rows(run, sums_rows))  # fmt: skip
    write_once(table_file(run.results, "search_decisions", FINAL), DECISION_COLUMNS,
               status.decision_rows())  # fmt: skip
    write_once(table_file(run.results, SUMS, FINAL), SUM_COLUMNS, sums_rows)
    configs = {}
    for label, reading in readings.items():
        configs[label] = {"run": reading.spec.name, "trees": reading.trees.trees,
                          **reading.spec.config.plain()}  # fmt: skip
    part = JobPart(FINAL, (), tuple(run.settings.targets))
    write_once(table_file(run.results, PARTS, FINAL), PART_COLUMNS, [part_row(run, part, configs)])


def run_search_part(run: SearchRun, name: str) -> None:
    """The job of a part the plan names as runnable now.

    Raises:
        ValueError: If the part is not runnable now, or the search stopped.
    """
    status = search_status(run)
    part = status.runnable_part(name)
    if part.name == FINAL:
        run_final(run, status)
    else:
        run_part(run, part)
