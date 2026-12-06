"""The LightGBM runs of v2-s3-m1's search (docs/proposal.md §5.8; LightGBM side).

A run (hmrec.preranking.search_plan.LgbConfig) trains one model per target F1-F4 on the target's
training rows and reads it every `read_every` trees on the target's whole table:

    Dataset   built from the samples' files one at a time (lightgbm.Sequence over each file,
              hmrec.preranking.search_inputs): the raw rows are never held whole, only the
              binned Dataset (the memory change of docs/proposal.md §5.7). With the
              config's data_random_seed it equals the Dataset of one array, byte for byte
              (tests/unit/test_ranker_preranking_search.py; checked on the full data by the
              time-only run, hmrec.preranking.lgb_check).
    train     the run's trees, the seconds at the end of every tree recorded
    score     per part of the table, the raw scores accumulated in float64 block by block of
              read_every trees (Booster.predict with start_iteration), so the score at k trees
              is the same number whichever later k the model was trained to; ranked as float32
              (hmrec.preranking.search_measure); the scoring seconds of a k-tree model are the
              blocks' seconds up to k
    model     kept (model.txt) in the target's committed folder

A final scoring (FinalConfig) loads a run's models, scores every candidate of F1-F4 at the final
point, keeps the scores, measures the four depths and Ks, and times the untrained orders' scores.

LightGBM side: this module never imports torch (AGENTS.md §5).
"""

import numbers
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from hmrec.csv_records import read_rows
from hmrec.preranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.preranking.measure import WeekSums, rrf_order
from hmrec.preranking.pairs import rank_column
from hmrec.preranking.search_context import SearchRun
from hmrec.preranking.search_inputs import (
    TrainingIndex,
    longest_query,
    query_sizes,
    read_part_values,
)
from hmrec.preranking.search_job import (
    RESULTS,
    LocalCopies,
    TargetClock,
    answers_labels,
    finish_run,
    require_machine,
    run_targets,
    score_table,
    search_sum_rows,
    staged_folder,
    table_parts,
    target_folder,
    timing_rows,
    training_index,
)
from hmrec.preranking.search_measure import PartRows, add_scored
from hmrec.preranking.search_plan import (
    LIGHTGBM,
    R6_ORDER,
    RRF,
    FinalConfig,
    LgbConfig,
    RunSpec,
)
from hmrec.preranking.search_records import SEARCH_SUM_COLUMNS, SUMS, table_file, usd_per_hour
from hmrec.preranking.table import TT_DOT
from hmrec.preranking.training_rows import tracked_step
from hmrec.r6_search.records import verified_folder
from hmrec.union_search.parts import part_name

LAMBDARANK = "lambdarank"
MODEL_FILE = "model.txt"


def lgb_params(run: SearchRun, config: LgbConfig, truncation: int) -> dict[str, Any]:
    """The run's LightGBM parameters: the configuration, the fixed ones, the job's threads.

    Args:
        run: The job.
        config: The run's configuration.
        truncation: lambdarank's truncation level (the longest sampled query); unused otherwise.
    """
    fixed = dict(run.settings.lightgbm.fixed)
    norm = fixed.pop("lambdarank_norm")
    params = {
        "objective": config.objective, "learning_rate": config.learning_rate,
        "num_leaves": config.num_leaves, "min_data_in_leaf": config.min_data_in_leaf,
        "num_threads": run.prerank.base.num_threads, "verbose": -1, **fixed,
    }  # fmt: skip
    if config.objective == LAMBDARANK:
        params |= {"lambdarank_truncation_level": truncation, "lambdarank_norm": norm}
    return params


class PartCache:
    """The values of one sample file at a time (the previous one is released first)."""

    def __init__(self, index: TrainingIndex, names: Sequence[str]) -> None:
        """Hold nothing yet."""
        self.index = index
        self.names = list(names)
        self.position = -1
        self.values = np.zeros((0, len(self.names)), dtype=np.float32)

    def part(self, position: int) -> np.ndarray:
        """float32 [rows, F] of file `position`.

        Raises:
            ValueError: If the file holds another number of kept rows than the index found.
        """
        if position != self.position:
            self.release()
            index = self.index
            values = read_part_values(index.parts[position], self.names, index.negatives,
                                      index.depth)  # fmt: skip
            if values.shape[0] != index.part_rows[position]:
                raise ValueError(f"{index.parts[position].name}: rows differ from the index")
            self.values, self.position = values, position
        return self.values

    def release(self) -> None:
        """Drop the held values."""
        self.values = np.zeros((0, len(self.names)), dtype=np.float32)
        self.position = -1


class PartSequence(lgb.Sequence):
    """One sample file as a lightgbm.Sequence.

    Rows by index for the bin sample (a single row as float64, as LightGBM's sample needs),
    by slice to push them.
    """

    def __init__(self, cache: PartCache, position: int, rows: int, batch_size: int) -> None:
        """The file at `position` of the cache's index, with `rows` kept rows."""
        self.cache = cache
        self.position = position
        self.rows = rows
        self.batch_size = batch_size

    def __len__(self) -> int:
        """The file's kept rows."""
        return self.rows

    def __getitem__(self, idx: int | slice | list[int]) -> np.ndarray:
        """A row (float64 [F]) or a slice of rows (float32 [n, F]).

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
    run: SearchRun, index: TrainingIndex, names: Sequence[str], params: dict[str, Any]
) -> lgb.Dataset:
    """The binned Dataset of the training rows, built file by file (see the module docstring)."""
    cache = PartCache(index, names)
    batch = run.settings.lightgbm.push_rows
    sequences = [PartSequence(cache, position, rows, batch)
                 for position, rows in enumerate(index.part_rows) if rows]  # fmt: skip
    categorical = [list(names).index(name) for name in run.settings.lightgbm.defaults.categorical
                   if name in names]  # fmt: skip
    group = query_sizes(index) if params["objective"] == LAMBDARANK else None
    dataset = lgb.Dataset(
        sequences, label=index.labels.astype(np.float32), group=group, feature_name=list(names),
        categorical_feature=categorical, params=params, free_raw_data=True,
    )  # fmt: skip
    dataset.construct()
    cache.release()
    return dataset


def train_booster(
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


def reading_points(config: LgbConfig) -> list[int]:
    """The trees a run is read at: every read_every trees up to num_trees."""
    return list(range(config.read_every, config.num_trees + 1, config.read_every))


def block_scores(
    booster: lgb.Booster, values: np.ndarray, points: Sequence[int], threads: int
) -> tuple[list[np.ndarray], list[float]]:
    """float32 [rows] scores at each point and the seconds of each block of trees.

    The raw score at k trees is the float64 sum of the blocks' raw scores up to k, the blocks
    being the trees between consecutive points.
    """
    raw = np.zeros(values.shape[0], dtype=np.float64)
    scores, seconds, previous = [], [], 0
    for point in points:
        started = time.perf_counter()
        block = booster.predict(values, start_iteration=previous, num_iteration=point - previous,
                                raw_score=True, num_threads=threads)  # fmt: skip
        raw += np.asarray(block, dtype=np.float64)
        seconds.append(time.perf_counter() - started)
        scores.append(raw.astype(np.float32))
        previous = point
    return scores, seconds


class TableScorer:
    """Scores a table's parts in blocks of trees and adds the sums of the measured points.

    For a final scoring it also keeps every part's keys and its last point's scores.
    """

    def __init__(
        self, booster: lgb.Booster, points: tuple[list[int], list[int], int],
        cuts: tuple[Sequence[int], Sequence[int]], keep: bool,
    ) -> None:  # fmt: skip
        """Hold the model and what to measure.

        Args:
            booster: The model.
            points: (the block boundaries, the points measured, the job's threads).
            cuts: (the depths, the Ks) measured.
            keep: Keep each part's keys and its last scores.
        """
        self.booster = booster
        self.blocks, self.measured, self.threads = points
        self.cuts = cuts
        self.keep = keep
        self.kept: list[tuple[pl.DataFrame, np.ndarray]] = []

    def __call__(
        self, values: np.ndarray, keys: pl.DataFrame, rows: PartRows, sums: WeekSums,
        clock: TargetClock,
    ) -> None:  # fmt: skip
        """Score one part (see block_scores) and add its sums under each measured point."""
        scores, seconds = block_scores(self.booster, values, self.blocks, self.threads)
        for point, block in zip(self.blocks, seconds, strict=True):
            clock.score[point] = clock.score.get(point, 0.0) + block
        started = time.perf_counter()
        for point, score in zip(self.blocks, scores, strict=True):
            if point in self.measured:
                add_scored(sums, rows, (str(point), score), self.cuts)
        clock.measure += time.perf_counter() - started
        if self.keep:
            self.kept.append((keys, scores[-1]))


def cumulative(seconds: dict[int, float]) -> dict[int, float]:
    """Point -> the seconds of the blocks up to it."""
    total, out = 0.0, {}
    for point in sorted(seconds):
        total += seconds[point]
        out[point] = total
    return out


def lgb_target(
    run: SearchRun, spec: RunSpec, target: str, copies: LocalCopies
) -> tuple[Path, dict[str, Any]]:
    """Train, keep and measure the model of one target (see the module docstring)."""
    config = spec.config
    assert isinstance(config, LgbConfig)
    memory: list[dict[str, str]] = []
    clock = TargetClock()
    labels = answers_labels(run, spec, target)
    names = run.prerank.columns.of_groups(config.groups)
    started = time.perf_counter()
    with tracked_step(run.prerank, LIGHTGBM, f"{target} read_index", memory) as note:
        index = training_index(run, target, (config.negatives, config.depth), copies)
        note.rows = index.rows
    clock.read = time.perf_counter() - started
    truncation = longest_query(index)
    params = lgb_params(run, config, truncation)
    started = time.perf_counter()
    with tracked_step(run.prerank, LIGHTGBM, f"{target} dataset", memory) as note:
        dataset = build_dataset(run, index, names, params)
        note.rows = index.rows
    clock.prepare = time.perf_counter() - started
    with tracked_step(run.prerank, LIGHTGBM, f"{target} train", memory) as note:
        booster, ends = train_booster(params, dataset, config.num_trees)
        note.rows = index.rows
    del dataset
    points = reading_points(config)
    clock.train = {point: ends[point - 1] for point in points}
    staged = staged_folder(run, spec, target)
    booster.save_model(str(staged / MODEL_FILE))
    scorer = TableScorer(booster, (points, points, run.prerank.base.num_threads),
                         ([config.depth], [run.settings.measure.k]), keep=False)  # fmt: skip
    with tracked_step(run.prerank, LIGHTGBM, f"{target} score", memory) as note:
        table = score_table(run, target, labels, scorer, (names, clock, copies))
        note.rows = table.rows
    clock.score = cumulative(clock.score)
    extra = {"clock": clock, "train_rows": index.rows, "train_queries": query_sizes(index).size,
             "score_rows": table.rows, "gpu_peak_memory_gb": "",
             "library": f"lightgbm {lgb.__version__}",
             "usd_per_hour": usd_per_hour(run.prices, run.prerank.runtime)}  # fmt: skip
    record = {
        "sums": search_sum_rows(spec, target, table.sums, LIGHTGBM),
        "timing": timing_rows(run, spec, target, extra), "memory": memory,
        "check": table.check, "truncation": truncation, "config": asdict(config),
    }  # fmt: skip
    return staged, record


def run_lgb(run: SearchRun, spec: RunSpec) -> None:
    """Every target of a LightGBM run, then the run's tables (hmrec.preranking.search_job)."""
    require_machine(run, run.settings.lightgbm.machine, "cpu")
    records = run_targets(run, spec, lambda target, copies: lgb_target(run, spec, target, copies))
    finish_run(run, spec, records)


def write_scores(folder: Path, parts: Sequence[tuple[pl.DataFrame, np.ndarray]]) -> None:
    """Write each part's keys and final scores (query_id, article_idx, score float32).

    The parts sit next to the record of the target's folder (an output folder holds files).
    """
    for chunk, (keys, scores) in enumerate(parts):
        frame = keys.select(QUERY_ID, ARTICLE_IDX).with_columns(pl.Series("score", scores))
        frame.write_parquet(folder / part_name(chunk))


def load_model(run: SearchRun, source: RunSpec, target: str) -> lgb.Booster:
    """A committed run's model of a target (its folder checked against its record)."""
    folder = verified_folder(target_folder(run, source, target))
    return lgb.Booster(model_file=str(folder / MODEL_FILE))


# ---------------------------------------------------------------- the final scoring


def untrained_timing(
    run: SearchRun, target: str, copies: LocalCopies
) -> dict[str, tuple[float, float]]:
    """The untrained orders' (seconds reading their columns, seconds computing their scores).

    RRF at the selection's depth from the six ranks (m0's expression,
    hmrec.preranking.measure.rrf_order) and the R6 order (tt_dot). Their recall is m0's; only
    their time is measured here, for the arms' costs.
    """
    depth = next(d for d in run.prerank.lock.depths if d.budget == run.settings.measure.depth)
    rank_columns = [rank_column(channel) for channel in depth.quotas]
    timing = {RRF: (0.0, 0.0), R6_ORDER: (0.0, 0.0)}
    for path in table_parts(run, target, copies):
        started = time.perf_counter()
        ranks = pl.read_parquet(path, columns=rank_columns)
        read = time.perf_counter() - started
        started = time.perf_counter()
        ranks.select(rrf_order(depth, run.prerank.settings.measures.rrf_k)[0])
        timing[RRF] = (timing[RRF][0] + read, timing[RRF][1] + time.perf_counter() - started)
        started = time.perf_counter()
        pl.read_parquet(path, columns=[TT_DOT])
        timing[R6_ORDER] = (timing[R6_ORDER][0] + time.perf_counter() - started, 0.0)
    return timing


def untrained_rows(
    run: SearchRun, spec: RunSpec, target: str, timing: dict[str, tuple[float, float]]
) -> list[dict[str, str]]:
    """Timing rows of the untrained orders (arm rrf and r6_order, point 0, no training)."""
    rows = []
    for arm, (read, score) in timing.items():
        clock = TargetClock(table_read=read, train={0: 0.0}, score={0: score})
        extra = {"clock": clock, "train_rows": 0, "train_queries": 0, "score_rows": 0,
                 "gpu_peak_memory_gb": "", "library": f"polars {pl.__version__}",
                 "usd_per_hour": usd_per_hour(run.prices, run.prerank.runtime)}  # fmt: skip
        rows += [{**row, "arm": arm} for row in timing_rows(run, spec, target, extra)]
    return rows


def final_target(
    run: SearchRun, spec: RunSpec, source: RunSpec, where: tuple[str, LocalCopies]
) -> tuple[Path, dict[str, Any]]:
    """Score every candidate of a target with the source run's model at the final point.

    Args:
        run: The job.
        spec: The final scoring.
        source: The run whose model is scored.
        where: (the F week, its local copies).
    """
    target, copies = where
    final, config = spec.config, source.config
    assert isinstance(final, FinalConfig) and isinstance(config, LgbConfig)
    memory: list[dict[str, str]] = []
    clock = TargetClock()
    labels = answers_labels(run, spec, target)
    names = run.prerank.columns.of_groups(config.groups)
    booster = load_model(run, source, target)
    blocks = [point for point in reading_points(config) if point <= final.point]
    measure = run.settings.measure
    scorer = TableScorer(booster, (blocks, [final.point], run.prerank.base.num_threads),
                         (measure.final_depths, measure.final_ks), keep=True)  # fmt: skip
    with tracked_step(run.prerank, LIGHTGBM, f"{target} score", memory) as note:
        table = score_table(run, target, labels, scorer, (names, clock, copies))
        note.rows = table.rows
    clock.score = {final.point: sum(clock.score.values())}
    clock.train = {final.point: 0.0}
    staged = staged_folder(run, spec, target)
    write_scores(staged, scorer.kept)
    extra = {"clock": clock, "train_rows": 0, "train_queries": 0, "score_rows": table.rows,
             "gpu_peak_memory_gb": "", "library": f"lightgbm {lgb.__version__}",
             "usd_per_hour": usd_per_hour(run.prices, run.prerank.runtime)}  # fmt: skip
    timing = timing_rows(run, spec, target, extra)
    timing += untrained_rows(run, spec, target, untrained_timing(run, target, copies))
    sums = search_sum_rows(spec, target, table.sums, LIGHTGBM)
    check = same_as_source(run, source, target, (final.point, sums))
    record = {"sums": sums, "timing": timing, "memory": memory,
              "check": f"{table.check}; {check}", "source": source.name}  # fmt: skip
    return staged, record


def same_as_source(
    run: SearchRun, source: RunSpec, target: str, scored: tuple[int, list[dict[str, str]]]
) -> str:
    """The final scoring's Recall@300 at 1,500 must be the source run's at the same point.

    Raises:
        ValueError: If the sums differ (the model or the scoring is not the run's).
    """
    point, sums = scored
    measure = run.settings.measure
    key = (str(point), str(measure.depth), str(measure.k))
    mine = [row for row in sums if (row["point"], row["depth"], row["k"]) == key]
    path = table_file(run.paths.state_root / RESULTS, SUMS, source.name)
    rows = [row for row in read_rows(path, SEARCH_SUM_COLUMNS) if row["week"] == target]
    theirs = [row for row in rows if (row["point"], row["depth"], row["k"]) == key]
    fields = ("recall_sum", "new_hits", "nohist_recall_sum")
    if len(mine) != 1 or len(theirs) != 1 or any(mine[0][f] != theirs[0][f] for f in fields):
        raise ValueError(f"{target}: the final scoring differs from {source.name} at {point}")
    return f"{target} at {point} trees = {source.name}'s record"


def run_final_lgb(run: SearchRun, spec: RunSpec, source: RunSpec) -> None:
    """The final scoring of LightGBM: every target, then the tables."""
    require_machine(run, run.settings.lightgbm.machine, "cpu")
    records = run_targets(
        run, spec, lambda target, copies: final_target(run, spec, source, (target, copies))
    )
    finish_run(run, spec, records)
