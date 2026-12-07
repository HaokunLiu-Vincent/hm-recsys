"""The unit time of the LightGBM ranker (v2-s4-m0, item 8; docs/proposal.md §5.10; LightGBM side).

Time only: no metric is computed, no score and no model is kept, and no label of V1 is read.
v1's locked hyperparameters (configs/locks/ranker.lock.yaml, read through
hmrec.ranker.v2_entry.load_locked_ranker_for_v2_batch with the v2 runtime's threads: the user's
answer 3 of 2026-12-08) on f0's 64 columns (the six article codes categorical), trained for the
target V1 on the samples of F1-F4 at v1's 40 negatives per positive (hmrec.ranking.samples), to
configs/v2/ranking.yaml's num_trees (the lock has 500), then V1's wide table scored at those
trees. Recorded (ranker_timing.csv): the seconds and rows of reading, the Dataset, training (the
elapsed seconds after every record_every trees) and scoring, and the memory of each step
(ranker_timing_memory.csv).

LightGBM side: this module never imports torch (AGENTS.md §5).
"""

import time
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from hmrec.memory import read_process_peak_memory
from hmrec.preranking.training_rows import MEMORY_COLUMNS, tracked_step
from hmrec.r6_search.records import part_table_file, verified_folder
from hmrec.ranker.runtime import read_lightgbm_runtime
from hmrec.ranker.train import dataset_params, training_params
from hmrec.ranker.v2_entry import V2LockedRanker, load_locked_ranker_for_v2_batch
from hmrec.ranking.columns import KEYS, QUERY_ID
from hmrec.ranking.context import RankingRun, prerank_view
from hmrec.ranking.job import require_machine
from hmrec.ranking.samples import LABEL, negatives_mask, same_keys
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.union_search.parts import part_files

WIDE, SAMPLES = "wide", "samples"
TIMING_COLUMNS = (
    "run_id", "step", "trees", "rows", "queries", "seconds", "rows_per_second",
    "process_max_rss_gb", "num_threads", "machine_type", "lightgbm_version", "openmp",
    "config_id", "features", "git_commit", "finished_at_utc",
)  # fmt: skip


def week_folders(run: RankingRun, week: str) -> tuple[list, list]:
    """The week's wide parts and sample parts (each folder checked against its record)."""
    wide = part_files(verified_folder(run.paths.ranking_output_dir(week, WIDE)))
    samples = part_files(verified_folder(run.paths.ranking_output_dir(week, SAMPLES)))
    if len(wide) != len(samples):
        raise ValueError(f"{week}: {len(wide)} wide parts against {len(samples)} sample parts")
    return wide, samples


def training_arrays(
    run: RankingRun, names: Sequence[str], negatives: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(values float32 [N, F], labels float32 [N], query group sizes int32 [G]) of F1-F4.

    The rows of v1's sampling with `negatives` per positive, week by week and part by part.

    Raises:
        ValueError: If a sample part is not aligned with its wide part.
    """
    values, labels, queries = [], [], []
    for week in run.settings.timing.train_weeks:
        for wide_path, sample_path in zip(*week_folders(run, week), strict=True):
            sample = pl.read_parquet(sample_path)
            wide = pl.read_parquet(wide_path, columns=[*KEYS, *names])
            if not same_keys(sample, wide):
                raise ValueError(f"{week} {sample_path.name}: not aligned with the wide part")
            keep = sample.select(negatives_mask(negatives)).to_series().to_numpy()
            values.append(wide.select(names).filter(pl.Series(keep)).cast(pl.Float32).to_numpy())
            labels.append(sample[LABEL].to_numpy()[keep].astype(np.float32))
            queries.append(sample[QUERY_ID].to_numpy()[keep])
    query_ids = np.concatenate(queries)
    starts = np.flatnonzero(np.r_[True, query_ids[1:] != query_ids[:-1]])
    groups = np.diff(np.r_[starts, query_ids.size]).astype(np.int32)
    return np.concatenate(values), np.concatenate(labels), groups


def timing_row(
    run: RankingRun, entry: V2LockedRanker, step: tuple[str, int], counts: tuple[int, int, float]
) -> dict[str, str]:
    """One row of ranker_timing.csv (step: its name and trees; counts: rows, queries, seconds)."""
    name, trees = step
    rows, queries, seconds = counts
    return {
        "run_id": run.run_id, "step": name, "trees": str(trees), "rows": str(rows),
        "queries": str(queries), "seconds": repr(seconds),
        "rows_per_second": repr(rows / seconds if seconds > 0 else 0.0),
        "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
        "num_threads": str(entry.locked.num_threads), "machine_type": run.runtime.machine_type,
        "lightgbm_version": entry.lightgbm.lightgbm_version,
        "openmp": entry.lightgbm.libomp_version, "config_id": entry.locked.config_id,
        "features": "+".join(run.settings.timing.groups), "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip


def train_timed(
    params: dict[str, Any], dataset: lgb.Dataset, trees: int, every: int
) -> tuple[lgb.Booster, dict[int, float]]:
    """Train `trees` trees; the elapsed seconds after every `every` trees."""
    elapsed: dict[int, float] = {}
    started = time.perf_counter()

    def record(env: Any) -> None:  # lightgbm.callback.CallbackEnv
        done = env.iteration + 1
        if done % every == 0 or done == trees:
            elapsed[done] = time.perf_counter() - started

    booster = lgb.train(params, dataset, num_boost_round=trees, callbacks=[record])
    return booster, elapsed


def score_seconds(
    run: RankingRun, booster: lgb.Booster, names: Sequence[str], threads: int
) -> tuple[int, float]:
    """(rows, seconds) of scoring the target's wide table at every tree (nothing is kept)."""
    rows, seconds = 0, 0.0
    folder = verified_folder(run.paths.ranking_output_dir(run.settings.timing.target, WIDE))
    for path in part_files(folder):
        values = pl.read_parquet(path, columns=list(names)).cast(pl.Float32).to_numpy()
        started = time.perf_counter()
        booster.predict(values, raw_score=True, num_threads=threads)
        seconds += time.perf_counter() - started
        rows += values.shape[0]
    return rows, seconds


def run_timing(run: RankingRun) -> None:
    """The unit time (see the module docstring): ranker_timing.csv and its memory table.

    Raises:
        FileExistsError: If the timing table exists (the unit time was measured already).
    """
    require_machine(run, run.settings.machine, "cpu")
    path = part_table_file(run.paths, "ranker_timing", run.settings.timing.target)
    if path.exists():
        raise FileExistsError(f"{path} exists: the unit time was measured already")
    entry = load_locked_ranker_for_v2_batch(run.paths, run.base, read_lightgbm_runtime(),
                                            run.runtime)  # fmt: skip
    locked, timing = entry.locked, run.settings.timing
    names = run.columns.of_groups(timing.groups)
    categorical = [names.index(name) for name in run.columns.categorical(timing.groups)]
    memory: list[dict[str, str]] = []
    view, rows = prerank_view(run), []
    started = time.perf_counter()
    with tracked_step(view, "ranker", "read", memory) as note:
        values, labels, groups = training_arrays(run, names, locked.tuned.negatives_per_positive)
        note.rows, note.array_bytes = labels.size, values.nbytes
    rows.append(timing_row(run, entry, ("read", 0), (labels.size, groups.size,
                                                      time.perf_counter() - started)))  # fmt: skip
    started = time.perf_counter()
    with tracked_step(view, "ranker", "dataset", memory) as note:
        dataset = lgb.Dataset(values, label=labels, group=groups, feature_name=list(names),
                              categorical_feature=categorical,
                              params=dataset_params(locked.config, locked.num_threads),
                              free_raw_data=True)  # fmt: skip
        dataset.construct()
        note.rows = labels.size
    rows.append(
        timing_row(
            run, entry, ("dataset", 0), (labels.size, groups.size, time.perf_counter() - started)
        )
    )
    del values
    params = training_params(locked.config, locked.tuned, locked.histogram_mode,
                             locked.num_threads)  # fmt: skip
    with tracked_step(view, "ranker", "train", memory) as note:
        booster, elapsed = train_timed(params, dataset, timing.num_trees, timing.record_every)
        note.rows = labels.size
    for trees, seconds in sorted(elapsed.items()):
        rows.append(timing_row(run, entry, ("train", trees), (labels.size, groups.size, seconds)))
    with tracked_step(view, "ranker", "score", memory) as note:
        scored, seconds = score_seconds(run, booster, names, locked.num_threads)
        note.rows = scored
    rows.append(timing_row(run, entry, ("score", timing.num_trees), (scored, 0, seconds)))
    write_new_table(path, TIMING_COLUMNS, rows)
    write_new_table(part_table_file(run.paths, "ranker_timing_memory", timing.target),
                    MEMORY_COLUMNS, memory)  # fmt: skip
