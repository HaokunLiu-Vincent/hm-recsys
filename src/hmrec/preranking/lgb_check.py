"""Phase 1's time-only LightGBM run of v2-s3-m1 (docs/proposal.md §5.8; LightGBM side).

configs/v2/preranking_search.yaml: timing. No recall is computed and no label of an F week is
read; the models are not kept. For the target (F1) on its four training weeks:

    reader check   the incumbent's Dataset built from one array by m0's reader and built from
                   the samples' files one at a time (hmrec.preranking.lgb_search): the two
                   binary Datasets (Dataset.save_binary) must be equal byte for byte, with the
                   same labels and query ids; otherwise the run stops before any 160-negative
                   Dataset is built (reader_check_lightgbm.csv)
    variants       the incumbent with one change each, trained for `trees` trees, the seconds
                   of every tree (timing_variants_lightgbm.csv)
    scoring        the incumbent's model on the target's table in blocks of predict_block
                   trees, and the measure's ranking of its scores at 1,500 and K 300, timed
                   without labels (timing_scoring_lightgbm.csv)

Each step's memory goes to timing_memory_lightgbm.csv (m0's columns).

LightGBM side: this module never imports torch.
"""

import hashlib
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from hmrec.memory import read_process_peak_memory
from hmrec.preranking.lgb_search import block_scores, build_dataset, lgb_params, train_booster
from hmrec.preranking.search_context import SearchRun
from hmrec.preranking.search_inputs import TrainingIndex, longest_query
from hmrec.preranking.search_job import (
    RESULTS,
    LocalCopies,
    local_copies,
    read_table_part,
    require_machine,
    table_parts,
    time_reading,
    training_index,
)
from hmrec.preranking.search_measure import order_keys, query_layout, top_masks_of
from hmrec.preranking.search_plan import LgbConfig, l1_runs
from hmrec.preranking.search_settings import LgbVariant
from hmrec.preranking.training_rows import MEMORY_COLUMNS, read_training_rows, tracked_step
from hmrec.recall_diagnosis.records import write_new_table

ARM = "lightgbm"
CHECK_COLUMNS = ("run_id", "target", "groups", "negatives", "train_rows", "m0_sha256",
                 "parts_sha256", "binary_bytes", "labels_equal", "queries_equal", "equal",
                 "git_commit")  # fmt: skip
VARIANT_COLUMNS = (
    "run_id", "variant", "objective", "num_leaves", "groups", "negatives", "features",
    "train_rows", "truncation", "read_index_seconds", "dataset_seconds", "trees",
    "first_tree_seconds", "median_tree_seconds", "mean_tree_seconds", "train_seconds",
    "process_max_rss_gb", "git_commit",
)  # fmt: skip
SCORING_COLUMNS = (
    "run_id", "target", "rows", "parts", "trees", "block", "read_seconds", "layout_seconds",
    "predict_seconds", "seconds_per_tree", "rank_seconds_per_point", "git_commit",
)  # fmt: skip


def incumbent_config(run: SearchRun) -> LgbConfig:
    """The incumbent at the start (L1's first rate) trained for the timing's trees."""
    config = l1_runs(run.settings)[0][0].config
    assert isinstance(config, LgbConfig)
    return replace(config, num_trees=run.settings.timing.trees, read_every=1)


def binary_sha256(dataset: lgb.Dataset, folder: Path, name: str) -> tuple[str, int]:
    """(sha256, bytes) of the Dataset's binary file (written to a temporary folder, removed)."""
    path = folder / f"{name}.bin"
    dataset.save_binary(str(path))
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    size = path.stat().st_size
    path.unlink()
    return digest.hexdigest(), size


def m0_dataset(
    run: SearchRun, config: LgbConfig, memory: list[dict[str, str]]
) -> tuple[lgb.Dataset, np.ndarray, np.ndarray]:
    """The Dataset of one array read by m0's reader; with its labels and query ids."""
    target = run.settings.timing.target
    names = run.prerank.columns.of_groups(config.groups)
    with tracked_step(run.prerank, ARM, "m0 read_samples", memory) as note:
        rows = read_training_rows(run.prerank, run.settings.training_weeks(target), names,
                                  config.negatives)  # fmt: skip
        note.rows = int(rows.labels.size)
    categorical = [names.index(name) for name in run.settings.lightgbm.defaults.categorical]
    params = lgb_params(run, config, 0)
    with tracked_step(run.prerank, ARM, "m0 dataset", memory) as note:
        dataset = lgb.Dataset(
            rows.values, label=rows.labels.astype(np.float32), feature_name=list(names),
            categorical_feature=categorical, params=params, free_raw_data=True,
        )  # fmt: skip
        dataset.construct()
        note.rows = int(rows.labels.size)
    return dataset, rows.labels, rows.query_ids


def reader_check(
    run: SearchRun, config: LgbConfig, memory: list[dict[str, str]], folder: Path
) -> dict[str, str]:
    """The reader check (see the module docstring).

    Raises:
        ValueError: If the two Datasets, labels or query ids differ.
    """
    target = run.settings.timing.target
    dataset, labels, queries = m0_dataset(run, config, memory)
    m0_hash, size = binary_sha256(dataset, folder, "m0")
    del dataset
    with local_copies() as copies:
        index = training_index(run, target, (config.negatives, config.depth), copies)
        names = run.prerank.columns.of_groups(config.groups)
        with tracked_step(run.prerank, ARM, "parts dataset", memory) as note:
            dataset = build_dataset(run, index, names, lgb_params(run, config, 0))
            note.rows = index.rows
    parts_hash, _ = binary_sha256(dataset, folder, "parts")
    labels_equal = bool(np.array_equal(labels, index.labels))
    queries_equal = bool(np.array_equal(queries, index.query_ids))
    equal = m0_hash == parts_hash and labels_equal and queries_equal
    row = {"run_id": run.run_id, "target": target, "groups": " ".join(config.groups),
           "negatives": str(config.negatives), "train_rows": str(index.rows),
           "m0_sha256": m0_hash, "parts_sha256": parts_hash, "binary_bytes": str(size),
           "labels_equal": str(labels_equal), "queries_equal": str(queries_equal),
           "equal": str(equal), "git_commit": run.prerank.stamp.git_commit}  # fmt: skip
    write_new_table(run.paths.state_root / RESULTS / "reader_check_lightgbm.csv", CHECK_COLUMNS,
                    [row])  # fmt: skip
    if not equal:
        raise ValueError(f"the Dataset from the files differs from m0's reader's: {row}")
    return row


def variant_config(base: LgbConfig, variant: LgbVariant) -> LgbConfig:
    """The incumbent with the variant's changes."""
    return replace(
        base,
        objective=variant.objective or base.objective,
        num_leaves=variant.num_leaves or base.num_leaves,
        groups=variant.groups or base.groups,
        negatives=variant.negatives or base.negatives,
    )


def time_variant(
    run: SearchRun, variant: LgbVariant, memory: list[dict[str, str]], copies: LocalCopies
) -> tuple[dict[str, str], lgb.Booster, LgbConfig]:
    """Build the variant's Dataset and train it for the timing's trees.

    The variant's fixed parameters (if any) replace the config's (a time-only measure).
    """
    config = variant_config(incumbent_config(run), variant)
    target = run.settings.timing.target
    started = time.perf_counter()
    index: TrainingIndex = training_index(run, target, (config.negatives, config.depth), copies)
    read_seconds = time.perf_counter() - started
    names = run.prerank.columns.of_groups(config.groups)
    truncation = longest_query(index)
    params = lgb_params(run, config, truncation) | dict(variant.fixed)
    started = time.perf_counter()
    with tracked_step(run.prerank, ARM, f"{variant.name} dataset", memory) as note:
        dataset = build_dataset(run, index, names, params)
        note.rows = index.rows
    dataset_seconds = time.perf_counter() - started
    with tracked_step(run.prerank, ARM, f"{variant.name} train", memory) as note:
        booster, ends = train_booster(params, dataset, config.num_trees)
        note.rows = index.rows
    trees = [ends[0], *np.diff(ends).tolist()]
    row = {
        "run_id": run.run_id, "variant": variant.name, "objective": config.objective,
        "num_leaves": str(config.num_leaves), "groups": " ".join(config.groups),
        "negatives": str(config.negatives), "features": str(len(names)),
        "train_rows": str(index.rows), "truncation": str(truncation),
        "read_index_seconds": repr(read_seconds), "dataset_seconds": repr(dataset_seconds),
        "trees": str(len(trees)), "first_tree_seconds": repr(trees[0]),
        "median_tree_seconds": repr(statistics.median(trees[1:])),
        "mean_tree_seconds": repr(statistics.fmean(trees[1:])), "train_seconds": repr(ends[-1]),
        "process_max_rss_gb": memory[-1]["process_max_rss_gb"],
        "git_commit": run.prerank.stamp.git_commit,
    }  # fmt: skip
    return row, booster, config


def time_scoring(
    run: SearchRun, booster: lgb.Booster, config: LgbConfig, copies: LocalCopies
) -> dict[str, str]:
    """The model scored on the target's table in blocks, and the ranking timed (no labels)."""
    target, block = run.settings.timing.target, run.settings.timing.predict_block
    names = run.prerank.columns.of_groups(config.groups)
    points = list(range(block, config.num_trees + 1, block))
    predict = rank = read = layout = 0.0
    rows = parts = 0
    measure = run.settings.measure
    for path in table_parts(run, target, copies):
        started = time.perf_counter()
        keys, values = read_table_part(path, names)
        read += time.perf_counter() - started
        raw = np.zeros(values.shape[0], dtype=np.float64)
        previous, threads = 0, run.prerank.base.num_threads
        started = time.perf_counter()
        query_row, position, longest = query_layout(keys["query_id"].to_numpy())
        layout += time.perf_counter() - started
        for point in points:
            started = time.perf_counter()
            scores = booster.predict(values, start_iteration=previous,
                                     num_iteration=point - previous, raw_score=True,
                                     num_threads=threads)  # fmt: skip
            raw += np.asarray(scores, dtype=np.float64)
            predict += time.perf_counter() - started
            started = time.perf_counter()
            order = order_keys(raw.astype(np.float32), keys["article_idx"].to_numpy())
            top_masks_of((query_row, position, longest), order,
                         keys["depth"].to_numpy() <= measure.depth, [measure.k])  # fmt: skip
            rank += time.perf_counter() - started
            previous = point
        rows += values.shape[0]
        parts += 1
    return {"run_id": run.run_id, "target": target, "rows": str(rows), "parts": str(parts),
            "trees": str(config.num_trees), "block": str(block), "read_seconds": repr(read),
            "layout_seconds": repr(layout), "predict_seconds": repr(predict),
            "seconds_per_tree": repr(predict / config.num_trees),
            "rank_seconds_per_point": repr(rank / len(points)),
            "git_commit": run.prerank.stamp.git_commit}  # fmt: skip


def run_lgb_timing(run: SearchRun) -> dict[str, Any]:
    """The reader check, the variants and the scoring (see the module docstring)."""
    require_machine(run, run.settings.lightgbm.machine, "cpu")
    memory: list[dict[str, str]] = []
    results = run.paths.state_root / RESULTS
    if (results / "timing_variants_lightgbm.csv").exists():
        raise ValueError("the time-only LightGBM run has run already")
    with tempfile.TemporaryDirectory() as folder:
        check = reader_check(run, incumbent_config(run), memory, Path(folder))
    rows, scoring = [], {}
    with local_copies() as copies:
        for variant in run.settings.timing.variants:
            row, booster, config = time_variant(run, variant, memory, copies)
            rows.append(row)
            if variant.name == "incumbent":
                scoring = time_scoring(run, booster, config, copies)
    write_new_table(results / "timing_variants_lightgbm.csv", VARIANT_COLUMNS, rows)
    write_new_table(results / "timing_scoring_lightgbm.csv", SCORING_COLUMNS, [scoring])
    write_new_table(results / "timing_memory_lightgbm.csv", MEMORY_COLUMNS, memory)
    return {"check": check, "variants": rows, "scoring": scoring}


def run_lgb_read_timing(run: SearchRun) -> dict[str, Any]:
    """time-read-lightgbm: the reads from local copies, then the fixed-parameter variants.

    The variants are timing.lightgbm_fixed_variants; the tables are timing_read_{machine}.csv
    and timing_fixed_lightgbm.csv.
    """
    require_machine(run, run.settings.lightgbm.machine, "cpu")
    results = run.paths.state_root / RESULTS
    if (results / "timing_fixed_lightgbm.csv").exists():
        raise ValueError("the time-only reading run has run already")
    reading = time_reading(run)
    memory: list[dict[str, str]] = []
    rows = []
    with local_copies() as copies:
        for variant in run.settings.timing.fixed_variants:
            rows.append(time_variant(run, variant, memory, copies)[0])
    write_new_table(results / "timing_fixed_lightgbm.csv", VARIANT_COLUMNS, rows)
    write_new_table(results / "timing_fixed_memory_lightgbm.csv", MEMORY_COLUMNS, memory)
    return {"reading": reading, "variants": rows}


# ---------------------------------------------------------------- the histogram mode, the blocks

MODE_COLUMNS = (
    "run_id", "mode", "fixed", "train_rows", "features", "trees", "first_tree_seconds",
    "median_tree_seconds", "mean_tree_seconds", "train_seconds", "process_max_rss_gb",
    "git_commit",
)  # fmt: skip
BLOCK_COLUMNS = ("run_id", "target", "mode", "rows", "trees", "block", "calls",
                 "predict_seconds", "seconds_per_tree", "git_commit")  # fmt: skip


def mode_row(
    run: SearchRun, mode: LgbVariant, ends: list[float], counts: tuple[int, int]
) -> dict[str, str]:
    """One row of timing_modes_lightgbm.csv: a mode's seconds per tree (trees 2 on)."""
    rows, features = counts
    trees = [ends[0], *np.diff(ends).tolist()]
    return {
        "run_id": run.run_id, "mode": mode.name,
        "fixed": " ".join(f"{key}={value}" for key, value in mode.fixed),
        "train_rows": str(rows), "features": str(features), "trees": str(len(trees)),
        "first_tree_seconds": repr(trees[0]),
        "median_tree_seconds": repr(statistics.median(trees[1:])),
        "mean_tree_seconds": repr(statistics.fmean(trees[1:])), "train_seconds": repr(ends[-1]),
        "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
        "git_commit": run.prerank.stamp.git_commit,
    }  # fmt: skip


def time_blocks(
    run: SearchRun, booster: lgb.Booster, names: tuple[str, ...], copies: LocalCopies
) -> list[dict[str, str]]:
    """The target's table predicted in blocks of each of timing.predict_blocks trees."""
    timing = run.settings.timing
    seconds = dict.fromkeys(timing.predict_blocks, 0.0)
    rows = 0
    for path in table_parts(run, timing.target, copies):
        _, values = read_table_part(path, names)
        for block in timing.predict_blocks:
            started = time.perf_counter()
            block_scores(booster, values, list(range(block, timing.predict_trees + 1, block)),
                         run.prerank.base.num_threads)  # fmt: skip
            seconds[block] += time.perf_counter() - started
        rows += values.shape[0]
    return [{"run_id": run.run_id, "target": timing.target, "mode": "", "rows": str(rows),
             "trees": str(timing.predict_trees), "block": str(block),
             "calls": str(timing.predict_trees // block), "predict_seconds": repr(spent),
             "seconds_per_tree": repr(spent / timing.predict_trees),
             "git_commit": run.prerank.stamp.git_commit}
            for block, spent in seconds.items()]  # fmt: skip


def train_modes(
    run: SearchRun, dataset: lgb.Dataset, setup: tuple[dict[str, Any], tuple[int, int]],
    memory: list[dict[str, str]],
) -> list[dict[str, str]]:  # fmt: skip
    """The timing's trees on the one Dataset in each histogram mode (timing.lightgbm_modes)."""
    params, counts = setup
    rows = []
    for mode in run.settings.timing.modes:
        with tracked_step(run.prerank, ARM, f"{mode.name} train", memory):
            _, ends = train_booster(params | dict(mode.fixed), dataset, run.settings.timing.trees)
        rows.append(mode_row(run, mode, ends, counts))
    return rows


def run_lgb_mode_timing(run: SearchRun) -> dict[str, Any]:
    """time-mode-lightgbm: the histogram modes on one Dataset, then the blocks of prediction.

    The prediction's model is the incumbent trained to timing.predict_trees trees in the
    fastest forced mode (deterministic needs a forced mode; "neither" lets LightGBM test both
    at the first tree and keep one, so it is timed but not chosen).
    """
    require_machine(run, run.settings.lightgbm.machine, "cpu")
    results = run.paths.state_root / RESULTS
    if (results / "timing_modes_lightgbm.csv").exists():
        raise ValueError("the time-only mode run has run already")
    config, timing, memory = incumbent_config(run), run.settings.timing, []
    names = run.prerank.columns.of_groups(config.groups)
    with local_copies() as copies:
        index = training_index(run, timing.target, (config.negatives, config.depth), copies)
        params = lgb_params(run, config, longest_query(index))
        with tracked_step(run.prerank, ARM, "modes dataset", memory) as note:
            dataset = build_dataset(run, index, names, params)
            note.rows = index.rows
        modes = train_modes(run, dataset, (params, (index.rows, len(names))), memory)
        forced = [row for row in modes if row["mode"] != "neither"]
        fastest = min(forced, key=lambda row: float(row["median_tree_seconds"]))
        chosen = next(mode for mode in timing.modes if mode.name == fastest["mode"])
        booster, _ = train_booster(params | dict(chosen.fixed), dataset, timing.predict_trees)
        del dataset
        blocks = [{**row, "mode": chosen.name} for row in time_blocks(run, booster, names, copies)]
    write_new_table(results / "timing_modes_lightgbm.csv", MODE_COLUMNS, modes)
    write_new_table(results / "timing_blocks_lightgbm.csv", BLOCK_COLUMNS, blocks)
    write_new_table(results / "timing_modes_memory_lightgbm.csv", MEMORY_COLUMNS, memory)
    return {"modes": modes, "fastest": chosen.name, "blocks": blocks}
