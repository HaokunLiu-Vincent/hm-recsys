"""The base training arrays of the search of R6, built once by a CPU job (v2-s2-m1).

docs/proposal.md §5.4. A set of arrays is v1's samples and histories (hmrec.recall.twotower.
data.build_window_arrays: one positive per (customer, day, article), the last L purchases
before the purchase day) for one window and history length, e.g. "w182_h20". The window
ends at D1's anchor, so no training row is in a D week (checked).

The set of v1's settings (w182_h20) is compared file by file with v1's arrays
(configs/v2/r6_v1_arrays_manifest.json, written on the laptop from artifacts/twotower/data/
base/): a difference stops the job. The other sets (another window or history) have no v1
counterpart.

Torch side (hmrec.recall.twotower.data imports torch); no lightgbm. Reads no label.
"""

import time
from dataclasses import asdict
from datetime import UTC, datetime

from hmrec.config import TrainingWindow, TwoTowerConfig
from hmrec.csv_records import append_row
from hmrec.data.metadata import scan_processed_parquet
from hmrec.data_manifest import read_data_manifest
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.r6_search.context import SearchRun
from hmrec.r6_search.records import (
    ARRAYS_COLUMNS,
    ARRAYS_TABLE,
    commit_folder,
    output_is_done,
    verified_folder,
)
from hmrec.r6_search.settings import array_key
from hmrec.recall.twotower.data import (
    TrainingArrays,
    build_window_arrays,
    check_window_before_tuning,
    read_training_arrays,
    summarize_training_arrays,
    write_training_arrays,
)
from hmrec.recall_search.records import file_hashes

LOGGER = get_logger("r6_search.arrays")
V1_ARRAYS_PREFIX = "artifacts/twotower/data/base/"
MATCHES_V1 = "yes"
NOT_COMPARED = "not compared (no v1 arrays of this window and history)"


def v1_array_hashes(run: SearchRun) -> dict[str, str]:
    """File name -> sha256 of v1's base arrays (configs/v2/r6_v1_arrays_manifest.json)."""
    entries = read_data_manifest(run.paths.r6_v1_arrays_manifest_file)
    hashes = {}
    for entry in entries:
        if not entry.path.startswith(V1_ARRAYS_PREFIX):
            raise ValueError(f"{entry.path} is not an array of {V1_ARRAYS_PREFIX}")
        hashes[entry.path.removeprefix(V1_ARRAYS_PREFIX)] = entry.sha256
    return hashes


def compare_with_v1(run: SearchRun, config: TwoTowerConfig, staged_hashes: dict[str, str]) -> str:
    """MATCHES_V1 if the arrays are v1's file by file; NOT_COMPARED for another window or history.

    metadata.json is not compared: it records the commit and the time of the build.

    Raises:
        ValueError: If the set of v1's settings differs from v1's arrays.
    """
    lock = run.lock_config
    if (config.base_window, config.history_length) != (lock.base_window, lock.history_length):
        return NOT_COMPARED
    expected = v1_array_hashes(run)
    built = {name: sha for name, sha in staged_hashes.items() if name.endswith(".npy")}
    if built != expected:
        differing = sorted(name for name in expected if built.get(name) != expected[name])
        raise ValueError(f"the arrays of v1's settings differ from v1's arrays: {differing}")
    return MATCHES_V1


def build_arrays(
    run: SearchRun, window: TrainingWindow, history_length: int
) -> tuple[TrainingArrays, int]:
    """The arrays of one window and history length (purchase days [end - days, end)).

    Returns:
        (the arrays, the number of real articles: the padding index of the histories).

    Raises:
        ValueError: If the window reaches into the first D week.
    """
    first_d = run.manifest.get(run.settings.folds[0])
    check_window_before_tuning(window, first_d.anchor)
    paths, preprocess = run.paths, run.preprocess
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    n_articles = (
        scan_processed_parquet(paths.articles_file, metadata, preprocess)
        .select("article_idx")
        .collect()
        .height
    )
    arrays = build_window_arrays(
        transactions, window, preprocess.day_zero, history_length, n_articles
    )
    return arrays, n_articles


def run_arrays(run: SearchRun, config: TwoTowerConfig) -> dict[str, str] | None:
    """Build, check and commit the arrays of one configuration's window and history.

    Returns:
        The row of r6_arrays.csv, or None if the set exists already (skipped).
    """
    key = array_key(config)
    target = run.paths.r6_arrays_dir(key)
    if output_is_done(target):
        LOGGER.info("arrays %s: recorded by an earlier run; skipped", key)
        return None
    started = time.perf_counter()
    arrays, n_articles = build_arrays(run, config.base_window, config.history_length)
    summary = summarize_training_arrays(arrays)
    staged = run.paths.r6_staging_dir(run.run_id) / key
    metadata = {
        "key": key,
        "window": config.base_window,
        "history_length": config.history_length,
        "padding_idx": n_articles,
        "summary": asdict(summary),
        "git_commit": run.stamp.git_commit,
    }
    # v1's writer: every array as {name}.npy and metadata.json, into an empty folder only.
    write_training_arrays(arrays, staged, metadata)
    matches = compare_with_v1(run, config, file_hashes(staged))
    commit_folder(staged, target, {"key": key, "matches_v1": matches, "run_id": run.run_id})
    seconds = time.perf_counter() - started
    row = {
        "run_id": run.run_id,
        "key": key,
        "window_days": str(config.base_window.window_days),
        "history_length": str(config.history_length),
        "n_samples": str(summary.n_samples),
        "n_groups": str(summary.n_groups),
        "n_users": str(summary.n_users),
        "n_articles": str(summary.n_articles),
        "mean_history_length": repr(summary.mean_history_length),
        "empty_history_share": repr(summary.empty_history_share),
        "array_bytes": str(summary.array_bytes),
        "matches_v1": matches,
        "seconds": repr(seconds),
        "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
        **run.runtime.columns(),
        **run.runtime.device_columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    append_row(run.paths.diagnosis_table_file(ARRAYS_TABLE), ARRAYS_COLUMNS, row)
    LOGGER.info(
        "arrays %s: %d samples in %.1f s; matches v1: %s", key, summary.n_samples, seconds, matches
    )
    return row


def read_option_arrays(run: SearchRun, config: TwoTowerConfig) -> TrainingArrays:
    """The arrays of a configuration's window and history, after the sha256 check."""
    return read_training_arrays(verified_folder(run.paths.r6_arrays_dir(array_key(config))))
