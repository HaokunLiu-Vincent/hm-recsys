"""Part C of v2-s1-m1: the recall diagnosis tables of D1-D4 from the files of part B.

docs/proposal.md §5 (milestone v2-s1-m1, part C); configs/v2/recall_diagnosis.yaml.

For each D week:
    1. its six candidate files, each compared with its record (sha256, cutoff);
    2. its answers through hmrec.eval.d_week_labels, which refuses any week that is not
       a D week and records the read first; the queries they give must be the query
       list part B generated for;
    3. its slices (hmrec.eval.slices), from purchases before the anchor only;
    4. every scenario measured (hmrec.recall_diagnosis.measure).
Then the five tables (hmrec.recall_diagnosis.tables) are written once into
{state}/results/, and one row per run into recall_diagnosis_runs.csv.

The quotas of v1 are read from the lock files through hmrec.locks (only the numbers;
no channel is built here, so hmrec.recall.locked and torch are not loaded). This module
loads neither torch nor lightgbm.
"""

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from hmrec.config import PreprocessConfig, load_catalog_config, load_queries_config
from hmrec.csv_records import append_row
from hmrec.data.catalog import build_catalog
from hmrec.data.folds import Fold, FoldManifest
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.d_week_labels import DWeekAnswers, load_d_week_answers, require_d_week
from hmrec.eval.slices import (
    article_freshness_slices,
    history_relation_classes,
    pool_membership_classes,
    user_history_slices,
)
from hmrec.locks import ALL_CHANNELS, R6_CHANNEL, load_channels_lock, load_twotower_lock
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.recall_diagnosis.measure import Scenario, WeekInputs, measure_week
from hmrec.recall_diagnosis.records import (
    LABEL_ACCESS_TABLE,
    read_record,
    read_week_queries,
    verified_step_file,
    write_new_table,
)
from hmrec.recall_diagnosis.settings import Quotas, RecallDiagnosisSettings, union_profiles
from hmrec.recall_diagnosis.tables import (
    DEPTH_COLUMNS,
    MISS_COLUMNS,
    OVERLAP_COLUMNS,
    PROFILE_COLUMNS,
    SLICE_COLUMNS,
    MeasuredWeek,
    WeekSlices,
    article_slice_rows,
    customer_slice_rows,
    depth_name,
    depth_rows,
    miss_rows,
    overlap_rows,
    profile_name,
    profile_rows,
)
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS, V2Runtime

LOGGER = get_logger("recall_diagnosis.evaluate")

RUNS_TABLE = "recall_diagnosis_runs"
RUN_COLUMNS = (
    "run_id",
    "folds",
    "seconds",
    "process_max_rss_gb",
    *RUNTIME_COLUMNS,
    *DEVICE_COLUMNS,
    "git_commit",
    "finished_at_utc",
)
TABLES = {
    "recall_depth": DEPTH_COLUMNS,
    "recall_profiles": PROFILE_COLUMNS,
    "recall_overlap": OVERLAP_COLUMNS,
    "recall_slices": SLICE_COLUMNS,
    "recall_misses": MISS_COLUMNS,
}


@dataclass(frozen=True)
class DiagnosisRun:
    """What one run of part C works with.

    Attributes:
        paths: The inputs, the v2 state root and the configs.
        runtime: The v2 runtime of the process.
        preprocess: configs/preprocess.yaml.
        settings: configs/v2/recall_diagnosis.yaml.
        manifest: The fold manifest.
        stamp: The commit of the code.
        run_id: The run, e.g. "diagnosis-20261202T120000Z".
        script: The script (for the label-access record).
    """

    paths: RecallDiagnosisPaths
    runtime: V2Runtime
    preprocess: PreprocessConfig
    settings: RecallDiagnosisSettings
    manifest: FoldManifest
    stamp: RunStamp
    run_id: str
    script: str


def v1_quotas(paths: ProjectPaths) -> Quotas:
    """Channel -> its locked quota (configs/locks/, parsed by hmrec.locks)."""
    channels = load_channels_lock(paths.channels_lock_file).channels
    quotas = {channel: channels[channel].quota for channel in ALL_CHANNELS[:-1]}
    quotas[R6_CHANNEL] = load_twotower_lock(paths.twotower_lock_file).channel.quota
    return quotas


def diagnosis_scenarios(
    settings: RecallDiagnosisSettings, profiles: list[tuple[str, Quotas]]
) -> list[Scenario]:
    """Every ladder rung of every channel alone, then every union profile (with RRF)."""
    scenarios = [
        Scenario(depth_name(channel, cutoff), {channel: cutoff})
        for channel in ALL_CHANNELS
        for cutoff in settings.depth_ladders[channel]
    ]
    scenarios += [Scenario(profile_name(name), quotas, rrf=True) for name, quotas in profiles]
    return scenarios


def candidate_files(run: DiagnosisRun, fold: str) -> dict[str, Path]:
    """The six files of a D week, each checked against its record (sha256, cutoff).

    Raises:
        FileNotFoundError: If a channel has not finished.
        ValueError: If a file is not the recorded one or has another cutoff.
    """
    files: dict[str, Path] = {}
    for channel in ALL_CHANNELS:
        path = verified_step_file(run.paths, fold, channel)
        recorded = read_record(run.paths.diagnosis_record_file(fold, channel))["cutoff"]
        if recorded != str(run.settings.max_cutoffs[channel]):
            raise ValueError(
                f"{fold} {channel}: written at cutoff {recorded}, the settings say "
                f"{run.settings.max_cutoffs[channel]}"
            )
        files[channel] = path
    return files


def week_answers(
    run: DiagnosisRun, fold: Fold, transactions: pl.LazyFrame, catalog: pl.DataFrame
) -> DWeekAnswers:
    """The week's answers (read recorded first), checked against part B's query list."""
    paths = run.paths
    offset = load_queries_config(paths.queries_config_file).query_id_fold_offset
    answers = load_d_week_answers(
        transactions,
        catalog,
        fold,
        run.manifest,
        run.preprocess.day_zero,
        offset,
        paths.diagnosis_table_file(LABEL_ACCESS_TABLE),
        {"run_id": run.run_id, "script": run.script, "git_commit": run.stamp.git_commit},
    )
    generated_for = read_week_queries(paths, fold.name)
    if not generated_for.equals(answers.queries):
        raise ValueError(f"{fold.name}: the answers' queries are not part B's query list")
    return answers


def week_slices(
    run: DiagnosisRun,
    fold: Fold,
    answers: DWeekAnswers,
    transactions: pl.LazyFrame,
    articles: pl.DataFrame,
) -> WeekSlices:
    """The customer and label-article slices of a week, aligned with the measures."""
    settings, day_zero = run.settings, run.preprocess.day_zero
    pool_config = load_catalog_config(run.paths.catalog_config_file).active_pool
    labels = answers.labels
    users = user_history_slices(
        answers.queries, transactions, fold.anchor, day_zero, settings.recent_purchase_days
    )
    fresh = article_freshness_slices(
        labels, transactions, fold.anchor, day_zero, settings.new_article_days
    )
    pools = pool_membership_classes(
        labels, transactions, fold.anchor, day_zero, pool_config, settings.sale_window_days
    )
    relations = history_relation_classes(
        labels, answers.queries, articles, transactions, fold.anchor, day_zero
    )
    return WeekSlices(
        user_slice=users["user_slice"].to_numpy(),
        article_slice=fresh["article_slice"].to_numpy(),
        pool_class=pools["pool_class"].to_numpy(),
        history_relation=relations["history_relation"].to_numpy(),
    )


def measure_one_week(
    run: DiagnosisRun,
    fold_name: str,
    scenarios: list[Scenario],
    transactions: pl.LazyFrame,
    articles: pl.DataFrame,
) -> MeasuredWeek:
    """Steps 1-4 of the module docstring for one D week."""
    fold = run.manifest.get(fold_name)
    require_d_week(fold)
    files = candidate_files(run, fold.name)
    catalog = build_catalog(articles.lazy())
    answers = week_answers(run, fold, transactions, catalog)
    labels = answers.labels.sort("query_id", "article_idx")
    inputs = WeekInputs(
        fold=fold.name,
        query_ids=answers.queries["query_id"].to_numpy(),
        label_query_ids=labels["query_id"].to_numpy(),
        label_articles=labels["article_idx"].to_numpy(),
        candidate_files=files,
        max_cutoffs=run.settings.max_cutoffs,
    )
    settings = run.settings
    measures = measure_week(
        inputs, scenarios, (settings.rrf_k, settings.rrf_top), settings.query_chunk_size
    )
    slices = week_slices(run, fold, answers, transactions, articles)
    LOGGER.info(
        "%s: %d queries, %d labels measured",
        fold.name,
        inputs.query_ids.size,
        inputs.label_query_ids.size,
    )
    return MeasuredWeek(measures=measures, slices=slices)


def diagnosis_tables(
    weeks: list[MeasuredWeek], settings: RecallDiagnosisSettings, profiles: list[tuple[str, Quotas]]
) -> dict[str, list[dict[str, str]]]:
    """The five tables (rows) from the measured weeks."""
    maxima = settings.max_cutoffs
    return {
        "recall_depth": depth_rows(weeks, settings.depth_ladders),
        "recall_profiles": profile_rows(weeks, profiles, settings.rrf_top),
        "recall_overlap": overlap_rows(weeks, maxima),
        "recall_slices": customer_slice_rows(weeks, maxima) + article_slice_rows(weeks, maxima),
        "recall_misses": miss_rows(weeks),
    }


def run_diagnosis(run: DiagnosisRun) -> dict[str, Path]:
    """Measure D1-D4 and write the five tables once; record the run.

    Returns:
        Table name -> its file.

    Raises:
        FileExistsError: If a table exists already (they are written once).
        RuntimeError: If the true peak passed the memory line (after the run was recorded).
    """
    started = time.perf_counter()
    paths = run.paths
    targets = {name: paths.diagnosis_table_file(name) for name in TABLES}
    existing = [str(path) for path in targets.values() if path.exists()]
    if existing:
        raise FileExistsError(f"the tables of the diagnosis are written once; {existing} exist")
    for fold_name in run.settings.folds:
        require_d_week(run.manifest.get(fold_name))
    profiles = union_profiles(run.settings, v1_quotas(paths))
    scenarios = diagnosis_scenarios(run.settings, profiles)
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, run.preprocess)
    articles = (
        scan_processed_parquet(paths.articles_file, metadata, run.preprocess)
        .select("article_idx", "product_code", "product_type_no")
        .collect()
    )
    weeks = [
        measure_one_week(run, fold, scenarios, transactions, articles)
        for fold in run.settings.folds
    ]
    for name, rows in diagnosis_tables(weeks, run.settings, profiles).items():
        write_new_table(targets[name], TABLES[name], rows)
    record_run(run, time.perf_counter() - started)
    return targets


def record_run(run: DiagnosisRun, seconds: float) -> None:
    """Append the run's row (runtime, time, true peak); stop if the peak passed the line."""
    peak_gb = read_process_peak_memory().process_max_rss_gb
    row = {
        "run_id": run.run_id,
        "folds": " ".join(run.settings.folds),
        "seconds": repr(seconds),
        "process_max_rss_gb": repr(peak_gb),
        **run.runtime.columns(),
        **run.runtime.device_columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    append_row(run.paths.diagnosis_table_file(RUNS_TABLE), RUN_COLUMNS, row)
    if peak_gb > run.runtime.memory_limit_gb:
        raise RuntimeError(
            f"true peak {peak_gb:.2f} GB is above the memory line "
            f"{run.runtime.memory_limit_gb} GB of the runtime; the run stops for the user"
        )
