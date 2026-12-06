"""One week of v2-s3-m0: its sources, its table or samples, its measures (torch side, CPU).

docs/proposal.md §5.7. One CPU job per week (scripts/v2_prerank_week.py --weeks W --part W; up
to three side by side on stage 3's state, each writing only its own week's files and tables).
Each step runs in its own process and is skipped if its output's record exists.

A D week (D1-D4), its steps in order:

    r5_factors   R5 fitted again (hmrec.preranking.sources.fit_r5)
    r5_compare   the new fit against the frozen R5 candidates: r5_refit_{week}.csv
    r4_source    R4's seeds and kept neighbours
    lookups      the article, customer and affinity lookups
    samples      the week's labels (read recorded first); for each chunk of queries: the pairs
                 of the locked union, the RRF and R6 sums at the four depths (the RRF check of
                 the lock), the labels the union returns (the misses), the sample, and every
                 column of the table for the sampled rows only: prerank/{week}/samples/,
                 baseline_sums_{week}.csv, misses_{week}.csv

An F week (F1-F4), its steps in order:

    r12_vectors  R12's vectors from the continued chain (the chain job must have committed the
                 model that predicts the week)
    r4_source, lookups   as for a D week
    table        every pair of the union with every column, one part per chunk of queries:
                 prerank/{week}/table/ (no label is read)
    evaluate     the week's labels (read recorded first): the untrained baselines' sums from
                 the table (baseline_sums_{week}.csv) and, for a sample week, the samples drawn
                 from the table's parts (prerank/{week}/samples/)

Every step appends a row to prerank_generation_{week}.csv (rows, seconds, the true peak).
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from hmrec.config import load_features_config
from hmrec.csv_records import append_row
from hmrec.data.metadata import scan_processed_parquet
from hmrec.features.base import FoldData
from hmrec.frozen_candidates.lock import RecallLock
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.preranking.answers import WeekAnswers, miss_classes, week_answers
from hmrec.preranking.columns import QUERY_ID, check_frame
from hmrec.preranking.context import CATEGORY_CODES_KEY, PrerankRun
from hmrec.preranking.lookups import (
    AFFINITY_FILES,
    WeekLookups,
    article_values,
    r11_config,
    read_category_codes,
    week_lookups,
)
from hmrec.preranking.measure import (
    MISS_COLUMNS,
    R5_REFIT_COLUMNS,
    SUM_COLUMNS,
    WeekSums,
    add_chunk,
    miss_rows,
    query_table,
    start_sums,
    sum_rows,
    with_flags,
)
from hmrec.preranking.pairs import base_columns, channel_rows, union_rows
from hmrec.preranking.r4_source import NEIGHBORS_FILE, SEEDS_FILE, week_similarity
from hmrec.preranking.samples import label_flags, sample_rows
from hmrec.preranking.sources import (
    R4_SOURCE,
    build_r4_source,
    build_r12_vectors,
    fit_r5,
    r5_compare,
    r5_factors,
    r6_vectors,
    r12_vectors,
    stage_folder,
    week_queries,
)
from hmrec.preranking.steps import week_steps
from hmrec.preranking.table import (
    NO_ROWS,
    DotCheck,
    WeekSources,
    dot_check,
    table_rows,
    with_r6_dot,
)
from hmrec.r6_search.records import (
    commit_folder,
    output_is_done,
    output_record,
    part_table_file,
    verified_folder,
)
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.union_search.parts import chunk_count, part_files, part_name
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS

LOGGER = get_logger("preranking.week")
GENERATION_TABLE, SUMS_TABLE, MISSES_TABLE = "prerank_generation", "baseline_sums", "misses"
R5_REFIT_TABLE = "r5_refit"
GENERATION_COLUMNS = (
    "run_id", "week", "step", "rows", "queries", "seconds", "rows_per_second", "bytes",
    "process_max_rss_gb", "detail", *RUNTIME_COLUMNS, *DEVICE_COLUMNS, "git_commit",
    "finished_at_utc",
)  # fmt: skip
LOOKUPS, TABLE, SAMPLES = "lookups", "table", "samples"
R6, R5 = "r6_twotower", "r5_wals"


@dataclass(frozen=True)
class StepResult:
    """What a step did: rows, queries, bytes written and a short detail for its row."""

    rows: int
    queries: int
    bytes: int
    detail: str


def output_of(run: PrerankRun, week: str, step: str) -> Path | None:
    """The folder a step commits (None for r5_compare, which writes a table)."""
    if step == "r5_compare":
        return None
    return run.paths.prerank_output_dir(week, step if step != "evaluate" else SAMPLES)


def step_is_done(run: PrerankRun, week: str, step: str) -> bool:
    """True if the step's output (its record, or its table) exists."""
    if step == "r5_compare":
        return part_table_file(run.paths, R5_REFIT_TABLE, week).exists()
    if step == "evaluate":
        return part_table_file(run.paths, SUMS_TABLE, week).exists()
    folder = output_of(run, week, step)
    return folder is not None and output_is_done(folder)


def folder_bytes(folder: Path) -> int:
    """The bytes of the files of a committed folder."""
    return sum(file.stat().st_size for file in folder.iterdir() if file.is_file())


# ---------------------------------------------------------------- sources and lookups


def fold_data(run: PrerankRun, week: str) -> FoldData:
    """The inputs v1's feature functions read, as of the week's anchor (the week's queries)."""
    paths, preprocess = run.paths, run.preprocess
    metadata = paths.processed_metadata_file
    fold = run.manifest.get(week)
    return FoldData(
        fold=week, anchor=fold.anchor, day_zero=preprocess.day_zero,
        transactions=scan_processed_parquet(paths.transactions_file, metadata, preprocess),
        customers=scan_processed_parquet(paths.customers_file, metadata, preprocess).collect(),
        articles=scan_processed_parquet(paths.articles_file, metadata, preprocess).collect(),
        queries=week_queries(run, week).select(QUERY_ID, "customer_idx"),
    )  # fmt: skip


def lookups_step(run: PrerankRun, week: str) -> StepResult:
    """The week's lookups, committed to prerank/{week}/lookups/."""
    data = fold_data(run, week)
    config = load_features_config(run.paths.features_config_file)
    codes = read_category_codes(run.paths.inputs_file(CATEGORY_CODES_KEY))
    lookups = week_lookups(data, config, codes, r11_config(run.lock.not_candidates or {}))
    staged = stage_folder(run, LOOKUPS)
    lookups.articles.write_parquet(staged / "articles.parquet")
    lookups.customers.write_parquet(staged / "customers.parquet")
    lookups.year_lines.write_parquet(staged / "year_lines.parquet")
    for field, name in AFFINITY_FILES.items():
        lookups.affinity[field].write_parquet(staged / f"{name}.parquet")
    target = run.paths.prerank_output_dir(week, LOOKUPS)
    commit_folder(
        staged,
        target,
        {
            "fold": week,
            "articles": lookups.articles.height,
            "customers": lookups.customers.height,
            "run_id": run.run_id,
        },
    )
    return StepResult(lookups.articles.height, lookups.customers.height, folder_bytes(target), "")


def read_lookups(run: PrerankRun, week: str) -> WeekLookups:
    """The week's committed lookups (every file checked against its record)."""
    folder = verified_folder(run.paths.prerank_output_dir(week, LOOKUPS))
    affinity = {field: pl.read_parquet(folder / f"{name}.parquet")
                for field, name in AFFINITY_FILES.items()}  # fmt: skip
    return WeekLookups(pl.read_parquet(folder / "articles.parquet"),
                       pl.read_parquet(folder / "customers.parquet"), affinity,
                       pl.read_parquet(folder / "year_lines.parquet"))  # fmt: skip


def week_sources(run: PrerankRun, week: str) -> WeekSources:
    """Everything the week's rows are computed from, each read after its record is checked."""
    r4 = run.paths.prerank_output_dir(week, R4_SOURCE)
    record = output_record(verified_folder(r4))
    n_articles = int(record["n_articles"])
    neighbors = pl.read_parquet(r4 / NEIGHBORS_FILE)
    paths, preprocess = run.paths, run.preprocess
    articles = scan_processed_parquet(paths.articles_file, paths.processed_metadata_file,
                                      preprocess).collect()  # fmt: skip
    return WeekSources(
        queries=week_queries(run, week).select(QUERY_ID, "customer_idx"),
        lookups=read_lookups(run, week), values=article_values(articles),
        r6=r6_vectors(run, week), r5=r5_factors(run, week), r12=r12_vectors(run, week),
        r4_seeds=pl.read_parquet(r4 / SEEDS_FILE),
        r4_similarity=week_similarity(neighbors, n_articles), n_articles=n_articles,
    )  # fmt: skip


# ---------------------------------------------------------------- the pairs of a chunk


def channel_folders(run: PrerankRun, week: str) -> dict[str, list[Path]]:
    """Each locked channel's parts of the week (its folder checked once), in the lock's order.

    Raises:
        ValueError: If the channels do not have the same number of parts.
    """
    folders = {channel: part_files(verified_folder(run.candidates.search_week_dir(week) / channel))
               for channel in run.lock.quotas}  # fmt: skip
    counts = {len(parts) for parts in folders.values()}
    queries = week_queries(run, week).height
    if counts != {chunk_count(queries, run.settings.query_chunk_size)}:
        raise ValueError(f"{week}: the channels' parts {counts} do not cover {queries} queries")
    return folders


def chunk_pairs(
    lock: RecallLock, folders: dict[str, list[Path]], chunk: int, k: int
) -> pl.DataFrame:
    """The base rows of chunk `chunk`: the union of its six parts with depth and the RRF score."""
    parts = {channel: channel_rows(files[chunk], channel) for channel, files in folders.items()}
    return base_columns(union_rows(parts), list(lock.quotas), lock.depths, k)


def write_part(frame: pl.DataFrame, folder: Path, chunk: int) -> None:
    """Write one part into the staging folder."""
    frame.write_parquet(folder / part_name(chunk))


def check_dots(week: str, checks: dict[str, DotCheck], tolerance: float, with_r5: bool) -> str:
    """Fail if R6's dot (and R5's, if its factors made the candidates) is off its score.

    Raises:
        ValueError: If a checked dot differs from the channel's score beyond the tolerance.
    """
    checked = [R6, R5] if with_r5 else [R6]
    for channel in checked:
        if checks[channel].max_difference > tolerance:
            raise ValueError(f"{week} {channel}: a dot differs from its score by "
                             f"{checks[channel].max_difference} (> {tolerance})")  # fmt: skip
    return "; ".join(
        f"{channel} dot: {check.rows} rows, {check.differing} not bit-equal, "
        f"max {check.max_difference:.3g}"
        for channel, check in checks.items()
    )  # fmt: skip


def table_step(run: PrerankRun, week: str) -> StepResult:
    """Every pair of an F week with every column, one part per chunk (no label is read)."""
    sources = week_sources(run, week)
    folders = channel_folders(run, week)
    staged = stage_folder(run, TABLE)
    checks = {R6: NO_ROWS, R5: NO_ROWS}
    rows = 0
    for chunk in range(len(folders[R6])):
        pairs = chunk_pairs(run.lock, folders, chunk, run.settings.measures.rrf_k)
        table = table_rows(pairs, sources, run.columns, run.settings.pair_chunk_size)
        checks = {R6: checks[R6] + dot_check(table, R6, "tt_dot"),
                  R5: checks[R5] + dot_check(table, R5, "wals_dot")}  # fmt: skip
        write_part(table, staged, chunk)
        rows += table.height
    detail = check_dots(week, checks, run.settings.dot_relative_tolerance, with_r5=True)
    target = run.paths.prerank_output_dir(week, TABLE)
    commit_folder(staged, target, {"fold": week, "rows": rows, "parts": len(folders[R6]),
                                   "dot_checks": detail, "run_id": run.run_id})  # fmt: skip
    return StepResult(rows, sources.queries.height, folder_bytes(target), detail)


def write_sums(run: PrerankRun, week: str, sums: WeekSums, answers: WeekAnswers | None) -> None:
    """Write baseline_sums_{week}.csv and, for a D week, misses_{week}.csv (each once)."""
    paths = run.paths
    write_new_table(part_table_file(paths, SUMS_TABLE, week), SUM_COLUMNS, sum_rows(week, sums))
    if answers is not None:
        rows = miss_rows(week, miss_classes(run, week, answers), sums)
        write_new_table(part_table_file(paths, MISSES_TABLE, week), MISS_COLUMNS, rows)


def d_chunk(
    run: PrerankRun, pairs: pl.DataFrame, answers: WeekAnswers, setup: tuple[WeekSums, WeekSources]
) -> pl.DataFrame:
    """A D chunk: add all its pairs to the sums, then draw its sample (keys and base columns).

    Args:
        run: The run.
        pairs: The chunk's base rows (every pair of the union).
        answers: The week's answers.
        setup: (the week's sums, the week's sources: R6's vectors give the R6 order's key).
    """
    settings = run.settings
    sums, sources = setup
    measured = with_r6_dot(pairs, sources, settings.pair_chunk_size)
    flagged = with_flags(measured, answers.labels, query_table(answers.labels))
    add_chunk(sums, flagged, run.lock.depths, settings.measures.ks, settings.measures.rrf_k)
    is_label = label_flags(pairs[QUERY_ID].to_numpy(), pairs["article_idx"].to_numpy(),
                           answers.labels)  # fmt: skip
    sampling = settings.sampling
    return sample_rows(pairs, is_label, sampling.seed, sampling.negatives_per_positive)


def samples_step(run: PrerankRun, week: str) -> StepResult:
    """A D week's measures, misses and samples (the sampled rows get every column)."""
    answers = week_answers(run, week)
    sources = week_sources(run, week)
    folders = channel_folders(run, week)
    staged = stage_folder(run, SAMPLES)
    sums, checks, rows = start_sums(answers.labels), {R6: NO_ROWS, R5: NO_ROWS}, 0
    extra = ["label", "draw", "query_positives"]
    for chunk in range(len(folders[R6])):
        pairs = chunk_pairs(run.lock, folders, chunk, run.settings.measures.rrf_k)
        drawn = d_chunk(run, pairs, answers, (sums, sources))
        table = table_rows(drawn.drop(extra), sources, run.columns, run.settings.pair_chunk_size)
        sample = pl.concat([table, drawn.select(extra)], how="horizontal")
        check_frame(sample, run.columns.sample_schema(), "a part of the samples")
        checks = {R6: checks[R6] + dot_check(table, R6, "tt_dot"),
                  R5: checks[R5] + dot_check(table, R5, "wals_dot")}  # fmt: skip
        write_part(sample, staged, chunk)
        rows += sample.height
    # The D weeks' R5 factors are a new fit: their dot is reported against the frozen score,
    # not checked (r5_compare says how the fit differs).
    detail = check_dots(week, checks, run.settings.dot_relative_tolerance, with_r5=False)
    write_sums(run, week, sums, answers)
    target = run.paths.prerank_output_dir(week, SAMPLES)
    commit_folder(staged, target, {"fold": week, "rows": rows, "parts": len(folders[R6]),
                                   "dot_checks": detail, "run_id": run.run_id,
                                   "sampling": vars(run.settings.sampling)})  # fmt: skip
    return StepResult(rows, answers.labels.query_ids.size, folder_bytes(target), detail)


MEASURE_COLUMNS = (QUERY_ID, "article_idx", "depth", "pop_rank", "rep_rank", "sib_rank",
                   "wals_rank", "tt_rank", "r7_rank", "tt_dot")  # fmt: skip


def evaluate_step(run: PrerankRun, week: str) -> StepResult:
    """An F week's baseline sums from its table and, for a sample week, its samples."""
    answers = week_answers(run, week)
    table = verified_folder(run.paths.prerank_output_dir(week, TABLE))
    sums, queries = start_sums(answers.labels), query_table(answers.labels)
    sampling = run.settings.sampling
    sampled = week in run.settings.sample_weeks
    staged = stage_folder(run, SAMPLES) if sampled else None
    rows = 0
    for chunk, part in enumerate(part_files(table)):
        frame = pl.read_parquet(part)
        flagged = with_flags(frame.select(MEASURE_COLUMNS), answers.labels, queries)
        add_chunk(sums, flagged, run.lock.depths, run.settings.measures.ks,
                  run.settings.measures.rrf_k)  # fmt: skip
        if staged is not None:
            is_label = label_flags(frame[QUERY_ID].to_numpy(), frame["article_idx"].to_numpy(),
                                   answers.labels)  # fmt: skip
            sample = sample_rows(frame, is_label, sampling.seed, sampling.negatives_per_positive)
            check_frame(sample, run.columns.sample_schema(), "a part of the samples")
            write_part(sample, staged, chunk)
            rows += sample.height
    write_sums(run, week, sums, None)
    if staged is None:
        return StepResult(0, answers.labels.query_ids.size, 0, "baselines only")
    target = run.paths.prerank_output_dir(week, SAMPLES)
    commit_folder(staged, target, {"fold": week, "rows": rows, "run_id": run.run_id,
                                   "sampling": vars(sampling)})  # fmt: skip
    return StepResult(rows, answers.labels.query_ids.size, folder_bytes(target), "")


def r5_factors_step(run: PrerankRun, week: str) -> StepResult:
    """R5 fitted again on a D week."""
    target, fields = fit_r5(run, week)
    return StepResult(
        int(str(fields["items"])), int(str(fields["users"])), folder_bytes(target), ""
    )


def r5_compare_step(run: PrerankRun, week: str) -> StepResult:
    """The new R5 fit against the week's frozen R5 candidates: r5_refit_{week}.csv."""
    row = r5_compare(run, week)
    write_new_table(part_table_file(run.paths, R5_REFIT_TABLE, week), R5_REFIT_COLUMNS, [row])
    detail = (f"{row['queries_list_differs']} of {row['queries']} lists differ; "
              f"{row['rows_score_differs']} scores differ")  # fmt: skip
    return StepResult(int(row["stored_rows"]), int(row["queries"]), 0, detail)


def r4_source_step(run: PrerankRun, week: str) -> StepResult:
    """R4's seeds and kept neighbours of the week."""
    target, fields = build_r4_source(run, week)
    rows = int(str(fields["neighbors"]))
    return StepResult(rows, int(str(fields["seeds"])), folder_bytes(target), "")


def r12_vectors_step(run: PrerankRun, week: str) -> StepResult:
    """R12's vectors of an F week."""
    target, fields = build_r12_vectors(run, week)
    return StepResult(int(str(fields["users"])), int(str(fields["users"])),
                      folder_bytes(target), str(fields["model"]))  # fmt: skip


STEPS: dict[str, Callable[[PrerankRun, str], StepResult]] = {
    "r5_factors": r5_factors_step, "r5_compare": r5_compare_step, "r4_source": r4_source_step,
    "lookups": lookups_step, "samples": samples_step, "r12_vectors": r12_vectors_step,
    "table": table_step, "evaluate": evaluate_step,
}  # fmt: skip


def generation_row(
    run: PrerankRun, week: str, step: str, result: StepResult, seconds: float
) -> dict[str, str]:
    """One row of prerank_generation_{week}.csv."""
    peak = read_process_peak_memory().process_max_rss_gb
    return {
        "run_id": run.run_id, "week": week, "step": step, "rows": str(result.rows),
        "queries": str(result.queries), "seconds": repr(seconds),
        "rows_per_second": repr(result.rows / seconds if seconds > 0 else 0.0),
        "bytes": str(result.bytes), "process_max_rss_gb": repr(peak), "detail": result.detail,
        **run.runtime.columns(), **run.runtime.device_columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip


def run_step(run: PrerankRun, week: str, step: str) -> None:
    """Run one step of the week unless its output exists, and record it.

    Raises:
        ValueError: If the step is not a step of the week.
    """
    steps = week_steps(run.settings, week)
    if step not in steps:
        raise ValueError(f"{step} is not a step of {week}: {steps}")
    if step_is_done(run, week, step):
        LOGGER.info("%s %s: done before, skipped", week, step)
        return
    started = time.perf_counter()
    result = STEPS[step](run, week)
    seconds = time.perf_counter() - started
    row = generation_row(run, week, step, result, seconds)
    append_row(part_table_file(run.paths, GENERATION_TABLE, week), GENERATION_COLUMNS, row)
    LOGGER.info("%s %s: %d rows in %.1f s (%s)", week, step, result.rows, seconds, result.detail)
