"""The curve job of the union search (v2-s2-m3, part A; docs/proposal.md §5.6; torch side).

One CPU job (scripts/v2_union_curve.py) on the search's state (scratch/s2m3-union):

  1. per D week: the label sets through hmrec.eval.d_week_labels (the read recorded FIRST in
     label_access_union.csv) and their slices; every channel's file of the stage-2 state,
     checked by its record; the week's pairs at the maximum cutoffs, kept on the local disk;
     and the pairs of v1's six channels at v1's quotas (the reference);
  2. the allocation's material (signatures and labels of all weeks), then the curve (the
     twelve-channel allocation to every maximum), and per budget the leave-one-out runs, the
     inclusion, the proposed union and the add-one-in runs (hmrec.union_search.inclusion);
  3. per week again: the RRF Recall@300 of every union reported, and the overlap of the
     channels at each budget's quotas (hmrec.union_search.rrf);
  4. the tables (hmrec.union_search.tables), written once into {state}/results/.

This is the only module of hmrec.union_search that reads label sets. Torch side.
"""

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hmrec.config import load_queries_config
from hmrec.data.catalog import build_catalog
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.d_week_labels import load_d_week_answers
from hmrec.eval.label_access import UNION_LABELS_PURPOSE
from hmrec.eval.slices import article_freshness_slices, user_history_slices
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.r6_search.records import part_table_file
from hmrec.recall.base import QUERY_ID
from hmrec.recall_diagnosis.records import read_week_queries, verified_step_file, write_new_table
from hmrec.recall_search.measure import WeekLabels, week_labels
from hmrec.recall_search.records import verified_output
from hmrec.union_search import tables
from hmrec.union_search.allocate import (
    AllocationPath,
    Bands,
    PathPoint,
    UnionValues,
    band_index,
    build_union_data,
    channel_bands,
    run_allocation,
    start_state,
    union_values,
)
from hmrec.union_search.context import UnionRun
from hmrec.union_search.inclusion import Allocations, Inclusion, add_one_in, include, proposed
from hmrec.union_search.pairs import WeekPairs, build_week_pairs, load_week_pairs, save_week_pairs
from hmrec.union_search.rrf import quota_vector, week_overlap, week_rrf_hits
from hmrec.union_search.settings import STEP_SOURCE, ChannelFile, Quotas
from hmrec.union_search.tables import WeekOverlap

LOGGER = get_logger("union_search.run")
LABEL_ACCESS = "label_access"  # label_access_union.csv


def week_answers(run: UnionRun, fold: str) -> WeekLabels:
    """The week's label sets (the read recorded first) and their slices, as arrays."""
    paths, preprocess = run.paths, run.preprocess
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    week = run.manifest.get(fold)
    answers = load_d_week_answers(
        transactions, catalog, week, run.manifest, preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
        part_table_file(paths, LABEL_ACCESS, "union"),
        {"run_id": run.run_id, "script": run.script, "git_commit": run.stamp.git_commit},
        purpose=UNION_LABELS_PURPOSE,
    )  # fmt: skip
    articles = article_freshness_slices(
        answers.labels, transactions, week.anchor, preprocess.day_zero,
        run.settings.new_article_days,
    )  # fmt: skip
    users = user_history_slices(
        answers.queries, transactions, week.anchor, preprocess.day_zero,
        run.settings.recent_purchase_days,
    )  # fmt: skip
    labels = week_labels(answers.queries, answers.labels, articles, users)
    queries = read_week_queries(run.stage2, fold)
    if not np.array_equal(np.sort(queries[QUERY_ID].to_numpy()), labels.query_ids):
        raise ValueError(f"{fold}: the stage-2 query list differs from the week's queries")
    return labels


def channel_path(run: UnionRun, fold: str, item: ChannelFile) -> Path:
    """A channel's file in the stage-2 state, after its sha256 was checked against its record."""
    if item.source == STEP_SOURCE:
        return verified_step_file(run.stage2, fold, item.name)
    return verified_output(run.stage2, fold, item.name)


def check_memory(run: UnionRun, what: str) -> None:
    """Stop if the process's true peak passed the memory line.

    Raises:
        RuntimeError: Above the line.
    """
    peak = read_process_peak_memory().process_max_rss_gb
    LOGGER.info("%s: true peak %.2f GB", what, peak)
    if peak > run.runtime.memory_limit_gb:
        raise RuntimeError(
            f"{what}: true peak {peak:.2f} GB is above the memory line "
            f"{run.runtime.memory_limit_gb} GB; the run stops for the user"
        )


def week_folder(run: UnionRun, fold: str) -> Path:
    """Where a week's pairs are kept between the allocation and the RRF pass."""
    return Path(run.settings.local_folder) / run.run_id / fold


def prepare_weeks(run: UnionRun) -> list[WeekPairs]:
    """Every week's pairs to the local disk; returns the reference's pairs of every week."""
    settings = run.settings
    references = []
    for fold in settings.folds:
        started = time.perf_counter()
        labels = week_answers(run, fold)
        files = {item.channel: channel_path(run, fold, item) for item in settings.channels}
        pairs = build_week_pairs(
            fold, files, settings.max_cutoffs(), labels, settings.query_chunk_size
        )
        save_week_pairs(pairs, week_folder(run, fold))
        LOGGER.info("%s: %d pairs in %.1f s", fold, pairs.n_pairs, time.perf_counter() - started)
        del pairs
        reference_files = {
            item.channel: channel_path(run, fold, item) for item in settings.reference_files
        }
        references.append(
            build_week_pairs(
                fold, reference_files, settings.reference_quotas, labels,
                settings.query_chunk_size,
            )
        )  # fmt: skip
        check_memory(run, f"{fold} pairs")
    return references


def stored_weeks(run: UnionRun) -> Iterator[WeekPairs]:
    """The weeks' pairs from the local disk, one at a time."""
    for fold in run.settings.folds:
        yield load_week_pairs(week_folder(run, fold), fold)


# ---------------------------------------------------------------- the allocations


@dataclass(frozen=True)
class Budget:
    """Everything of one budget."""

    budget: int
    main: PathPoint
    inclusions: list[Inclusion]
    dropped: tuple[str, ...]
    proposed: PathPoint | None
    added: list[tuple[str, PathPoint]]


def main_at(curve: AllocationPath, budget: int) -> PathPoint:
    """The curve's last point not above the budget.

    Raises:
        ValueError: If the start is above the budget.
    """
    below = [point for point in curve.points if point.candidates <= budget]
    if not below:
        raise ValueError(f"the start of the union is above the budget {budget}")
    return below[-1]


def allocate_all(run: UnionRun, allocations: Allocations, curve: AllocationPath) -> list[Budget]:
    """Per budget: the union, leave one out, inclusion, the proposed union, add one in."""
    budgets = []
    for budget in run.settings.budgets:
        main = main_at(curve, budget)
        inclusions = include(run.settings, allocations, main, budget)
        dropped, proposal = proposed(run.settings, allocations, inclusions, budget)
        added = add_one_in(run.settings, allocations, budget)
        budgets.append(Budget(budget, main, inclusions, dropped, proposal, added))
        LOGGER.info("budget %d: step %d, dropped %s", budget, main.step, list(dropped) or "none")
    return budgets


def reported_points(curve: AllocationPath, budgets: Sequence[Budget]) -> list[PathPoint]:
    """Every point whose RRF Recall@300 is reported."""
    points = list(curve.points)
    for item in budgets:
        points.extend(inc.without for inc in item.inclusions if inc.without is not None)
        points.extend([item.proposed] if item.proposed is not None else [])
        points.extend(point for _, point in item.added)
    return points


# ---------------------------------------------------------------- the RRF pass


def rrf_pass(
    run: UnionRun, points: Sequence[PathPoint], budgets: Sequence[Budget]
) -> tuple[dict[tuple[int, ...], tables.RrfValues], list[WeekOverlap]]:
    """RRF Recall@300 of every reported union, and the overlap at each budget's quotas.

    Returns:
        (quota key -> (pooled, weekly), one summed WeekOverlap per budget).
    """
    settings = run.settings
    channels = settings.channel_names
    keys = list(dict.fromkeys(tables.quota_key(channels, point.quotas) for point in points))
    vectors = [np.array(key, dtype=np.int64) for key in keys]
    sums = np.zeros((len(keys), len(settings.folds)), dtype=np.float64)
    queries = np.zeros(len(settings.folds), dtype=np.float64)
    overlaps: list[list[WeekOverlap]] = [[] for _ in budgets]
    rrf = (settings.rrf_k, settings.rrf_top)
    for position, pairs in enumerate(stored_weeks(run)):
        started = time.perf_counter()
        sums[:, position] = week_rrf_hits(pairs, vectors, rrf, settings.query_chunk_size)
        queries[position] = pairs.query_ids.size
        for item, parts in zip(budgets, overlaps, strict=True):
            vector = quota_vector(channels, item.main.quotas)
            parts.append(week_overlap(pairs, vector, settings.query_chunk_size))
        LOGGER.info(
            "%s: RRF of %d unions in %.1f s", pairs.fold, len(keys), time.perf_counter() - started
        )
        check_memory(run, f"{pairs.fold} RRF")
    values = {
        key: (float(sums[row].sum() / queries.sum()), tuple(float(v) for v in sums[row] / queries))
        for row, key in enumerate(keys)
    }
    return values, [tables.sum_overlaps(parts) for parts in overlaps]


def reference_values(
    run: UnionRun, references: Sequence[WeekPairs]
) -> tuple[Quotas, UnionValues, tables.RrfValues]:
    """v1's six channels at v1's quotas: every pair of their files within the quotas."""
    settings = run.settings
    channels = tuple(item.channel for item in settings.reference_files)
    quotas = dict(settings.reference_quotas)
    whole = Bands(
        channels=channels,
        step=settings.step,
        max_bands=np.ones(len(channels), dtype=np.int64),
        whole=np.ones(len(channels), dtype=bool),
        max_cutoffs=np.array([quotas[name] for name in channels], dtype=np.int64),
    )
    data = build_union_data(references, whole)
    state = start_state(data, band_index(data), channels)
    values = union_values(data, state.sig_covered, state.label_covered)
    vector = quota_vector(channels, quotas)
    rrf = (settings.rrf_k, settings.rrf_top)
    sums = np.array(
        [week_rrf_hits(pairs, [vector], rrf, settings.query_chunk_size)[0] for pairs in references]
    )
    counts = np.array([pairs.query_ids.size for pairs in references], dtype=np.float64)
    return (
        quotas,
        values,
        (float(sums.sum() / counts.sum()), tuple(float(v) for v in sums / counts)),
    )


# ---------------------------------------------------------------- the job


def run_curve(run: UnionRun) -> None:
    """Part A of the union search (see the module docstring)."""
    settings = run.settings
    references = prepare_weeks(run)
    bands = channel_bands(settings)
    data = build_union_data(stored_weeks(run), bands)
    check_memory(run, "signatures")
    index = band_index(data)
    curve = run_allocation(data, index, settings.channel_names)
    allocations = Allocations(data, index, settings.budgets)
    budgets = allocate_all(run, allocations, curve)
    rrf, overlaps = rrf_pass(run, reported_points(curve, budgets), budgets)
    reference = reference_values(run, references)
    write_tables(run, curve, budgets, (rrf, reference))
    write_overlaps(run, budgets, overlaps, int(data.query_week.size))


def write_table(
    run: UnionRun, name: str, columns: Sequence[str], rows: list[dict[str, str]]
) -> None:
    """One table of part A, written once into {state}/results/."""
    write_new_table(run.paths.diagnosis_table_file(name), columns, rows)


def proposed_rows(
    budgets: Sequence[Budget],
    rrf: dict[tuple[int, ...], tables.RrfValues],
    names: tuple[Sequence[str], Sequence[str]],
) -> list[dict[str, str]]:
    """union_proposed.csv: the union without the failed channels, per budget that has one."""
    channels, weeks = names
    rows = []
    for item in budgets:
        if item.proposed is not None:
            fields = tables.point_fields(item.proposed, rrf, channels, weeks)
            rows.append({"budget": str(item.budget), "dropped": " ".join(item.dropped), **fields})
    return rows


def write_tables(
    run: UnionRun,
    curve: AllocationPath,
    budgets: Sequence[Budget],
    measured: tuple[
        dict[tuple[int, ...], tables.RrfValues], tuple[Quotas, UnionValues, tables.RrfValues]
    ],
) -> None:
    """The curve, the budgets, leave one out, the proposed unions, add one in, the reference."""
    rrf, (quotas, values, reference_rrf) = measured
    settings = run.settings
    channels, weeks = settings.channel_names, settings.folds
    names = (channels, weeks)
    point_columns = tables.point_columns(channels, weeks)
    write_table(
        run,
        "union_curve",
        ("channel", *point_columns),
        tables.curve_rows(curve.points, rrf, channels, weeks),
    )
    write_table(run, "union_budgets", ("budget", *point_columns), [
        {"budget": str(item.budget), **tables.point_fields(item.main, rrf, channels, weeks)}
        for item in budgets
    ])  # fmt: skip
    write_table(run, "union_leave_one_out", tables.leave_one_out_columns(channels, weeks), [
        row for item in budgets for row in tables.leave_one_out_rows(
            item.budget, item.inclusions, settings.slice_channels, rrf, names)
    ])  # fmt: skip
    write_table(
        run,
        "union_proposed",
        ("budget", "dropped", *point_columns),
        proposed_rows(budgets, rrf, names),
    )
    write_table(run, "union_add_one_in", ("budget", "order", "added", *point_columns), [
        {"budget": str(item.budget), "order": str(order), "added": channel,
         **tables.point_fields(point, rrf, channels, weeks)}
        for item in budgets for order, (channel, point) in enumerate(item.added)
    ])  # fmt: skip
    reference_columns = ("name", *tables.quota_columns(channels), *tables.value_columns(weeks))
    write_table(run, "union_reference", reference_columns, [
        {"name": settings.reference_name, **tables.quota_fields(channels, quotas),
         **tables.value_fields(values, reference_rrf, weeks)}
    ])  # fmt: skip


def write_overlaps(
    run: UnionRun, budgets: Sequence[Budget], overlaps: Sequence[WeekOverlap], queries: int
) -> None:
    """union_overlap_pairs.csv (pooled over the weeks) and union_overlap_channels.csv."""
    channels = run.settings.channel_names
    pair_rows, channel_rows = [], []
    for item, overlap in zip(budgets, overlaps, strict=True):
        pair_rows.extend(tables.overlap_pair_rows(item.budget, "all", overlap, channels))
        channel_rows.extend(
            tables.overlap_channel_rows(item.budget, item.main.quotas, overlap, queries, channels)
        )
    write_table(run, "union_overlap_pairs", tables.OVERLAP_PAIR_COLUMNS, pair_rows)
    write_table(run, "union_overlap_channels", tables.OVERLAP_CHANNEL_COLUMNS, channel_rows)
