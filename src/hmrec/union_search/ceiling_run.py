"""The tables job of part A's second run (v2-s2-m3; docs/proposal.md §5.6; torch side).

One CPU job (scripts/v2_ceiling_tables.py) on the second run's state, after the four week jobs:

  1. Table 1 from the weeks' sums (hmrec.union_search.channel_table): each channel alone at
     every K, its coverage and MAP@12, the pools, the check values, R2's and R3's gain, and R5's
     old file against its new fit. The user's gates come here, before any allocation: a check
     value not equal to four decimals (R5, R6 and R12 exempt) or R5 moved by 2% or more stops
     the run (channel_table.gate_failures).
  2. The allocation's material of the four weeks (each checked by its record) merged, then the
     curve: R2 and R3 whole at their cap, every other channel from 0 to the ceiling, stopping
     at its first step above 1,500 candidates per query; read at every budget. At each decided
     budget: leave one out, the inclusion of R7-R12 (the first run's rule), the proposed union,
     add one in. Table 2: R6 and R12 alone at K = B, every channel but R6 allocated to B, the
     curve at B.
  3. Per week: the label sets (the read recorded FIRST in label_access_tables.csv), the
     reference (v1's six channels at v1's quotas from their frozen files), then ONE pass over
     the chunks for the RRF Recall@300 of the unions it is reported for (the reference, the
     budgets, the proposed unions, add one in, Table 2's allocations) and the overlap of the
     curve's and the proposed unions at the decided budgets. A channel alone keeps its own
     order under RRF, so its RRF Recall@300 is its recall@300 of Table 1.
  4. The tables, written once into {state}/results/.

Torch side (the RRF order); no lightgbm.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.r6_search.records import part_table_file, verified_folder
from hmrec.recall_diagnosis.records import verified_step_file, write_new_table
from hmrec.union_search import channel_table, tables
from hmrec.union_search.allocate import (
    AllocationPath,
    PathPoint,
    UnionData,
    UnionValues,
    band_index,
    channel_bands,
    quota_values,
    run_allocation,
    union_data_from_material,
)
from hmrec.union_search.ceiling_context import CeilingRun
from hmrec.union_search.ceiling_measure import (
    ONCE_TABLE,
    REFIT_TABLE,
    SUMS_TABLE,
    ceiling_answers,
    depth_rows,
)
from hmrec.union_search.ceiling_settings import GENERATION_TABLE
from hmrec.union_search.ceiling_tables import (
    ALL,
    ALONE,
    CHANNEL_COLUMNS,
    REACH_COLUMNS,
    WITHOUT,
    RrfTable,
    SingleRow,
    channel_rows,
    curve_columns,
    curve_rows,
    reach_rows,
    single_columns,
    single_rows,
)
from hmrec.union_search.context import UnionRun
from hmrec.union_search.inclusion import Allocations, Inclusion, add_one_in, include, proposed
from hmrec.union_search.material import load_material
from hmrec.union_search.pairs import (
    ChannelRows,
    WeekPairs,
    build_week_pairs,
    chunk_labels,
    pairs_from_rows,
)
from hmrec.union_search.parts import chunk_count, chunk_rows, read_part_rows
from hmrec.union_search.rrf import quota_vector, week_overlap, week_rrf_hits
from hmrec.union_search.run import main_at, reference_values
from hmrec.union_search.settings import Quotas
from hmrec.union_search.tables import WeekOverlap, sum_overlaps

LOGGER = get_logger("union_search.ceiling_run")
CURVE, PROPOSED = "curve", "proposed"


def check_memory(run: CeilingRun, what: str) -> None:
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


def write_table(
    run: CeilingRun, name: str, columns: Sequence[str], rows: list[dict[str, str]]
) -> None:
    """One table of the second run, written once into {state}/results/."""
    write_new_table(run.paths.diagnosis_table_file(name), columns, rows)


# ---------------------------------------------------------------- Table 1


def channel_tables(run: CeilingRun) -> dict[str, dict[int, list[channel_table.WeekSums]]]:
    """Table 1 and its companions, written; returns the weeks' sums (channel -> K -> weeks)."""
    ceiling, paths = run.ceiling, run.paths
    sums = {
        fold: channel_table.read_table(part_table_file(paths, SUMS_TABLE, fold))
        for fold in ceiling.folds
    }
    weekly = channel_table.read_week_sums(sums)
    recall_rows: list[dict[str, str]] = []
    coverage_rows: list[dict[str, str]] = []
    pool_rows: list[dict[str, str]] = []
    for fold in ceiling.folds:
        generation = channel_table.read_table(part_table_file(paths, GENERATION_TABLE, fold))
        pool_rows.extend(channel_table.pool_rows(generation))
    once = {
        fold: channel_table.read_table(part_table_file(paths, ONCE_TABLE, fold))
        for fold in ceiling.folds
    }
    for channel in ceiling.channel_names:
        recall_rows.extend(channel_table.recall_rows(channel, ceiling.k_grid, weekly[channel]))
        weeks = [row for fold in ceiling.folds for row in once[fold] if row["channel"] == channel]
        coverage_rows.extend(channel_table.coverage_rows(channel, weeks))
    write_table(run, "channel_recall_at_k", channel_table.RECALL_COLUMNS, recall_rows)
    write_table(run, "channel_coverage", channel_table.COVERAGE_COLUMNS, coverage_rows)
    write_table(run, "channel_pools", channel_table.POOL_COLUMNS, pool_rows)
    checks = channel_table.check_rows(recall_rows, ceiling.check_values)
    write_table(run, "channel_checks", channel_table.CHECK_COLUMNS, checks)
    gains = channel_table.whole_gain_rows(
        recall_rows, ceiling.whole, ceiling.k_grid, ceiling.whole_gain_flag
    )
    write_table(run, "channel_whole_gain", channel_table.WHOLE_GAIN_COLUMNS, gains)
    refit_weeks = {
        fold: channel_table.read_table(part_table_file(paths, REFIT_TABLE, fold))
        for fold in ceiling.folds
    }
    refits = channel_table.refit_rows(refit_weeks, ceiling.refit_max_relative)
    write_table(run, "ceiling_refit", channel_table.REFIT_COLUMNS, refits)
    failures = channel_table.gate_failures(checks, ceiling.check_exempt, refits)
    if failures:
        # The user's gates (configs/v2/union_ceiling.yaml): Table 1 and the checks are written;
        # nothing of the union is computed.
        raise RuntimeError(f"the run stops before the allocation: {'; '.join(failures)}")
    return weekly


# ---------------------------------------------------------------- the allocations


def load_union_data(run: CeilingRun) -> UnionData:
    """The four weeks' material (each folder checked against its record), merged."""
    bands = channel_bands(run.allocation)
    weeks = (
        load_material(verified_folder(run.paths.ceiling_material_dir(fold)), fold, bands)
        for fold in run.ceiling.folds
    )
    data = union_data_from_material(weeks, bands)
    LOGGER.info(
        "material: %d signatures, %d labels", data.sig_bands.shape[0], data.label_bands.shape[0]
    )
    return data


@dataclass(frozen=True)
class Decided:
    """Everything of one decided budget (as the first run's run.Budget)."""

    budget: int
    main: PathPoint
    inclusions: list[Inclusion]
    dropped: tuple[str, ...]
    proposed: PathPoint | None
    added: list[tuple[str, PathPoint]]


def decide(run: CeilingRun, allocations: Allocations, curve: AllocationPath) -> list[Decided]:
    """Per decided budget: the union, leave one out, inclusion, the proposed union, add one in."""
    settings = run.allocation
    decided = []
    for budget in run.ceiling.decided_budgets:
        main = main_at(curve, budget)
        inclusions = include(settings, allocations, main, budget)
        dropped, proposal = proposed(settings, allocations, inclusions, budget)
        added = add_one_in(settings, allocations, budget)
        decided.append(Decided(budget, main, inclusions, dropped, proposal, added))
        LOGGER.info("budget %d: step %d, dropped %s", budget, main.step, list(dropped) or "none")
    return decided


def require_point(point: PathPoint | None, what: str) -> PathPoint:
    """A point read at a budget.

    Raises:
        ValueError: If the allocation's start is above the budget.
    """
    if point is None or point.values is None:
        raise ValueError(f"{what}: the allocation's start is above the budget")
    return point


def single_points(
    run: CeilingRun, allocations: Allocations, curve: AllocationPath
) -> list[tuple[int, str, str, PathPoint | Quotas]]:
    """Table 2's unions: (budget, kind, channel, the allocation's point or the alone quotas)."""
    ceiling = run.ceiling
    others = [name for name in ceiling.channel_names if name != ceiling.without]
    unions: list[tuple[int, str, str, PathPoint | Quotas]] = []
    for budget in ceiling.single_budgets:
        unions.extend((budget, ALONE, name, {name: budget}) for name in ceiling.alone)
        without = require_point(allocations.at(others, budget), f"without R6 at {budget}")
        unions.append((budget, WITHOUT, ceiling.without, without))
        unions.append((budget, ALL, "", main_at(curve, budget)))
    return unions


# ---------------------------------------------------------------- the RRF pass


@dataclass(frozen=True)
class Measured:
    """What the RRF pass measured."""

    rrf: RrfTable
    overlaps: dict[tuple[int, str], WeekOverlap]
    reference: tuple[Quotas, UnionValues, tables.RrfValues]
    queries: int


def rrf_depths(run: CeilingRun, quota_sets: Sequence[Quotas]) -> dict[str, int]:
    """Each channel's deepest quota over the unions of the pass (0 if none holds it)."""
    return {
        channel: max((quotas.get(channel, 0) for quotas in quota_sets), default=0)
        for channel in run.ceiling.channel_names
    }


def chunk_rows_of(
    run: CeilingRun, fold: str, chunk: int, depths: dict[str, int], chunk_ids: np.ndarray
) -> dict[str, ChannelRows]:
    """Every channel's rows of one chunk within its depth of the pass (in the union's order)."""
    rows = {}
    for channel in run.ceiling.channel_names:
        depth = depths[channel]
        if depth == 0:
            empty = np.zeros(0, dtype=np.int32)
            rows[channel] = ChannelRows(empty, empty, np.zeros(0, dtype=np.int16))
            continue
        folder = run.paths.ceiling_channel_dir(fold, channel)
        rows[channel] = depth_rows(read_part_rows(folder, chunk, depth, chunk_ids), depth)
    return rows


def as_union_run(run: CeilingRun) -> UnionRun:
    """The run as the first run's context, for its reference code.

    The reference code reads only the stage-2 state's frozen files and the first run's
    reference settings (run.union).
    """
    return UnionRun(
        paths=run.paths, stage2=run.stage2, base=run.base, runtime=run.runtime,
        preprocess=run.preprocess, settings=run.union, manifest=run.manifest, stamp=run.stamp,
        run_id=run.run_id, script=run.script,
    )  # fmt: skip


def week_pass(
    run: CeilingRun,
    fold: str,
    unions: tuple[list[np.ndarray], list[np.ndarray]],
    depths: dict[str, int],
) -> tuple[np.ndarray, list[WeekOverlap], int, WeekPairs]:
    """One week: (RRF hit sums per union, overlaps, queries, the reference's pairs)."""
    rrf_vectors, overlap_vectors = unions
    labels = ceiling_answers(run, fold, "tables")
    union = run.union
    files = {
        item.channel: verified_step_file(run.stage2, fold, item.name)
        for item in union.reference_files
    }
    reference = build_week_pairs(
        fold, files, union.reference_quotas, labels, run.ceiling.query_chunk_size
    )
    size = run.ceiling.query_chunk_size
    sums = np.zeros(len(rrf_vectors), dtype=np.float64)
    overlaps: list[list[WeekOverlap]] = [[] for _ in overlap_vectors]
    rrf = (union.rrf_k, union.rrf_top)
    for chunk in range(chunk_count(labels.query_ids.size, size)):
        first, last = chunk_rows(labels.query_ids.size, size, chunk)
        rows = chunk_rows_of(run, fold, chunk, depths, labels.query_ids[first:last])
        pairs = pairs_from_rows(fold, rows, chunk_labels(labels, first, last), max(last - first, 1))
        sums += week_rrf_hits(pairs, rrf_vectors, rrf, size)
        for parts, vector in zip(overlaps, overlap_vectors, strict=True):
            parts.append(week_overlap(pairs, vector, size))
    return sums, [sum_overlaps(parts) for parts in overlaps], int(labels.query_ids.size), reference


def rrf_pass(
    run: CeilingRun, rrf_unions: Sequence[Quotas], overlap_unions: Sequence[tuple[int, str, Quotas]]
) -> Measured:
    """The RRF Recall@300 of every union given, the overlaps, and the reference (4 weeks)."""
    channels = run.ceiling.channel_names
    keys = list(dict.fromkeys(tables.quota_key(channels, quotas) for quotas in rrf_unions))
    rrf_vectors = [np.array(key, dtype=np.int64) for key in keys]
    overlap_vectors = [quota_vector(channels, quotas) for _, _, quotas in overlap_unions]
    depths = rrf_depths(run, [*rrf_unions, *(quotas for _, _, quotas in overlap_unions)])
    weeks = len(run.ceiling.folds)
    sums = np.zeros((len(keys), weeks), dtype=np.float64)
    queries = np.zeros(weeks, dtype=np.float64)
    overlap_parts: list[list[WeekOverlap]] = [[] for _ in overlap_unions]
    references = []
    for position, fold in enumerate(run.ceiling.folds):
        started = time.perf_counter()
        week_sums, overlaps, n_queries, reference = week_pass(
            run, fold, (rrf_vectors, overlap_vectors), depths
        )
        sums[:, position] = week_sums
        queries[position] = n_queries
        for parts, overlap in zip(overlap_parts, overlaps, strict=True):
            parts.append(overlap)
        references.append(reference)
        LOGGER.info(
            "%s: RRF of %d unions in %.1f s", fold, len(keys), time.perf_counter() - started
        )
        check_memory(run, f"{fold} RRF")
    rrf = RrfTable({
        key: (float(sums[row].sum() / queries.sum()), tuple(float(v) for v in sums[row] / queries))
        for row, key in enumerate(keys)
    })  # fmt: skip
    overlaps_by_union = {
        (budget, kind): sum_overlaps(parts)
        for (budget, kind, _), parts in zip(overlap_unions, overlap_parts, strict=True)
    }
    reference_measured = reference_values(as_union_run(run), references)
    return Measured(rrf, overlaps_by_union, reference_measured, int(queries.sum()))


# ---------------------------------------------------------------- the job


def alone_recall(
    weekly: dict[str, dict[int, list[channel_table.WeekSums]]], channel: str, k: int
) -> tables.RrfValues:
    """A channel's recall@K from the weeks' sums, pooled and per week (never blanked).

    Table 1 leaves a week's cell empty where the channel is exhausted; the value is still its
    recall at that K (the top min(K, rows)), which is what a union of the channel alone holds.
    """
    weeks = weekly[channel][k]
    pooled = sum(week.sums["recall_sum"] for week in weeks) / sum(
        week.sums["queries"] for week in weeks
    )
    return pooled, tuple(week.sums["recall_sum"] / week.sums["queries"] for week in weeks)


def single_table(
    run: CeilingRun,
    unions: Sequence[tuple[int, str, str, PathPoint | Quotas]],
    values: tuple[UnionData, RrfTable, dict[str, dict[int, list[channel_table.WeekSums]]]],
) -> list[SingleRow]:
    """Table 2's rows. A channel alone: its values at K = B, its RRF Recall@300 its recall@300."""
    data, rrf, weekly = values
    index = band_index(data)
    rrf_top = run.union.rrf_top
    rows = []
    for budget, kind, channel, union in unions:
        if isinstance(union, PathPoint):
            point = require_point(union, f"{kind} at {budget}")
            key = tables.quota_key(run.ceiling.channel_names, point.quotas)
            values_of = require_point(point, kind).values
            if values_of is None:
                raise ValueError(f"{kind} at {budget} has no values")
            rows.append(SingleRow(budget, kind, channel, str(point.step), point.quotas,
                                  values_of, rrf[key]))  # fmt: skip
            continue
        alone = quota_values(data, index, union)
        top = alone_recall(weekly, channel, rrf_top)
        rows.append(SingleRow(budget, kind, channel, "", union, alone, top))
    return rows


def write_union_tables(
    run: CeilingRun,
    curve: AllocationPath,
    decided: Sequence[Decided],
    measured: Measured,
) -> None:
    """The curve, its reach, the budgets, leave one out, the proposed unions, add one in."""
    channels, weeks = run.ceiling.channel_names, run.ceiling.folds
    names = (channels, weeks)
    rrf = measured.rrf
    columns = tables.point_columns(channels, weeks)
    write_table(run, "ceiling_curve", curve_columns(channels, weeks),
                curve_rows(curve.points, rrf, channels, weeks))  # fmt: skip
    depths = {channel: run.ceiling.depth(channel) for channel in channels}
    write_table(run, "ceiling_reach", REACH_COLUMNS, reach_rows(curve.points, channels, depths))
    write_table(run, "ceiling_budgets", ("budget", *columns), [
        {"budget": str(budget), **tables.point_fields(main_at(curve, budget), rrf, *names)}
        for budget in run.ceiling.budgets
    ])  # fmt: skip
    write_table(run, "ceiling_leave_one_out", tables.leave_one_out_columns(*names), [
        row for item in decided for row in tables.leave_one_out_rows(
            item.budget, item.inclusions, run.allocation.slice_channels, rrf, names)
    ])  # fmt: skip
    write_table(run, "ceiling_proposed", ("budget", "dropped", *columns), [
        {"budget": str(item.budget), "dropped": " ".join(item.dropped),
         **tables.point_fields(item.proposed, rrf, *names)}
        for item in decided if item.proposed is not None
    ])  # fmt: skip
    write_table(run, "ceiling_add_one_in", ("budget", "order", "added", *columns), [
        {"budget": str(item.budget), "order": str(order), "added": channel,
         **tables.point_fields(point, rrf, *names)}
        for item in decided for order, (channel, point) in enumerate(item.added)
    ])  # fmt: skip


def write_measured_tables(
    run: CeilingRun, decided: Sequence[Decided], measured: Measured, singles: list[SingleRow]
) -> None:
    """The channels of the curve's and the proposed unions, the reference, Table 2."""
    channels, weeks = run.ceiling.channel_names, run.ceiling.folds
    quotas_of = {(item.budget, CURVE): item.main.quotas for item in decided}
    quotas_of.update({
        (item.budget, PROPOSED): item.proposed.quotas
        for item in decided if item.proposed is not None
    })  # fmt: skip
    rows = []
    for (budget, kind), overlap in measured.overlaps.items():
        rows.extend(channel_rows((budget, kind), quotas_of[(budget, kind)], overlap,
                                 measured.queries, channels))  # fmt: skip
    write_table(run, "ceiling_channels", CHANNEL_COLUMNS, rows)
    quotas, values, reference_rrf = measured.reference
    reference_columns = ("name", *tables.quota_columns(channels), *tables.value_columns(weeks))
    write_table(run, "ceiling_reference", reference_columns, [
        {"name": run.union.reference_name, **tables.quota_fields(channels, quotas),
         **tables.value_fields(values, reference_rrf, weeks)}
    ])  # fmt: skip
    write_table(run, "single_vs_union", single_columns(channels, weeks),
                single_rows(singles, channels, weeks))  # fmt: skip


def run_ceiling_tables(run: CeilingRun) -> None:
    """The tables job (see the module docstring)."""
    torch.set_num_threads(run.base.num_threads)
    weekly = channel_tables(run)
    data = load_union_data(run)
    check_memory(run, "material")
    index = band_index(data)
    channels, stop = run.ceiling.channel_names, float(run.ceiling.stop_above)
    curve = run_allocation(data, index, channels, None, stop)
    allocations = Allocations(data, index, run.ceiling.budgets, stop)
    decided = decide(run, allocations, curve)
    unions = single_points(run, allocations, curve)
    check_memory(run, "allocations")
    rrf_unions = [main_at(curve, budget).quotas for budget in run.ceiling.budgets]
    rrf_unions += [item.proposed.quotas for item in decided if item.proposed is not None]
    rrf_unions += [point.quotas for item in decided for _, point in item.added]
    rrf_unions += [union.quotas for _, kind, _, union in unions if isinstance(union, PathPoint)]
    overlap_unions = [(item.budget, CURVE, item.main.quotas) for item in decided]
    overlap_unions += [
        (item.budget, PROPOSED, item.proposed.quotas)
        for item in decided
        if item.proposed is not None
    ]
    measured = rrf_pass(run, rrf_unions, overlap_unions)
    singles = single_table(run, unions, (data, measured.rrf, weekly))
    write_union_tables(run, curve, decided, measured)
    write_measured_tables(run, decided, measured, singles)
