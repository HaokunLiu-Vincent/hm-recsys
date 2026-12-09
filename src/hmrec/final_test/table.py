"""The label-free table of the T weeks (part t-table; the user's addition 3 of 2026-12-09; §5.14).

For each of T1-T4, next to the minimum and the maximum over V1-V4, computed by the same code from
the same kind of file (V1-V4 from the states of stages 2-4 and the lock's check, T1-T4 from m0's):

    queries                      the week's query list
    candidates a query           the pre-ranking table's rows (depth 800) / the queries
    {channel} rows a query       each locked channel's rows / the queries
    {column} present, mean       every wide column's non-missing share and mean (stage 4's
                                 wide_stats_{week}.csv; its min and max decide "constant")
    prerank, lightgbm, dcnv2     the mean score of the pre-ranker (on the panel) and of each arm
    score mean                   (LightGBM at 600 trees and DCNv2 C seed 42: the lock's check's
                                 kept scores for V1-V4, m0's for T1-T4)
    shared top-12 a query        the articles the two arms' Top-12 share, a query

It reads NO label. It is reported, and the advisor reads it before the user opens the T weeks.
m0 stops on its own only for a gross break (configs/v2/final_test.yaml, t_table.stop_if): a wide
column all missing or constant in a T week where it is so in no week of V1-V4, or a channel with
no rows in a T week.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from hmrec.csv_records import read_rows
from hmrec.final_test.context import FinalTestRun
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import output_record, verified_folder
from hmrec.ranking.dcn_gate import overlap_counts
from hmrec.ranking.records import write_once
from hmrec.ranking.search_measure import SCORE, order_by_score
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.union_search.parts import part_files

V_WEEKS = ("V1", "V2", "V3", "V4")
# The header of stage 4's wide_stats_{week}.csv (hmrec.ranking.wide.STATS_COLUMNS, which is on
# the torch side; tests/unit/test_final_test_code_rules.py compares the two).
STATS_COLUMNS = ("week", "column", "group", "rows", "missing", "missing_rate", "min", "max", "mean")
TABLE_COLUMNS = ("metric", "T1", "T2", "T3", "T4", "v_min", "v_max", "outside_v_range")
LOCK_LGB, LOCK_DCN = "lock-lgb", "lock-dcn"


def parquet_rows(folder: Path) -> int:
    """The rows of a committed folder's parts (from the files' metadata)."""
    return sum(pl.scan_parquet(path).select(pl.len()).collect().item()
               for path in part_files(verified_folder(folder)))  # fmt: skip


def column_mean(folder: Path, column: str) -> float:
    """The mean of a column over a committed folder's parts (NaN without a value)."""
    frame = pl.concat([pl.read_parquet(path, columns=[column])
                       for path in part_files(verified_folder(folder))])  # fmt: skip
    value = frame[column].cast(pl.Float64).mean()
    return float(value) if isinstance(value, int | float) else float("nan")


def shared_top12(lgb: Path, dcn: Path, k: int) -> float:
    """The mean number of articles the two arms' Top-12 share, from their kept scores."""
    queries = shared = 0
    for a, b in zip(part_files(verified_folder(lgb)), part_files(verified_folder(dcn)),
                    strict=True):  # fmt: skip
        first, second = pl.read_parquet(a), pl.read_parquet(b)
        top_a = order_by_score(first, first[SCORE].to_numpy(), k)
        top_b = order_by_score(second, second[SCORE].to_numpy(), k)
        count, total, _ = overlap_counts(top_a, top_b)
        queries, shared = queries + count, shared + total
    return shared / max(queries, 1)


@dataclass(frozen=True)
class WeekSources:
    """Where a week's files are: its candidates, its stage-4 outputs, its arms' kept scores."""

    candidates: RecallDiagnosisPaths
    stage4: RecallDiagnosisPaths
    lgb: Path
    dcn: Path


def week_sources(run: FinalTestRun, week: str) -> WeekSources:
    """V1-V4's files in the earlier states and the lock's check; T1-T4's in m0's state."""
    if week in V_WEEKS:
        final = run.state("final")
        return WeekSources(run.state("candidates"), run.state("ranking"),
                           final.ranking_final_dir(LOCK_LGB, week),
                           final.ranking_final_dir(LOCK_DCN, week))  # fmt: skip
    return WeekSources(run.paths, run.paths, run.paths.final_test_dir("lgb_scores", week),
                       run.paths.final_test_dir("dcn_scores", week))  # fmt: skip


def week_values(run: FinalTestRun, week: str) -> tuple[dict[str, float], dict[str, dict[str, str]]]:
    """(metric -> value, wide column -> its statistics row) of one week, label-free."""
    sources = week_sources(run, week)
    candidates, stage4 = sources.candidates, sources.stage4
    queries = read_week_queries(candidates, week).height
    values = {"queries": float(queries)}
    table = output_record(verified_folder(stage4.prerank_output_dir(week, "table")))
    values["candidates a query"] = float(table["rows"]) / queries
    for channel in run.m0.lock.quotas:
        rows = parquet_rows(candidates.search_week_dir(week) / channel)
        values[f"{channel} rows a query"] = rows / queries
    stats = {row["column"]: row for row in read_rows(
        stage4.state_root / "results" / f"wide_stats_{week}.csv", STATS_COLUMNS)}  # fmt: skip
    for column, row in stats.items():
        values[f"{column} present"] = 1.0 - float(row["missing_rate"])
        values[f"{column} mean"] = float(row["mean"]) if row["mean"] else float("nan")
    values["prerank score mean"] = column_mean(stage4.prerank_search_dir("m0-panels", week), SCORE)
    values["lightgbm score mean"] = column_mean(sources.lgb, SCORE)
    values["dcnv2 score mean"] = column_mean(sources.dcn, SCORE)
    values["shared top-12 a query"] = shared_top12(sources.lgb, sources.dcn, run.settings.top_k)
    return values, stats


def is_constant(row: Mapping[str, str]) -> bool:
    """A wide column whose present values are all equal (min == max), or all missing."""
    return not row["min"] or row["min"] == row["max"]


def gross_breaks(run: FinalTestRun, stats: Mapping[str, Mapping[str, Mapping[str, str]]],
                 values: Mapping[str, Mapping[str, float]]) -> list[str]:  # fmt: skip
    """The gross breaks of the T weeks (see the module docstring)."""
    breaks = []
    for week in run.settings.targets:
        for column, row in stats[week].items():
            missing_everywhere_in_v = any(float(stats[v][column]["missing_rate"]) == 1.0
                                          for v in V_WEEKS)  # fmt: skip
            if float(row["missing_rate"]) == 1.0 and not missing_everywhere_in_v:
                breaks.append(f"{week}: {column} is all missing")
            elif is_constant(row) and not any(is_constant(stats[v][column]) for v in V_WEEKS):
                breaks.append(f"{week}: {column} is constant")
        for channel in run.m0.lock.quotas:
            if values[week][f"{channel} rows a query"] == 0.0:
                breaks.append(f"{week}: {channel} has no rows")
    return breaks


def table_rows(
    run: FinalTestRun, values: Mapping[str, Mapping[str, float]]
) -> list[dict[str, str]]:
    """One row per metric: the T weeks' values, V1-V4's range, the T weeks outside it."""
    rows = []
    for metric in values[run.settings.targets[0]]:
        v_values = [values[week][metric] for week in V_WEEKS]
        low, high = min(v_values), max(v_values)
        outside = [week for week in run.settings.targets
                   if not low <= values[week][metric] <= high]  # fmt: skip
        rows.append({"metric": metric,
                     **{week: repr(values[week][metric]) for week in run.settings.targets},
                     "v_min": repr(low), "v_max": repr(high),
                     "outside_v_range": " ".join(outside)})  # fmt: skip
    return rows


def run_t_table(run: FinalTestRun, part: str) -> list[str]:
    """The table, written once; returns its gross breaks (the caller stops on any)."""
    weeks: Sequence[str] = (*V_WEEKS, *run.settings.targets)
    values, stats = {}, {}
    for week in weeks:
        values[week], stats[week] = week_values(run, week)
    write_once(run.results / "t_table.csv", TABLE_COLUMNS, table_rows(run, values))
    return gross_breaks(run, stats, values)
