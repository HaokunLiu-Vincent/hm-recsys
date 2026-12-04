"""The check of the frozen candidates (v2-s2-m3, part C; docs/proposal.md §5.6).

One CPU job after the week jobs (scripts/v2_frozen_check.py). It reads no label and changes no
output; it writes two tables of the candidates' state once:

    frozen_check.csv   one row per (week, step): the query list, the vectors folders and every
                       channel's file against its record (sha256); for a channel its rows,
                       its queries with rows, its longest list (at most the quota) and its
                       queries outside the week's list (none); and one row per week for the
                       union: the deduplicated (query, article) pairs and the candidates per
                       query over every query of the week's list.
    chain_check.csv    one row per (chain, week): the model's record against the chain (its
                       parent is the model before it, the first the lock's start; it predicts
                       the week after its week; its file matches its record) and the vectors of
                       the week it predicts were computed from it.

A row that differs has the status "differs"; the job exits 1 after writing both tables.

This module imports polars; neither torch nor lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.steps import (
    QUERIES_STEP,
    VECTORS_STEPS,
    model_name,
    predicted_week,
    week_steps,
)
from hmrec.locks import file_sha256
from hmrec.r6_search.records import output_record
from hmrec.recall.base import ARTICLE_IDX, QUERY_ID
from hmrec.recall_diagnosis.records import read_record, write_new_table
from hmrec.recall_search.records import file_hashes

OK, DIFFERS = "ok", "differs"
UNION = "union"
FROZEN_CHECK_TABLE = "frozen_check"
CHAIN_CHECK_TABLE = "chain_check"
FROZEN_CHECK_COLUMNS = (
    "week", "step", "quota", "rows", "queries", "queries_with_rows", "longest_list",
    "outside_queries", "candidates_per_query", "files", "status",
)  # fmt: skip
CHAIN_CHECK_COLUMNS = (
    "chain", "week", "predicts", "model_sha256", "parent", "file", "vectors", "status",
)  # fmt: skip


@dataclass(frozen=True)
class ChannelSummary:
    """One channel's file of a week against the week's query list."""

    rows: int
    queries_with_rows: int
    longest_list: int
    outside_queries: int


def channel_summary(candidates: pl.DataFrame, queries: pl.DataFrame) -> ChannelSummary:
    """Rows, queries with rows, the longest list and the queries not in the week's list.

    Args:
        candidates: One row per (query_id, article_idx) of one channel.
        queries: The week's query list, one row per query (column query_id).
    """
    per_query = candidates.group_by(QUERY_ID).len()
    outside = per_query.join(queries.select(QUERY_ID), on=QUERY_ID, how="anti").height
    longest = int(per_query.select(pl.col("len").max()).item()) if per_query.height else 0
    return ChannelSummary(candidates.height, per_query.height, longest, outside)


def union_pairs(frames: Sequence[pl.LazyFrame]) -> int:
    """The deduplicated (query_id, article_idx) pairs of a week's channels."""
    pairs = pl.concat([frame.select(QUERY_ID, ARTICLE_IDX) for frame in frames])
    return int(pairs.unique().select(pl.len()).collect().item())


def files_status(files: dict[str, str], recorded: dict[str, str]) -> str:
    """OK if the files' sha256 are the recorded ones."""
    return OK if files == recorded else DIFFERS


def step_files(run: FrozenRun, week: str, step: str) -> tuple[Path, dict[str, str], dict[str, str]]:
    """(the output, its files' sha256 now, their recorded sha256) of one step of a week."""
    paths = run.paths
    if step == QUERIES_STEP:
        output = paths.diagnosis_queries_file(week)
        recorded = {
            output.name: str(read_record(paths.diagnosis_record_file(week, step))["sha256"])
        }
        return output, {output.name: file_sha256(output)}, recorded
    if step in VECTORS_STEPS.values():
        output = paths.search_week_dir(week) / step
        return output, file_hashes(output), dict(output_record(output)["files"])
    output = paths.search_output_file(week, step)
    recorded = dict(read_record(paths.search_record_file(week, step))["files"])
    return output, file_hashes(output), recorded


def week_rows(run: FrozenRun, week: str) -> list[dict[str, str]]:
    """The rows of frozen_check.csv of one week."""
    queries = pl.read_parquet(run.paths.diagnosis_queries_file(week), columns=[QUERY_ID])
    rows, frames, all_ok = [], [], True
    for step in week_steps(run.lock):
        output, files, recorded = step_files(run, week, step)
        status = files_status(files, recorded)
        row = {"week": week, "step": step, "quota": "", "rows": "", "queries": str(queries.height),
               "queries_with_rows": "", "longest_list": "", "outside_queries": "",
               "candidates_per_query": "", "files": str(len(files))}  # fmt: skip
        if step in run.lock.quotas:
            quota = run.lock.quotas[step]
            summary = channel_summary(pl.read_parquet(output, columns=[QUERY_ID]), queries)
            if summary.longest_list > quota or summary.outside_queries:
                status = DIFFERS
            row.update(quota=str(quota), rows=str(summary.rows),
                       queries_with_rows=str(summary.queries_with_rows),
                       longest_list=str(summary.longest_list),
                       outside_queries=str(summary.outside_queries))  # fmt: skip
            frames.append(pl.scan_parquet(output))
        all_ok = all_ok and status == OK
        rows.append({**row, "status": status})
    pairs = union_pairs(frames)
    rows.append({"week": week, "step": UNION, "quota": str(sum(run.lock.quotas.values())),
                 "rows": str(pairs), "queries": str(queries.height), "queries_with_rows": "",
                 "longest_list": "", "outside_queries": "",
                 "candidates_per_query": repr(pairs / queries.height), "files": "",
                 "status": OK if all_ok else DIFFERS})  # fmt: skip
    return rows


def chain_rows(run: FrozenRun, chain: str) -> list[dict[str, str]]:
    """The rows of chain_check.csv of one chain."""
    parent = run.lock.chains[chain].start_sha256
    rows = []
    for week in run.settings.update_weeks(run.manifest):
        folder = run.paths.chain_model_dir(chain, week)
        record = output_record(folder)
        sha256 = str(record["files"][model_name(week)])
        predicts = predicted_week(run.manifest, week)
        vectors_dir = run.paths.search_week_dir(predicts) / VECTORS_STEPS[chain]
        vectors = output_record(vectors_dir)["model_sha256"]
        checks = {
            "parent": record["parent_sha256"] == parent,
            "file": file_hashes(folder) == record["files"],
            "vectors": vectors == sha256 and record["predicts"] == predicts,
        }
        rows.append({
            "chain": chain, "week": week, "predicts": predicts, "model_sha256": sha256,
            **{name: OK if passed else DIFFERS for name, passed in checks.items()},
            "status": OK if all(checks.values()) else DIFFERS,
        })  # fmt: skip
        parent = sha256
    return rows


def run_check(run: FrozenRun) -> bool:
    """Write both tables once; True if every row is ok."""
    week_table: list[dict[str, str]] = []
    for week in run.settings.weeks:
        week_table.extend(week_rows(run, week))
    chain_table: list[dict[str, str]] = []
    for chain in run.lock.chains:
        chain_table.extend(chain_rows(run, chain))
    paths = run.paths
    write_new_table(
        paths.diagnosis_table_file(FROZEN_CHECK_TABLE), FROZEN_CHECK_COLUMNS, week_table
    )
    write_new_table(paths.diagnosis_table_file(CHAIN_CHECK_TABLE), CHAIN_CHECK_COLUMNS, chain_table)
    return all(row["status"] == OK for row in [*week_table, *chain_table])
