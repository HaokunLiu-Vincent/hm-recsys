"""The check of the frozen candidates (v2-s2-m3, part C; docs/proposal.md §5.6).

One CPU job after the week jobs (scripts/v2_frozen_check.py). It reads no label and changes no
output; it writes two tables of the candidates' state once:

    frozen_check.csv   one row per (week, step), for the copied D weeks and the generated
                       weeks: the query list, the vectors and factors folders and every
                       channel's folder against its record (sha256); for a channel its rows,
                       its queries with rows, its longest list (at most the quota), its
                       queries outside the week's list (none) and its parts (one per chunk of
                       the week's queries). Then one row per depth of the lock for the union:
                       the deduplicated (query, article) pairs per query of the week. For a
                       D week the value must equal part A's second run's (the lock's table,
                       its sha256 checked), since the D weeks are that run's files cut at the
                       locked quotas.
    chain_check.csv    one row per (chain, week): the model's record against the chain (its
                       parent is the model before it, the first the lock's start; it predicts
                       the week after its week; its file matches its record) and the vectors of
                       the week it predicts were computed from it.

A row that differs has the status "differs"; the job exits 1 after writing both tables.

This module imports polars; neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.csv_records import read_rows
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.lock import LockDepth
from hmrec.frozen_candidates.steps import (
    QUERIES_STEP,
    VECTORS_STEPS,
    model_name,
    predicted_week,
    week_steps,
)
from hmrec.locks import check_file_sha256, file_sha256
from hmrec.r6_search.records import output_record
from hmrec.recall.base import ARTICLE_IDX, QUERY_ID, RANK
from hmrec.recall_diagnosis.records import read_record, write_new_table
from hmrec.recall_search.records import file_hashes
from hmrec.union_search.parts import chunk_count, part_files, part_name

OK, DIFFERS = "ok", "differs"
UNION = "union"
ENTRY = "entry"
FROZEN_CHECK_TABLE = "frozen_check"
CHAIN_CHECK_TABLE = "chain_check"
# A D week's candidates per query must be the second run's up to float rounding of the sums.
RELATIVE_TOLERANCE = 1e-9
FROZEN_CHECK_COLUMNS = (
    "week", "step", "quota", "rows", "queries", "queries_with_rows", "longest_list",
    "outside_queries", "parts", "candidates_per_query", "expected", "files", "status",
)  # fmt: skip
CHAIN_CHECK_COLUMNS = (
    "chain", "week", "predicts", "model_sha256", "parent", "file", "vectors", "status",
)  # fmt: skip


@dataclass(frozen=True)
class ChannelSummary:
    """One channel's parts of a week against the week's query list."""

    rows: int
    queries_with_rows: int
    longest_list: int
    outside_queries: int


def channel_summary(candidates: pl.DataFrame, queries: pl.DataFrame) -> ChannelSummary:
    """Rows, queries with rows, the longest list and the queries not in the week's list.

    Args:
        candidates: One row per (query_id, article_idx) of one channel (column query_id).
        queries: The week's query list, one row per query (column query_id).
    """
    per_query = candidates.group_by(QUERY_ID).len()
    outside = per_query.join(queries.select(QUERY_ID), on=QUERY_ID, how="anti").height
    longest = int(per_query.select(pl.col("len").max()).item()) if per_query.height else 0
    return ChannelSummary(candidates.height, per_query.height, longest, outside)


def entry_depths(frame: pl.LazyFrame, thresholds: Sequence[int]) -> pl.LazyFrame:
    """A channel's rows with the index of the shallowest depth that holds each row.

    The depths are nested, so a row of rank r is in depth d exactly when r <= quota(d), and
    the depths that hold it are d0, d0 + 1, ...: d0 = the number of depths whose quota is
    below r. A row that no depth holds gets len(thresholds).

    Args:
        frame: One channel's rows (query_id, article_idx, rank).
        thresholds: The channel's quota at each depth, shallowest first (0 if absent).
    """
    above = [(pl.col(RANK) > quota).cast(pl.Int8) for quota in thresholds]
    entry = pl.sum_horizontal(above) if above else pl.lit(0, pl.Int8)
    return frame.select(QUERY_ID, ARTICLE_IDX, entry.cast(pl.Int8).alias(ENTRY))


def union_counts(frames: Mapping[str, pl.LazyFrame], depths: Sequence[LockDepth]) -> np.ndarray:
    """int64 [D]: the deduplicated (query_id, article_idx) pairs of the union at each depth.

    A pair enters at the shallowest depth of any of its rows (entry_depths); the pairs of
    depth d are those that entered at d or before.

    Args:
        frames: Channel -> its rows of the same queries (e.g. one chunk's parts).
        depths: The lock's depths, shallowest first.
    """
    parts = [
        entry_depths(frame, [depth.quotas.get(channel, 0) for depth in depths])
        for channel, frame in frames.items()
    ]
    pairs = pl.concat(parts).group_by(QUERY_ID, ARTICLE_IDX).agg(pl.col(ENTRY).min()).collect()
    entered = np.bincount(pairs[ENTRY].to_numpy(), minlength=len(depths) + 1)
    return np.cumsum(entered[: len(depths)]).astype(np.int64)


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
    output = paths.search_week_dir(week) / step
    return output, file_hashes(output), dict(output_record(output)["files"])


def empty_row(week: str, step: str, queries: int) -> dict[str, str]:
    """A row of frozen_check.csv with only the week, the step and the queries."""
    row: dict[str, str] = {column: "" for column in FROZEN_CHECK_COLUMNS}
    row.update({"week": week, "step": step, "queries": str(queries)})
    return row


def channel_row(
    run: FrozenRun, week: str, step: str, output: Path, queries: pl.DataFrame
) -> dict[str, str]:
    """The fields of a channel's row; status DIFFERS if a list is too long or outside."""
    quota = run.lock.quotas[step]
    parts = part_files(output)
    candidates = pl.concat([pl.read_parquet(part, columns=[QUERY_ID]) for part in parts])
    summary = channel_summary(candidates, queries)
    expected_parts = chunk_count(queries.height, run.settings.query_chunk_size)
    bad = summary.longest_list > quota or summary.outside_queries or len(parts) != expected_parts
    return {
        "quota": str(quota), "rows": str(summary.rows),
        "queries_with_rows": str(summary.queries_with_rows),
        "longest_list": str(summary.longest_list),
        "outside_queries": str(summary.outside_queries), "parts": str(len(parts)),
        "status": DIFFERS if bad else OK,
    }  # fmt: skip


def week_union(run: FrozenRun, week: str, n_queries: int) -> np.ndarray:
    """int64 [D]: the union's pairs of the week at each depth, chunk by chunk."""
    total = np.zeros(len(run.lock.depths), dtype=np.int64)
    for chunk in range(chunk_count(n_queries, run.settings.query_chunk_size)):
        frames = {
            channel: pl.scan_parquet(run.paths.search_week_dir(week) / channel / part_name(chunk))
            for channel in run.lock.quotas
        }
        total += union_counts(frames, run.lock.depths)
    return total


def expected_candidates(run: FrozenRun, week: str) -> dict[int, float]:
    """Depth budget -> the second run's candidates per query of a D week (the lock's table)."""
    source = dict(run.lock.source or {})
    table = run.paths.project_root / str(source["table"])
    check_file_sha256(table, str(source["table_sha256"]))
    with table.open(newline="", encoding="utf-8") as handle:
        header = handle.readline().strip().split(",")
    return {
        int(row["budget"]): float(row[f"candidates_{week}"]) for row in read_rows(table, header)
    }


def union_rows(run: FrozenRun, week: str, n_queries: int, files_ok: bool) -> list[dict[str, str]]:
    """One row per depth of the lock: the union's candidates per query of the week."""
    counts = week_union(run, week, n_queries)
    expected = expected_candidates(run, week) if week in run.settings.d_weeks else {}
    rows = []
    for depth, count in zip(run.lock.depths, counts, strict=True):
        value = float(count) / n_queries
        status = OK if files_ok else DIFFERS
        if depth.budget in expected:
            reference = expected[depth.budget]
            if abs(value - reference) > RELATIVE_TOLERANCE * abs(reference):
                status = DIFFERS
        row = empty_row(week, f"{UNION}_{depth.budget}", n_queries)
        row.update(quota=str(sum(depth.quotas.values())), rows=str(int(count)),
                   candidates_per_query=repr(value),
                   expected=repr(expected[depth.budget]) if depth.budget in expected else "",
                   status=status)  # fmt: skip
        rows.append(row)
    return rows


def week_rows(run: FrozenRun, week: str) -> list[dict[str, str]]:
    """The rows of frozen_check.csv of one week."""
    queries = pl.read_parquet(run.paths.diagnosis_queries_file(week), columns=[QUERY_ID])
    copied = week in run.settings.d_weeks
    rows, all_ok = [], True
    for step in week_steps(run.lock, copied=copied):
        output, files, recorded = step_files(run, week, step)
        row = empty_row(week, step, queries.height)
        row.update(files=str(len(files)), status=files_status(files, recorded))
        if step in run.lock.quotas:
            channel = channel_row(run, week, step, output, queries)
            if row["status"] == DIFFERS:
                channel["status"] = DIFFERS
            row.update(channel)
        all_ok = all_ok and row["status"] == OK
        rows.append(row)
    return rows + union_rows(run, week, queries.height, all_ok)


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
    for week in (*run.settings.d_weeks, *run.settings.weeks):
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
