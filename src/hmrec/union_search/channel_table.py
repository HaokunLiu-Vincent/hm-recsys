"""Table 1 of part A's second run: each channel alone at every K (v2-s2-m3; docs/proposal.md §5.6).

The week jobs write each week's sums (hmrec.union_search.ceiling_measure:
ceiling_channel_sums_{fold}.csv, ceiling_channel_once_{fold}.csv) and each channel's pool
(ceiling_generation_{fold}.csv). This module turns them into the tables of the report, pooled
by query over the weeks and per week:

    channel_recall_at_k.csv   one row per (channel, K, scope); scope "pooled" or a week:
                              recall@K, rows per query, fill rate, new-article recall,
                              no-history recall, the share of queries with a hit
    channel_coverage.csv      one row per (channel, scope): coverage, MAP@12 of the channel's
                              own order, the most rows of a query, rows per query at the ceiling
    channel_pools.csv         one row per (channel, week) with a pool: its size
    channel_checks.csv        each check value of configs/v2/union_ceiling.yaml against the
                              pooled recall at its K, both to four decimals
    channel_whole_gain.csv    R2 and R3: their recall at their cap (100) against their recall
                              where they are exhausted, and whether the gain is above the flag

Exhaustion: in a week where no query has more rows than at the previous K, the cells from that
K on are empty. A pooled cell is empty only if every week is exhausted at that K; otherwise it
is computed over every query (an exhausted week keeps its last value, which is exact: recall@K
takes the top min(K, rows)) and the exhausted weeks are named in `exhausted_weeks`.

This module reads no label; it imports neither torch nor lightgbm.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

POOLED = "pooled"
RECALL_COLUMNS = (
    "channel", "k", "scope", "queries", "recall", "rows_per_query", "fill_rate",
    "new_article_recall", "no_history_recall", "hit_share", "exhausted_weeks",
)  # fmt: skip
COVERAGE_COLUMNS = (
    "channel", "scope", "queries", "coverage", "map_at_12", "max_rows", "rows_per_query",
)  # fmt: skip
POOL_COLUMNS = ("channel", "fold", "pool", "pool_size")
CHECK_COLUMNS = ("channel", "k", "expected", "measured", "measured_rounded", "equal")
WHOLE_GAIN_COLUMNS = (
    "channel", "cap", "recall_at_cap", "exhausted_at_k", "recall_at_exhaustion", "gain", "flag",
    "flagged",
)  # fmt: skip
SUM_FIELDS = (
    "queries", "recall_sum", "rows_sum", "filled", "hit_queries", "new_hits", "new_labels",
    "no_history_recall_sum", "no_history_queries",
)  # fmt: skip


@dataclass(frozen=True)
class WeekSums:
    """One channel's sums of one week at one K (ceiling_channel_sums_{fold}.csv)."""

    fold: str
    sums: Mapping[str, float]
    max_rows: int


def ratio(numerator: float, denominator: float) -> float:
    """The quotient numerator / denominator; NaN for an empty denominator."""
    return numerator / denominator if denominator else math.nan


def cell_values(sums: Mapping[str, float]) -> dict[str, float]:
    """The measures of Table 1 from (possibly summed) sums."""
    queries = sums["queries"]
    return {
        "recall": ratio(sums["recall_sum"], queries),
        "rows_per_query": ratio(sums["rows_sum"], queries),
        "fill_rate": ratio(sums["filled"], queries),
        "new_article_recall": ratio(sums["new_hits"], sums["new_labels"]),
        "no_history_recall": ratio(sums["no_history_recall_sum"], sums["no_history_queries"]),
        "hit_share": ratio(sums["hit_queries"], queries),
    }


def exhausted(max_rows: int, k_grid: Sequence[int], position: int) -> bool:
    """True if no query has more rows than the previous K of the grid (never at the first K)."""
    return position > 0 and max_rows <= k_grid[position - 1]


def recall_rows(
    channel: str, k_grid: Sequence[int], weekly: Mapping[int, Sequence[WeekSums]]
) -> list[dict[str, str]]:
    """channel_recall_at_k.csv rows of one channel (weekly: K -> each week's sums)."""
    rows = []
    for position, k in enumerate(k_grid):
        weeks = weekly[k]
        tired = [week.fold for week in weeks if exhausted(week.max_rows, k_grid, position)]
        pooled = {name: math.fsum(week.sums[name] for week in weeks) for name in SUM_FIELDS}
        empty = len(tired) == len(weeks)
        rows.append(cell_row(channel, k, POOLED, pooled, empty, " ".join(tired)))
        for week in weeks:
            rows.append(cell_row(channel, k, week.fold, week.sums, week.fold in tired, ""))
    return rows


def cell_row(
    channel: str, k: int, scope: str, sums: Mapping[str, float], empty: bool, tired: str
) -> dict[str, str]:
    """One row of channel_recall_at_k.csv ("" in every measure of an exhausted cell)."""
    values = cell_values(sums)
    measures = {name: "" if empty else repr(value) for name, value in values.items()}
    return {
        "channel": channel, "k": str(k), "scope": scope, "queries": str(int(sums["queries"])),
        **measures, "exhausted_weeks": tired,
    }  # fmt: skip


def read_week_sums(
    files: Mapping[str, Sequence[Mapping[str, str]]],
) -> dict[str, dict[int, list[WeekSums]]]:
    """Each channel's sums by K and week, from each week's sums table (fold -> its rows)."""
    out: dict[str, dict[int, list[WeekSums]]] = {}
    for fold, table in files.items():
        for row in table:
            sums = {name: float(row[name]) for name in SUM_FIELDS}
            item = WeekSums(fold, sums, int(row["max_rows"]))
            out.setdefault(str(row["channel"]), {}).setdefault(int(row["k"]), []).append(item)
    return out


def coverage_rows(channel: str, weeks: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """channel_coverage.csv rows of one channel: pooled, then each week."""
    pooled = {
        "queries": sum(int(row["queries"]) for row in weeks),
        "covered": sum(int(row["covered"]) for row in weeks),
        "ap_sum": math.fsum(float(row["ap_sum"]) for row in weeks),
        "max_rows": max(int(row["max_rows"]) for row in weeks),
        "rows": sum(int(row["rows"]) for row in weeks),
    }
    scopes = [(POOLED, pooled)]
    for row in weeks:
        scopes.append((
            str(row["fold"]),
            {"queries": int(row["queries"]), "covered": int(row["covered"]),
             "ap_sum": float(row["ap_sum"]), "max_rows": int(row["max_rows"]),
             "rows": int(row["rows"])},
        ))  # fmt: skip
    return [
        {
            "channel": channel,
            "scope": scope,
            "queries": str(item["queries"]),
            "coverage": repr(ratio(item["covered"], item["queries"])),
            "map_at_12": repr(ratio(item["ap_sum"], item["queries"])),
            "max_rows": str(item["max_rows"]),
            "rows_per_query": repr(ratio(item["rows"], item["queries"])),
        }  # fmt: skip
        for scope, item in scopes
    ]


def pooled_recall(rows: Sequence[Mapping[str, str]], channel: str, k: int) -> float | None:
    """The pooled recall@K of a channel in channel_recall_at_k.csv (None if empty)."""
    for row in rows:
        if row["channel"] == channel and int(row["k"]) == k and row["scope"] == POOLED:
            return float(row["recall"]) if row["recall"] else None
    raise KeyError(f"{channel} at {k}")


def check_rows(
    rows: Sequence[Mapping[str, str]], checks: Mapping[str, tuple[int, float]]
) -> list[dict[str, str]]:
    """channel_checks.csv: each check value against the pooled recall at its K."""
    out = []
    for channel, (k, expected) in checks.items():
        measured = pooled_recall(rows, channel, k)
        rounded = "" if measured is None else f"{measured:.4f}"
        out.append({
            "channel": channel, "k": str(k), "expected": f"{expected:.4f}",
            "measured": "" if measured is None else repr(measured),
            "measured_rounded": rounded, "equal": "yes" if rounded == f"{expected:.4f}" else "no",
        })  # fmt: skip
    return out


def whole_gain_rows(
    rows: Sequence[Mapping[str, str]], caps: Mapping[str, int], k_grid: Sequence[int], flag: float
) -> list[dict[str, str]]:
    """channel_whole_gain.csv: each whole channel's recall at its cap against its last cell.

    Args:
        rows: Table 1's rows.
        caps: Each whole channel (R2, R3) -> its cap in the union (100; a K of the grid).
        k_grid: The K grid.
        flag: The gain above which the row is flagged for the user's decision.
    """
    out = []
    for channel, cap in caps.items():
        at_cap = pooled_recall(rows, channel, cap)
        filled = [(k, pooled_recall(rows, channel, k)) for k in k_grid]
        last_k, last = next((k, value) for k, value in reversed(filled) if value is not None)
        gain = None if at_cap is None or last is None else last - at_cap
        out.append({
            "channel": channel, "cap": str(cap),
            "recall_at_cap": "" if at_cap is None else repr(at_cap),
            "exhausted_at_k": str(last_k), "recall_at_exhaustion": repr(last),
            "gain": "" if gain is None else repr(gain), "flag": repr(flag),
            "flagged": "yes" if gain is not None and gain > flag else "no",
        })  # fmt: skip
    return out


def pool_rows(generation: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """channel_pools.csv: the pool of every channel that has one, per week."""
    return [
        {
            "channel": row["channel"],
            "fold": row["fold"],
            "pool": row["pool"],
            "pool_size": row["pool_size"],
        }  # fmt: skip
        for row in generation
        if row["pool"]
    ]


def read_table(path: Path) -> list[dict[str, str]]:
    """A csv table as rows of strings (every column read as text)."""
    frame = pl.read_csv(str(path), infer_schema=False)
    return [
        {key: "" if value is None else value for key, value in row.items()}
        for row in frame.to_dicts()
    ]


REFIT_COLUMNS = (
    "channel", "depth", "scope", "queries", "old_recall", "new_recall", "relative",
    "max_relative", "passes",
)  # fmt: skip


def refit_rows(
    weeks: Mapping[str, Sequence[Mapping[str, str]]], max_relative: float
) -> list[dict[str, str]]:
    """ceiling_refit.csv: the refitted channel's old file against its new fit, per depth.

    Args:
        weeks: Each week's ceiling_refit_{fold}.csv rows (fold -> rows).
        max_relative: The pooled |new / old - 1| must stay below this (the user's 2%).

    Returns:
        Per depth one pooled row (it decides "passes") and one row per week (reported).
    """
    by_depth: dict[tuple[str, int], list[Mapping[str, str]]] = {}
    for rows in weeks.values():
        for row in rows:
            by_depth.setdefault((str(row["channel"]), int(row["depth"])), []).append(row)
    out = []
    for (channel, depth), rows in by_depth.items():
        scopes = [(POOLED, rows), *((str(row["fold"]), [row]) for row in rows)]
        for scope, items in scopes:
            queries = sum(int(item["queries"]) for item in items)
            old = ratio(math.fsum(float(item["old_recall_sum"]) for item in items), queries)
            new = ratio(math.fsum(float(item["new_recall_sum"]) for item in items), queries)
            relative = new / old - 1.0 if old else math.nan
            passes = abs(relative) < max_relative if scope == POOLED else None
            out.append({
                "channel": channel, "depth": str(depth), "scope": scope, "queries": str(queries),
                "old_recall": repr(old), "new_recall": repr(new), "relative": repr(relative),
                "max_relative": repr(max_relative),
                "passes": "" if passes is None else ("yes" if passes else "no"),
            })  # fmt: skip
    return out


def gate_failures(
    checks: Sequence[Mapping[str, str]],
    exempt: Sequence[str],
    refits: Sequence[Mapping[str, str]],
) -> list[str]:
    """Why the tables job stops before the allocation (empty: it goes on).

    A check value not equal to four decimals stops it unless its channel is exempt (R6 and R12:
    near-ties; R5: fitted again); the refitted channel stops it if its pooled recall moved by
    max_relative or more at a depth (configs/v2/union_ceiling.yaml; the user's additions).
    """
    failures = [
        f"check value of {row['channel']} at {row['k']}: {row['measured_rounded']} "
        f"against {row['expected']}"
        for row in checks
        if row["equal"] != "yes" and row["channel"] not in exempt
    ]
    failures += [
        f"{row['channel']} fitted again moved by {float(row['relative']):+.4%} at {row['depth']}"
        for row in refits
        if row["scope"] == POOLED and row["passes"] != "yes"
    ]
    return failures
