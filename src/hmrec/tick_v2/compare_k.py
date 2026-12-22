"""The rule of full-k (v2-s6-m2; configs/v2/tick.yaml, acceptance_m2.full_k; the part full-k2).

The advisor's correction of 2026-12-19, made after the smoke's result and before any real tick
(docs/decisions.md, "v2-s6-m2: the rule of full-k replaced"). At K, R12 is updated again on a GPU
and R5 is fitted again, so two runs of one week cannot give the same lists. The rule separates what
must be exact from what those two trainings may move. It compares the tick's K week with v2-s5-m2's
(states/s5m2-kaggle), whose query ids are the same (K's base plus customer_idx):

    1. exact   for every compared customer, the lists of R1, R2, R3, R6 and R7; on the rows both
               runs hold, every column of the table at depth 800 and of the wide table that is not
               derived from R12 or R5 (the four float-sum columns within the float-sum tolerance)
    2. R5      the pairs kept of v2-s5-m2's R5 list, at least r5_pairs_kept_min
    3. derived on the rows both hold, each derived column's correlation and mean absolute
               difference (of the mean absolute value) against the chain rule's thresholds
    4. reported, for both arms, on every customer of the state: the share of identical ordered
               Top-12, the share identical as sets, the mean number of shared articles; on the
               compared customers: the rows only one run holds, and for the customers whose lists
               differ, the first step that differs (the config's steps, in the tick's order)

The compared customers are those of the reference shard (K01) the state holds. They are read in
batches of customers (batch_customers), each batch from every part whose query ids it may hold,
so no process holds a whole shard's table. Nothing of the system is computed: every value is a
row of one of the two runs. This module imports neither torch nor lightgbm.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hmrec.r6_search.records import verified_folder
from hmrec.tick_v2.compare import Outcome, acceptance_row
from hmrec.union_search.parts import part_files

QUERY, ARTICLE, RANK = "query_id", "article_idx", "rank"
KEYS = [QUERY, ARTICLE]
PART = "full-k2"
BATCH_CUSTOMERS = 5000


@dataclass(frozen=True)
class KRule:
    """acceptance_m2.full_k with the thresholds of acceptance_m2 (see the config)."""

    raw: Mapping[str, Any]
    float_columns: tuple[str, ...]
    float_tolerance: float
    r5_minimum: float

    def derived(self, kind: str) -> tuple[str, ...]:
        """The columns of a table ("table" or "wide") derived from R12 or R5."""
        return tuple(str(name) for name in self.raw["derived"][kind])


@dataclass(frozen=True)
class Runs:
    """Where the two runs' K week lies.

    Attributes:
        mine: The tick's work state and the shards that hold the compared customers.
        theirs: v2-s5-m2's state and its reference shard.
        ids: int64 [n], the compared customers' query ids, sorted.
    """

    mine: tuple[Path, tuple[str, ...]]
    theirs: tuple[Path, str]
    ids: np.ndarray


def read_batch(root: Path, folder: str, weeks: Sequence[str], ids: np.ndarray) -> pl.DataFrame:
    """The rows of a batch of query ids from one folder of every given week, in query order.

    Each part is filtered by the batch's query-id range first (its statistics let a part outside
    the range be skipped), then by the ids themselves.
    """
    low, high = int(ids[0]), int(ids[-1])
    frames = []
    for week in weeks:
        parts = part_files(verified_folder(root / folder.format(week=week)))
        frame = (
            pl.scan_parquet(parts)
            .filter(pl.col(QUERY).is_between(low, high))
            .filter(pl.col(QUERY).is_in(pl.Series(ids).cast(pl.Int32).implode()))
            .collect()
        )
        frames.append(frame)
    return pl.concat(frames).sort(KEYS)


def pair(runs: Runs, folder: str, ids: np.ndarray) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(mine, theirs) rows of one folder for a batch of query ids."""
    mine_root, mine_weeks = runs.mine
    their_root, their_week = runs.theirs
    return read_batch(mine_root, folder, mine_weeks, ids), read_batch(
        their_root, folder, [their_week], ids
    )


def queries_of(frame: pl.DataFrame) -> set[int]:
    """The query ids a frame holds."""
    return set(frame[QUERY].unique().to_list())


def differing_lists(mine: pl.DataFrame, theirs: pl.DataFrame) -> set[int]:
    """The queries whose ordered lists (articles in rank order) differ between the runs."""
    lists = []
    for frame in (mine, theirs):
        grouped = frame.sort(QUERY, RANK).group_by(QUERY, maintain_order=True)
        lists.append(grouped.agg(pl.col(ARTICLE).alias("articles")))
    joined = lists[1].join(lists[0], on=QUERY, how="full", coalesce=True, suffix="_mine")
    differ = joined.filter(
        pl.col("articles").is_null()
        | pl.col("articles_mine").is_null()
        | (pl.col("articles") != pl.col("articles_mine"))
    )
    return set(differ[QUERY].to_list())


@dataclass
class Correlation:
    """Running sums of one derived column over the rows both runs hold (float64).

    mismatched counts the rows where one run's value is missing and the other's is not.
    """

    n: int = 0
    sums: list[float] = field(default_factory=lambda: [0.0] * 7)
    mismatched: int = 0

    def add(self, mine: np.ndarray, theirs: np.ndarray) -> None:
        """Add the rows of one batch."""
        a, b = mine.astype(np.float64), theirs.astype(np.float64)
        nan_a, nan_b = np.isnan(a), np.isnan(b)
        self.mismatched += int(np.count_nonzero(nan_a != nan_b))
        both = ~nan_a & ~nan_b
        a, b = a[both], b[both]
        self.n += int(a.size)
        parts = (
            a.sum(),
            b.sum(),
            (a * a).sum(),
            (b * b).sum(),
            (a * b).sum(),
            np.abs(a - b).sum(),
            np.abs(b).sum(),
        )
        self.sums = [total + float(part) for total, part in zip(self.sums, parts, strict=True)]

    def values(self) -> tuple[float, float]:
        """(Pearson correlation, mean absolute difference / mean absolute value)."""
        n, (sx, sy, sxx, syy, sxy, sad, say) = self.n, self.sums
        spread = (n * sxx - sx * sx) * (n * syy - sy * sy)
        if n == 0 or spread <= 0:
            same = sad == 0.0
            return (1.0 if same else float("nan")), (0.0 if same else float("nan"))
        return (n * sxy - sx * sy) / math.sqrt(spread), (sad / say if say else float("nan"))


@dataclass
class Tally:
    """What the batches add up to (see the module docstring)."""

    list_differ: dict[str, set[int]] = field(default_factory=dict)
    exact_problems: dict[str, list[str]] = field(default_factory=dict)
    derived: dict[str, Correlation] = field(default_factory=dict)
    only_one: dict[str, tuple[int, int]] = field(default_factory=dict)
    r5: tuple[int, int] = (0, 0)
    steps: dict[str, set[int]] = field(default_factory=dict)

    def step(self, name: str, queries: set[int]) -> None:
        """Mark the queries that differ at a step."""
        self.steps.setdefault(name, set()).update(queries)


def compare_shared(
    kind: str, frames: tuple[pl.DataFrame, pl.DataFrame], rule: KRule, tally: Tally
) -> None:
    """A table's rows both runs hold: exact columns (point 1), derived ones (point 3)."""
    mine, theirs = frames
    joined = theirs.join(mine, on=KEYS, how="inner", suffix="_mine")
    derived = rule.derived(kind)
    problems = tally.exact_problems.setdefault(kind, [])
    for column in [name for name in theirs.columns if name not in KEYS]:
        a, b = joined[f"{column}_mine"], joined[column]
        if column in derived:
            tally.derived.setdefault(f"{kind}:{column}", Correlation()).add(
                a.to_numpy(), b.to_numpy()
            )
            unequal = values_differ(a.to_numpy(), b.to_numpy())
            tally.step(f"{kind}_derived", set(joined[QUERY].to_numpy()[unequal].tolist()))
        elif column not in problems and not exact_column(
            a, b, column in rule.float_columns, rule.float_tolerance
        ):
            problems.append(column)
    only_mine = mine.join(theirs, on=KEYS, how="anti")
    only_theirs = theirs.join(mine, on=KEYS, how="anti")
    seen = tally.only_one.get(kind, (0, 0))
    tally.only_one[kind] = (seen[0] + only_mine.height, seen[1] + only_theirs.height)
    tally.step(f"{kind}_rows", queries_of(only_mine) | queries_of(only_theirs))


def values_differ(mine: np.ndarray, theirs: np.ndarray) -> np.ndarray:
    """Bool [rows]: True where two columns' values differ (two missing values are equal)."""
    a, b = mine.astype(np.float64), theirs.astype(np.float64)
    both_missing = np.isnan(a) & np.isnan(b)
    return ~both_missing & ~(a == b)


def exact_column(mine: pl.Series, theirs: pl.Series, float_sum: bool, tolerance: float) -> bool:
    """One column equal on the rows both hold (NaN equal to NaN; a float sum within tolerance)."""
    if not mine.dtype.is_float():
        return bool(mine.eq_missing(theirs).all())
    a, b = mine.to_numpy().astype(np.float64), theirs.to_numpy().astype(np.float64)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    present = ~np.isnan(a)
    if not float_sum:
        return bool(np.array_equal(a[present], b[present]))
    gaps = np.abs(a[present] - b[present]) / np.maximum(1.0, np.abs(b[present]))
    return bool(gaps.size == 0 or gaps.max() <= tolerance)


def scores_differ(frames: tuple[pl.DataFrame, pl.DataFrame]) -> set[int]:
    """The queries whose scores differ on a pair both runs scored."""
    mine, theirs = frames
    joined = theirs.join(mine, on=KEYS, how="inner", suffix="_mine")
    return set(joined.filter(pl.col("score") != pl.col("score_mine"))[QUERY].to_list())


def compare_batch(runs: Runs, ids: np.ndarray, rule: KRule, tally: Tally) -> None:
    """Every folder of the rule for one batch of query ids (see the module docstring)."""
    raw = rule.raw
    for channel in raw["exact_lists"]:
        mine, theirs = pair(runs, f"search/{{week}}/{channel}", ids)
        tally.list_differ.setdefault(str(channel), set()).update(differing_lists(mine, theirs))
    mine, theirs = pair(runs, f"search/{{week}}/{raw['r5_list']}", ids)
    kept = theirs.select(KEYS).join(mine.select(KEYS), on=KEYS, how="semi").height
    tally.r5 = (tally.r5[0] + kept, tally.r5[1] + theirs.height)
    tally.step("r5_list", differing_lists(mine, theirs))
    compare_shared("table", pair(runs, str(raw["table"]), ids), rule, tally)
    mine, theirs = pair(runs, str(raw["panel"]), ids)
    only = mine.select(KEYS).join(theirs.select(KEYS), on=KEYS, how="anti")
    other = theirs.select(KEYS).join(mine.select(KEYS), on=KEYS, how="anti")
    tally.step("panel_rows", queries_of(only) | queries_of(other))
    compare_shared("wide", pair(runs, str(raw["wide"]), ids), rule, tally)
    for arm, folder in raw["scores"].items():
        tally.step(f"{arm}_scores", scores_differ(pair(runs, str(folder), ids)))


def tally_runs(runs: Runs, rule: KRule) -> Tally:
    """Every batch of the compared customers."""
    tally = Tally()
    for start in range(0, runs.ids.size, BATCH_CUSTOMERS):
        compare_batch(runs, runs.ids[start : start + BATCH_CUSTOMERS], rule, tally)
    return tally


def judged_rows(tally: Tally, rule: KRule, compared: int) -> list[dict[str, str]]:
    """Points 1 to 3 as rows of acceptance_full-k2.csv."""
    rows = []
    for channel, differ in tally.list_differ.items():
        outcome = Outcome(not differ, f"{compared} customers; {len(differ)} lists differ")
        rows.append(acceptance_row(PART, "1", (channel, "states/s5m2-kaggle"), "exact", outcome))
    for kind in ("table", "wide"):
        problems = tally.exact_problems.get(kind, [])
        outcome = Outcome(
            not problems, f"columns not derived from R12 or R5 that differ: {problems}"
        )
        rows.append(
            acceptance_row(
                PART,
                "1",
                (f"{kind}: the other columns", "states/s5m2-kaggle"),
                "exact on the rows both hold",
                outcome,
            )
        )
    kept, total = tally.r5
    share = kept / total if total else 0.0
    rows.append(
        acceptance_row(
            PART,
            "2",
            (str(rule.raw["r5_list"]), "states/s5m2-kaggle"),
            f"at least {rule.r5_minimum:g}",
            Outcome(share >= rule.r5_minimum, f"{kept} of {total} pairs kept ({share!r})"),
        )
    )
    low, high = (
        float(rule.raw["derived_min_correlation"]),
        float(rule.raw["derived_max_mean_abs_difference"]),
    )
    for name, correlation in tally.derived.items():
        value, gap = correlation.values()
        outcome = Outcome(
            value >= low and gap <= high,
            f"rows {correlation.n}; correlation {value!r}; mean absolute difference "
            f"{gap!r} of the mean; missing in one run only {correlation.mismatched}",
        )
        rows.append(
            acceptance_row(
                PART,
                "3",
                (name, "states/s5m2-kaggle"),
                f"correlation at least {low:g}, mean absolute difference at most {high:g}",
                outcome,
            )
        )
    return rows


def first_steps(tally: Tally, differing: set[int], steps: Sequence[str]) -> dict[str, int]:
    """For the queries whose Top-12 differ, how many first differ at each step (or none)."""
    counts = {step: 0 for step in (*steps, "none")}
    for query in differing:
        first = next((step for step in steps if query in tally.steps.get(step, set())), "none")
        counts[first] += 1
    return counts


def reported_rows(
    tally: Tally,
    lists: Mapping[str, tuple[pl.DataFrame, pl.DataFrame]],
    rule: KRule,
    ids: np.ndarray,
) -> list[dict[str, str]]:
    """Point 4: the arms' Top-12 statistics, the rows only one run holds, the first steps."""
    rows = []
    compared = set(ids.tolist())
    for arm, (mine, theirs) in lists.items():
        stats, differing = top12_statistics(mine, theirs)
        rows.append(
            acceptance_row(
                PART, "4", (f"top12-{arm}", "the submitted files' shards"), "reported", stats
            )
        )
        counts = first_steps(tally, differing & compared, list(rule.raw["steps"]))
        rows.append(
            acceptance_row(
                PART,
                "4",
                (f"top12-{arm}: the first step that differs", "the compared customers"),
                "reported",
                f"{len(differing & compared)} compared customers differ; first steps {counts}",
            )
        )
    for kind, (only_mine, only_theirs) in tally.only_one.items():
        rows.append(
            acceptance_row(
                PART,
                "4",
                (f"{kind}: rows only one run holds", "both runs"),
                "reported",
                f"only the tick's {only_mine}; only v2-s5-m2's {only_theirs}",
            )
        )
    return rows


@dataclass(frozen=True)
class Top12Agreement:
    """How two runs' Top-12 of the same queries compare.

    Attributes:
        queries: The queries.
        in_order: The queries whose lists are identical, in order.
        as_sets: The queries whose lists hold the same articles.
        mean_shared: The mean number of articles the two lists share.
        differing: The queries whose ordered lists differ.
    """

    queries: int
    in_order: int
    as_sets: int
    mean_shared: float
    differing: set[int]


def top12_agreement(mine: pl.DataFrame, theirs: pl.DataFrame) -> Top12Agreement:
    """Two runs' Top-12 of the same queries (query_id, article_idx, rank) compared."""
    differing = differing_lists(mine, theirs)
    shared = theirs.join(mine, on=KEYS, how="inner").group_by(QUERY).len()
    queries = theirs[QUERY].n_unique()
    as_sets = (
        theirs.group_by(QUERY)
        .agg(pl.col(ARTICLE).sort().alias("a"))
        .join(mine.group_by(QUERY).agg(pl.col(ARTICLE).sort().alias("b")), on=QUERY, how="inner")
    )
    same_sets = as_sets.filter(pl.col("a") == pl.col("b")).height
    mean_shared = float(shared["len"].sum()) / max(queries, 1)
    return Top12Agreement(queries, queries - len(differing), same_sets, mean_shared, differing)


def top12_statistics(mine: pl.DataFrame, theirs: pl.DataFrame) -> tuple[str, set[int]]:
    """top12_agreement in words for a reported row, and the queries whose ordered lists differ."""
    found = top12_agreement(mine, theirs)
    queries = max(found.queries, 1)
    text = (
        f"{found.in_order} of {found.queries} identical in order "
        f"({found.in_order / queries!r}); {found.as_sets} identical as sets "
        f"({found.as_sets / queries!r}); mean shared articles "
        f"{found.mean_shared!r}"
    )
    return text, found.differing
