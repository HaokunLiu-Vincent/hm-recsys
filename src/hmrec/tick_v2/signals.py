"""The signals of a full-customer week and the cost flags (docs/mlops_v2.md §12.1; v2-s6-m2).

Built before the smoke (the user's answer 2 of 2026-12-19). Where the tick already writes the
numbers, their records are aggregated and no shard's table is read again:

    same week (o8-publish)
        candidates per query at depth 800   the table steps' rows of the shards' generation
                                            tables (prerank_generation_<shard>.csv)
        each channel's rows per query       the channel steps' rows of part C's generation
                                            tables (frozen_generation_<shard>.csv), over the
                                            shards' queries
        each wide column's missing rate     the shards' wide statistics (wide_stats_<shard>.csv),
        and mean                            weighted by their rows; the pre-ranker's score mean is
                                            the wide column prerank_score's
        the popularity share                the served Top-12's rows among the 100 most popular
                                            articles of the 7 days before the anchor (the tick's
                                            own transactions, through hmrec.data.asof)
        the new articles' share             the served Top-12's rows whose article was first sold
                                            at most 28 days before the anchor (stage 3's slices,
                                            hmrec.eval.slices: one definition)
        the customers without history       the share of the week's queries with no purchase
                                            before the anchor (the same slices)
    cost (o8-publish)
        a task's minutes                    each unit's done try against its worst minutes
                                            (configs/v2/tick.yaml, plan.lists): a flag above it
        the tick's computed cost            every try of the attempt (start to end, by its
                                            machine's price) plus each run's fee: a flag above 1.5
                                            times the realistic plan, the alert tick_cost above
                                            the worst (o8-publish's own minutes are not in it). A
                                            killed try that could not record its seconds counts its
                                            task's whole time limit, the most it can have run
                                            (v2-s6-m3)

These functions give each signal's value; its history and what it raises are hmrec.tick_v2.rules'
(v2-s6-m3). This module imports neither torch nor lightgbm.
"""

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl

from hmrec.csv_records import read_rows
from hmrec.data.asof import history_window
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.slices import USER_SLICE, article_freshness_slices, user_history_slices
from hmrec.r6_search.records import part_table_file
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.tick_v2.monitoring import COST, NOTHING, SAME_WEEK, Signal
from hmrec.tick_v2.settings import TaskSettings
from hmrec.tick_v2.view import TickView

ARTICLE_SLICE = "article_slice"
WIDE_STATS_COLUMNS = (
    "week", "column", "group", "rows", "missing", "missing_rate", "min", "max", "mean",
)  # fmt: skip
GENERATION_KEYS = ("step", "rows")


def ratio(numerator: float, denominator: float) -> float:
    """Numerator / denominator, NaN when the denominator is 0."""
    return numerator / denominator if denominator else float("nan")


def step_rows(view: TickView, table: str, shard: str) -> dict[str, int]:
    """The rows of each step of a shard's generation table (its last row of a step).

    The table has many columns; only "step" and "rows" are read (csv.DictReader), as m1's
    comparison learned (hmrec.tick_v2.compare.step_table_rows).

    Raises:
        ValueError: If the table lacks one of the two columns.
    """
    path = part_table_file(view.paths, table, shard)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        missing = [name for name in GENERATION_KEYS if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name} has no column {missing}")
        return {row["step"]: int(row["rows"]) for row in reader}


def generation_signals(view: TickView, shards: Sequence[str], queries: int) -> list[Signal]:
    """Candidates per query at depth 800 and each channel's rows per query, from the records."""
    channels = list(view.m0.stage3.lock.quotas)
    table_rows, channel_rows = 0, dict.fromkeys(channels, 0)
    for shard in shards:
        table_rows += step_rows(view, "prerank_generation", shard).get("table", 0)
        frozen = step_rows(view, "frozen_generation", shard)
        for channel in channels:
            channel_rows[channel] += frozen.get(channel, 0)
    signals = [Signal(SAME_WEEK, "candidates_per_query_800", ratio(table_rows, queries), (),
                      NOTHING)]  # fmt: skip
    for channel, rows in channel_rows.items():
        signals.append(Signal(SAME_WEEK, f"rows_per_query:{channel}", ratio(rows, queries), (),
                              NOTHING))  # fmt: skip
    return signals


def wide_signals(view: TickView, shards: Sequence[str]) -> list[Signal]:
    """Each wide column's missing rate and mean over every shard, from the wide statistics."""
    frames = [
        pl.DataFrame(
            read_rows(part_table_file(view.paths, "wide_stats", shard), WIDE_STATS_COLUMNS)
        )  # fmt: skip
        for shard in shards
    ]
    stats = pl.concat(frames).with_columns(
        pl.col("rows", "missing").cast(pl.Float64), pl.col("mean").cast(pl.Float64)
    )
    present = pl.col("rows") - pl.col("missing")
    summed = stats.group_by("column", maintain_order=True).agg(
        (pl.col("missing").sum() / pl.col("rows").sum()).alias("missing_rate"),
        ((pl.col("mean") * present).sum() / present.sum()).alias("mean"),
    )
    signals = []
    for column, missing_rate, mean in summed.iter_rows():
        signals.append(Signal(SAME_WEEK, f"wide_missing_rate:{column}", missing_rate, (), NOTHING))
        signals.append(Signal(SAME_WEEK, f"wide_mean:{column}", mean, (), NOTHING))
    return signals


def tick_transactions(view: TickView) -> pl.LazyFrame:
    """The tick's own transactions (every row before the anchor), through the processed check."""
    paths, preprocess = view.paths, view.m0.stage3.preprocess
    return scan_processed_parquet(paths.transactions_file, paths.processed_metadata_file,
                                  preprocess)  # fmt: skip


def popularity_share(view: TickView, served: pl.DataFrame, popularity: tuple[int, int]) -> float:
    """The served rows' share among the `top` most popular articles of the `days` before the anchor.

    Popularity is the count of purchase lines in [anchor - days, anchor) (hmrec.data.asof); ties
    go to the smaller article_idx.
    """
    days, top = popularity
    day_zero = view.m0.stage3.preprocess.day_zero
    lines = history_window(tick_transactions(view), view.tick.anchor, day_zero, days,
                           [ARTICLE_IDX])  # fmt: skip
    counts = lines.group_by(ARTICLE_IDX).len().sort(["len", ARTICLE_IDX], descending=[True, False])
    popular = counts.head(top).select(ARTICLE_IDX)
    hits = served.join(popular, on=ARTICLE_IDX, how="semi").height
    return ratio(hits, served.height)


def freshness_shares(
    view: TickView, served: pl.DataFrame, shards: Sequence[str]
) -> tuple[float, float]:
    """(the new articles' share of the served rows, the customers without history's share)."""
    slices = view.m0.stage3.settings.slices
    day_zero, anchor = view.m0.stage3.preprocess.day_zero, view.tick.anchor
    transactions = tick_transactions(view)
    pairs = served.select(QUERY_ID, ARTICLE_IDX).unique().sort(QUERY_ID, ARTICLE_IDX)
    articles = article_freshness_slices(pairs, transactions, anchor, day_zero,
                                        slices.new_article_days)  # fmt: skip
    new = articles.filter(pl.col(ARTICLE_SLICE) == "new_article").height
    queries = pl.concat([read_week_queries(view.paths, shard).select(QUERY_ID, "customer_idx")
                         for shard in shards])  # fmt: skip
    users = user_history_slices(queries, transactions, anchor, day_zero,
                                slices.recent_purchase_days)  # fmt: skip
    without = users.filter(pl.col(USER_SLICE) == "no_history").height
    return ratio(new, articles.height), ratio(without, users.height)


def full_week_signals(
    view: TickView, shards: Sequence[str], served: pl.DataFrame, popularity: tuple[int, int]
) -> list[Signal]:
    """The same-week signals of a full-customer week (see the module docstring)."""
    queries = served[QUERY_ID].n_unique()
    new_share, without_share = freshness_shares(view, served, shards)
    return [
        *generation_signals(view, shards, queries),
        *wide_signals(view, shards),
        Signal(
            SAME_WEEK, "popularity_share", popularity_share(view, served, popularity), (), NOTHING
        ),  # fmt: skip
        Signal(SAME_WEEK, "new_article_share", new_share, (), NOTHING),
        Signal(SAME_WEEK, "no_history_share", without_share, (), NOTHING),
    ]


# ---------------------------------------------------------------- the cost flags


@dataclass(frozen=True)
class CostPlan:
    """A tick's plan for the cost flags (configs/v2/tick.yaml, plan.lists.<list>).

    Attributes:
        minutes: Each task's realistic minutes.
        worst_factor: The worst case's factor of the minutes.
        usd: The tick's (realistic, worst) computed cost.
        prices: USD per hour of each machine ("cpu", "gpu").
        machines: Each task's machine.
        fee: The fee of one run.
        limits: Each task's time limit in minutes (what a killed try counts).
    """

    minutes: Mapping[str, float]
    worst_factor: float
    usd: tuple[float, float]
    prices: Mapping[str, float]
    machines: Mapping[str, str]
    fee: float
    limits: Mapping[str, float]


def task_of(unit: str, tasks: Sequence[str]) -> str:
    """The task of a unit ("o5-shard-s03" -> "o5-shard")."""
    return max((task for task in tasks if unit == task or unit.startswith(f"{task}-")), key=len)


def cost_signals(
    rows: Sequence[Mapping[str, str]], attempt: tuple[str, int], plan: CostPlan
) -> tuple[list[Signal], bool]:
    """The cost flags of an attempt (see the module docstring); and whether tick_cost is raised.

    Args:
        rows: Every try's row of the pipeline state (results/tasks/).
        attempt: (the anchor, the attempt).
        plan: The tick's plan.
    """
    anchor, number = attempt
    own = [row for row in rows if row["anchor"] == anchor and row["attempt"] == str(number)]
    signals, usd = [], 0.0
    for row in own:
        task = task_of(row["unit"], list(plan.minutes))
        minutes = float(row["seconds"]) / 60.0 if row["seconds"] else plan.limits[task]
        usd += minutes / 60.0 * plan.prices[plan.machines[task]]
        if row["status"] == "done":
            worst = plan.minutes[task] * plan.worst_factor
            raised = NOTHING if minutes <= worst else f"flag: above its worst {worst:g} minutes"
            signals.append(Signal(COST, f"minutes:{row['unit']}", minutes, (), raised))
    usd += plan.fee * len({row["run"] for row in own})
    realistic, worst = plan.usd
    alert = usd > worst
    if alert:
        raised = f"alert tick_cost: above the worst {worst:g} USD"
    elif usd > 1.5 * realistic:
        raised = f"flag: above 1.5 times the realistic {realistic:g} USD"
    else:
        raised = NOTHING
    signals.append(Signal(COST, "tick_usd_so_far", usd, (), raised))
    return signals, alert


def plan_of(raw: Mapping[str, Any], list_name: str, week: str, prices: Mapping[str, float],
            tasks: Mapping[str, TaskSettings]) -> CostPlan:  # fmt: skip
    """The cost plan of a full-customer tick from configs/v2/tick.yaml's plan and tasks."""
    plan = raw["plan"]
    listed = plan["lists"][list_name]
    usd = listed["usd"][week]
    return CostPlan(
        {str(task): float(value) for task, value in listed["minutes"].items()},
        float(plan["worst_factor"]),
        (float(usd["realistic"]), float(usd["worst"])),
        prices,
        {name: task.machine for name, task in tasks.items()},
        float(raw["pipeline_run_fee_usd"]),
        {name: float(task.timeout_minutes) for name, task in tasks.items()},
    )
