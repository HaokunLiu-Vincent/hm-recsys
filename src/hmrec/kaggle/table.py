"""The label-free table of the Kaggle week's predictions (v2-s5-m2; reported, no pass or fail).

docs/proposal.md §5.15; configs/v2/kaggle.yaml (label_free_table). For each scope:

    K01 ... K18   one shard
    K             every customer
    T4            m0's frozen files of T4 (its buyers, at T4's anchor)
    K_T4_buyers   K's predictions restricted to the customers who bought in T4

the statistics:

    customers
    candidates_per_customer        the pre-ranking table's rows (the union at depth 800)
    panel_rows_per_customer        the panel's rows (the top 300)
    {channel}_rows_per_customer    each channel's rows (the user's check 2 of 2026-12-14)
    share_without_history          the customers with no purchase before the anchor
    new_article_share_{order}      the share of the Top-12s' articles first sold at most 28
                                   days before the anchor (blend and lightgbm)
    distinct_articles_{order}      the distinct articles in the Top-12s
    first_is_most_common_{order}   the share of customers whose first article is the most
                                   common first article
    shared_articles_per_customer   the mean number of articles the two files share

No label is read: T4's buyers are m0's query list of T4, and the purchases read are the history
before each anchor.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.data.day_index import date_to_day_index
from hmrec.data.metadata import scan_processed_parquet
from hmrec.kaggle.context import KaggleRun
from hmrec.kaggle.plan import CHANNELS
from hmrec.kaggle.weeks import customer_of
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import verified_folder
from hmrec.ranking.records import write_once
from hmrec.ranking.steps import PANELS_RUN
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.union_search.parts import part_files

TABLE_COLUMNS = ("statistic", "scope", "value")
ORDERS = ("blend", "lightgbm")
CUSTOMER, QUERY = "customer_idx", "query_id"


def rows_per_query(folder: Path) -> pl.DataFrame:
    """query_id and its rows in a committed folder's parts (only the query_id column is read)."""
    frames = [
        pl.read_parquet(path, columns=[QUERY]).group_by(QUERY).len()
        for path in part_files(verified_folder(folder))
    ]
    return pl.concat(frames).group_by(QUERY).agg(pl.col("len").sum())


def top12_of(folder: Path) -> pl.DataFrame:
    """query_id, article_idx, rank of a committed Top-12 folder."""
    return pl.concat(
        [
            pl.read_parquet(path, columns=[QUERY, "article_idx", "rank"])
            for path in part_files(verified_folder(folder))
        ]
    )


def history_customers(run: KaggleRun, anchor: date) -> np.ndarray:
    """The customers with a purchase before the anchor, int32 [n]."""
    paths, preprocess = run.paths, run.base.m0.stage3.preprocess
    transactions = scan_processed_parquet(
        paths.transactions_file, paths.processed_metadata_file, preprocess
    )
    day = date_to_day_index(anchor, preprocess.day_zero)
    found = transactions.filter(pl.col("t_dat_day") < day).select(CUSTOMER).unique().collect()
    return found[CUSTOMER].to_numpy()


def new_articles(run: KaggleRun, anchor: date) -> np.ndarray:
    """The articles first sold at most new_article_days before the anchor, int32 [n]."""
    paths, preprocess = run.paths, run.base.m0.stage3.preprocess
    transactions = scan_processed_parquet(
        paths.transactions_file, paths.processed_metadata_file, preprocess
    )
    day = date_to_day_index(anchor, preprocess.day_zero)
    first = date_to_day_index(
        anchor - timedelta(days=run.settings.new_article_days), preprocess.day_zero
    )
    firsts = (
        transactions.filter(pl.col("t_dat_day") < day)
        .group_by("article_idx")
        .agg(pl.col("t_dat_day").min().alias("first"))
        .collect()
    )
    return firsts.filter(pl.col("first") >= first)["article_idx"].to_numpy()


def top12_stats(tops: dict[str, pl.DataFrame], new: np.ndarray) -> dict[str, float]:
    """The Top-12 statistics of one scope (tops: order -> customer_idx, article_idx, rank)."""
    stats: dict[str, float] = {}
    for order, frame in tops.items():
        is_new = np.isin(frame["article_idx"].to_numpy(), new)
        stats[f"new_article_share_{order}"] = float(is_new.mean()) if is_new.size else 0.0
        stats[f"distinct_articles_{order}"] = float(frame["article_idx"].n_unique())
        firsts = frame.filter(pl.col("rank") == 1)["article_idx"]
        common = firsts.value_counts(sort=True)["count"][0] if firsts.len() else 0
        stats[f"first_is_most_common_{order}"] = float(common) / max(firsts.len(), 1)
    keys = [CUSTOMER, "article_idx"]
    shared = tops["blend"].select(keys).join(tops["lightgbm"].select(keys), on=keys, how="inner")
    customers = max(tops["blend"][CUSTOMER].n_unique(), 1)
    stats["shared_articles_per_customer"] = shared.height / customers
    return stats


def scope_stats(
    counts: dict[str, pl.DataFrame],
    tops: dict[str, pl.DataFrame],
    customers: np.ndarray,
    extra: tuple[np.ndarray, np.ndarray],
) -> dict[str, float]:
    """Every statistic of one scope.

    Args:
        counts: name -> customer_idx and its rows (table, panel, each channel).
        tops: order -> customer_idx, article_idx, rank.
        customers: The scope's customers, int32 [n].
        extra: (the customers with history before the anchor, the new articles).
    """
    history, new = extra
    stats: dict[str, float] = {"customers": float(customers.size)}
    for name, frame in counts.items():
        inside = frame.filter(pl.col(CUSTOMER).is_in(customers))
        stats[f"{name}_per_customer"] = float(inside["len"].sum()) / max(customers.size, 1)
    stats["share_without_history"] = float((~np.isin(customers, history)).mean())
    scoped = {
        order: frame.filter(pl.col(CUSTOMER).is_in(customers)) for order, frame in tops.items()
    }
    return {**stats, **top12_stats(scoped, new)}


def week_counts(
    paths: RecallDiagnosisPaths, week: str, to_customers: Callable[[np.ndarray], np.ndarray]
) -> dict[str, pl.DataFrame]:
    """The week's rows per customer in its table, panel and channels (customer_idx, len)."""
    folders = {
        "candidates": paths.prerank_output_dir(week, "table"),
        "panel_rows": paths.prerank_search_dir(PANELS_RUN, week),
    }
    folders |= {f"{channel}_rows": paths.search_week_dir(week) / channel for channel in CHANNELS}
    counts = {}
    for name, folder in folders.items():
        frame = rows_per_query(folder)
        counts[name] = frame.with_columns(
            pl.Series(CUSTOMER, to_customers(frame[QUERY].to_numpy()))
        )
    return counts


def week_tops(
    paths: RecallDiagnosisPaths, week: str, to_customers: Callable[[np.ndarray], np.ndarray]
) -> dict[str, pl.DataFrame]:
    """The week's Top-12s: order -> customer_idx, article_idx, rank."""
    tops = {}
    for order in ORDERS:
        frame = top12_of(paths.final_test_dir(f"top12-{order}", week))
        tops[order] = frame.with_columns(
            pl.Series(CUSTOMER, to_customers(frame[QUERY].to_numpy()))
        ).drop(QUERY)
    return tops


def gather(parts: list[dict[str, pl.DataFrame]]) -> dict[str, pl.DataFrame]:
    """The shards' frames put together, name by name."""
    return {name: pl.concat([part[name] for part in parts]) for name in parts[0]}


def run_table(run: KaggleRun, part: str) -> list[dict[str, str]]:
    """The table (written once into results/label_free_k_{part}.csv); its rows."""
    rows: list[dict[str, str]] = []
    k_extra = (
        history_customers(run, run.settings.week.anchor),
        new_articles(run, run.settings.week.anchor),
    )
    all_counts, all_tops = [], []
    for shard in run.settings.shard_names():

        def to_customers(ids: np.ndarray, shard: str = shard) -> np.ndarray:
            return customer_of(run.settings, shard, ids)

        counts, tops = (
            week_counts(run.paths, shard, to_customers),
            week_tops(run.paths, shard, to_customers),
        )
        first, end = run.settings.shard_range(shard)
        stats = scope_stats(counts, tops, np.arange(first, end, dtype=np.int32), k_extra)
        rows += [
            {"statistic": name, "scope": shard, "value": repr(value)}
            for name, value in stats.items()
        ]
        all_counts.append(counts)
        all_tops.append(tops)
    counts, tops = gather(all_counts), gather(all_tops)
    everyone = np.arange(run.settings.customers, dtype=np.int32)
    t4 = run.settings.week.window[-1]
    t4_queries = read_week_queries(run.test(), t4).select(QUERY, CUSTOMER)
    buyers = t4_queries[CUSTOMER].to_numpy()
    for scope, customers in (("K", everyone), ("K_T4_buyers", buyers)):
        stats = scope_stats(counts, tops, customers, k_extra)
        rows += [
            {"statistic": name, "scope": scope, "value": repr(value)}
            for name, value in stats.items()
        ]
    mapping = dict(zip(t4_queries[QUERY].to_list(), t4_queries[CUSTOMER].to_list(), strict=True))

    def t4_customers(ids: np.ndarray) -> np.ndarray:
        return np.array([mapping[int(i)] for i in ids], dtype=np.int32)

    anchor = run.manifest.get(t4).anchor
    stats = scope_stats(
        week_counts(run.test(), t4, t4_customers),
        week_tops(run.test(), t4, t4_customers),
        buyers,
        (history_customers(run, anchor), new_articles(run, anchor)),
    )
    rows += [
        {"statistic": name, "scope": t4, "value": repr(value)} for name, value in stats.items()
    ]
    write_once(run.results / f"label_free_k_{part}.csv", TABLE_COLUMNS, rows)
    return rows
