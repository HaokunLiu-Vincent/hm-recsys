"""The closed week's label sets for the close tasks, through stage 6's door (docs/mlops_v2.md §4.2).

The only module that imports hmrec.eval.s6_close_labels (tests/unit/test_tick_v2_code_rules.py).
c2-evaluate and c3-samples of the tick at the Kaggle week's anchor close T4: they read T4's label
sets here, each read recorded FIRST in label_access_<task>.csv of the tick's work state. The door
refuses every other week, task, anchor and job. The answers are built as stage 5 built them
(hmrec.depth_followup.answers, hmrec.kaggle.samples): the label sets, the slices of stage 3, and a
check that the closed week's frozen query list holds exactly the week's buyers. Nothing here
computes a metric.
"""

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from hmrec.config import load_queries_config
from hmrec.data.catalog import build_catalog
from hmrec.data.folds import FoldManifest
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.s6_close_labels import CloseRead, load_close_answers, load_close_purchase_values
from hmrec.eval.slices import USER_SLICE, article_freshness_slices, user_history_slices
from hmrec.paths import RecallDiagnosisPaths
from hmrec.preranking.answers import PAIR, WeekAnswers
from hmrec.r6_search.records import part_table_file
from hmrec.ranking.answers import LABEL_ACCESS
from hmrec.ranking.columns import QUERY_ID
from hmrec.ranking.context import RankingRun
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_search.measure import week_labels
from hmrec.tick_v2.view import TickView
from hmrec.v2_runtime import read_v2_milestone


@dataclass(frozen=True)
class ClosedTarget:
    """Which week's labels are read, by which tick, in which view of the manifest.

    Attributes:
        week: The closed week (T4).
        read_anchor: The anchor of the tick that closes it (the door's rule).
        manifest: The fold manifest's view (K right after T4, the door's rule).
    """

    week: str
    read_anchor: date
    manifest: FoldManifest


def closed_week_answers(
    view: TickView,
    ranking: RankingRun,
    task: str,
    closed: tuple[RecallDiagnosisPaths, bool],
    target: ClosedTarget | None = None,
) -> WeekAnswers:
    """The closed week's label sets with the slices, after the read was recorded.

    Args:
        view: The closing tick's view (its work state records the read).
        ranking: Stage 4's context of the closed week (hmrec.final_test.context.week_view).
        task: "c2-evaluate" or "c3-samples".
        closed: (the state that holds the closed week's query list, whether that list is every
            customer of a full-customer week). A buyers-mode list (the previous release's, or the
            buyers' view c3-samples moved) must be exactly the week's buyers; a full-customer list
            must hold every buyer (else a buyer is missing from the kept rows, docs/mlops_v2.md §7).
        target: The week, the reading tick's anchor and the manifest's view; by default the
            closing tick's own (its window's last week, its anchor, its view). The exact check of
            §7 names T4, the Kaggle week's anchor and the view with K after T4 itself.

    Raises:
        ValueError: On every refusal of the door (nothing is read then), or if the closed week's
            query list is not the week's buyers (or misses one).
    """
    if target is None:
        target = ClosedTarget(view.settings.windows[view.tick.week][-1], view.tick.anchor,
                              view.manifest)  # fmt: skip
    week = target.week
    paths, preprocess = view.paths, ranking.preprocess
    slices = ranking.stage3.settings.slices
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    fold = target.manifest.get(week)
    fields = {"run_id": view.run_id, "script": view.script, "git_commit": view.stamp.git_commit}
    setup = (
        preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
    )
    read = CloseRead(read_v2_milestone(), task, target.read_anchor, paths.state_root.name)
    answers = load_close_answers(
        transactions,
        catalog,
        fold,
        target.manifest,
        setup,
        (part_table_file(paths, LABEL_ACCESS, task), fields),
        read,
    )
    articles = article_freshness_slices(
        answers.labels, transactions, fold.anchor, preprocess.day_zero, slices.new_article_days
    )
    users = user_history_slices(
        answers.queries, transactions, fold.anchor, preprocess.day_zero, slices.recent_purchase_days
    )
    labels = week_labels(answers.queries, answers.labels, articles, users)
    closed_paths, every_customer = closed
    frozen = read_week_queries(closed_paths, week)
    queries = answers.queries.select(QUERY_ID, "customer_idx").sort(QUERY_ID)
    if every_customer:
        kept = np.isin(queries["customer_idx"].to_numpy(), frozen["customer_idx"].to_numpy())
        if not kept.all():
            raise ValueError(f"{week}: {int((~kept).sum())} buyers are missing from the shards")
    elif not np.array_equal(np.sort(frozen[QUERY_ID].to_numpy()), labels.query_ids):
        raise ValueError(f"{week}: the closed week's query list is not the week's buyers")
    return WeekAnswers(
        labels,
        answers.labels.select(PAIR).unique().sort(PAIR),
        queries,
        users.select(QUERY_ID, USER_SLICE),
        articles,
    )


def closed_purchase_values(view: TickView, ranking: RankingRun) -> pl.DataFrame:
    """What every buyer of the closed week paid for each article (the hit value), read first.

    c2-evaluate only, through stage 6's door (load_close_purchase_values), the read recorded first
    in label_access_c2-evaluate.csv. One row per (customer_idx, article_idx) with purchase_value.
    """
    week = view.settings.windows[view.tick.week][-1]
    paths, preprocess = view.paths, ranking.preprocess
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    fields = {"run_id": view.run_id, "script": view.script, "git_commit": view.stamp.git_commit}
    return load_close_purchase_values(
        transactions,
        catalog,
        (view.manifest.get(week), view.manifest, preprocess.day_zero),
        (part_table_file(paths, LABEL_ACCESS, "c2-evaluate"), fields),
        CloseRead(read_v2_milestone(), "c2-evaluate", view.tick.anchor, paths.state_root.name),
    )
