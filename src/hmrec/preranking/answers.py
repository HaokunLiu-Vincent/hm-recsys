"""The answers of a D or F week for v2-s3-m0, and their slices (docs/proposal.md §5.7).

The only module of stage 3 that reads label sets: through hmrec.eval.df_week_labels, which
refuses every V and T week and records the read FIRST in {state}/results/label_access_{week}.csv
(one table per week, as every week job writes only its own tables).

The slices are v2-s1-m1's (hmrec.eval.slices, configs/v2/preranking.yaml: slices): a label is
of a new article if the article's first sale is within new_article_days before the anchor; a
query is without history if its customer bought nothing before it. For the misses of a D week
the labels are also classified by the article's pool membership and the customer's earlier
purchases (pool_membership_classes, history_relation_classes).

This module imports neither torch nor lightgbm.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from hmrec.config import load_catalog_config, load_queries_config
from hmrec.data.catalog import build_catalog
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.df_week_labels import load_df_week_answers
from hmrec.eval.label_access import PRERANK_D_LABELS_PURPOSE, PRERANK_F_LABELS_PURPOSE
from hmrec.eval.slices import (
    ARTICLE_SLICE,
    HISTORY_RELATION,
    POOL_CLASS,
    USER_SLICE,
    article_freshness_slices,
    history_relation_classes,
    pool_membership_classes,
    user_history_slices,
)
from hmrec.preranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.preranking.context import PrerankRun
from hmrec.r6_search.records import part_table_file
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_search.measure import WeekLabels, week_labels

LABEL_ACCESS = "label_access"  # label_access_{week}.csv
PAIR = [QUERY_ID, ARTICLE_IDX]


@dataclass(frozen=True)
class WeekAnswers:
    """A week's answers: as arrays (labels) and as tables (for the miss classes).

    Attributes:
        labels: The answers as arrays, with the new-article and no-history slices.
        pairs: One row per label pair: query_id, article_idx, sorted.
        queries: One row per query: query_id, customer_idx, sorted.
        user_slices: One row per query: query_id, user_slice.
        article_slices: One row per label pair: query_id, article_idx, article_slice.
    """

    labels: WeekLabels
    pairs: pl.DataFrame
    queries: pl.DataFrame
    user_slices: pl.DataFrame
    article_slices: pl.DataFrame


def week_answers(run: PrerankRun, fold: str, access: tuple[str, str] | None = None) -> WeekAnswers:
    """The week's label sets (the read recorded first) and their slices.

    Args:
        run: The run; the read is recorded in its state's label_access_{part}.csv.
        fold: The D or F week.
        access: (the table's part, the purpose) of the record; by default the week's own table
            with m0's purpose (a search run of v2-s3-m1 names its own, one table per run).

    Raises:
        ValueError: If the week is a V or T week, or the candidates' query list is not the
            week's queries.
    """
    paths, preprocess = run.paths, run.preprocess
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    week = run.manifest.get(fold)
    if access is None:
        purpose = (PRERANK_D_LABELS_PURPOSE if run.settings.is_d_week(fold)
                   else PRERANK_F_LABELS_PURPOSE)  # fmt: skip
        access = (fold, purpose)
    part, purpose = access
    fields = {"run_id": run.run_id, "script": run.script, "git_commit": run.stamp.git_commit,
              "purpose": purpose}  # fmt: skip
    answers = load_df_week_answers(
        transactions, catalog, week, run.manifest, preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
        (part_table_file(paths, LABEL_ACCESS, part), fields),
    )  # fmt: skip
    slices = run.settings.slices
    articles = article_freshness_slices(
        answers.labels, transactions, week.anchor, preprocess.day_zero, slices.new_article_days
    )
    users = user_history_slices(
        answers.queries, transactions, week.anchor, preprocess.day_zero,
        slices.recent_purchase_days,
    )  # fmt: skip
    labels = week_labels(answers.queries, answers.labels, articles, users)
    frozen = read_week_queries(run.candidates, fold)
    if not np.array_equal(np.sort(frozen[QUERY_ID].to_numpy()), labels.query_ids):
        raise ValueError(f"{fold}: the candidates' query list differs from the week's queries")
    queries = answers.queries.select(QUERY_ID, "customer_idx").sort(QUERY_ID)
    return WeekAnswers(labels, answers.labels.select(PAIR).unique().sort(PAIR), queries,
                       users.select(QUERY_ID, USER_SLICE), articles)  # fmt: skip


def miss_classes(run: PrerankRun, fold: str, answers: WeekAnswers) -> pl.DataFrame:
    """Every label pair of a D week with its four classes (v2-s1-m1's table 5, and the user slice).

    Returns:
        One row per label pair: query_id, article_idx, article_slice, pool_class,
        history_relation, user_slice; sorted.
    """
    paths, preprocess = run.paths, run.preprocess
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    articles = scan_processed_parquet(paths.articles_file, metadata, preprocess).collect()
    anchor = run.manifest.get(fold).anchor
    pool = load_catalog_config(paths.catalog_config_file).active_pool
    pools = pool_membership_classes(
        answers.pairs, transactions, anchor, preprocess.day_zero, pool,
        run.settings.slices.sale_window_days,
    )  # fmt: skip
    history = history_relation_classes(
        answers.pairs, answers.queries, articles, transactions, anchor, preprocess.day_zero
    )
    classes = answers.article_slices.select(*PAIR, ARTICLE_SLICE)
    for table in (pools.select(*PAIR, POOL_CLASS), history.select(*PAIR, HISTORY_RELATION)):
        classes = classes.join(table, on=PAIR, how="left")
    return classes.join(answers.user_slices, on=QUERY_ID, how="left").sort(PAIR)
