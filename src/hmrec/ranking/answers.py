"""The answers of an F or V week for v2-s4-m0, and their slices (docs/proposal.md §5.10).

The only module of stage 4 that reads label sets: through hmrec.eval.fv_week_labels, which
refuses every D and T week and records the read FIRST in {state}/results/label_access_{part}.csv
(one table per job part, as every part job writes only its own tables). The reads of m0 (the
user's answer 1 of 2026-12-08): F4's for the check's samples; the V weeks' for the pre-ranker's
samples, the panels' reported recall and the untrained baselines; every panel week's for the
ranker's samples.

The slices are stage 3's (configs/v2/preranking.yaml: slices, the same values as
configs/v2/ranking.yaml): a label is of a new article if the article's first sale is within
new_article_days before the anchor; a query is without history if its customer bought nothing
before it.

This module imports neither torch nor lightgbm.
"""

import numpy as np
import polars as pl

from hmrec.config import load_queries_config
from hmrec.data.catalog import build_catalog
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.fv_week_labels import load_fv_week_answers
from hmrec.eval.slices import USER_SLICE, article_freshness_slices, user_history_slices
from hmrec.preranking.answers import PAIR, WeekAnswers
from hmrec.r6_search.records import part_table_file
from hmrec.ranking.columns import QUERY_ID
from hmrec.ranking.context import RankingRun
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_search.measure import week_labels

LABEL_ACCESS = "label_access"  # label_access_{part}.csv


def week_answers(run: RankingRun, fold: str, access: tuple[str, str]) -> WeekAnswers:
    """The week's label sets (the read recorded first) and their slices.

    Args:
        run: The run; the read is recorded in its state's label_access_{part}.csv.
        fold: The F or V week.
        access: (the table's part, the purpose of the read).

    Raises:
        ValueError: If the week is a D or T week, the slices' settings differ from stage 3's,
            or the candidates' query list is not the week's queries.
    """
    paths, preprocess = run.paths, run.preprocess
    slices = run.stage3.settings.slices
    if slices.new_article_days != run.settings.new_article_days:
        raise ValueError("the new-article slice of stage 4 must be stage 3's")
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    week = run.manifest.get(fold)
    part, purpose = access
    fields = {"run_id": run.run_id, "script": run.script, "git_commit": run.stamp.git_commit,
              "purpose": purpose}  # fmt: skip
    answers = load_fv_week_answers(
        transactions, catalog, week, run.manifest, preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
        (part_table_file(paths, LABEL_ACCESS, part), fields),
    )  # fmt: skip
    articles = article_freshness_slices(
        answers.labels, transactions, week.anchor, preprocess.day_zero, slices.new_article_days
    )
    users = user_history_slices(
        answers.queries, transactions, week.anchor, preprocess.day_zero,
        slices.recent_purchase_days,
    )  # fmt: skip
    labels = week_labels(answers.queries, answers.labels, articles, users)
    frozen = read_week_queries(run.stage3.candidates, fold)
    if not np.array_equal(np.sort(frozen[QUERY_ID].to_numpy()), labels.query_ids):
        raise ValueError(f"{fold}: the candidates' query list differs from the week's queries")
    queries = answers.queries.select(QUERY_ID, "customer_idx").sort(QUERY_ID)
    return WeekAnswers(labels, answers.labels.select(PAIR).unique().sort(PAIR), queries,
                       users.select(QUERY_ID, USER_SLICE), articles)  # fmt: skip


def label_pairs(answers: WeekAnswers) -> pl.DataFrame:
    """One row per label pair of the week: query_id, article_idx (int32), sorted."""
    return answers.pairs.select(pl.col(name).cast(pl.Int32) for name in PAIR)
