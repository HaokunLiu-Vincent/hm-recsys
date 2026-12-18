"""The closed week's label sets for the close tasks, through stage 6's door (docs/mlops_v2.md §4.2).

The only module that imports hmrec.eval.s6_close_labels (tests/unit/test_tick_v2_code_rules.py).
c2-evaluate and c3-samples of the tick at the Kaggle week's anchor close T4: they read T4's label
sets here, each read recorded FIRST in label_access_<task>.csv of the tick's work state. The door
refuses every other week, task, anchor and job. The answers are built as stage 5 built them
(hmrec.depth_followup.answers, hmrec.kaggle.samples): the label sets, the slices of stage 3, and a
check that the closed week's frozen query list holds exactly the week's buyers. Nothing here
computes a metric.
"""

import numpy as np

from hmrec.config import load_queries_config
from hmrec.data.catalog import build_catalog
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.s6_close_labels import CloseRead, load_close_answers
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


def closed_week_answers(
    view: TickView, ranking: RankingRun, task: str, closed: RecallDiagnosisPaths
) -> WeekAnswers:
    """The closed week's label sets with the slices, after the read was recorded.

    Args:
        view: The closing tick's view (its work state records the read).
        ranking: Stage 4's context of the closed week (hmrec.final_test.context.week_view).
        task: "c2-evaluate" or "c3-samples".
        closed: The state that holds the closed week's frozen query list (the previous release's
            work state).

    Raises:
        ValueError: On every refusal of the door (nothing is read then), or if the closed week's
            query list is not the week's buyers.
    """
    week = view.settings.windows[view.tick.week][-1]
    paths, preprocess = view.paths, ranking.preprocess
    slices = ranking.stage3.settings.slices
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    fold = view.manifest.get(week)
    fields = {"run_id": view.run_id, "script": view.script, "git_commit": view.stamp.git_commit}
    setup = (
        preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
    )
    read = CloseRead(read_v2_milestone(), task, view.tick.anchor)
    answers = load_close_answers(
        transactions,
        catalog,
        fold,
        view.manifest,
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
    frozen = read_week_queries(closed, week)
    if not np.array_equal(np.sort(frozen[QUERY_ID].to_numpy()), labels.query_ids):
        raise ValueError(f"{week}: the closed week's query list is not the week's buyers")
    queries = answers.queries.select(QUERY_ID, "customer_idx").sort(QUERY_ID)
    return WeekAnswers(
        labels,
        answers.labels.select(PAIR).unique().sort(PAIR),
        queries,
        users.select(QUERY_ID, USER_SLICE),
        articles,
    )
