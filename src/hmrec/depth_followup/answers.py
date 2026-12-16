"""The labels of a week for v2-s5-m3 (docs/proposal.md §5.16): the ONLY module that reads them.

    F or V week   through stage 4's hmrec.ranking.answers.week_answers (the F/V door
                  hmrec.eval.fv_week_labels), with m3's purpose DEPTH_FV_LABELS_PURPOSE
    T week        through m3's own door hmrec.eval.depth_t_labels, as training labels (T1-T3: the
                  pre-ranker's and the ranker's samples) or for the one added evaluation
                  (T1-T4, part eval-T, once)

Each read is recorded first, in label_access_{part}.csv of the view's state. The slices are
stage 3's (they are part of the answers, as stage 4 builds them).

This module imports neither torch nor lightgbm.
"""

import numpy as np

from hmrec.config import load_queries_config
from hmrec.data.catalog import build_catalog
from hmrec.data.metadata import scan_processed_parquet
from hmrec.depth_followup.context import DepthView
from hmrec.depth_followup.records import values_table
from hmrec.depth_followup.settings import EVAL_T
from hmrec.eval.depth_t_labels import DepthTRead, load_depth_t_answers
from hmrec.eval.label_access import DEPTH_FV_LABELS_PURPOSE
from hmrec.eval.slices import USER_SLICE, article_freshness_slices, user_history_slices
from hmrec.preranking.answers import PAIR, WeekAnswers
from hmrec.r6_search.records import part_table_file
from hmrec.ranking.answers import LABEL_ACCESS, week_answers
from hmrec.ranking.columns import QUERY_ID
from hmrec.ranking.context import RankingRun
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_search.measure import week_labels
from hmrec.v2_runtime import read_v2_milestone

T_PHASE = "T"


def t_answers(view: DepthView, ranking: RankingRun, week: str, access: tuple[str, str]) -> (
    WeekAnswers
):  # fmt: skip
    """A T week's label sets through m3's door (the read recorded first), with the slices.

    Args:
        view: The view (the main one: the control check reads no T week).
        ranking: Stage 4's context of the week (hmrec.final_test.context.week_view).
        week: T1-T4.
        access: (the table's part, the use: "training" or "evaluation").

    Raises:
        ValueError: On every refusal of the door (nothing is read then), or if the candidates'
            query list is not the week's queries.
    """
    part, use = access
    paths, preprocess = ranking.paths, ranking.preprocess
    slices = ranking.stage3.settings.slices
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    fold = view.manifest.get(week)
    fields = {"run_id": view.run_id, "script": view.script, "git_commit": view.stamp.git_commit}
    read = DepthTRead(use, read_v2_milestone(), values_table(view.results, EVAL_T))
    setup = (
        preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
    )
    answers = load_depth_t_answers(transactions, catalog, fold, view.manifest, setup,
                                   (part_table_file(view.paths, LABEL_ACCESS, part), fields),
                                   read)  # fmt: skip
    articles = article_freshness_slices(answers.labels, transactions, fold.anchor,
                                        preprocess.day_zero, slices.new_article_days)  # fmt: skip
    users = user_history_slices(answers.queries, transactions, fold.anchor, preprocess.day_zero,
                                slices.recent_purchase_days)  # fmt: skip
    labels = week_labels(answers.queries, answers.labels, articles, users)
    frozen = read_week_queries(ranking.stage3.candidates, week)
    if not np.array_equal(np.sort(frozen[QUERY_ID].to_numpy()), labels.query_ids):
        raise ValueError(f"{week}: the candidates' query list differs from the week's queries")
    queries = answers.queries.select(QUERY_ID, "customer_idx").sort(QUERY_ID)
    return WeekAnswers(labels, answers.labels.select(PAIR).unique().sort(PAIR), queries,
                       users.select(QUERY_ID, USER_SLICE), articles)  # fmt: skip


def answers_of(view: DepthView, ranking: RankingRun, week: str, access: tuple[str, str]) -> (
    WeekAnswers
):  # fmt: skip
    """A week's answers: an F or V week through stage 4's door, a T week through m3's.

    Args:
        view: The view.
        ranking: Stage 4's context of the week.
        week: The week.
        access: (the table's part, the use of a T week's labels: "training" or "evaluation").
    """
    if view.phase(week) == T_PHASE:
        return t_answers(view, ranking, week, access)
    return week_answers(ranking, week, (access[0], DEPTH_FV_LABELS_PURPOSE))
