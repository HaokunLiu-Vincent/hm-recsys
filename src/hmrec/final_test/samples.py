"""The labels of a training week and the ranker's samples of v2-s5-m0 (docs/proposal.md §5.14).

The ONLY module of stage 5's path that reads label sets (the evaluation has its own door):

    V4 (the rehearsal)   through stage 4's hmrec.ranking.answers.week_answers (the F/V door
                         hmrec.eval.fv_week_labels), with the rehearsal's purpose
    T1, T2, T3           through hmrec.eval.t_train_labels, which refuses every other week (T4
                         included) before anything is read, with the purpose
                         FINAL_TRAINING_LABELS_PURPOSE

Each read is recorded first in {m0's state}/results/label_access_{part}.csv. The labels mark the
positives of the training samples and nothing else: this module computes no metric, recall, hit
count or comparison of a week's predictions with its purchases, and its records carry no count
of labelled rows (blind records, hmrec.final_test.records).

The ranker's samples are stage 4's (hmrec.ranking.samples.sample_index: v1's draw, seed 42),
one part per part of the week's wide table, written into ranking/{week}/samples/ of m0's state.

This module imports neither torch nor lightgbm.
"""

from pathlib import Path

import numpy as np
import polars as pl

from hmrec.config import load_queries_config
from hmrec.data.catalog import build_catalog
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.slices import USER_SLICE, article_freshness_slices, user_history_slices
from hmrec.eval.t_train_labels import load_t_training_answers
from hmrec.final_test.context import FinalTestRun, week_view
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    CHECKS,
    FILE_COLUMNS,
    FILES,
    check_row,
    folder_rows,
    write_rows,
)
from hmrec.preranking.answers import PAIR, WeekAnswers
from hmrec.preranking.columns import check_frame
from hmrec.r6_search.records import commit_folder, output_is_done, part_table_file, verified_folder
from hmrec.ranking.answers import LABEL_ACCESS, week_answers
from hmrec.ranking.columns import QUERY_ID
from hmrec.ranking.context import RankingRun
from hmrec.ranking.samples import SAMPLE_SCHEMA, sample_index
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_search.measure import week_labels
from hmrec.union_search.parts import part_files, part_name

SAMPLES, WIDE = "samples", "wide"
KEYS = [QUERY_ID, "article_idx"]


def training_answers(run: FinalTestRun, ranking: RankingRun, week: str, part: str) -> WeekAnswers:
    """T1, T2 or T3's label sets for the samples (the read recorded first), with the slices.

    Stage 4's week_answers with the T training door instead of the F/V one; the slices are
    stage 3's, as there (they are part of the answers, not a measure of anything).

    Raises:
        ValueError: For any week but T1-T3 (nothing is read then), or if the candidates' query
            list is not the week's queries.
    """
    paths, preprocess = ranking.paths, ranking.preprocess
    slices = ranking.stage3.settings.slices
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    fold = run.manifest.get(week)
    fields = {"run_id": run.run_id, "script": run.script, "git_commit": run.stamp.git_commit}
    answers = load_t_training_answers(
        transactions, catalog, fold, run.manifest, preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
        (part_table_file(run.paths, LABEL_ACCESS, part), fields),
    )  # fmt: skip
    articles = article_freshness_slices(
        answers.labels, transactions, fold.anchor, preprocess.day_zero, slices.new_article_days
    )
    users = user_history_slices(
        answers.queries, transactions, fold.anchor, preprocess.day_zero,
        slices.recent_purchase_days,
    )  # fmt: skip
    labels = week_labels(answers.queries, answers.labels, articles, users)
    frozen = read_week_queries(ranking.stage3.candidates, week)
    if not np.array_equal(np.sort(frozen[QUERY_ID].to_numpy()), labels.query_ids):
        raise ValueError(f"{week}: the candidates' query list differs from the week's queries")
    queries = answers.queries.select(QUERY_ID, "customer_idx").sort(QUERY_ID)
    return WeekAnswers(labels, answers.labels.select(PAIR).unique().sort(PAIR), queries,
                       users.select(QUERY_ID, USER_SLICE), articles)  # fmt: skip


def answers_for_samples(
    run: FinalTestRun, ranking: RankingRun, week: str, part: str
) -> WeekAnswers:
    """A training week's answers: V4's through stage 4's door, T1-T3's through the T door.

    Raises:
        ValueError: For a week that is neither the rehearsal's nor T1-T3 (T4 included).
    """
    if run.is_rehearsal_week(week):
        return week_answers(ranking, week, (part, run.purpose("v4")))
    return training_answers(run, ranking, week, part)


def ranker_samples(run: FinalTestRun, ranking: RankingRun, week: str, part: str) -> Path:
    """The week's ranker samples, one part per wide part, committed with a blind record.

    Returns:
        The committed folder (ranking/{week}/samples/ of m0's state).
    """
    target = run.paths.ranking_output_dir(week, SAMPLES)
    if output_is_done(target):
        return verified_folder(target)
    answers = answers_for_samples(run, ranking, week, part)
    wide = part_files(verified_folder(run.paths.ranking_output_dir(week, WIDE)))
    staged = run.paths.ranking_staging_dir(run.run_id) / f"{SAMPLES}-{week}"
    staged.mkdir(parents=True, exist_ok=False)
    sampling = ranking.settings.sampling
    for chunk, path in enumerate(wide):
        keys = pl.read_parquet(path, columns=KEYS)
        sample = sample_index(keys, answers.labels, sampling.seed)
        check_frame(sample, SAMPLE_SCHEMA, f"{week} samples {part_name(chunk)}")
        sample.write_parquet(staged / part_name(chunk))
    # A blind record: the week, the run and the sampling, no count of rows or positives.
    commit_folder(staged, target, {"week": week, "fold": week, "run_id": run.run_id,
                                   "negatives_per_positive": sampling.negatives_per_positive,
                                   "seed": sampling.seed})  # fmt: skip
    return verified_folder(target)


def run_samples_part(run: FinalTestRun, part: str) -> None:
    """samples-T: the ranker samples of T1-T3 (their labels through the T training door)."""
    files, checks = [], []
    for week in run.settings.part(part).weeks:
        ranking, _ = week_view(run, week)
        folder = ranker_samples(run, ranking, week, part)
        files += folder_rows(part, SAMPLES, week, folder, run.paths.state_root)
        checks.append(check_row(part, week, SAMPLES, "aligned with the wide table; blind record"))
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
