"""T4's training samples for the Kaggle week: the pre-ranker's and the ranker's (v2-s5-m2).

docs/proposal.md §5.15. K trains on T1-T4. The samples of T1-T3 are m0's (read in m0's state);
T4's were never built (m0's door refused T4's labels). This part builds them from m0's files of
T4, by the locks' sampling, into m2's state:

    the pre-ranker's samples   from T4's candidates and pre-ranking table in m0's state, as
                               m0's samples_step draws them (hmrec.final_test.week), into
                               prerank/T4/samples/ of m2's state
    the ranker's samples       from T4's wide table in m0's state, as m0's ranker_samples draws
                               them (hmrec.final_test.samples), into ranking/T4/samples/

T4's label sets are read through the ONE door of m2, hmrec.eval.k_train_labels (T4 only, with K
right after it in the manifest's view), twice (one read for each kind of sample), each read
recorded first in results/label_access_{part}.csv with KAGGLE_TRAINING_LABELS_PURPOSE. The query
ids are T4's own (its place in the manifest), as m0 numbered T4's queries, so every draw seeded
by a query id is the draw m0's code would make. The labels mark the samples' positives and
nothing else: no metric is computed.

Torch side (stage 3's week module); no lightgbm.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.config import load_queries_config
from hmrec.data.catalog import build_catalog
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.k_train_labels import load_kaggle_training_answers
from hmrec.eval.slices import USER_SLICE, article_freshness_slices, user_history_slices
from hmrec.final_test.context import week_view
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    CHECKS,
    FILE_COLUMNS,
    FILES,
    check_row,
    folder_rows,
    write_rows,
)
from hmrec.kaggle.context import TEST, KaggleRun, KaggleView
from hmrec.logging_utils import get_logger
from hmrec.preranking.answers import PAIR, WeekAnswers
from hmrec.preranking.columns import QUERY_ID, check_frame
from hmrec.preranking.context import PrerankRun
from hmrec.preranking.samples import label_flags
from hmrec.preranking.week import R6, TABLE, channel_folders, chunk_pairs, write_part
from hmrec.r6_search.records import commit_folder, output_is_done, part_table_file, verified_folder
from hmrec.ranking.answers import LABEL_ACCESS
from hmrec.ranking.context import RankingRun, read_lock_document
from hmrec.ranking.samples import SAMPLE_SCHEMA, sample_index
from hmrec.ranking.vpath import sample_part
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_search.measure import week_labels
from hmrec.union_search.parts import part_files, part_name

LOGGER = get_logger("kaggle.samples")
SAMPLES, WIDE = "samples", "wide"
KEYS = [QUERY_ID, "article_idx"]


def t4_answers(view: KaggleView, ranking: RankingRun, part: str) -> WeekAnswers:
    """T4's label sets for K's samples (the read recorded first), with stage 3's slices.

    m0's training_answers (hmrec.final_test.samples) with m2's door.

    Raises:
        ValueError: If the door refuses the week, or the query list of T4's candidates in m0's
            state is not T4's queries.
    """
    week = view.window[-1]
    paths, preprocess = ranking.paths, ranking.preprocess
    slices = ranking.stage3.settings.slices
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    fold = view.manifest.get(week)
    fields = {"run_id": view.run_id, "script": view.script, "git_commit": view.stamp.git_commit}
    answers = load_kaggle_training_answers(
        transactions,
        catalog,
        fold,
        view.manifest,
        preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
        (part_table_file(view.paths, LABEL_ACCESS, part), fields),
    )
    articles = article_freshness_slices(
        answers.labels, transactions, fold.anchor, preprocess.day_zero, slices.new_article_days
    )
    users = user_history_slices(
        answers.queries,
        transactions,
        fold.anchor,
        preprocess.day_zero,
        slices.recent_purchase_days,
    )
    labels = week_labels(answers.queries, answers.labels, articles, users)
    frozen = read_week_queries(view.state(TEST), week)
    if not np.array_equal(np.sort(frozen[QUERY_ID].to_numpy()), labels.query_ids):
        raise ValueError(f"{week}: m0's query list of {week} differs from the week's queries")
    queries = answers.queries.select(QUERY_ID, "customer_idx").sort(QUERY_ID)
    return WeekAnswers(
        labels,
        answers.labels.select(PAIR).unique().sort(PAIR),
        queries,
        users.select(QUERY_ID, USER_SLICE),
        articles,
    )


def staged(view: KaggleView, name: str) -> Path:
    """A new staging folder of the run in m2's state."""
    folder = view.paths.kaggle_staging_dir(view.run_id) / name
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def prerank_samples(
    view: KaggleView, ranking: RankingRun, m0_prerank: PrerankRun, part: str
) -> Path:
    """T4's pre-ranker samples (m0's samples_step, reading m0's T4 files); the folder."""
    week = view.window[-1]
    target = view.paths.prerank_output_dir(week, SAMPLES)
    if output_is_done(target):
        return verified_folder(target)
    answers = t4_answers(view, ranking, part)
    lock = read_lock_document(ranking)
    drawn = m0_prerank.settings.sampling
    sampling = (
        drawn.seed,
        drawn.negatives_per_positive,
        int(lock["sampling"]["negatives_per_positive"]),
        int(lock["depth"]),
    )
    folders = channel_folders(m0_prerank, week)
    tables = part_files(verified_folder(m0_prerank.paths.prerank_output_dir(week, TABLE)))
    folder = staged(view, f"prerank-{SAMPLES}-{week}")
    for chunk in range(len(folders[R6])):
        pairs = chunk_pairs(m0_prerank.lock, folders, chunk, m0_prerank.settings.measures.rrf_k)
        is_label = label_flags(
            pairs[QUERY_ID].to_numpy(), pairs["article_idx"].to_numpy(), answers.labels
        )
        sample = sample_part(pairs, is_label, pl.read_parquet(tables[chunk]), sampling)
        check_frame(sample, m0_prerank.columns.sample_schema(), "a part of the samples")
        write_part(sample, folder, chunk)
    commit_folder(
        folder,
        target,
        {
            "fold": week,
            "run_id": view.run_id,
            "sampling": dict(zip(("seed", "drawn", "kept", "depth"), sampling, strict=True)),
        },
    )
    return verified_folder(target)


def ranker_samples(view: KaggleView, ranking: RankingRun, part: str) -> Path:
    """T4's ranker samples, one part per part of m0's T4 wide table; the folder."""
    week = view.window[-1]
    target = view.paths.ranking_output_dir(week, SAMPLES)
    if output_is_done(target):
        return verified_folder(target)
    answers = t4_answers(view, ranking, part)
    wide = part_files(verified_folder(view.state(TEST).ranking_output_dir(week, WIDE)))
    folder = staged(view, f"ranker-{SAMPLES}-{week}")
    sampling = ranking.settings.sampling
    rows = 0
    for chunk, path in enumerate(wide):
        keys = pl.read_parquet(path, columns=KEYS)
        sample = sample_index(keys, answers.labels, sampling.seed)
        check_frame(sample, SAMPLE_SCHEMA, f"{week} samples {part_name(chunk)}")
        sample.write_parquet(folder / part_name(chunk))
        rows += sample.height
    commit_folder(
        folder,
        target,
        {
            "week": week,
            "fold": week,
            "run_id": view.run_id,
            "negatives_per_positive": sampling.negatives_per_positive,
            "seed": sampling.seed,
            "rows": rows,
        },
    )
    return verified_folder(target)


def run_samples_t4(run: KaggleRun, part: str) -> None:
    """samples-T4: T4's pre-ranker and ranker samples for K (two reads of T4's label sets)."""
    view = run.k_view()
    week = view.window[-1]
    ranking, prerank = week_view(view, week)
    m0_state = view.state(TEST)
    m0_prerank = replace(prerank, paths=m0_state, candidates=m0_state)
    first = prerank_samples(view, ranking, m0_prerank, part)
    second = ranker_samples(view, ranking, part)
    files = folder_rows(part, "prerank_samples", week, first, view.paths.state_root)
    files += folder_rows(part, "ranker_samples", week, second, view.paths.state_root)
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(
        run.results,
        CHECKS,
        part,
        CHECK_COLUMNS,
        [
            check_row(part, week, "prerank_samples", "the lock's sampling of m0's T4 table"),
            check_row(part, week, "ranker_samples", "aligned with m0's T4 wide table"),
        ],
    )
    LOGGER.info("%s: T4's samples are written", part)
