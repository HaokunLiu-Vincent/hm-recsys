"""The ranker's samples of v2-s5-m3's panels at 1,500 (docs/proposal.md §5.16).

Stage 4's samples (hmrec.ranking.samples.sample_index: v1's draw, seed 42), one part per part of
the week's wide table, written into ranking/{week}/samples/ of m3's state, as stage 5 builds them
(hmrec.final_test.samples.ranker_samples), with the labels from hmrec.depth_followup.answers as
training labels: F1-F4 and V1-V4 through stage 4's F/V door, T1-T3 through m3's T door. The
labels mark the positives of the training samples and nothing else; the record is blind (no
count of rows or positives).

This module imports neither torch nor lightgbm.
"""

from pathlib import Path

import polars as pl

from hmrec.depth_followup.answers import answers_of
from hmrec.depth_followup.context import DepthRun, DepthView
from hmrec.depth_followup.records import CHECKS, FILES
from hmrec.final_test.context import week_view
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    FILE_COLUMNS,
    check_row,
    folder_rows,
    write_rows,
)
from hmrec.preranking.columns import check_frame
from hmrec.r6_search.records import commit_folder, output_is_done, verified_folder
from hmrec.ranking.columns import QUERY_ID
from hmrec.ranking.context import RankingRun
from hmrec.ranking.samples import SAMPLE_SCHEMA, sample_index
from hmrec.union_search.parts import part_files, part_name

SAMPLES, WIDE = "samples", "wide"
KEYS = [QUERY_ID, "article_idx"]
TRAINING = "training"


def ranker_samples(view: DepthView, ranking: RankingRun, week: str, part: str) -> Path:
    """The week's ranker samples, one part per wide part, committed with a blind record."""
    target = view.paths.ranking_output_dir(week, SAMPLES)
    if output_is_done(target):
        return verified_folder(target)
    answers = answers_of(view, ranking, week, (part, TRAINING))
    wide = part_files(verified_folder(view.paths.ranking_output_dir(week, WIDE)))
    staged = view.paths.ranking_staging_dir(view.run_id) / f"{SAMPLES}-{week}"
    staged.mkdir(parents=True, exist_ok=False)
    sampling = ranking.settings.sampling
    for chunk, path in enumerate(wide):
        keys = pl.read_parquet(path, columns=KEYS)
        sample = sample_index(keys, answers.labels, sampling.seed)
        check_frame(sample, SAMPLE_SCHEMA, f"{week} samples {part_name(chunk)}")
        sample.write_parquet(staged / part_name(chunk))
    commit_folder(staged, target, {"week": week, "fold": week, "run_id": view.run_id,
                                   "negatives_per_positive": sampling.negatives_per_positive,
                                   "seed": sampling.seed})  # fmt: skip
    return verified_folder(target)


def run_samples_part(run: DepthRun, part: str) -> None:
    """samples-FV (F1-F4, V1-V4) or samples-T (T1-T3): the ranker samples of each week."""
    view = run.view(part)
    files, checks = [], []
    for week in run.settings.part(part).weeks:
        ranking, _ = week_view(view, week)
        folder = ranker_samples(view, ranking, week, part)
        files += folder_rows(part, SAMPLES, week, folder, run.paths.state_root)
        checks.append(check_row(part, week, SAMPLES, "aligned with the wide table; blind record"))
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
