"""c3-samples: the closed week's samples, on the torch side (docs/mlops_v2.md §4.2, §7).

The closed week's pre-ranker and ranker samples by the locks' sampling (seed 42, 40 negatives),
from the closed week's table and wide table, into the closing tick's work state: v2-s5-m2's
samples-T4 (hmrec.kaggle.samples), unchanged, on stage 6's door (hmrec.tick_v2.answers). In buyers
mode the closed week's tables hold its buyers, so no row is moved; full-customer mode takes the
buyers' rows from the shards (§7, v2-s6-m2). On the torch side because stage 3's week module
(channel_folders, chunk_pairs) is, as v2-s5-m2's samples module was. It imports no lightgbm.
"""

from pathlib import Path

import polars as pl

from hmrec.paths import RecallDiagnosisPaths
from hmrec.preranking.answers import WeekAnswers
from hmrec.preranking.columns import QUERY_ID, check_frame
from hmrec.preranking.context import PrerankRun
from hmrec.preranking.samples import label_flags
from hmrec.preranking.week import R6, TABLE, channel_folders, chunk_pairs, write_part
from hmrec.r6_search.records import commit_folder, output_is_done, verified_folder
from hmrec.ranking.columns import ARTICLE_IDX
from hmrec.ranking.context import RankingRun, read_lock_document
from hmrec.ranking.samples import SAMPLE_SCHEMA, sample_index
from hmrec.ranking.vpath import sample_part
from hmrec.tick_v2.answers import closed_week_answers
from hmrec.tick_v2.close import KEYS, closed_state, closed_view, closed_week
from hmrec.tick_v2.view import TickView
from hmrec.union_search.parts import part_files, part_name

SAMPLES, WIDE = "samples", "wide"


def staged(view: TickView, name: str) -> Path:
    """A new staging folder of the run in the work state."""
    folder = view.paths.final_test_staging_dir(view.run_id) / name
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def prerank_samples(
    view: TickView, ranking: RankingRun, closed: PrerankRun, answers: WeekAnswers
) -> Path:
    """The closed week's pre-ranker samples (v2-s5-m2's prerank_samples); the folder."""
    week = closed_week(view)
    target = view.paths.prerank_output_dir(week, SAMPLES)
    if output_is_done(target):
        return verified_folder(target)
    lock = read_lock_document(ranking)
    drawn = closed.settings.sampling
    sampling = (
        drawn.seed,
        drawn.negatives_per_positive,
        int(lock["sampling"]["negatives_per_positive"]),
        int(lock["depth"]),
    )
    folders = channel_folders(closed, week)
    tables = part_files(verified_folder(closed.paths.prerank_output_dir(week, TABLE)))
    folder = staged(view, f"prerank-{SAMPLES}-{week}")
    for chunk in range(len(folders[R6])):
        pairs = chunk_pairs(closed.lock, folders, chunk, closed.settings.measures.rrf_k)
        is_label = label_flags(
            pairs[QUERY_ID].to_numpy(), pairs[ARTICLE_IDX].to_numpy(), answers.labels
        )
        sample = sample_part(pairs, is_label, pl.read_parquet(tables[chunk]), sampling)
        check_frame(sample, closed.columns.sample_schema(), "a part of the samples")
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


def ranker_samples(
    view: TickView, ranking: RankingRun, closed: RecallDiagnosisPaths, answers: WeekAnswers
) -> Path:
    """The closed week's ranker samples, one part per part of its wide table; the folder."""
    week = closed_week(view)
    target = view.paths.ranking_output_dir(week, SAMPLES)
    if output_is_done(target):
        return verified_folder(target)
    wide = part_files(verified_folder(closed.ranking_output_dir(week, WIDE)))
    folder = staged(view, f"ranker-{SAMPLES}-{week}")
    sampling = ranking.settings.sampling
    rows = 0
    for chunk, path in enumerate(wide):
        sample = sample_index(pl.read_parquet(path, columns=KEYS), answers.labels, sampling.seed)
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


def closed_week_samples(view: TickView) -> tuple[Path, Path]:
    """c3-samples: the closed week's two sample folders in the work state."""
    ranking, prerank = closed_view(view)
    closed = closed_state(view)
    answers = closed_week_answers(view, ranking, "c3-samples", closed)
    return (
        prerank_samples(view, ranking, prerank, answers),
        ranker_samples(view, ranking, closed, answers),
    )
