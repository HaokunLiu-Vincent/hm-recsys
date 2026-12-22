"""c3-samples: the closed week's samples, on the torch side (docs/mlops_v2.md §4.2, §7).

The closed week's pre-ranker and ranker samples by the locks' sampling (seed 42, 40 negatives),
from the closed week's table and wide table, into the closing tick's work state: v2-s5-m2's
samples-T4 (hmrec.kaggle.samples), unchanged, on stage 6's door (hmrec.tick_v2.answers). In buyers
mode the closed week's tables hold its buyers, so no row is moved; full-customer mode takes the
buyers' rows from the shards (§7, v2-s6-m2). On the torch side because stage 3's week module
(channel_folders, chunk_pairs) is, as v2-s5-m2's samples module was. It imports no lightgbm.
"""

from dataclasses import replace
from pathlib import Path

import polars as pl

from hmrec.data.queries import ANCHOR, CUSTOMER_IDX, FOLD, QUERIES_SCHEMA
from hmrec.final_test.context import frozen_view, week_view
from hmrec.frozen_candidates.steps import QUERIES_STEP, trained_week
from hmrec.frozen_candidates.week import generation_row, record_step, step_is_done, write_queries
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
from hmrec.ranking.trace import carried
from hmrec.ranking.vpath import sample_part
from hmrec.recall_diagnosis.records import verified_step_file
from hmrec.tick_v2.answers import ClosedTarget, closed_week_answers
from hmrec.tick_v2.buyers_view import Shards, buyer_ids, move_closed_week
from hmrec.tick_v2.close import KEYS, closed_state, closed_view, closed_week
from hmrec.tick_v2.shards_torch import staged_folder
from hmrec.tick_v2.view import TickView
from hmrec.union_search.parts import part_files, part_name

SAMPLES, WIDE = "samples", "wide"


def staged(view: TickView, name: str) -> Path:
    """A new staging folder of the run in the work state."""
    folder = view.paths.final_test_staging_dir(view.run_id) / name
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def prerank_samples(
    view: TickView,
    ranking: RankingRun,
    closed: PrerankRun,
    answers: WeekAnswers,
    week: str | None = None,
) -> Path:
    """The closed week's pre-ranker samples (v2-s5-m2's prerank_samples); the folder.

    `week` is the closed week (by default the closing tick's); the exact check of §7 names T4.
    """
    week = week or closed_week(view)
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
    table = verified_folder(closed.paths.prerank_output_dir(week, TABLE))
    tables = part_files(table)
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
            **carried(table),
        },
    )
    return verified_folder(target)


def ranker_samples(
    view: TickView,
    ranking: RankingRun,
    closed: RecallDiagnosisPaths,
    answers: WeekAnswers,
    week: str | None = None,
) -> Path:
    """The closed week's ranker samples, one part per part of its wide table; the folder.

    `week` is the closed week (by default the closing tick's); the exact check of §7 names T4.
    """
    week = week or closed_week(view)
    target = view.paths.ranking_output_dir(week, SAMPLES)
    if output_is_done(target):
        return verified_folder(target)
    wide = verified_folder(closed.ranking_output_dir(week, WIDE))
    folder = staged(view, f"ranker-{SAMPLES}-{week}")
    sampling = ranking.settings.sampling
    rows = 0
    for chunk, path in enumerate(part_files(wide)):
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
            **carried(wide),
        },
    )
    return verified_folder(target)


def closed_week_samples(view: TickView) -> tuple[Path, Path]:
    """c3-samples in buyers mode: the closed week's two sample folders in the work state."""
    ranking, prerank = closed_view(view)
    closed = closed_state(view)
    answers = closed_week_answers(view, ranking, "c3-samples", (closed, False))
    return (
        prerank_samples(view, ranking, prerank, answers),
        ranker_samples(view, ranking, closed, answers),
    )


def write_buyers_queries(view: TickView, week: str, buyers: pl.DataFrame) -> Path:
    """The closed week's query list of its buyers (the door's), written by part C's writer once.

    Args:
        view: The closing tick's view (its work state).
        week: The closed week.
        buyers: query_id (the buyers mode's), customer_idx; one row per buyer.
    """
    frozen = frozen_view(view, (week,), trained_week(view.manifest, week))
    if not step_is_done(frozen, week, QUERIES_STEP):
        fold = view.manifest.get(week)
        queries = buyers.select(
            pl.col(QUERY_ID).cast(QUERIES_SCHEMA[QUERY_ID]),
            pl.lit(fold.name).alias(FOLD),
            pl.col(CUSTOMER_IDX).cast(QUERIES_SCHEMA[CUSTOMER_IDX]),
            pl.lit(fold.anchor, dtype=pl.Date).alias(ANCHOR),
        ).sort(QUERY_ID)
        staged = staged_folder(frozen, week, QUERIES_STEP)
        detail = f"the closed week's {queries.height} buyers (stage 6's door); rows moved, §7"
        output = write_queries(frozen, fold, queries, staged, detail)
        row = generation_row(frozen, week, QUERIES_STEP, output, (0.0, 0.0))
        record_step(frozen, week, QUERIES_STEP, row, output.output)
    return verified_step_file(view.paths, week, QUERIES_STEP)


def own_closed_view(view: TickView) -> tuple[RankingRun, PrerankRun]:
    """Stage 4's and stage 3's contexts of the closed week on THIS tick's work state."""
    ranking, prerank = week_view(view, closed_week(view))
    stage3 = replace(ranking.stage3, candidates=view.paths)
    own = replace(prerank, paths=view.paths, candidates=view.paths)
    return replace(ranking, stage3=stage3), own


def full_closed_week_samples(
    view: TickView, shards: Shards, shard_base: int, readers: int
) -> list[Path]:
    """c3-samples in full-customer mode (docs/mlops_v2.md §7): the buyers' view, then the samples.

    Args:
        view: The closing tick's view.
        shards: (shard, last query id) of the closed week, in order (its shards' table).
        shard_base: The query_id of customer_idx 0 in the closed week's shards.
        readers: How many shard files are read at once (configs/v2/tick.yaml, buyers_view).

    Returns:
        The buyers' view's query list and folders, then the two sample folders.
    """
    week = closed_week(view)
    ranking, prerank = closed_view(view)
    closed = closed_state(view)
    answers = closed_week_answers(view, ranking, "c3-samples", (closed, True))
    ids = buyer_ids(answers.queries, shard_base, prerank.settings.query_chunk_size)
    queries = write_buyers_queries(view, week, answers.queries)
    channels = list(prerank.lock.quotas)
    moved = move_closed_week(
        closed, (view.paths, view.run_id), (week, channels), shards, ids, readers
    )
    own_ranking, own_prerank = own_closed_view(view)
    return [
        queries,
        *[folder.folder for folder in moved],
        prerank_samples(view, own_ranking, own_prerank, answers),
        ranker_samples(view, own_ranking, view.paths, answers),
    ]


def check_samples(view: TickView, target: ClosedTarget) -> tuple[Path, Path]:
    """The exact check of docs/mlops_v2.md §7: T4's samples built in buyers mode on the check state.

    `view` is a view of the closed week (T4) on the check state, whose candidates, table, panel and
    wide table were built in buyers mode from the full-customer T4 tick's own R5 factors and models
    (hmrec.tick_v2.check7). T4's label sets are read through stage 6's door as "c3-check", recorded
    first. The samples are drawn by the same functions as c3-samples', to be compared with them.
    """
    week = target.week
    ranking, prerank = week_view(view, week)
    answers = closed_week_answers(view, ranking, "c3-check", (view.paths, False), target)
    return (
        prerank_samples(view, ranking, prerank, answers, week),
        ranker_samples(view, ranking, view.paths, answers, week),
    )
