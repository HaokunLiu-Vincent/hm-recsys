"""A new draw of a training week's samples with more negatives (v2-s3-m1, L6; torch side, CPU).

docs/proposal.md §5.8. Run only if L6's rule calls for 320 negatives per positive (160 beats
80). m0's draw is numpy's default_rng([seed, query_id]).permutation over the query's negatives
in article_idx order, and m0 kept its first 160 x P(q); the new draw takes the first 320 x P(q)
of the SAME permutation (hmrec.preranking.samples.sample_rows with 320). So its first 160 x P(q)
negatives of every query must equal m0's stored rows, every column: each part is compared with
m0's part of the same chunk, and the work stops on any difference.

    a D week   the locked union of each chunk built again from the frozen candidates (m0's
               code, hmrec.preranking.week), its labels, the draw, and every column of the
               table for the drawn rows from m0's sources of the week (read, never written)
    an F week  drawn from m0's full table of the week

The samples are committed to {m1 state}/prerank_search/L6-draw{n}-{week}/samples/ (the record
last), with the same columns as m0's samples. The week's labels are read once, the read
recorded first in label_access_{run}.csv.

Torch side (m0's sources load torch); runs on the CPU.
"""

from collections.abc import Iterator
from pathlib import Path

import polars as pl

from hmrec.eval.label_access import PRERANK_DRAW_LABELS_PURPOSE
from hmrec.preranking.answers import week_answers
from hmrec.preranking.columns import ARTICLE_IDX, DRAW, LABEL, POSITIVES, QUERY_ID, check_frame
from hmrec.preranking.samples import label_flags, nested_mask, sample_rows
from hmrec.preranking.search_context import SearchRun
from hmrec.preranking.search_job import RESULTS, SAMPLES, TABLE, require_machine
from hmrec.preranking.search_plan import DrawConfig, RunSpec
from hmrec.preranking.search_records import RUN_COLUMNS, RUNS, run_row, table_file
from hmrec.preranking.table import table_rows
from hmrec.preranking.week import channel_folders, chunk_pairs, week_sources, write_part
from hmrec.r6_search.records import commit_folder, output_is_done, verified_folder
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.recall_search.measure import WeekLabels
from hmrec.union_search.parts import part_files

EXTRA = [LABEL, DRAW, POSITIVES]


def d_week_samples(
    run: SearchRun, week: str, labels: WeekLabels, count: int
) -> Iterator[pl.DataFrame]:
    """The new samples of a D week, chunk by chunk (m0's union, draw and columns)."""
    prerank = run.prerank
    sources = week_sources(prerank, week)
    folders = channel_folders(prerank, week)
    seed, k = prerank.settings.sampling.seed, prerank.settings.measures.rrf_k
    for chunk in range(len(next(iter(folders.values())))):
        pairs = chunk_pairs(prerank.lock, folders, chunk, k)
        is_label = label_flags(pairs[QUERY_ID].to_numpy(), pairs[ARTICLE_IDX].to_numpy(), labels)
        drawn = sample_rows(pairs, is_label, seed, count)
        table = table_rows(drawn.drop(EXTRA), sources, prerank.columns,
                           prerank.settings.pair_chunk_size)  # fmt: skip
        yield pl.concat([table, drawn.select(EXTRA)], how="horizontal")


def f_week_samples(
    run: SearchRun, week: str, labels: WeekLabels, count: int
) -> Iterator[pl.DataFrame]:
    """The new samples of an F week, part by part from m0's full table."""
    seed = run.prerank.settings.sampling.seed
    table = verified_folder(run.prerank.paths.prerank_output_dir(week, TABLE))
    for part in part_files(table):
        frame = pl.read_parquet(part)
        is_label = label_flags(frame[QUERY_ID].to_numpy(), frame[ARTICLE_IDX].to_numpy(), labels)
        yield sample_rows(frame, is_label, seed, count)


def check_prefix(new: pl.DataFrame, stored: pl.DataFrame, stored_count: int, label: str) -> None:
    """The new part's first stored_count x P(q) negatives of every query are m0's rows.

    Raises:
        ValueError: If any row or column differs.
    """
    prefix = new.filter(nested_mask(stored_count))
    if not prefix.equals(stored):
        raise ValueError(f"{label}: the new draw's first {stored_count} negatives per positive "
                         "are not m0's stored samples")  # fmt: skip


def run_draw(run: SearchRun, spec: RunSpec) -> None:
    """Draw, check and commit one week's samples, then the run's record row."""
    config = spec.config
    assert isinstance(config, DrawConfig)
    require_machine(run, run.settings.lightgbm.machine, "cpu")
    prerank = run.prerank
    target = run.paths.prerank_search_dir(spec.name, SAMPLES)
    if not output_is_done(target):
        answers = week_answers(run.answers_view, config.week,
                               (spec.name, PRERANK_DRAW_LABELS_PURPOSE))  # fmt: skip
        stored = part_files(verified_folder(prerank.paths.prerank_output_dir(config.week,
                                                                            SAMPLES)))  # fmt: skip
        staged = run.paths.prerank_search_staging_dir(run.run_id) / spec.name
        staged.mkdir(parents=True, exist_ok=False)
        make = d_week_samples if prerank.settings.is_d_week(config.week) else f_week_samples
        rows = write_drawn(run, (config, staged), make(run, config.week, answers.labels,
                                                        config.negatives), stored)  # fmt: skip
        commit_folder(staged, target, {"fold": config.week, "rows": rows, "run_id": run.run_id,
                                       "negatives_per_positive": config.negatives,
                                       "prefix_of": "m0's samples"})  # fmt: skip
    row = run_row(spec, [config.week], prerank.runtime, prerank.stamp.git_commit)
    write_new_table(table_file(run.paths.state_root / RESULTS, RUNS, spec.name), RUN_COLUMNS,
                    [row])  # fmt: skip


def write_drawn(
    run: SearchRun, where: tuple[DrawConfig, Path], parts: Iterator[pl.DataFrame],
    stored: list[Path],
) -> int:  # fmt: skip
    """Check every new part against m0's part of the same chunk and stage it; return the rows.

    Raises:
        ValueError: If the parts are not as many as m0's, or a prefix differs.
    """
    config, staged = where
    schema = run.prerank.columns.sample_schema()
    stored_count = run.prerank.settings.sampling.negatives_per_positive
    rows = chunks = 0
    for chunk, sample in enumerate(parts):
        if chunk >= len(stored):
            raise ValueError(f"{config.week}: more parts than m0's samples")
        check_frame(sample, schema, "a part of the new samples")
        check_prefix(sample, pl.read_parquet(stored[chunk]), stored_count,
                     f"{config.week} part {chunk}")  # fmt: skip
        write_part(sample, staged, chunk)
        rows += sample.height
        chunks += 1
    if chunks != len(stored):
        raise ValueError(f"{config.week}: {chunks} parts, m0's samples have {len(stored)}")
    return rows
