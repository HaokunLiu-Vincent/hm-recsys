"""A week's sources, pre-ranking table and samples at the view's depth (v2-s5-m3; torch, CPU).

docs/proposal.md §5.16. Stage 4's V path through stage 5's week_view, on m3's view, one step per
process:

    sources   the week's R12 vectors, R4's source and lookups, COPIED from the state that holds
              them (stage 4's for a V week, m0's for a T week), each folder verified against its
              record before the copy and the copy's sha256 compared with it after; the copy's
              record keeps every field of the source's (its readers read them) and says where it
              came from: they are read, never computed again (the user's point 3 of 2026-12-16)
    table     the pre-ranking table at the view's depth (hmrec.ranking.week.table_step, with
              v_tables.keep_depth replaced in memory by the view)
    samples   the pre-ranker's samples by the lock's sampling at the view's depth (stage 4's
              hmrec.ranking.vpath.sample_part), for the weeks a window holds (V1-V4, T1-T3)
              and the control check's V4; the labels from hmrec.depth_followup.answers, as
              training labels; recorded blind (no count of rows)

The checks of a week part: at depth 1,500, the table's rows with depth <= 800 equal the frozen
table at 800, part for part, value for value (the four float sums of configs/v2/ranking.yaml
within its tolerance). In the control check (depth 800), the table and the samples equal stage
4's of V4 in the same way.

Torch side (hmrec.ranking.week); no lightgbm.
"""

import shutil
import time
from pathlib import Path

import polars as pl
import torch

from hmrec.csv_records import append_row
from hmrec.depth_followup.answers import answers_of
from hmrec.depth_followup.context import DepthRun, DepthView
from hmrec.depth_followup.records import CHECKS
from hmrec.final_test import rehearsal
from hmrec.final_test.context import week_view
from hmrec.final_test.records import CHECK_COLUMNS, check_row, write_rows
from hmrec.logging_utils import get_logger
from hmrec.preranking.columns import DEPTH, QUERY_ID, check_frame
from hmrec.preranking.context import PrerankRun
from hmrec.preranking.samples import label_flags
from hmrec.preranking.sources import stage_folder
from hmrec.preranking.week import (
    GENERATION_COLUMNS,
    GENERATION_TABLE,
    R6,
    SAMPLES,
    TABLE,
    StepResult,
    channel_folders,
    chunk_pairs,
    folder_bytes,
    generation_row,
    write_part,
)
from hmrec.r6_search.records import (
    commit_folder,
    output_is_done,
    output_record,
    part_table_file,
    verified_folder,
)
from hmrec.ranking.context import RankingRun, read_lock_document
from hmrec.ranking.vpath import sample_part
from hmrec.ranking.week import table_step
from hmrec.union_search.parts import part_files

LOGGER = get_logger("depth_followup.week")
SOURCES = "sources"
SOURCE_FOLDERS = ("r12_vectors", "r4_source", "lookups")
STEPS = (SOURCES, TABLE, SAMPLES)
TRAINING = "training"


def week_steps_of(view: DepthView, week: str) -> list[str]:
    """The steps of a week: every step, except the samples of a week no window holds (T4)."""
    in_windows = {name for window in view.settings.windows.values() for name in window}
    with_samples = view.control or week in in_windows
    return [step for step in STEPS if step != SAMPLES or with_samples]


def state_key(paths_root: Path, folder: Path) -> str:
    """A folder of another state named by its key below the bucket (AGENTS.md §13: no mount)."""
    return f"{paths_root.parent.name}/{paths_root.name}/{folder.relative_to(paths_root)}"


COPY_FIELDS = ("copied_from", "copied_by_run")


def copy_folder(source: Path, target: Path, staged: Path, origin: tuple[str, str]) -> None:
    """Copy a committed folder: its files, and its record's fields with where it came from.

    The readers of a source read fields of its record (R4's source: n_articles), so the copy's
    record holds every field of the source's record, its files' sha256 included, and two more:
    copied_from (the source's key below the bucket) and copied_by_run.

    Args:
        source: The committed source folder (checked against its record by the caller).
        target: The copy's folder; it must not exist.
        staged: A new, empty staging folder of the run.
        origin: (the source's key below the bucket, the run that copies it).

    Raises:
        ValueError: If the source holds a subfolder, its record already names a copy field, or
            the copy's files differ from the source record's.
    """
    record = output_record(source)
    if any(field in record for field in COPY_FIELDS):
        raise ValueError(f"{origin[0]}: the source's record already names {COPY_FIELDS}")
    for path in sorted(source.iterdir()):
        if not path.is_file():
            raise ValueError(f"{origin[0]}: a source folder holds files only")
        shutil.copyfile(path, staged / path.name)
    fields = {key: value for key, value in record.items() if key != "files"}
    commit_folder(staged, target, {**fields, "copied_from": origin[0], "copied_by_run": origin[1]})
    if output_record(verified_folder(target))["files"] != record["files"]:
        raise ValueError(f"{target.name}: the copy differs from {origin[0]}")


def copy_source(view: DepthView, prerank: PrerankRun, week: str, name: str) -> str:
    """One source folder copied from the frozen state (copy_folder), checked against its record.

    Raises:
        ValueError: If the frozen folder or the copy differs from the frozen record.
    """
    frozen = view.frozen_paths(week)
    source = verified_folder(frozen.prerank_output_dir(week, name))
    key = state_key(frozen.state_root, source)
    target = view.paths.prerank_output_dir(week, name)
    if not output_is_done(target):
        copy_folder(source, target, stage_folder(prerank, name), (key, view.run_id))
    copied = output_record(verified_folder(target))
    expected = output_record(source)
    if {k: v for k, v in copied.items() if k not in COPY_FIELDS} != expected:
        raise ValueError(f"{week} {name}: the copy's record differs from {key}'s")
    return key


def sources_step(view: DepthView, prerank: PrerankRun, week: str) -> StepResult:
    """The week's three sources, copied and checked (see the module docstring)."""
    keys = [copy_source(view, prerank, week, name) for name in SOURCE_FOLDERS]
    size = sum(folder_bytes(view.paths.prerank_output_dir(week, name)) for name in SOURCE_FOLDERS)
    return StepResult(0, 0, size, "copied from " + ", ".join(keys))


def samples_step(view: DepthView, ranking: RankingRun, prerank: PrerankRun, week: str,
                 part: str) -> StepResult:  # fmt: skip
    """The pre-ranker's samples of the week by the lock's sampling at the view's depth (blind)."""
    answers = answers_of(view, ranking, week, (part, TRAINING))
    lock = read_lock_document(ranking)
    drawn = prerank.settings.sampling
    sampling = (drawn.seed, drawn.negatives_per_positive,
                int(lock["sampling"]["negatives_per_positive"]), view.depth)  # fmt: skip
    folders = channel_folders(prerank, week)
    tables = part_files(verified_folder(prerank.paths.prerank_output_dir(week, TABLE)))
    staged = stage_folder(prerank, SAMPLES)
    for chunk in range(len(folders[R6])):
        pairs = chunk_pairs(prerank.lock, folders, chunk, prerank.settings.measures.rrf_k)
        is_label = label_flags(pairs[QUERY_ID].to_numpy(), pairs["article_idx"].to_numpy(),
                               answers.labels)  # fmt: skip
        sample = sample_part(pairs, is_label, pl.read_parquet(tables[chunk]), sampling)
        check_frame(sample, prerank.columns.sample_schema(), "a part of the samples")
        write_part(sample, staged, chunk)
    target = prerank.paths.prerank_output_dir(week, SAMPLES)
    commit_folder(staged, target, {"fold": week, "run_id": view.run_id,
                                   "sampling": dict(zip(("seed", "drawn", "kept", "depth"),
                                                        sampling, strict=True))})  # fmt: skip
    # Blind: no count of the sample rows or of the labels.
    return StepResult(0, 0, folder_bytes(target), "blind")


def step_is_done(view: DepthView, week: str, step: str) -> bool:
    """Whether a step's output (every source folder for the sources) is committed."""
    names = SOURCE_FOLDERS if step == SOURCES else (step,)
    return all(output_is_done(view.paths.prerank_output_dir(week, name)) for name in names)


def run_week_step(run: DepthRun, part: str, week: str, step: str) -> None:
    """One step of the week in THIS process, unless its output exists; then its row.

    Raises:
        ValueError: If the step is not a step of the week.
    """
    view = run.view(part)
    if step not in week_steps_of(view, week):
        raise ValueError(f"{step} is not a step of {week}: {week_steps_of(view, week)}")
    ranking, prerank = week_view(view, week)
    if step_is_done(view, week, step):
        LOGGER.info("%s %s: done before, skipped", week, step)
        return
    torch.set_num_threads(view.base.num_threads)
    started = time.perf_counter()
    if step == SOURCES:
        result = sources_step(view, prerank, week)
    elif step == TABLE:
        result = table_step(ranking, prerank, week)
    else:
        result = samples_step(view, ranking, prerank, week, part)
    seconds = time.perf_counter() - started
    row = generation_row(prerank, week, step, result, seconds)
    append_row(part_table_file(prerank.paths, GENERATION_TABLE, week), GENERATION_COLUMNS, row)
    LOGGER.info("%s %s at depth %d: %.1f s (%s)", week, step, view.depth, seconds, result.detail)


# ---------------------------------------------------------------- the checks


def check_shallow_rows(view: DepthView, week: str, control_depth: int) -> str:
    """The table's rows with depth <= the control depth equal the frozen table, part for part.

    Raises:
        ValueError: If the parts differ in number or a part differs.
    """
    mine = part_files(verified_folder(view.paths.prerank_output_dir(week, TABLE)))
    theirs = part_files(verified_folder(view.frozen_paths(week).prerank_output_dir(week, TABLE)))
    if len(mine) != len(theirs):
        raise ValueError(f"{week}: {len(mine)} table parts against {len(theirs)} frozen ones")
    sums = view.m0.settings.float_sums.columns
    tolerance = view.settings.tolerances.float_sums
    rows = shallow = not_equal = 0
    for path, frozen in zip(mine, theirs, strict=True):
        frame = pl.read_parquet(path)
        kept = frame.filter(pl.col(DEPTH) <= control_depth)
        differing, _ = rehearsal.compare_frames(kept, pl.read_parquet(frozen), sums, tolerance)
        rows, shallow, not_equal = rows + frame.height, shallow + kept.height, not_equal + differing
    return (f"{rows} rows at {view.depth}; the {shallow} at <= {control_depth} equal the frozen "
            f"table ({not_equal} float-sum values not bit-equal, within {tolerance})")  # fmt: skip


def control_checks(view: DepthView, part: str, week: str) -> list[dict[str, str]]:
    """The control check's table and samples against stage 4's of the week."""
    theirs = view.frozen_paths(week)
    sums = view.m0.settings.float_sums.columns
    tolerance = view.settings.tolerances.float_sums
    checks = []
    for step in (TABLE, SAMPLES):
        detail = rehearsal.compare_folders(view.paths.prerank_output_dir(week, step),
                                           theirs.prerank_output_dir(week, step), sums,
                                           tolerance)  # fmt: skip
        checks.append(check_row(part, week, step, f"equal to stage 4's: {detail}"))
    return checks


def finish_part(run: DepthRun, part: str) -> None:
    """After every step: the checks of each week of the part, in m3's results/."""
    view = run.view(part)
    checks = []
    for week in run.settings.part(part).weeks:
        for step in week_steps_of(view, week):
            if not step_is_done(view, week, step):
                raise ValueError(f"{part}: {week} {step} is not committed")
        checks.append(check_row(part, week, SOURCES, "copied; sha256 equal to the frozen record"))
        if view.control:
            checks += control_checks(view, part, week)
        else:
            detail = check_shallow_rows(view, week, run.settings.control_depth)
            checks.append(check_row(part, week, TABLE, detail))
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
