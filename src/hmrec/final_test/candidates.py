"""A week's candidates by the stage-5 path (v2-s5-m0; docs/proposal.md §5.14; torch side, CPU).

Part C's week (hmrec.frozen_candidates.week), unchanged, on m0's state through frozen_view (which
alone lets a T week through): the query list (who buys in the week, the label sets dropped), v2's
R6 vectors from the chain model that predicts the week, R5's weekly fit (its factors kept), and
the six channels of configs/v2/recall.lock.yaml at their quotas, one part per 5,000 queries. Each
step runs in its own process (scripts/v2_final_test.py --one) and is skipped if its record
exists.

The rehearsal (part r-candidates, V4): R6's vectors come from the kept model that predicts V4
(part C's chains/r6/V3/V3.pt), passed explicitly, because m0's own chains/r6/V3 is the rehearsed
update's. Then every output is compared with part C's V4 (compare_rehearsal): the query list,
R6's vectors and the lists of R1, R2, R3, R6 and R7 exactly; R5, refit on several threads, by
its Recall@100 and the union's recall at depths 800 and 1,500 within the config's tolerance
(V4's labels read through stage 4's door), with the share of the frozen list's pairs it keeps.

Torch side; no lightgbm.
"""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hmrec.final_test import rehearsal
from hmrec.final_test.chains import located
from hmrec.final_test.context import FinalTestRun, frozen_view, week_view
from hmrec.final_test.records import CHECK_COLUMNS, CHECKS, check_row, write_rows
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.models import load_r6_model, r6_setup
from hmrec.frozen_candidates.steps import R6_VECTORS_STEP, trained_week, week_steps
from hmrec.frozen_candidates.week import (
    TWOTOWER_SOURCE,
    StepOutput,
    commit_vectors,
    generation_row,
    record_step,
    require_week,
    run_week_step,
    step_is_done,
    v1_inputs,
)
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.preranking.context import PrerankRun
from hmrec.preranking.week import channel_folders, chunk_pairs
from hmrec.r6_search.models import week_vectors as r6_week_vectors
from hmrec.r6_search.records import verified_folder
from hmrec.recall.build import twotower_chunks
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.union_search.parts import part_files
from hmrec.vectors import load_vectors, save_vectors

LOGGER = get_logger("final_test.candidates")
R5_CHANNEL = "r5_wals"
EXACT_CHANNELS = ("r1_popularity", "r2_repurchase", "r3_sibling", "r6_twotower", "r7_coldstart")
UNION_DEPTHS = (800, 1500)


def candidates_view(run: FinalTestRun, week: str) -> FrozenRun:
    """Part C's context for one week on m0's state (the chain's update week before it)."""
    return frozen_view(run, (week,), trained_week(run.manifest, week))


def candidate_steps(run: FinalTestRun, week: str) -> list[str]:
    """The week's steps: part C's for a generated week."""
    return week_steps(candidates_view(run, week).lock)


def kept_r6_vectors(view: FrozenRun, fold_name: str, staged: Path,
                    model: tuple[Path, str]) -> StepOutput:  # fmt: skip
    """Part C's r6_vectors_step with the model passed in (the kept model that predicts V4)."""
    fold = view.manifest.get(fold_name)
    setup = r6_setup(view, view.lock.chains["r6"])
    resources = load_r6_model(view, setup, *model)
    queries = read_week_queries(view.paths, fold.name)
    chunk = twotower_chunks(view.base).encode_queries
    vectors = r6_week_vectors(resources, setup.config, queries, v1_inputs(view, fold), chunk)
    folder = staged / R6_VECTORS_STEP
    save_vectors(vectors, folder, TWOTOWER_SOURCE, fold.name, None, overwrite=False)
    return commit_vectors(view, fold, (folder, R6_VECTORS_STEP), vectors, model)


def run_kept_r6_step(run: FinalTestRun, view: FrozenRun, week: str) -> None:
    """The rehearsal's R6 vectors step, recorded as run_week_step records a step."""
    require_week(view, week)
    if step_is_done(view, week, R6_VECTORS_STEP):
        LOGGER.info("%s %s: recorded by an earlier run; skipped", week, R6_VECTORS_STEP)
        return
    torch.set_num_threads(view.base.num_threads)
    file, sha256, _ = located(run, run.settings.chains["r6"].start)
    staged = view.paths.search_staging_dir(view.run_id) / week / R6_VECTORS_STEP
    staged.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    output = kept_r6_vectors(view, week, staged, (file, sha256))
    peak = read_process_peak_memory().process_max_rss_gb
    row = generation_row(view, week, R6_VECTORS_STEP, output, (time.perf_counter() - started, peak))
    record_step(view, week, R6_VECTORS_STEP, row, output.output)


def run_candidate_step(run: FinalTestRun, week: str, step: str) -> None:
    """One step of a week's candidates in THIS process (see the module docstring)."""
    view = candidates_view(run, week)
    if step == R6_VECTORS_STEP and run.is_rehearsal_week(week):
        run_kept_r6_step(run, view, week)
        return
    # A T week's R6 vectors come from m0's own chain (part C's week_model reads the model that
    # predicts the week from the state it writes to: chain-r6's chains/r6/{the week before}).
    run_week_step(view, week, step)


# ---------------------------------------------------------------- the rehearsal's comparison


def union_pairs(prerank: PrerankRun, week: str) -> pl.DataFrame:
    """Every pair of the locked union at 1,500 with its depth (stage 3's chunk_pairs)."""
    folders = channel_folders(prerank, week)
    k = prerank.settings.measures.rrf_k
    return pl.concat([chunk_pairs(prerank.lock, folders, chunk, k).select(
        "query_id", "article_idx", "depth") for chunk in range(len(next(iter(folders.values()))))
    ])  # fmt: skip


def channel_list(week_dir: Path, channel: str) -> pl.DataFrame:
    """A channel's committed list of the week, every part."""
    parts = part_files(verified_folder(week_dir / channel))
    return pl.concat([pl.read_parquet(path) for path in parts])


def compare_rehearsal(run: FinalTestRun, part: str) -> list[dict[str, str]]:
    """r-candidates: m0's V4 candidates against part C's (see the module docstring).

    Raises:
        ValueError: On a difference outside the config's tolerance.
    """
    week = run.settings.rehearsal_week
    rehearsal.require_rehearsal_week(run, week)
    mine, theirs = run.paths, run.state("candidates")
    checks = []
    if not read_week_queries(mine, week).equals(read_week_queries(theirs, week)):
        raise ValueError("r-candidates: the query list differs from part C's")
    a = load_vectors(verified_folder(mine.search_week_dir(week) / R6_VECTORS_STEP),
                     TWOTOWER_SOURCE, week)  # fmt: skip
    b = load_vectors(verified_folder(theirs.search_week_dir(week) / R6_VECTORS_STEP),
                     TWOTOWER_SOURCE, week)  # fmt: skip
    for field in ("user_customer_idx", "user_vectors", "item_article_idx", "item_vectors"):
        if not np.array_equal(getattr(a, field), getattr(b, field)):
            raise ValueError(f"r-candidates: R6's {field} differ from part C's")
    checks.append(check_row(part, week, "queries_r6_vectors", "query list and R6 vectors equal"))
    for channel in EXACT_CHANNELS:
        detail = rehearsal.compare_folders(
            mine.search_week_dir(week) / channel, theirs.search_week_dir(week) / channel, (), 0.0
        )
        checks.append(check_row(part, week, channel, detail))
    checks.append(compare_r5(run, part))
    return checks


def compare_r5(run: FinalTestRun, part: str) -> dict[str, str]:
    """R5's refit: its Recall@100 and the union's recall at 800 and 1,500 within tolerance.

    Raises:
        ValueError: If one differs by more than the config's r5_recall.
    """
    week = run.settings.rehearsal_week
    ranking, frozen_prerank = week_view(run, week)
    labels = rehearsal.rehearsal_answers(run, ranking, part).labels
    mine_prerank: PrerankRun = replace(frozen_prerank, candidates=run.paths)
    tolerance = run.settings.tolerances.r5_recall

    def recall(frame: pl.DataFrame) -> float:
        return rehearsal.pooled_recall(frame["query_id"].to_numpy(),
                                       frame["article_idx"].to_numpy(), labels)  # fmt: skip

    values: dict[str, tuple[float, float]] = {}
    lists = {
        name: channel_list(paths.search_week_dir(week), R5_CHANNEL)
        for name, paths in (("mine", run.paths), ("theirs", run.state("candidates")))
    }
    values["r5_recall_at_100"] = (recall(lists["mine"]), recall(lists["theirs"]))
    unions = {"mine": union_pairs(mine_prerank, week), "theirs": union_pairs(frozen_prerank, week)}
    for depth in UNION_DEPTHS:
        mine = recall(unions["mine"].filter(pl.col("depth") <= depth))
        theirs = recall(unions["theirs"].filter(pl.col("depth") <= depth))
        values[f"union_recall_{depth}"] = (mine, theirs)
    gaps = {name: rehearsal.relative_difference(*pair) for name, pair in values.items()}
    if max(gaps.values()) > tolerance:
        raise ValueError(f"r-candidates: R5's refit moves a recall by more than {tolerance}: "
                         f"{gaps}")  # fmt: skip
    kept = lists["mine"].join(lists["theirs"], on=["query_id", "article_idx"], how="semi").height
    share = kept / max(lists["theirs"].height, 1)
    detail = "; ".join(f"{name} {mine!r} against {theirs!r} ({gaps[name]:.3g})"
                       for name, (mine, theirs) in values.items())  # fmt: skip
    return check_row(part, week, "r5_refit", f"{detail}; the frozen R5 pairs kept {share:.4f} "
                                             f"(tolerance {tolerance:g})")  # fmt: skip


def finish_part(run: FinalTestRun, part: str) -> None:
    """After every step: the rehearsal's comparison (V4) or a check row of each T week."""
    checks = []
    for week in run.settings.part(part).weeks:
        if run.is_rehearsal_week(week):
            checks += compare_rehearsal(run, part)
        else:
            for step in candidate_steps(run, week):
                checks.append(check_row(part, week, step, "recorded"))
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
