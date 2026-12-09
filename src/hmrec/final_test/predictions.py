"""The frozen predictions of stage 5: the blend and the Top-12 of every order (v2-s5-m0; §5.14).

For each week of a part (the rehearsal's V4, or T1-T4), from the two arms' kept scores and the
week's wide table (the panel's rows, with prerank_rank, rrf_score and best_rank), part by part
(the three are aligned row for row, checked):

    blend      the lock's blend: w_l z_lightgbm + w_d z_dcnv2 on within-query z-scores
               (hmrec.ranking.dcn_gate.blend_scores, the weights of configs/v2/rank.lock.yaml);
               the order the lock serves
    lightgbm   the LightGBM arm alone (the lock's alternative)
    dcnv2      the DCNv2 arm alone
    prerank    the pre-ranker's order of the panel (prerank_rank ascending)
    rrf        rrf_score DESC, best_rank ASC, article_idx ASC (hmrec.ranking.final_arms.rrf_top)

Every Top-12 is score DESC, then article_idx ASC (hmrec.ranking.search_measure.order_by_score),
query_id, article_idx, rank 1..12, written ONCE into final_test/top12-{order}/{week}/ with its
record, and each file's sha256 goes to frozen_predictions.csv (T1-T4) for the gate of m1. No
label is read here.

The rehearsal (r-predictions, V4): the Top-12 of LightGBM alone, of the pre-ranker's order and of
RRF must equal the same orders made from the records (lock-lgb's kept scores and stage 4's wide
table), part for part.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.csv_records import read_rows
from hmrec.final_test import rehearsal
from hmrec.final_test.context import FinalTestRun
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    CHECKS,
    FILE_COLUMNS,
    FILES,
    FROZEN,
    FROZEN_COLUMNS,
    check_row,
    file_sha256,
    folder_rows,
    write_rows,
)
from hmrec.r6_search.records import commit_folder, output_is_done, verified_folder
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.dcn_gate import blend_scores
from hmrec.ranking.final_arms import BEST_RANK, PRERANK_RANK, RRF_SCORE, rrf_top
from hmrec.ranking.records import write_once
from hmrec.ranking.search_measure import SCORE, order_by_score
from hmrec.union_search.parts import part_files, part_name

ORDERS = ("blend", "lightgbm", "dcnv2", "prerank", "rrf")
LGB_SCORES, DCN_SCORES = "lgb_scores", "dcn_scores"
WIDE = "wide"
WIDE_COLUMNS = [QUERY_ID, ARTICLE_IDX, PRERANK_RANK, RRF_SCORE, BEST_RANK]
BLEND_FORM = ("lightgbm", "dcnv2", "within_query_zscore", "article_idx_ascending")


def blend_weights(lock: Mapping[str, object]) -> tuple[float, float]:
    """The lock's blend weights, its form checked.

    Raises:
        ValueError: If the lock's blend is not (LightGBM, DCNv2) on within-query z-scores with
            ties by article_idx.
    """
    blend = lock["blend"]
    if not isinstance(blend, Mapping):
        raise ValueError("the lock has no blend")
    form = (*blend["arms"], blend["normalisation"], blend["tie_order"])
    if tuple(form) != BLEND_FORM:
        raise ValueError(f"the lock's blend {form} is not {BLEND_FORM}")
    first, second = (float(weight) for weight in blend["weights"])
    return first, second


def part_orders(
    wide: pl.DataFrame,
    arms: tuple[pl.DataFrame, pl.DataFrame],
    weights: tuple[float, float],
    k: int,
) -> dict[str, pl.DataFrame]:
    """The five Top-12 of one part (see the module docstring).

    Args:
        wide: The part's query_id, article_idx, prerank_rank, rrf_score, best_rank.
        arms: (LightGBM's kept scores, DCNv2's kept scores) of the same part.
        weights: The blend's weights.
        k: The cut (12).

    Raises:
        ValueError: If the three are not aligned row for row.
    """
    lightgbm, dcnv2 = arms
    keys = wide.select(QUERY_ID, ARTICLE_IDX)
    for name, frame in (("lightgbm", lightgbm), ("dcnv2", dcnv2)):
        if not frame.select(QUERY_ID, ARTICLE_IDX).equals(keys):
            raise ValueError(f"the {name} scores are not aligned with the wide part")
    lgb_scores = lightgbm[SCORE].to_numpy().astype(np.float64)
    dcn_scores = dcnv2[SCORE].to_numpy().astype(np.float64)
    blend = blend_scores(keys, (lgb_scores, dcn_scores), weights)
    prerank = -wide[PRERANK_RANK].to_numpy().astype(np.float64)
    return {
        "blend": order_by_score(keys, blend, k),
        "lightgbm": order_by_score(keys, lgb_scores, k),
        "dcnv2": order_by_score(keys, dcn_scores, k),
        "prerank": order_by_score(keys, prerank, k),
        "rrf": rrf_top(wide, k),
    }


def week_inputs(run: FinalTestRun, week: str) -> tuple[list[Path], list[Path], list[Path]]:
    """(the wide parts, LightGBM's kept score parts, DCNv2's) of a week in m0's state."""
    wide = part_files(verified_folder(run.paths.ranking_output_dir(week, WIDE)))
    lgb = part_files(verified_folder(run.paths.final_test_dir(LGB_SCORES, week)))
    dcn = part_files(verified_folder(run.paths.final_test_dir(DCN_SCORES, week)))
    if not len(wide) == len(lgb) == len(dcn):
        raise ValueError(f"{week}: {len(wide)} wide, {len(lgb)} LightGBM, {len(dcn)} DCNv2 parts")
    return wide, lgb, dcn


def order_folder(run: FinalTestRun, order: str, week: str) -> Path:
    """final_test/top12-{order}/{week}/ of m0's state."""
    return run.paths.final_test_dir(f"top12-{order}", week)


def write_week(run: FinalTestRun, week: str) -> dict[str, Path]:
    """The five Top-12 of a week, each written once with its record; the committed folders."""
    folders = {order: order_folder(run, order, week) for order in ORDERS}
    if all(output_is_done(folder) for folder in folders.values()):
        return {order: verified_folder(folder) for order, folder in folders.items()}
    weights, k = blend_weights(run.lock), run.settings.top_k
    staging = run.paths.final_test_staging_dir(run.run_id) / f"top12-{week}"
    for order in ORDERS:
        (staging / order).mkdir(parents=True, exist_ok=False)
    wide, lgb, dcn = week_inputs(run, week)
    for chunk, paths in enumerate(zip(wide, lgb, dcn, strict=True)):
        frames = (pl.read_parquet(paths[0], columns=WIDE_COLUMNS), pl.read_parquet(paths[1]),
                  pl.read_parquet(paths[2]))  # fmt: skip
        orders = part_orders(frames[0], (frames[1], frames[2]), weights, k)
        for order, frame in orders.items():
            frame.write_parquet(staging / order / part_name(chunk))
    for order in ORDERS:
        commit_folder(staging / order, folders[order], {
            "week": week, "order": order, "k": k, "weights": list(weights),
            "serve": run.lock["serve"], "run_id": run.run_id,
        })  # fmt: skip
    return {order: verified_folder(folder) for order, folder in folders.items()}


def record_orders(run: FinalTestRun, week: str) -> list[dict[str, pl.DataFrame]]:
    """V4's orders made from the records.

    The records are lock-lgb's kept scores and stage 4's wide table (DCNv2's slot holds
    lock-dcn's kept scores; only LightGBM, prerank and RRF are compared).
    """
    rehearsal.require_rehearsal_week(run, week)
    wide = part_files(verified_folder(run.state("ranking").ranking_output_dir(week, WIDE)))
    final = run.state("final")
    lgb = part_files(verified_folder(final.ranking_final_dir(rehearsal.LOCK_LGB, week)))
    dcn = part_files(verified_folder(final.ranking_final_dir(rehearsal.LOCK_DCN, week)))
    weights, k = blend_weights(run.lock), run.settings.top_k
    return [part_orders(pl.read_parquet(w, columns=WIDE_COLUMNS),
                        (pl.read_parquet(a), pl.read_parquet(b)), weights, k)
            for w, a, b in zip(wide, lgb, dcn, strict=True)]  # fmt: skip


def check_record_orders(run: FinalTestRun, part: str, week: str,
                        folders: Mapping[str, Path]) -> list[dict[str, str]]:  # fmt: skip
    """r-predictions: LightGBM alone, prerank and RRF equal the records' orders, part for part.

    Raises:
        ValueError: If one differs.
    """
    theirs = record_orders(run, week)
    for order in ("lightgbm", "prerank", "rrf"):
        mine = part_files(folders[order])
        if len(mine) != len(theirs):
            raise ValueError(f"{order}: {len(mine)} parts against {len(theirs)}")
        for path, other in zip(mine, theirs, strict=True):
            rehearsal.compare_frames(pl.read_parquet(path), other[order], (), 0.0)
    return [check_row(part, week, "orders", "lightgbm, prerank and rrf equal the records' orders")]


def frozen_rows(run: FinalTestRun, week: str, folders: Mapping[str, Path]) -> list[dict[str, str]]:
    """The manifest rows of a week's frozen predictions (each file's sha256)."""
    rows = []
    for order in ORDERS:
        folder = folders[order]
        queries = sum(pl.read_parquet(path, columns=[QUERY_ID])[QUERY_ID].n_unique()
                      for path in part_files(folder))  # fmt: skip
        for path in part_files(folder):
            rows.append({"week": week, "order": order,
                         "folder": str(folder.relative_to(run.paths.state_root)),
                         "file": path.name, "sha256": file_sha256(path),
                         "bytes": str(path.stat().st_size), "queries": str(queries)})  # fmt: skip
    return rows


def run_predictions_part(run: FinalTestRun, part: str) -> None:
    """r-predictions (V4, with its check) or predictions-T (T1-T4, with the frozen manifest)."""
    files, checks, frozen = [], [], []
    for week in run.settings.part(part).weeks:
        folders = write_week(run, week)
        for order, folder in folders.items():
            files += folder_rows(part, f"top12-{order}", week, folder, run.paths.state_root)
        if run.is_rehearsal_week(week):
            checks += check_record_orders(run, part, week, folders)
        else:
            frozen += frozen_rows(run, week, folders)
            checks.append(check_row(part, week, "frozen", f"{len(ORDERS)} orders written once"))
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
    if frozen:
        write_once(run.results / f"{FROZEN}.csv", FROZEN_COLUMNS, frozen)


def frozen_files(results: Path, weeks: Sequence[str]) -> list[dict[str, str]]:
    """The manifest's rows of the given weeks (read by the gate of m1)."""
    return [row for row in read_rows(results / f"{FROZEN}.csv", FROZEN_COLUMNS)
            if row["week"] in weeks]  # fmt: skip
