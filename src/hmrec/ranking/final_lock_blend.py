"""lock-blend: the lock's check of the blend and the locked ranker's Top-12 (v2-s4-m3).

docs/proposal.md §5.13; configs/v2/ranking_final.yaml (parts.lock-blend). After lock-lgb and
lock-dcn, for each target V1-V4, part by part (the parts are the wide table's; the keys are
checked):

    the blend    the lock's form (configs/v2/rank.lock.yaml: blend) of the two re-scored arms:
                 0.5 times each arm's within-query z-score over the panel's rows, ties by
                 article_idx ASC (phase A's gate's code)
    the Top-12   the lock's serving form (`serve`: the blend, or LightGBM alone), the top 12 of
                 each query (score DESC, then article_idx ASC), written once into m3's state
                 (ranking_final/lock-blend/{target}/: query_id, article_idx, rank), the record last
    measured     the served order's and the blend's MAP@12 (the V labels read, recorded first).
                 The blend's sums must equal the record of blend-C-combined-seed42 (phase B):
                 the queries exactly, each sum within the lock's tolerance (1e-5 relative, the
                 DCNv2 arm's). LightGBM alone must equal lock-lgb's sums exactly

The tables: final_sums_lock-blend, final_checks_lock-blend, final_models_lock-blend, then the
parts row.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping
from typing import Any

import polars as pl

from hmrec.r6_search.records import commit_folder, output_is_done, output_record, verified_folder
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.dcn_gate import blend_scores
from hmrec.ranking.dcn_search_records import SearchBook, blend_run
from hmrec.ranking.final_context import (
    FinalRun,
    final_answers,
    final_book,
    final_status,
    require_machine,
    write_models_and_part,
)
from hmrec.ranking.final_lock import read_lock
from hmrec.ranking.final_plan import require_runnable
from hmrec.ranking.final_records import (
    CHECK_COLUMNS,
    CHECKS,
    SUM_COLUMNS,
    SUMS,
    sum_rows,
    table_file,
)
from hmrec.ranking.final_settings import LOCK_BLEND, LOCK_DCN, LOCK_LGB
from hmrec.ranking.records import write_once
from hmrec.ranking.search_measure import (
    SCORE,
    Sums,
    add_sums,
    order_by_score,
    part_labels,
    point_sums,
    week_labels,
)
from hmrec.union_search.parts import part_files, part_name

BLEND, LIGHTGBM, SERVED = "lock-blend", "lock-lightgbm-alone", "top12"


def compared(
    sums: Sums, recorded: Mapping[tuple[str, int, str], tuple[int, float]], tolerance: float
) -> float:
    """The largest relative difference of the sums from a record (the queries exactly).

    Args:
        sums: The new sums, under point 0.
        recorded: (point, slice) of the record's run and target -> (queries, ap_sum), keyed here
            by (point, slice) with the run fixed by the caller.
        tolerance: The largest relative difference allowed (0: exact).

    Raises:
        ValueError: If a slice is missing, its queries differ, or its sum is further than allowed.
    """
    worst = 0.0
    for (point, slice_name), (queries, total) in point_sums(sums).items():
        record = recorded.get(("", point, slice_name))
        if record is None or queries != record[0]:
            raise ValueError(f"{slice_name}: {queries} queries, the record {record}")
        difference = abs(total - record[1]) / max(abs(record[1]), 1e-300)
        if difference > tolerance:
            raise ValueError(
                f"{slice_name}: {total} against {record[1]}, {difference:.3g} relative"
            )
        worst = max(worst, difference)
    return worst


def record_of(
    book: SearchBook, run: str, target: str, point: int
) -> dict[tuple[str, int, str], tuple[int, float]]:
    """A run's recorded sums of a target at a point, keyed by ("", 0, slice)."""
    return {("", 0, key[3]): value for key, value in book.sums.items()
            if key[0] == run and key[1] == target and key[2] == point}  # fmt: skip


def blend_target_lock(run: FinalRun, target: str, lock: Mapping[str, Any]) -> dict[str, Any]:
    """Blend the two re-scored arms of one target, write its Top-12, measure and check it."""
    k = run.phase_b.phase_a.measure.k
    weights = tuple(float(weight) for weight in lock["blend"]["weights"])
    lgb_files = part_files(verified_folder(run.paths.ranking_final_dir(LOCK_LGB, target)))
    dcn_files = part_files(verified_folder(run.paths.ranking_final_dir(LOCK_DCN, target)))
    labels = week_labels(final_answers(run, LOCK_BLEND, target), target, run.slices)
    staging = run.paths.ranking_final_staging_dir(run.m0.run_id) / LOCK_BLEND / target
    staging.mkdir(parents=True, exist_ok=False)
    sums: dict[str, Sums] = {BLEND: {}, LIGHTGBM: {}}
    for chunk, (lgb_path, dcn_path) in enumerate(zip(lgb_files, dcn_files, strict=True)):
        lgb, dcn = pl.read_parquet(lgb_path), pl.read_parquet(dcn_path)
        if not lgb.select(QUERY_ID, ARTICLE_IDX).equals(dcn.select(QUERY_ID, ARTICLE_IDX)):
            raise ValueError(f"{target} part {chunk}: the two arms' keys differ")
        labels_part = part_labels(labels, lgb)
        blend = blend_scores(lgb, (lgb[SCORE].to_numpy(), dcn[SCORE].to_numpy()), weights)
        blend_top = order_by_score(lgb, blend, k)
        lgb_top = order_by_score(lgb, lgb[SCORE].to_numpy(), k)
        add_sums(sums[BLEND], 0, blend_top, labels_part, k)
        add_sums(sums[LIGHTGBM], 0, lgb_top, labels_part, k)
        (blend_top if lock["serve"] == "blend" else lgb_top).write_parquet(
            staging / part_name(chunk)
        )
    book = final_book(run)
    seed = int(lock["dcnv2"]["seed"])
    blend_record = record_of(book, blend_run(run.settings.lock.dcnv2_run, seed), target, 0)
    lgb_rows = output_record(run.paths.ranking_final_dir(LOCK_LGB, target))["sums"]
    lgb_record = {("", 0, row["slice"]): (int(row["queries"]), float(row["ap_sum"]))
                  for row in lgb_rows}  # fmt: skip
    tolerance = float(lock["check"]["dcn_sum_tolerance"])
    checks = {
        "blend": f"within {compared(sums[BLEND], blend_record, tolerance):.3g} of the record of "
                 f"{blend_run(run.settings.lock.dcnv2_run, seed)} (tolerance {tolerance:g})",
        "lightgbm": f"equal to lock-lgb's sums ({compared(sums[LIGHTGBM], lgb_record, 0.0):g})",
        "served": f"the Top-12 of the {lock['serve']} written",
    }  # fmt: skip
    rows = [*sum_rows(BLEND, target, point_sums(sums[BLEND])),
            *sum_rows(LIGHTGBM, target, point_sums(sums[LIGHTGBM]))]  # fmt: skip
    record = {"sums": rows, "checks": [{"run": SERVED, "target": target, "check": name,
                                        "passed": "True", "detail": detail}
                                       for name, detail in checks.items()]}  # fmt: skip
    fields = {**record, "serve": lock["serve"], "target": target, "run_id": run.m0.run_id}
    commit_folder(staging, run.paths.ranking_final_dir(LOCK_BLEND, target), fields)
    return record


def run_lock_blend(run: FinalRun) -> None:
    """lock-blend (see the module docstring); its tables, each once, the parts row last.

    Raises:
        ValueError: If the part is not runnable now, the job runs elsewhere, or a check fails.
    """
    part = run.settings.part(LOCK_BLEND)
    require_runnable(final_status(run), LOCK_BLEND)
    require_machine(run, part)
    lock = read_lock(run.paths.project_root, run.lock_file)
    for target in part.targets:
        if not output_is_done(run.paths.ranking_final_dir(LOCK_BLEND, target)):
            blend_target_lock(run, target, lock)
    records = [output_record(run.paths.ranking_final_dir(LOCK_BLEND, target))
               for target in part.targets]  # fmt: skip
    write_once(table_file(run.results, SUMS, LOCK_BLEND), SUM_COLUMNS,
               [row for record in records for row in record["sums"]])  # fmt: skip
    write_once(table_file(run.results, CHECKS, LOCK_BLEND), CHECK_COLUMNS,
               [row for record in records for row in record["checks"]])  # fmt: skip
    write_models_and_part(run, LOCK_BLEND, SERVED)
