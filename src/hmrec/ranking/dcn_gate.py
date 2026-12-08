"""The gate job of phase A: the preliminary blend and the Top-12 overlaps (v2-s4-m2).

docs/proposal.md §5.12; configs/v2/ranking_dcnv2.yaml (parts.gate). It reads the kept scores of
lgb600 (S2-f1 at 600 trees, float64) and of the ref parts (DCNv2 after its last epoch, one per
seed, float32) for every row of the V1-V4 panels, each folder checked against its record first,
and the targets' V labels (each read recorded first). For each target, part by part (the parts
of the kept scores are the wide table's, row for row; the keys are checked):

    checks     each arm measured again from its kept scores (m1's measure) must give its part's
               record: lgb600's sums at 600 trees and each seed's sums at its last epoch, the
               queries exactly and each sum of AP@12 within the measure's tolerance of a second
               measurement (measure.prerank_check_tolerance, 1e-9 relative). The sum is not
               exact across two measurements: hmrec.ranking.baselines.ap_sum adds the per-query
               values in the order polars' group_by returns them, which is not fixed (the first
               gate job stopped on a difference of 2.4e-16, relative)
    the blend  configs/v2/ranking.yaml's form (`blend`): within each query, each arm's scores
               over the panel's rows become z = (s - mean) / std (population std, float64; 0 for
               a query whose scores are all equal), and blend = 0.5 z_lightgbm + 0.5 z_dcnv2;
               its Top-12 is blend DESC, then article_idx ASC; MAP@12 with m1's measure, one blend
               per seed. It is PRELIMINARY: it selects nothing
    overlap    each arm's own Top-12 (score DESC, then article_idx ASC); per query, the number of
               articles in both (0-12), summed over the week's queries, and the queries whose two
               Top-12 lists hold the same articles

The tables: dcn_sums_gate (runs blend-seed{seed}, point 0), dcn_overlap_gate, dcn_checks_gate,
then the parts row. The gate report itself is printed on the laptop from the downloaded tables
(scripts/v2_rank_dcn_status.py).

This module imports neither torch nor lightgbm.
"""

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.r6_search.records import verified_folder
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.dcn_context import DcnRun, require_machine, target_answers
from hmrec.ranking.dcn_plan import require_runnable
from hmrec.ranking.dcn_records import (
    CHECK_COLUMNS,
    CHECKS,
    OVERLAP,
    OVERLAP_COLUMNS,
    PART_COLUMNS,
    PARTS,
    SUM_COLUMNS,
    SUMS,
    blend_run_name,
    finished_parts,
    lgb_run_name,
    load_dcn_book,
    ref_run_name,
    sum_rows,
    table_file,
)
from hmrec.ranking.dcn_settings import GATE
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
from hmrec.union_search.parts import part_files

BLEND_POINT = 0
BLEND_FORM = (("lightgbm", "dcnv2"), "within_query_zscore", "article_idx_ascending")


def within_query_z(keys: pl.DataFrame, scores: np.ndarray) -> np.ndarray:
    """float64 [rows]: each score's z within its query (population std; 0 if all are equal)."""
    frame = keys.select(QUERY_ID).with_columns(pl.Series(SCORE, scores.astype(np.float64)))
    value = pl.col(SCORE)
    equal = value.min().over(QUERY_ID) == value.max().over(QUERY_ID)
    z = (
        pl.when(equal).then(0.0)
        .otherwise((value - value.mean().over(QUERY_ID)) / value.std(ddof=0).over(QUERY_ID))
    )  # fmt: skip
    return frame.select(z.alias(SCORE)).to_series().to_numpy()


def blend_scores(
    keys: pl.DataFrame, scores: tuple[np.ndarray, np.ndarray], weights: tuple[float, ...]
) -> np.ndarray:
    """float64 [rows]: w_l z_lightgbm + w_d z_dcnv2 (configs/v2/ranking.yaml's blend)."""
    lightgbm, dcnv2 = scores
    return weights[0] * within_query_z(keys, lightgbm) + weights[1] * within_query_z(keys, dcnv2)


def blend_weights(run: DcnRun) -> tuple[float, ...]:
    """The blend's weights of configs/v2/ranking.yaml (m0's settings), its form checked.

    Raises:
        ValueError: If the committed blend is not (LightGBM, DCNv2) on within-query z-scores with
            ties by article_idx.
    """
    blend = run.m0.settings.blend
    form = (tuple(blend.arms), blend.normalisation, blend.tie_order)
    if form != BLEND_FORM:
        raise ValueError(f"configs/v2/ranking.yaml's blend {form} is not {BLEND_FORM}")
    return tuple(blend.weights)


def overlap_counts(first: pl.DataFrame, second: pl.DataFrame) -> tuple[int, int, int]:
    """(queries, the sum of shared articles, the queries with the same articles) of two Top-12.

    Args:
        first: query_id, article_idx, rank of one arm's Top-12 (every query of the part).
        second: The other arm's, of the same queries.
    """
    shared = first.join(second, on=[QUERY_ID, ARTICLE_IDX], how="inner").group_by(QUERY_ID).len()
    sizes = first.group_by(QUERY_ID).len().rename({"len": "size"})
    counted = sizes.join(shared, on=QUERY_ID, how="left").with_columns(pl.col("len").fill_null(0))
    identical = counted.filter(pl.col("len") == pl.col("size")).height
    return counted.height, int(counted["len"].sum()), identical


def read_kept(folder: Path) -> list[pl.DataFrame]:
    """The kept scores of a committed folder, part by part (the folder checked first)."""
    return [pl.read_parquet(path) for path in part_files(verified_folder(folder))]


def same_keys(first: pl.DataFrame, second: pl.DataFrame, where: str) -> None:
    """The two parts hold the same rows in the same order.

    Raises:
        ValueError: If the keys differ.
    """
    if not first.select(QUERY_ID, ARTICLE_IDX).equals(second.select(QUERY_ID, ARTICLE_IDX)):
        raise ValueError(f"{where}: the kept scores' keys differ")


def gate_target(
    run: DcnRun, target: str, seeds: Sequence[int], labels: Mapping[str, pl.DataFrame]
) -> tuple[dict[str, Sums], list[dict[str, str]]]:
    """A target's sums (lgb600, each seed's last epoch, each blend) and its overlap rows."""
    arm = run.settings.lightgbm_arm
    lgb_name = lgb_run_name(arm.run, arm.trees)
    k = run.settings.measure.k
    lightgbm = read_kept(run.paths.ranking_dcn_dir(lgb_name, target))
    dcnv2 = {seed: read_kept(run.paths.ranking_dcn_dir(ref_run_name(seed), target))
             for seed in seeds}  # fmt: skip
    if any(len(parts) != len(lightgbm) for parts in dcnv2.values()):
        raise ValueError(f"{target}: the arms' kept scores hold different numbers of parts")
    sums: dict[str, Sums] = {}
    overlap = {seed: [0, 0, 0] for seed in seeds}
    for chunk, lgb_part in enumerate(lightgbm):
        labels_part = part_labels(labels, lgb_part)
        lgb_top = order_by_score(lgb_part, lgb_part[SCORE].to_numpy(), k)
        add_sums(sums.setdefault(lgb_name, {}), arm.trees, lgb_top, labels_part, k)
        for seed in seeds:
            part = dcnv2[seed][chunk]
            same_keys(lgb_part, part, f"{target} part {chunk} seed {seed}")
            dcn_scores = part[SCORE].to_numpy()
            dcn_top = order_by_score(part, dcn_scores, k)
            last = run.settings.training.epochs
            add_sums(sums.setdefault(ref_run_name(seed), {}), last, dcn_top, labels_part, k)
            blend = blend_scores(
                lgb_part, (lgb_part[SCORE].to_numpy(), dcn_scores), blend_weights(run)
            )
            add_sums(sums.setdefault(blend_run_name(seed), {}), BLEND_POINT,
                     order_by_score(lgb_part, blend, k), labels_part, k)  # fmt: skip
            counts = overlap_counts(lgb_top, dcn_top)
            overlap[seed] = [total + count for total, count in zip(overlap[seed], counts,
                                                                    strict=True)]  # fmt: skip
    rows = [{"seed": str(seed), "target": target, "queries": str(queries),
             "overlap_sum": str(shared), "identical_queries": str(identical)}
            for seed, (queries, shared, identical) in overlap.items()]  # fmt: skip
    return sums, rows


def equal_to_records(run: DcnRun, target: str, sums: Mapping[str, Sums]) -> list[dict[str, str]]:
    """Each arm's sums from its kept scores give its part's record (see the module docstring).

    Raises:
        ValueError: If a slice's queries differ, or its sum differs by more than the tolerance.
    """
    book = load_dcn_book(run.results)
    tolerance = run.settings.measure.prerank_check_tolerance
    rows = []
    for name, entry in sums.items():
        if name.startswith("blend-"):
            continue
        worst = 0.0
        for (point, slice_name), (queries, total) in point_sums(entry).items():
            recorded = book.sums.get((name, target, point, slice_name))
            if recorded is None or queries != recorded[0]:
                raise ValueError(f"{name} {target} {point} {slice_name}: {queries} queries from "
                                 f"the kept scores, {recorded} in the record")  # fmt: skip
            difference = abs(total - recorded[1]) / max(abs(recorded[1]), 1e-300)
            if difference > tolerance:
                raise ValueError(f"{name} {target} {point} {slice_name}: {total} from the kept "
                                 f"scores, {recorded[1]} in the record")  # fmt: skip
            worst = max(worst, difference)
        detail = (f"the kept scores give the record's sums: the queries exactly, the sums within "
                  f"{worst:.3g} (tolerance {tolerance:g})")  # fmt: skip
        rows.append({"run": name, "target": target, "check": "kept_scores", "passed": "True",
                     "detail": detail})  # fmt: skip
    return rows


def run_gate(run: DcnRun) -> None:
    """The gate part (see the module docstring).

    Raises:
        ValueError: If the part is not runnable now, the job runs elsewhere, or a check fails.
    """
    part = run.settings.part(GATE)
    require_runnable(run.settings, finished_parts(run.results), GATE)
    require_machine(run, part)
    seeds = run.settings.training.seeds
    sum_table, overlap_rows, check_rows = [], [], []
    for target in part.targets:
        labels = week_labels(target_answers(run, GATE, target), target, run.slices)
        sums, overlaps = gate_target(run, target, seeds, labels)
        check_rows += equal_to_records(run, target, sums)
        for seed in seeds:
            name = blend_run_name(seed)
            sum_table += sum_rows(name, target, point_sums(sums[name]))
        overlap_rows += overlaps
    write_once(table_file(run.results, SUMS, GATE), SUM_COLUMNS, sum_table)
    write_once(table_file(run.results, OVERLAP, GATE), OVERLAP_COLUMNS, overlap_rows)
    write_once(table_file(run.results, CHECKS, GATE), CHECK_COLUMNS, check_rows)
    runtime = run.m0.runtime
    weights = list(blend_weights(run))
    configs = {blend_run_name(seed): {"weights": weights, "normalisation": BLEND_FORM[1],
                                      "seed": seed} for seed in seeds}  # fmt: skip
    row = {
        "part": GATE, "runs": " ".join(sorted(configs)), "targets": " ".join(part.targets),
        "configs": json.dumps(configs, sort_keys=True), "machine_type": runtime.machine_type,
        "device": runtime.device, "num_threads": str(run.m0.base.num_threads),
        "image_digest": runtime.image_digest, "git_commit": run.m0.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip
    write_once(table_file(run.results, PARTS, GATE), PART_COLUMNS, [row])
