"""The arms side by side: the added runs' blends and every order's Top-12 overlap (v2-s4-m3).

docs/proposal.md §5.13; configs/v2/ranking_final.yaml (parts.arms). Once the decision lets m3 go on,
for each target V1-V4:

    the blends   the added runs' blends with S2-f1 at 600 trees, by phase B's code
                 (hmrec.ranking.dcn_search_blends.blend_target, with lgb600's kept scores of m2's
                 state): each seed's blend measured (the V labels read, each read recorded first),
                 and each run's kept scores measured again against its record (phase B's check)
    the overlaps for every order of the side-by-side table, the number of articles its Top-12
                 shares with S2-f1's at 600 trees, per query, summed over the week's queries, and
                 the queries whose two lists hold the same twelve. The orders:
                     prerank           the pre-ranker's order (prerank_rank ASC)
                     rrf               the RRF order (rrf_score DESC, best_rank ASC, then
                                       article_idx ASC)
                     m1-reference-500  m1's reference at its k* (m1's kept scores)
                     S2-f1-400         S2-f1 at the rule's k* (m1's kept scores)
                     <run>             each seed of DCNv2 at 1 epoch, C and the added runs (kept)
                     blend-<run>       each such seed's blend with S2-f1 at 600 trees
                 Every order's Top-12 is score DESC, then article_idx ASC, except RRF's (above)

The tables: final_sums_arms (the added runs' blends), final_overlap_arms, final_checks_arms, then
the parts row. Nothing is selected here: the MAP@12 of every row of the table comes from a record.

This module imports neither torch nor lightgbm.
"""

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from hmrec.r6_search.records import verified_folder
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.dcn_gate import blend_scores, blend_weights, overlap_counts
from hmrec.ranking.dcn_records import lgb_run_name
from hmrec.ranking.dcn_search_blends import blend_target, equal_to_book
from hmrec.ranking.dcn_search_records import blend_run, training_run
from hmrec.ranking.final_context import (
    FinalRun,
    final_answers,
    final_book,
    final_status,
    require_machine,
)
from hmrec.ranking.final_plan import require_runnable
from hmrec.ranking.final_records import (
    CHECK_COLUMNS,
    CHECKS,
    OVERLAP,
    OVERLAP_COLUMNS,
    PART_COLUMNS,
    PARTS,
    SUM_COLUMNS,
    SUMS,
    sum_rows,
    table_file,
)
from hmrec.ranking.final_settings import ARMS
from hmrec.ranking.records import write_once
from hmrec.ranking.search_inputs import target_parts
from hmrec.ranking.search_measure import SCORE, order_by_score, point_sums, week_labels
from hmrec.union_search.parts import part_files

PRERANK_RANK, RRF_SCORE, BEST_RANK = "prerank_rank", "rrf_score", "best_rank"
RANK = "rank"
ONE_EPOCH = "B1-e1"
M1_KEPT = (("m1-reference-500", "final-reference"), ("S2-f1-400", "final-final"))


def rrf_top(frame: pl.DataFrame, k: int) -> pl.DataFrame:
    """The RRF order's top k of each query (rrf_score DESC, best_rank ASC, article_idx ASC)."""
    ordered = frame.sort([QUERY_ID, RRF_SCORE, BEST_RANK, ARTICLE_IDX],
                         descending=[False, True, False, False])  # fmt: skip
    ranked = ordered.with_columns(pl.int_range(1, pl.len() + 1).over(QUERY_ID).alias(RANK))
    return ranked.filter(pl.col(RANK) <= k).select(QUERY_ID, ARTICLE_IDX, RANK)


def kept_runs(run: FinalRun) -> dict[str, str]:
    """Each DCNv2 seed of the table: run -> the milestone whose state keeps its scores."""
    out: dict[str, str] = {}
    for candidate in (ONE_EPOCH, run.settings.sources["dcnv2"].run):
        for seed in run.settings.seeds:
            out[training_run(candidate, seed)] = "m2"
    for candidate in run.settings.dcnv2_runs:
        for seed in run.settings.seeds:
            out[training_run(candidate, seed)] = "m3"
    return out


def target_folders(run: FinalRun, target: str) -> dict[str, list[Path]]:
    """Every kept order of the target: its part files (each folder checked against its record)."""
    folders: dict[str, Path] = {}
    for label, name in M1_KEPT:
        folders[label] = run.m1_paths.ranking_search_dir(name, target)
    for name, state in kept_runs(run).items():
        paths = run.m2_paths if state == "m2" else run.paths
        folders[name] = paths.ranking_dcn_search_dir(name, target)
    return {name: part_files(verified_folder(folder)) for name, folder in folders.items()}


def lgb600_files(run: FinalRun, target: str) -> list[Path]:
    """lgb600's kept scores of the target (m2's state), its folder checked first."""
    arm = run.phase_b.phase_a.lightgbm_arm
    folder = run.m2_paths.ranking_dcn_dir(lgb_run_name(arm.run, arm.trees), target)
    return part_files(verified_folder(folder))


def add_overlap(totals: dict[str, list[int]], name: str, first: pl.DataFrame,
                second: pl.DataFrame) -> None:  # fmt: skip
    """Add one part's overlap of two Top-12 lists to an order's totals."""
    counts = overlap_counts(first, second)
    entry = totals.setdefault(name, [0, 0, 0])
    entry[:] = [total + count for total, count in zip(entry, counts, strict=True)]


def target_overlaps(run: FinalRun, target: str) -> list[dict[str, str]]:
    """Every order's Top-12 overlap with S2-f1's at 600 trees on one target."""
    k = run.phase_b.phase_a.measure.k
    weights = blend_weights(run.dcn_view().dcn)
    kept = target_folders(run, target)
    wide = target_parts(run.m0, target)
    lightgbm = lgb600_files(run, target)
    dcn_runs = list(kept_runs(run))
    totals: dict[str, list[int]] = {}
    for chunk, lgb_path in enumerate(lightgbm):
        lgb = pl.read_parquet(lgb_path)
        lgb_scores = lgb[SCORE].to_numpy()
        lgb_top = order_by_score(lgb, lgb_scores, k)
        columns = [QUERY_ID, ARTICLE_IDX, PRERANK_RANK, RRF_SCORE, BEST_RANK]
        panel = pl.read_parquet(wide[chunk], columns=columns)
        if not panel.select(QUERY_ID, ARTICLE_IDX).equals(lgb.select(QUERY_ID, ARTICLE_IDX)):
            raise ValueError(f"{target} part {chunk}: the wide part and lgb600's keys differ")
        prerank = -panel[PRERANK_RANK].to_numpy().astype("float64")
        add_overlap(totals, "prerank", lgb_top, order_by_score(panel, prerank, k))
        add_overlap(totals, "rrf", lgb_top, rrf_top(panel, k))
        for name, files in kept.items():
            part = pl.read_parquet(files[chunk])
            if not part.select(QUERY_ID, ARTICLE_IDX).equals(lgb.select(QUERY_ID, ARTICLE_IDX)):
                raise ValueError(f"{target} part {chunk} {name}: the kept scores' keys differ")
            scores = part[SCORE].to_numpy()
            add_overlap(totals, name, lgb_top, order_by_score(part, scores, k))
            if name in dcn_runs:
                blend = blend_scores(lgb, (lgb_scores, scores), weights)
                add_overlap(totals, f"blend-{name}", lgb_top, order_by_score(lgb, blend, k))
    return [{"order": name, "target": target, "queries": str(queries),
             "overlap_sum": str(shared), "identical_queries": str(identical)}
            for name, (queries, shared, identical) in totals.items()]  # fmt: skip


def added_blends(
    run: FinalRun, target: str, labels: Mapping[str, pl.DataFrame]
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """The added runs' blend sums and their kept scores' checks on one target (phase B's code)."""
    view = run.dcn_view()
    candidates = [(name, run.settings.dcn_config(name)) for name in run.settings.dcnv2_runs]
    arm = run.phase_b.phase_a.lightgbm_arm
    folder = run.m2_paths.ranking_dcn_dir(lgb_run_name(arm.run, arm.trees), target)
    sums, _ = blend_target(view, target, candidates, labels, folder)
    checks = equal_to_book(final_book(run), target, sums,
                           run.phase_b.phase_a.measure.prerank_check_tolerance)  # fmt: skip
    rows = []
    for name, _ in candidates:
        for seed in run.settings.seeds:
            blend = blend_run(name, seed)
            rows += sum_rows(blend, target, point_sums(sums[blend]))
    return rows, checks


def run_arms(run: FinalRun) -> None:
    """The arms part (see the module docstring); its tables, each once, the parts row last.

    Raises:
        ValueError: If the part is not runnable now, the job runs elsewhere, or a check fails.
    """
    part = run.settings.part(ARMS)
    require_runnable(final_status(run), ARMS)
    require_machine(run, part)
    sums_table: list[dict[str, str]] = []
    overlap_table: list[dict[str, str]] = []
    check_table: list[dict[str, str]] = []
    for target in part.targets:
        labels = week_labels(final_answers(run, ARMS, target), target, run.slices)
        rows, checks = added_blends(run, target, labels)
        sums_table += rows
        check_table += checks
        overlap_table += target_overlaps(run, target)
    write_once(table_file(run.results, SUMS, ARMS), SUM_COLUMNS, sums_table)
    write_once(table_file(run.results, OVERLAP, ARMS), OVERLAP_COLUMNS, overlap_table)
    write_once(table_file(run.results, CHECKS, ARMS), CHECK_COLUMNS, check_table)
    write_parts_row(run, ARMS, sorted({row["order"] for row in overlap_table}))


def write_parts_row(run: FinalRun, name: str, runs: Sequence[str]) -> None:
    """The parts row of a part of m3's own (written last)."""
    part, runtime = run.settings.part(name), run.m0.runtime
    row = {
        "part": name, "runs": " ".join(runs), "targets": " ".join(part.targets),
        "configs": json.dumps({"lock": run.settings.lock.file}),
        "machine_type": runtime.machine_type, "device": runtime.device,
        "num_threads": str(run.m0.base.num_threads), "image_digest": runtime.image_digest,
        "git_commit": run.m0.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip
    write_once(table_file(run.results, PARTS, name), PART_COLUMNS, [row])
