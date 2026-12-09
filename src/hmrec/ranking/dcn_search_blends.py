"""The blends part of phase B: section E's blends and overlaps, and the decisions table (v2-s4-m2).

docs/proposal.md §5.12; configs/v2/ranking_dcnv2_search.yaml (parts.blends). Once the walk's last
decision is made, it reads, for every candidate that ran, each seed's kept scores of every row of
the V1-V4 panels (after its last epoch), and S2-f1's at 600 trees (phase A's lgb600), each folder
checked against its record first, and the targets' V labels (each read recorded first). For each
target, part by part (the parts are the wide table's, row for row; the keys are checked):

    checks     each candidate measured again from its kept scores gives its record's sums at its
               last epoch: the queries exactly, each sum within the measure's tolerance
               (phase A's gate check)
    the blend  configs/v2/ranking.yaml's form (phase A's gate: within-query z-scores, 0.5 each,
               ties by article_idx ASC), one blend per seed: run blend-{candidate}-seed{n}, point 0
    overlap    the number of articles DCNv2's and S2-f1's Top-12 share per query, summed, and the
               queries whose two lists hold the same articles: per run and target

The blends are REPORTED ONLY: nothing is selected by them (the user's task, E). The first
incumbent's blends are phase A's gate's (blend-seed{n}), not computed again. The decisions table
holds the walk's rows and one row of the selected configuration. The labels and the book are read
through hmrec.ranking.dcn_search_context (as `context.<function>`, so a test can give fakes).

This module imports neither torch nor lightgbm.
"""

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from hmrec.ranking import dcn_search_context as context
from hmrec.ranking.dcn_gate import (
    BLEND_FORM,
    BLEND_POINT,
    blend_scores,
    blend_weights,
    overlap_counts,
    read_kept,
    same_keys,
)
from hmrec.ranking.dcn_records import lgb_run_name
from hmrec.ranking.dcn_search_context import DcnSearchRun, require_machine
from hmrec.ranking.dcn_search_plan import Decisions, candidate_config, require_runnable
from hmrec.ranking.dcn_search_records import (
    CHECK_COLUMNS,
    CHECKS,
    DECISION_COLUMNS,
    DECISIONS,
    OVERLAP,
    OVERLAP_COLUMNS,
    PART_COLUMNS,
    PARTS,
    SUM_COLUMNS,
    SUMS,
    SearchBook,
    blend_run,
    sum_rows,
    table_file,
    training_run,
)
from hmrec.ranking.dcn_search_settings import BLENDS, DcnConfig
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


def ran(run: DcnSearchRun, decisions: Decisions) -> list[tuple[str, DcnConfig]]:
    """The candidates that ran, with their configurations, in the config's order."""
    out = []
    for name, candidate in run.settings.candidates.items():
        if candidate.stage == "C" and decisions.c_config is None:
            continue
        out.append((name, candidate_config(run.settings, decisions, name)))
    return out


def blend_target(
    run: DcnSearchRun, target: str, candidates: Sequence[tuple[str, DcnConfig]],
    labels: Mapping[str, pl.DataFrame], lightgbm_folder: Path | None = None,
) -> tuple[dict[str, Sums], list[dict[str, str]]]:  # fmt: skip
    """A target's sums (each training's last epoch, each blend) and its overlap rows.

    lightgbm_folder is the folder of lgb600's kept scores of the target (None: the run's own
    state's, as in phase B; v2-s4-m3 gives m2's).
    """
    arm = run.settings.phase_a.lightgbm_arm
    k = run.settings.phase_a.measure.k
    weights = blend_weights(run.dcn)
    folder = lightgbm_folder or run.paths.ranking_dcn_dir(lgb_run_name(arm.run, arm.trees), target)
    lightgbm = read_kept(folder)
    sums: dict[str, Sums] = {}
    overlap: dict[str, list[int]] = {}
    for name, config in candidates:
        for seed in run.settings.seeds:
            training = training_run(name, seed)
            kept = read_kept(run.paths.ranking_dcn_search_dir(training, target))
            if len(kept) != len(lightgbm):
                raise ValueError(f"{target} {training}: {len(kept)} kept parts, lgb600 has "
                                 f"{len(lightgbm)}")  # fmt: skip
            totals = overlap.setdefault(training, [0, 0, 0])
            for chunk, (lgb_part, part) in enumerate(zip(lightgbm, kept, strict=True)):
                same_keys(lgb_part, part, f"{target} part {chunk} {training}")
                labels_part = part_labels(labels, part)
                scores = part[SCORE].to_numpy()
                top = order_by_score(part, scores, k)
                add_sums(sums.setdefault(training, {}), config.epochs, top, labels_part, k)
                blend = blend_scores(lgb_part, (lgb_part[SCORE].to_numpy(), scores), weights)
                add_sums(sums.setdefault(blend_run(name, seed), {}), BLEND_POINT,
                         order_by_score(part, blend, k), labels_part, k)  # fmt: skip
                lgb_top = order_by_score(lgb_part, lgb_part[SCORE].to_numpy(), k)
                counts = overlap_counts(lgb_top, top)
                totals[:] = [total + count for total, count in zip(totals, counts, strict=True)]
    rows = [{"run": training, "target": target, "queries": str(queries),
             "overlap_sum": str(shared), "identical_queries": str(identical)}
            for training, (queries, shared, identical) in overlap.items()]  # fmt: skip
    return sums, rows


def equal_to_book(
    book: SearchBook, target: str, sums: Mapping[str, Sums], tolerance: float
) -> list[dict[str, str]]:
    """Each training's sums from its kept scores give its record's (phase A's gate check).

    Raises:
        ValueError: If a slice's queries differ, or its sum differs by more than the tolerance.
    """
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


def decision_rows(decisions: Decisions) -> list[dict[str, str]]:
    """The walk's rows, C's detail and the selected configuration."""
    if decisions.final is None:
        raise ValueError("the blends run once the last decision is made")
    final = decisions.final
    empty = dict.fromkeys(DECISION_COLUMNS, "")
    rows = [*decisions.rows,
            {**empty, "stage": "D4", "detail": decisions.c_detail},
            {**empty, "stage": "selected", "candidate": final.name, "adopted": "True",
             "config": json.dumps(final.config.as_dict(), sort_keys=True),
             "detail": "the incumbent after the last decision; reported, not locked"}]  # fmt: skip
    return [{column: row[column] for column in DECISION_COLUMNS} for row in rows]


def run_blends(run: DcnSearchRun) -> None:
    """The blends part (see the module docstring).

    Raises:
        ValueError: If the part is not runnable now, the job runs elsewhere, or a check fails.
    """
    part = run.settings.part(BLENDS)
    book = context.search_book(run)
    status = require_runnable(run.settings, book, run.rule, BLENDS)
    require_machine(run, part)
    candidates = ran(run, status.decisions)
    tolerance = run.settings.phase_a.measure.prerank_check_tolerance
    sum_table, overlap_rows, check_rows = [], [], []
    for target in part.targets:
        labels = week_labels(context.search_answers(run, BLENDS, target), target, run.dcn.slices)
        sums, overlaps = blend_target(run, target, candidates, labels)
        check_rows += equal_to_book(book, target, sums, tolerance)
        for name in sums:
            if name.startswith("blend-"):
                sum_table += sum_rows(name, target, point_sums(sums[name]))
        overlap_rows += overlaps
    write_once(table_file(run.results, SUMS, BLENDS), SUM_COLUMNS, sum_table)
    write_once(table_file(run.results, OVERLAP, BLENDS), OVERLAP_COLUMNS, overlap_rows)
    write_once(table_file(run.results, CHECKS, BLENDS), CHECK_COLUMNS, check_rows)
    write_once(table_file(run.results, DECISIONS, BLENDS), DECISION_COLUMNS,
               decision_rows(status.decisions))  # fmt: skip
    runtime = run.dcn.m0.runtime
    configs = {blend_run(name, seed): {"weights": list(blend_weights(run.dcn)),
                                       "normalisation": BLEND_FORM[1], "seed": seed}
               for name, _ in candidates for seed in run.settings.seeds}  # fmt: skip
    row = {
        "part": BLENDS, "runs": " ".join(sorted(configs)), "targets": " ".join(part.targets),
        "configs": json.dumps(configs, sort_keys=True), "machine_type": runtime.machine_type,
        "device": runtime.device, "num_threads": str(run.dcn.m0.base.num_threads),
        "image_digest": runtime.image_digest, "git_commit": run.dcn.m0.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip
    write_once(table_file(run.results, PARTS, BLENDS), PART_COLUMNS, [row])
