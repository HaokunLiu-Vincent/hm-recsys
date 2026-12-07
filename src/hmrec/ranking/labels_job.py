"""The labels job of v2-s4-m0: the ranker's samples and the untrained baselines (items 6, 7).

docs/proposal.md §5.10. For each panel week (F1-F4, V1-V4), after its wide table is committed:
the week's labels are read once (the read recorded first in label_access_labels.csv), the
week's samples are written aligned with its wide parts (hmrec.ranking.samples), and for a V week
the baselines' sums are computed from the wide table's prerank_rank, rrf_score and best_rank
(hmrec.ranking.baselines). Each week is committed to ranking/{week}/samples/ with its counts and
baseline rows in the record (written last), so a job started again reads no week twice. Then the
tables: ranker_samples.csv (one row per week) and baselines.csv (per week, pooled by query over
V1-V4, the weekly mean, and v1's record quoted from configs/v2/ranking.yaml).

This module imports neither torch nor lightgbm.
"""

from pathlib import Path
from typing import Any

import polars as pl

from hmrec.eval.label_access import (
    RANK_SAMPLES_BASELINES_LABELS_PURPOSE,
    RANK_SAMPLES_LABELS_PURPOSE,
)
from hmrec.preranking.columns import check_frame
from hmrec.r6_search.records import (
    commit_folder,
    output_is_done,
    output_record,
    part_table_file,
    verified_folder,
)
from hmrec.ranking.answers import week_answers
from hmrec.ranking.baselines import BASELINE_COLUMNS, ORDER_COLUMNS, pooled_rows, week_rows
from hmrec.ranking.columns import KEYS
from hmrec.ranking.context import RankingRun
from hmrec.ranking.job import require_machine
from hmrec.ranking.records import write_once
from hmrec.ranking.samples import (
    LABEL,
    SAMPLE_SCHEMA,
    negatives_mask,
    sample_index,
    whole_panel_mask,
)
from hmrec.union_search.parts import part_files, part_name

WIDE, SAMPLES, LABELS_PART = "wide", "samples", "labels"
SAMPLE_TABLE_COLUMNS = (
    "week", "rows", "queries", "positive_queries", "positives", "rows_negatives",
    "rows_whole_panel", "negatives_per_positive", "seed", "run_id",
)  # fmt: skip


def sample_counts(sample: pl.DataFrame, negatives: int) -> dict[str, int]:
    """The counts of one sample part."""
    positive = sample.filter(pl.col(LABEL) == 1)
    return {
        "rows": sample.height, "queries": sample["query_id"].n_unique(),
        "positive_queries": positive["query_id"].n_unique(), "positives": positive.height,
        "rows_negatives": sample.filter(negatives_mask(negatives)).height,
        "rows_whole_panel": sample.filter(whole_panel_mask()).height,
    }  # fmt: skip


def week_samples(run: RankingRun, week: str) -> dict[str, Any]:
    """The week's samples and, for a V week, its baseline rows; committed; the record."""
    target = run.paths.ranking_output_dir(week, SAMPLES)
    if output_is_done(target):
        return output_record(verified_folder(target))
    is_v = week in run.settings.v_weeks
    purpose = RANK_SAMPLES_BASELINES_LABELS_PURPOSE if is_v else RANK_SAMPLES_LABELS_PURPOSE
    answers = week_answers(run, week, (LABELS_PART, purpose))
    wide = part_files(verified_folder(run.paths.ranking_output_dir(week, WIDE)))
    staged: Path = run.paths.ranking_staging_dir(run.run_id) / f"{SAMPLES}-{week}"
    staged.mkdir(parents=True, exist_ok=False)
    sampling = run.settings.sampling
    totals: dict[str, int] = {}
    frames = []
    for chunk, path in enumerate(wide):
        frame = pl.read_parquet(path, columns=list(ORDER_COLUMNS))
        sample = sample_index(frame.select(KEYS), answers.labels, sampling.seed)
        check_frame(sample, SAMPLE_SCHEMA, f"{week} samples {part_name(chunk)}")
        sample.write_parquet(staged / part_name(chunk))
        for key, value in sample_counts(sample, sampling.negatives_per_positive).items():
            totals[key] = totals.get(key, 0) + value
        if is_v:
            frames.append(frame)
    baselines = week_rows(pl.concat(frames), answers, week, run.settings.baseline_k) if is_v else []
    record = {
        **totals,
        "week": week,
        "fold": week,
        "baselines": baselines,
        "run_id": run.run_id,
        "negatives_per_positive": sampling.negatives_per_positive,
        "seed": sampling.seed,
    }
    commit_folder(staged, target, record)
    return output_record(verified_folder(target))


def v1_record_rows(run: RankingRun) -> list[dict[str, str]]:
    """v1's record of MAP@12 on V1-V4, quoted (configs/v2/ranking.yaml), not run again."""
    rows = []
    k = str(run.settings.baseline_k)
    for name, record in run.settings.v1_record.items():
        weeks = dict(record["weeks"])
        pooled = record.get("pooled", record.get("pooled_derived"))
        for week, value in [*weeks.items(), ("+".join(weeks), pooled)]:
            rows.append(
                {
                    "week": week,
                    "order": f"v1_record_{name}",
                    "slice": "all",
                    "queries": "",
                    "ap_sum": "",
                    "map_at_k": repr(float(value)),
                    "k": k,
                }
            )
    return rows


def run_labels(run: RankingRun) -> None:
    """Every panel week's samples (and the V weeks' baselines), then the two tables."""
    require_machine(run, run.settings.machine, "cpu")
    records = [week_samples(run, week) for week in run.settings.panel_weeks]
    sample_rows = [{column: str(record[column]) for column in SAMPLE_TABLE_COLUMNS}
                   for record in records]  # fmt: skip
    write_once(part_table_file(run.paths, "ranker_samples", LABELS_PART),
                    SAMPLE_TABLE_COLUMNS, sample_rows)  # fmt: skip
    weekly = [row for record in records for row in record["baselines"]]
    k = run.settings.baseline_k
    rows = [*weekly, *pooled_rows(weekly, run.settings.baseline_weeks, k), *v1_record_rows(run)]
    write_once(part_table_file(run.paths, "baselines", LABELS_PART), BASELINE_COLUMNS, rows)
