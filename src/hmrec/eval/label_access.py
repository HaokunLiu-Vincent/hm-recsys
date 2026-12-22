"""The record of every read of a D week's answers in v2-s1-m1 (docs/proposal.md §5).

One row per read, appended to {state}/results/label_access.csv BEFORE the answers are
read, as the weekly pipeline does (hmrec.weekly.driver.record_label_access). Two kinds
of read exist in the recall diagnosis:

    query list   who buys in the week (hmrec.recall_diagnosis.generate): the label
                 sets that come with it are dropped, as in the pipeline's `eval` mode
    labels       the label sets of the week (hmrec.eval.d_week_labels), for part C

This module reads no label and imports no polars.
"""

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

from hmrec.csv_records import append_row

LABEL_ACCESS_COLUMNS = (
    "recorded_at",
    "run_id",
    "week",
    "phase",
    "purpose",
    "script",
    "git_commit",
)
QUERY_LIST_PURPOSE = "query list: WHO buys in the D week (the label sets are dropped)"
LABELS_PURPOSE = "label sets of the D week: recall diagnosis tables (part C)"
SEARCH_LABELS_PURPOSE = "label sets of the D week: the recall search of stage 2 (v2-s2-m0)"
R6_SEARCH_LABELS_PURPOSE = "label sets of the D week: the search of R6 (v2-s2-m1)"
R6_UPDATE_ROWS_PURPOSE = "training rows of the D week: a weekly update of R6 (v2-s2-m1)"
R6_PART_D_LABELS_PURPOSE = (
    "label sets of the D week: v2-s2-m0's evaluation again with v2's R6 (v2-s2-m1)"
)
R12_SEARCH_LABELS_PURPOSE = "label sets of the D week: the search of R12 (v2-s2-m2)"
R12_UPDATE_ROWS_PURPOSE = "training rows of the D week: a weekly update of R12 (v2-s2-m2)"
UNION_LABELS_PURPOSE = "label sets of the D week: the union of the twelve channels (v2-s2-m3)"
CEILING_LABELS_PURPOSE = (
    "label sets of the D week: the union at a uniform ceiling (v2-s2-m3, part A's second run)"
)
CHAIN_ROWS_PURPOSE = (
    "history of the week: its purchases train the update that predicts the next week (v2-s2-m3)"
)
FV_QUERY_LIST_PURPOSE = "query list: who buys in the week, label sets dropped (v2-s2-m3)"
LOCK_CHECK_LABELS_PURPOSE = (
    "label sets of the D week: the lock's check and the channels outside it (v2-s2-m3, part B)"
)
PRERANK_D_LABELS_PURPOSE = (
    "label sets of the D week: the RRF check, the misses and the training samples (v2-s3-m0)"
)
PRERANK_F_LABELS_PURPOSE = (
    "label sets of the F week: the untrained baselines and the training samples (v2-s3-m0)"
)
PRERANK_SEARCH_LABELS_PURPOSE = (
    "label sets of the F week: the measure of a run of the pre-ranker's search (v2-s3-m1)"
)
PRERANK_LOCK_LABELS_PURPOSE = (
    "label sets of the F week: the scoring, the depth and the panels of the pre-ranker's lock "
    "(v2-s3-m2)"
)
RANK_CHECK_LABELS_PURPOSE = (
    "label sets of the F week: the pre-ranker's samples of the check of the V path (v2-s4-m0)"
)
RANK_PRERANK_LABELS_PURPOSE = "label sets of the V week: the pre-ranker's samples (v2-s4-m0)"
RANK_PANEL_LABELS_PURPOSE = "label sets of the V week: the reported recall of its panel (v2-s4-m0)"
RANK_SAMPLES_LABELS_PURPOSE = "label sets of the week: the ranker's samples (v2-s4-m0)"
RANK_SAMPLES_BASELINES_LABELS_PURPOSE = (
    "label sets of the V week: the ranker's samples and the untrained baselines (v2-s4-m0)"
)
RANK_SEARCH_LABELS_PURPOSE = (
    "label sets of the V week: the evaluation of a run of the LightGBM ranker's search (v2-s4-m1)"
)
RANK_DCN_LABELS_PURPOSE = (
    "label sets of the V week: the evaluation of a DCNv2 run of phase A (v2-s4-m2)"
)
RANK_DCN_SEARCH_LABELS_PURPOSE = (
    "label sets of the V week: the evaluation of a DCNv2 run of phase B (v2-s4-m2)"
)
RANK_FINAL_LABELS_PURPOSE = (
    "label sets of the V week: the evaluation of a run, a blend or the lock's check of v2-s4-m3"
)
PRERANK_DRAW_LABELS_PURPOSE = (
    "label sets of the week: a new draw of its training samples with more negatives (v2-s3-m1)"
)
FINAL_REHEARSAL_LABELS_PURPOSE = (
    "label sets of V4: the rehearsal of the stage-5 path and of its evaluation (v2-s5-m0)"
)
FINAL_TRAINING_LABELS_PURPOSE = (
    "label sets of T1, T2 or T3: the training samples of later weeks only, no metric (v2-s5-m0)"
)
FINAL_EVAL_LABELS_PURPOSE = "label sets of a T week: the one evaluation of T1-T4 (v2-s5-m1)"
KAGGLE_TRAINING_LABELS_PURPOSE = (
    "label sets of T4: the training samples of the Kaggle week only, no metric (v2-s5-m2)"
)
DEPTH_FV_LABELS_PURPOSE = (
    "label sets of the F or V week: the samples and the evaluation of the depth-1,500 follow-up "
    "(v2-s5-m3)"
)
DEPTH_T_TRAINING_LABELS_PURPOSE = (
    "label sets of T1, T2 or T3: the training samples of the depth-1,500 follow-up (v2-s5-m3)"
)
DEPTH_T_EVALUATION_LABELS_PURPOSE = (
    "label sets of a T week: the one added evaluation of the depth-1,500 follow-up (v2-s5-m3)"
)
S6_CLOSE_LABELS_PURPOSE = (
    "label sets of T4: the close of T4 inside stage 6's pipeline (its evaluation and its samples), "
    "a verification of the pipeline, not a new evaluation (v2-s6)"
)

SCORE_HISTORY_LABELS_PURPOSE = (
    "label sets of the F or V week: the strength of the four score sources, the history of a "
    "monitoring signal; nothing is selected (v2-s6-m3)"
)
R12_REPEATS_LABELS_PURPOSE = (
    "label sets of V4: the control and the evaluation of R12's update made again (v2-s6-m3)"
)


def record_label_access(table: Path, fields: Mapping[str, str]) -> None:
    """Append one row to the label-access table (call it BEFORE reading the answers).

    Args:
        table: {state}/results/label_access.csv.
        fields: run_id, week, phase, purpose, script, git_commit. recorded_at is
            added here (local time, seconds).

    Raises:
        ValueError: If a field is missing or unknown, or the table has another header.
    """
    expected = set(LABEL_ACCESS_COLUMNS) - {"recorded_at"}
    if set(fields) != expected:
        raise ValueError(f"label access fields {sorted(fields)}, expected {sorted(expected)}")
    row = {"recorded_at": datetime.now().isoformat(timespec="seconds"), **fields}
    append_row(
        table, LABEL_ACCESS_COLUMNS, {column: row[column] for column in LABEL_ACCESS_COLUMNS}
    )
