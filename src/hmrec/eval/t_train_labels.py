"""The label sets of T1, T2 and T3 as training labels of later weeks (v2-s5-m0; §5.14).

The user's section C of 2026-12-09: in v2-s5-m0 the purchases of T1, T2 and T3 may be read as
history and as training labels of later weeks, by the unchanged time rule; the label sets of T4
may not be read (no later week needs them), and no metric, recall, hit count or comparison of a
T week's predictions with that week's purchases may be computed. load_t_training_answers is the
one door to those label sets:

    - it refuses, BEFORE anything is read or recorded, every week that is not a T week and the
      last T week of the manifest (T4);
    - it records the read FIRST in the given table, with the purpose
      FINAL_TRAINING_LABELS_PURPOSE;
    - it builds the answers with the function of stage 1, hmrec.data.queries.build_fold_queries
      (the only caller of the label week is hmrec.data.queries, AGENTS.md §3.1).

Only hmrec.final_test.samples imports this module, and that module computes no metric
(tests/unit/test_final_test_code_rules.py). The answers mark the positives of the training
samples; nothing else of them is kept.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from hmrec.data.folds import Fold, FoldManifest
from hmrec.data.queries import build_fold_queries, check_fold_queries
from hmrec.eval.label_access import FINAL_TRAINING_LABELS_PURPOSE, record_label_access

T_PHASE = "T"


@dataclass(frozen=True)
class TrainingAnswers:
    """What a T week's purchases say, for its training samples only.

    Attributes:
        queries: One row per query (query_id, fold, customer_idx, anchor), sorted.
        labels: One row per (query_id, article_idx) bought in the week (query_id, fold,
            article_idx), sorted.
    """

    queries: pl.DataFrame
    labels: pl.DataFrame


def training_t_weeks(manifest: FoldManifest) -> tuple[str, ...]:
    """The T weeks whose label sets may be read as training labels: every T week but the last."""
    t_weeks = [fold.name for fold in manifest.folds if fold.phase == T_PHASE]
    return tuple(t_weeks[:-1])


def require_training_t_week(fold: Fold, manifest: FoldManifest) -> None:
    """Fail unless the week is a T week whose labels a later week trains on (T1, T2, T3).

    Raises:
        ValueError: For a week of another phase, and for the last T week (T4).
    """
    allowed = training_t_weeks(manifest)
    if fold.name not in allowed:
        raise ValueError(f"the training labels of stage 5 are those of {allowed}; "
                         f"{fold.name} ({fold.phase}) is refused")  # fmt: skip


def load_t_training_answers(
    transactions: pl.LazyFrame,
    catalog: pl.DataFrame,
    fold: Fold,
    manifest: FoldManifest,
    day_zero: date,
    query_id_fold_offset: int,
    access: tuple[Path, Mapping[str, str]],
) -> TrainingAnswers:
    """The queries and label sets of T1, T2 or T3, after the read was recorded.

    Args:
        transactions: Processed transactions (scan_processed_parquet).
        catalog: The catalog C (hmrec.data.catalog.build_catalog).
        fold: T1, T2 or T3.
        manifest: The fold manifest.
        day_zero: Day 0 of t_dat_day.
        query_id_fold_offset: From configs/queries.yaml.
        access: (the label-access table, the fields run_id, script and git_commit of the run;
            week, phase and purpose are filled in here).

    Returns:
        queries: one row per query; labels: one row per (query_id, article_idx) bought.

    Raises:
        ValueError: For any other week (nothing is read or recorded then).
    """
    require_training_t_week(fold, manifest)
    table, fields = access
    record_label_access(table, {**fields, "week": fold.name, "phase": fold.phase,
                                "purpose": FINAL_TRAINING_LABELS_PURPOSE})  # fmt: skip
    built = build_fold_queries(
        transactions, catalog, fold, manifest, day_zero, query_id_fold_offset
    )
    check_fold_queries(built)
    return TrainingAnswers(queries=built.queries, labels=built.labels)
