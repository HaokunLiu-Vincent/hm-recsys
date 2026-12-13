"""The label sets of T4 as training labels of the Kaggle week (v2-s5-m2; docs/proposal.md §5.15).

The user's task of 2026-12-14: the Kaggle week K (anchor 2020-09-23) is trained as every week
before it, on the four weeks before it, T1-T4. So T4's label sets become training labels here for
the first time, for K's samples only (the pre-ranker's and the ranker's). The door of m0,
hmrec.eval.t_train_labels, keeps refusing T4; this module is the one door to T4's label sets in
m2:

    - it refuses, BEFORE anything is read or recorded, every week but the last T week of the
      manifest (T4), and a manifest whose last T week is not followed by the Kaggle week;
    - it records the read FIRST in the given table, with the purpose
      KAGGLE_TRAINING_LABELS_PURPOSE;
    - it builds the answers with the function of stage 1, hmrec.data.queries.build_fold_queries
      (the only caller of the label week is hmrec.data.queries, AGENTS.md §3.1).

Only hmrec.kaggle.samples imports this module, and that module computes no metric
(tests/unit/test_kaggle_code_rules.py). The answers mark the positives of the training samples;
nothing else of them is kept.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from hmrec.data.folds import Fold, FoldManifest
from hmrec.data.queries import build_fold_queries, check_fold_queries
from hmrec.eval.label_access import KAGGLE_TRAINING_LABELS_PURPOSE, record_label_access

T_PHASE, KAGGLE_PHASE = "T", "K"


@dataclass(frozen=True)
class TrainingAnswers:
    """What T4's purchases say, for K's training samples only.

    Attributes:
        queries: One row per query (query_id, fold, customer_idx, anchor), sorted.
        labels: One row per (query_id, article_idx) bought in the week (query_id, fold,
            article_idx), sorted.
    """

    queries: pl.DataFrame
    labels: pl.DataFrame


def last_t_week(manifest: FoldManifest) -> str:
    """The last T week of the manifest (T4).

    Raises:
        ValueError: If the manifest holds no T week.
    """
    t_weeks = [fold.name for fold in manifest.folds if fold.phase == T_PHASE]
    if not t_weeks:
        raise ValueError("the manifest holds no T week")
    return t_weeks[-1]


def require_kaggle_training_week(fold: Fold, manifest: FoldManifest) -> None:
    """Fail unless the week is T4 and the manifest's view puts the Kaggle week right after it.

    The view (hmrec.kaggle.weeks) adds K after T4; configs/fold_manifest.yaml itself has no K, so
    with the plain manifest the door stays shut.

    Raises:
        ValueError: For any other week, or a manifest without K after T4.
    """
    last = last_t_week(manifest)
    if fold.name != last:
        raise ValueError(f"the Kaggle week's training labels are those of {last}; "
                         f"{fold.name} ({fold.phase}) is refused")  # fmt: skip
    names = [entry.name for entry in manifest.folds]
    following = (
        manifest.folds[names.index(last) + 1] if names.index(last) + 1 < len(names) else None
    )
    if following is None or following.phase != KAGGLE_PHASE:
        raise ValueError(f"{last}'s labels are read only for the Kaggle week, which must follow it")


def load_kaggle_training_answers(
    transactions: pl.LazyFrame,
    catalog: pl.DataFrame,
    fold: Fold,
    manifest: FoldManifest,
    day_zero: date,
    query_id_fold_offset: int,
    access: tuple[Path, Mapping[str, str]],
) -> TrainingAnswers:
    """The queries and label sets of T4, after the read was recorded.

    Args:
        transactions: Processed transactions (scan_processed_parquet).
        catalog: The catalog C (hmrec.data.catalog.build_catalog).
        fold: T4.
        manifest: The view of the fold manifest with K after T4.
        day_zero: Day 0 of t_dat_day.
        query_id_fold_offset: From configs/queries.yaml.
        access: (the label-access table, the fields run_id, script and git_commit of the run;
            week, phase and purpose are filled in here).

    Returns:
        queries: one row per query; labels: one row per (query_id, article_idx) bought. The
        query ids are T4's own (its place in the manifest), as m0 numbered T4's queries.

    Raises:
        ValueError: For any other week (nothing is read or recorded then).
    """
    require_kaggle_training_week(fold, manifest)
    table, fields = access
    record_label_access(table, {**fields, "week": fold.name, "phase": fold.phase,
                                "purpose": KAGGLE_TRAINING_LABELS_PURPOSE})  # fmt: skip
    built = build_fold_queries(
        transactions, catalog, fold, manifest, day_zero, query_id_fold_offset
    )
    check_fold_queries(built)
    return TrainingAnswers(queries=built.queries, labels=built.labels)
