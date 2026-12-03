"""The label sets of a D week for the recall diagnosis of v2-s1-m1 (docs/proposal.md §3, §5).

The recall stage of v2 is selected on D1-D4, so the diagnosis reads D labels only:
load_d_week_answers refuses every other week BEFORE anything is read, records the read
in {state}/results/label_access.csv, and then builds the answers with the function of
stage 1, hmrec.data.queries.build_fold_queries (the only caller of the label week is
hmrec.data.queries, AGENTS.md §3.1). No label file of stage 1 is opened: the inputs of
the v2 bucket hold none.

The only code that imports this module is hmrec.recall_diagnosis.evaluate
(tests/unit/test_recall_diagnosis_code_rules.py).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from hmrec.data.folds import Fold, FoldManifest
from hmrec.data.queries import build_fold_queries, check_fold_queries
from hmrec.eval.label_access import LABELS_PURPOSE, record_label_access

D_PHASE = "D"


@dataclass(frozen=True)
class DWeekAnswers:
    """What a D week's purchases say.

    Attributes:
        queries: One row per query (query_id, fold, customer_idx, anchor), sorted.
        labels: One row per (query_id, article_idx) bought in the week (query_id,
            fold, article_idx), sorted.
    """

    queries: pl.DataFrame
    labels: pl.DataFrame


def require_d_week(fold: Fold) -> None:
    """Fail unless the week is a D week.

    Raises:
        ValueError: For an F, V or T week: the recall diagnosis reads D labels only.
    """
    if fold.phase != D_PHASE:
        raise ValueError(
            f"the recall diagnosis reads D labels only; {fold.name} is a {fold.phase} week"
        )


def load_d_week_answers(
    transactions: pl.LazyFrame,
    catalog: pl.DataFrame,
    fold: Fold,
    manifest: FoldManifest,
    day_zero: date,
    query_id_fold_offset: int,
    access_table: Path,
    access_fields: Mapping[str, str],
    purpose: str = LABELS_PURPOSE,
) -> DWeekAnswers:
    """The queries and label sets of one D week, after the read was recorded.

    Args:
        transactions: Processed transactions (scan_processed_parquet).
        catalog: The catalog C (hmrec.data.catalog.build_catalog).
        fold: The D week.
        manifest: The fold manifest (query ids).
        day_zero: Day 0 of t_dat_day.
        query_id_fold_offset: From configs/queries.yaml.
        access_table: {state}/results/label_access.csv.
        access_fields: run_id, script, git_commit of the run (week, phase and
            purpose are filled in here).
        purpose: What the labels are read for, as recorded (the diagnosis of v2-s1-m1
            by default).

    Raises:
        ValueError: If the week is not a D week (nothing is read or recorded then).
    """
    require_d_week(fold)
    fields = {**access_fields, "week": fold.name, "phase": fold.phase, "purpose": purpose}
    record_label_access(access_table, fields)
    built = build_fold_queries(
        transactions, catalog, fold, manifest, day_zero, query_id_fold_offset
    )
    check_fold_queries(built)
    return DWeekAnswers(queries=built.queries, labels=built.labels)
