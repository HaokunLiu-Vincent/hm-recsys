"""The label sets of a D or F week for stage 3 of v2 (v2-s3-m0; docs/proposal.md §3, §5.7).

The pre-ranker of v2 is trained on the candidates and labels of the four weeks before a target
and selected on F1-F4, so stage 3 reads the labels of D1-D4 and F1-F4 only:
load_df_week_answers refuses every V and T week BEFORE anything is read, records the read in
the given table, and then builds the answers with the function of stage 1,
hmrec.data.queries.build_fold_queries (the only caller of the label week is hmrec.data.queries,
AGENTS.md §3.1). No label file of stage 1 is opened: the inputs of the v2 bucket hold none.

The only code that imports this module is hmrec.preranking.answers
(tests/unit/test_preranking_code_rules.py).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from hmrec.data.folds import Fold, FoldManifest
from hmrec.data.queries import build_fold_queries, check_fold_queries
from hmrec.eval.label_access import record_label_access

STAGE3_PHASES = ("D", "F")


@dataclass(frozen=True)
class WeekAnswersTables:
    """What a D or F week's purchases say.

    Attributes:
        queries: One row per query (query_id, fold, customer_idx, anchor), sorted.
        labels: One row per (query_id, article_idx) bought in the week (query_id, fold,
            article_idx), sorted.
    """

    queries: pl.DataFrame
    labels: pl.DataFrame


def require_df_week(fold: Fold) -> None:
    """Fail unless the week is a D or F week.

    Raises:
        ValueError: For a V or T week: stage 3 reads D and F labels only.
    """
    if fold.phase not in STAGE3_PHASES:
        raise ValueError(f"stage 3 reads D and F labels only; {fold.name} is a {fold.phase} week")


def load_df_week_answers(
    transactions: pl.LazyFrame,
    catalog: pl.DataFrame,
    fold: Fold,
    manifest: FoldManifest,
    day_zero: date,
    query_id_fold_offset: int,
    access: tuple[Path, Mapping[str, str]],
) -> WeekAnswersTables:
    """The queries and label sets of one D or F week, after the read was recorded.

    Args:
        transactions: Processed transactions (scan_processed_parquet).
        catalog: The catalog C (hmrec.data.catalog.build_catalog).
        fold: The D or F week.
        manifest: The fold manifest (query ids).
        day_zero: Day 0 of t_dat_day.
        query_id_fold_offset: From configs/queries.yaml.
        access: (the label-access table, the fields run_id, script, git_commit and purpose of
            the run; week and phase are filled in here).

    Raises:
        ValueError: If the week is a V or T week (nothing is read or recorded then).
    """
    require_df_week(fold)
    table, fields = access
    record_label_access(table, {**fields, "week": fold.name, "phase": fold.phase})
    built = build_fold_queries(
        transactions, catalog, fold, manifest, day_zero, query_id_fold_offset
    )
    check_fold_queries(built)
    return WeekAnswersTables(queries=built.queries, labels=built.labels)
