"""Stage 6's door to T4's label sets: the close of T4 inside the pipeline (docs/mlops_v2.md §4.2).

The T weeks are open (docs/mlops_v2.md §2, rule 5): T4's labels are read again only to close T4
inside stage 6's pipeline, and those numbers verify the pipeline; they are not a new evaluation.
Two ticks close T4: m1's close-only tick in buyers mode and m2's tick of the Kaggle week (the
advisor's answer 2 of 2026-12-17). Both read T4's label sets through this door and through no
other. Before anything is read or recorded, it refuses:

    - every week but the last T week of the manifest (T4), and a view of the manifest that does
      not put the Kaggle week right after T4 (configs/fold_manifest.yaml itself has no K);
    - every job that is not a job of a milestone of stage 6 that closes T4 (HMREC_V2_MILESTONE,
      set by infra/operate.sh and by the pipeline's tasks): v2-s6-m1 and v2-s6-m2;
    - every caller but the close tasks c2-evaluate and c3-samples of a tick whose anchor is the
      Kaggle week's, 2020-09-23, and the exact check of docs/mlops_v2.md §7 (c3-check, a job of
      v2-s6-m2 only, after that tick: it builds T4's samples in buyers mode from the full-customer
      T4 tick's own R5 factors and models, to compare them with c3-samples'; v2-s6-m2's phase 1).

Then it records the read FIRST in the given table (label_access_{task}.csv of the tick's state),
with the purpose S6_CLOSE_LABELS_PURPOSE, and builds the answers with the function of stage 1,
hmrec.data.queries.build_fold_queries (the only caller of the label week is hmrec.data.queries,
AGENTS.md §3.1). It imports no metric. Only hmrec.tick_v2.answers imports this module
(tests/unit/test_tick_v2_code_rules.py).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from hmrec.data.folds import Fold, FoldManifest
from hmrec.data.queries import (
    build_fold_queries,
    check_fold_queries,
    label_week_purchase_values,
)
from hmrec.eval.label_access import S6_CLOSE_LABELS_PURPOSE, record_label_access

MILESTONES = ("v2-s6-m1", "v2-s6-m2")
CLOSE_TASKS = ("c2-evaluate", "c3-samples", "c3-check")
# The exact check of docs/mlops_v2.md §7 is v2-s6-m2's (full-customer mode); m1 had none.
CHECK_TASK, CHECK_MILESTONE = "c3-check", "v2-s6-m2"
# The hit value of the closed week (v2-s6-m2): c2-evaluate reads T4's purchase values.
HIT_VALUE_TASK = "c2-evaluate"
# The Kaggle week's anchor (docs/mlops_v2.md §4.2): the only tick that closes T4.
CLOSING_ANCHOR = date(2020, 9, 23)
T_PHASE, KAGGLE_PHASE = "T", "K"


@dataclass(frozen=True)
class CloseAnswers:
    """What T4's purchases say, for the close of T4 inside the pipeline.

    Attributes:
        queries: One row per query (query_id, fold, customer_idx, anchor), sorted.
        labels: One row per (query_id, article_idx) bought in the week (query_id, fold,
            article_idx), sorted.
    """

    queries: pl.DataFrame
    labels: pl.DataFrame


@dataclass(frozen=True)
class CloseRead:
    """Who asks for T4's labels.

    Attributes:
        milestone: The job's milestone (HMREC_V2_MILESTONE; "" outside a v2 job).
        task: The tick's task (c2-evaluate or c3-samples).
        anchor: The tick's anchor.
    """

    milestone: str
    task: str
    anchor: date


def last_t_week(manifest: FoldManifest) -> str:
    """The last T week of the manifest (T4).

    Raises:
        ValueError: If the manifest holds no T week.
    """
    weeks = [fold.name for fold in manifest.folds if fold.phase == T_PHASE]
    if not weeks:
        raise ValueError("the manifest holds no T week")
    return weeks[-1]


def require_kaggle_after(manifest: FoldManifest, last: str) -> None:
    """The view of the manifest puts the Kaggle week right after `last`.

    Raises:
        ValueError: Otherwise.
    """
    names = [fold.name for fold in manifest.folds]
    position = names.index(last) + 1
    following = manifest.folds[position] if position < len(names) else None
    if following is None or following.phase != KAGGLE_PHASE:
        raise ValueError(
            f"{last}'s labels are read only to close it at the Kaggle week, which "
            "must follow it in the view: refused"
        )


def require_close_read(fold: Fold, manifest: FoldManifest, read: CloseRead) -> None:
    """Fail unless the read is a close of T4 by a stage-6 tick (see the module docstring).

    Raises:
        ValueError: For another milestone, task, anchor or week (nothing is read then).
    """
    if read.milestone not in MILESTONES:
        raise ValueError(
            f"T4's labels are read inside the pipeline only by a job of "
            f"{list(MILESTONES)}, not {read.milestone!r}: refused"
        )
    if read.task not in CLOSE_TASKS:
        raise ValueError(
            f"T4's labels are read only by the close tasks {list(CLOSE_TASKS)}, "
            f"not by {read.task!r}: refused"
        )
    if read.task == CHECK_TASK and read.milestone != CHECK_MILESTONE:
        raise ValueError(f"{CHECK_TASK} is a check of {CHECK_MILESTONE} only: refused")
    if read.anchor != CLOSING_ANCHOR:
        raise ValueError(
            f"T4 is closed only by the tick at {CLOSING_ANCHOR.isoformat()}, not "
            f"at {read.anchor.isoformat()}: refused"
        )
    last = last_t_week(manifest)
    if fold.name != last:
        raise ValueError(
            f"only {last}'s labels are read inside the pipeline; {fold.name} "
            f"({fold.phase}) is refused"
        )
    require_kaggle_after(manifest, last)


def load_close_answers(
    transactions: pl.LazyFrame,
    catalog: pl.DataFrame,
    fold: Fold,
    manifest: FoldManifest,
    week_setup: tuple[date, int],
    access: tuple[Path, Mapping[str, str]],
    read: CloseRead,
) -> CloseAnswers:
    """T4's queries and label sets, after the read was recorded.

    Args:
        transactions: Processed transactions (scan_processed_parquet): the tick's own file,
            every row before the tick's anchor.
        catalog: The catalog C (hmrec.data.catalog.build_catalog).
        fold: T4.
        manifest: The view of the fold manifest with the Kaggle week after T4.
        week_setup: (day 0 of t_dat_day, query_id_fold_offset of configs/queries.yaml).
        access: (the label-access table, the fields run_id, script and git_commit of the run;
            week, phase and purpose are filled in here).
        read: The job's milestone, the task and the tick's anchor.

    Returns:
        queries: one row per query; labels: one row per (query_id, article_idx) bought. The
        query ids are T4's own (its place in the manifest), as stage 5 m0 numbered them.

    Raises:
        ValueError: On any refusal of require_close_read (nothing is read or recorded then).
    """
    require_close_read(fold, manifest, read)
    table, fields = access
    record_label_access(
        table,
        {**fields, "week": fold.name, "phase": fold.phase, "purpose": S6_CLOSE_LABELS_PURPOSE},
    )
    day_zero, query_id_fold_offset = week_setup
    built = build_fold_queries(
        transactions, catalog, fold, manifest, day_zero, query_id_fold_offset
    )
    check_fold_queries(built)
    return CloseAnswers(queries=built.queries, labels=built.labels)


def load_close_purchase_values(
    transactions: pl.LazyFrame,
    catalog: pl.DataFrame,
    target: tuple[Fold, FoldManifest, date],
    access: tuple[Path, Mapping[str, str]],
    read: CloseRead,
) -> pl.DataFrame:
    """What every T4 buyer paid for each article, for the hit value, after the read was recorded.

    The hit value of the closed week (docs/mlops_v2.md §12.1; docs/v1/mlops.md §10), recorded only
    (v2-s6-m2). Only c2-evaluate reads it: the same refusals as load_close_answers, then the read
    is recorded first, then hmrec.data.queries.label_week_purchase_values builds it (the one other
    reader of the label week inside hmrec.data.queries).

    Args:
        transactions: The tick's own processed transactions.
        catalog: The catalog C.
        target: (T4, the view of the manifest with K after T4, day 0 of t_dat_day).
        access: (the label-access table, the run's fields).
        read: The job's milestone, the task (c2-evaluate) and the tick's anchor.

    Returns:
        One row per (customer_idx, article_idx) bought in T4, with purchase_value (float64).

    Raises:
        ValueError: On any refusal (nothing is read or recorded then), or another task.
    """
    fold, manifest, day_zero = target
    require_close_read(fold, manifest, read)
    if read.task != HIT_VALUE_TASK:
        raise ValueError(f"the purchase values are read by {HIT_VALUE_TASK} only, not {read.task}")
    table, fields = access
    record_label_access(
        table,
        {**fields, "week": fold.name, "phase": fold.phase, "purpose": S6_CLOSE_LABELS_PURPOSE},
    )
    return label_week_purchase_values(transactions, catalog, fold, day_zero)
