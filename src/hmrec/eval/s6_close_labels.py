"""Stage 6's door to T4's label sets: the close of T4 inside the pipeline (docs/mlops_v2.md §4.2).

The T weeks are open (docs/mlops_v2.md §2, rule 5): T4's labels are read again only to close T4
inside stage 6's pipeline, and those numbers verify the pipeline; they are not a new evaluation.
The tick that closes T4 is the one of the Kaggle week (the advisor's answer 2 of 2026-12-17). It
reads T4's label sets through this door and through no other.

WHO MAY READ. m1's and m2's reads are done, and another one of theirs needs the user's word. Since
2026-12-22 the door is open for v2-s6-m3 only, for the second smoke (the user's decision 6 of that
day). Before anything is read or recorded, it refuses:

    - every week but the last T week of the manifest (T4), and a view of the manifest that does
      not put the Kaggle week right after T4 (configs/fold_manifest.yaml itself has no K);
    - every job that is not v2-s6-m3's (HMREC_V2_MILESTONE, set by infra/operate.sh and by the
      pipeline's tasks);
    - every caller but the close tasks c2-evaluate and c3-samples of a tick whose anchor is the
      Kaggle week's, 2020-09-23, and the exact check of docs/mlops_v2.md §7 (c3-check, a job after
      that tick: it builds T4's samples in buyers mode from the full-customer T4 tick's own R5
      factors and models, to compare them with c3-samples');
    - every state but m3's smoke and its copy: the two close tasks write into the work state of an
      attempt of that tick, the check into the smoke's check state;
    - a second read by c3-check on one check state: the user allowed one.

Then it records the read FIRST in the given table (label_access_{task}.csv of the tick's state),
with the purpose S6_CLOSE_LABELS_PURPOSE, and builds the answers with the function of stage 1,
hmrec.data.queries.build_fold_queries (the only caller of the label week is hmrec.data.queries,
AGENTS.md §3.1). It imports no metric. Only hmrec.tick_v2.answers imports this module
(tests/unit/test_tick_v2_code_rules.py).
"""

import re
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

MILESTONE = "v2-s6-m3"
CLOSE_TASKS = ("c2-evaluate", "c3-samples", "c3-check")
CHECK_TASK = "c3-check"  # the exact check of docs/mlops_v2.md §7
# m3's smoke and the copy its K tick is repeated on (configs/v2/tick.yaml, states).
SMOKE_STATES = ("s6m3-smoke", "s6m3-smoke2")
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
        task: The tick's task (c2-evaluate or c3-samples), or c3-check.
        anchor: The tick's anchor.
        state: The name of the state the reader writes into (the attempt's work state, or the
            check state).
    """

    milestone: str
    task: str
    anchor: date
    state: str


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


def allowed_state(task: str) -> str:
    """The pattern of the states a task may read T4's labels for (see the module docstring).

    The names are hmrec.tick_v2.layout.StateNames': "<pipeline>-<yyyymmdd>-a<n>" for an attempt
    of the closing tick, "<pipeline>-check" for the check.
    """
    smokes = "|".join(SMOKE_STATES)
    if task == CHECK_TASK:
        return f"({smokes})-check"
    return f"({smokes})-{CLOSING_ANCHOR:%Y%m%d}-a[1-9][0-9]*"


def require_close_read(fold: Fold, manifest: FoldManifest, read: CloseRead) -> None:
    """Fail unless the read is a close of T4 by m3's smoke (see the module docstring).

    Raises:
        ValueError: For another milestone, task, anchor, state or week (nothing is read then).
    """
    if read.milestone != MILESTONE:
        raise ValueError(
            f"T4's labels are read inside the pipeline only by a job of {MILESTONE}, "
            f"not {read.milestone!r}: refused"
        )
    if read.task not in CLOSE_TASKS:
        raise ValueError(
            f"T4's labels are read only by the close tasks {list(CLOSE_TASKS)}, "
            f"not by {read.task!r}: refused"
        )
    if re.fullmatch(allowed_state(read.task), read.state) is None:
        raise ValueError(
            f"{read.task} reads T4's labels only for the smoke states {list(SMOKE_STATES)} "
            f"({allowed_state(read.task)}), not for {read.state!r}: refused"
        )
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
        read: The job's milestone, the task, the tick's anchor and the state.

    Returns:
        queries: one row per query; labels: one row per (query_id, article_idx) bought. The
        query ids are T4's own (its place in the manifest), as stage 5 m0 numbered them.

    Raises:
        ValueError: On any refusal of require_close_read, or if the check read T4's labels on
            this check state before (nothing is read or recorded then).
    """
    require_close_read(fold, manifest, read)
    table, fields = access
    if read.task == CHECK_TASK and table.exists():
        raise ValueError(
            f"{CHECK_TASK} read T4's labels on {read.state} before, and one read is allowed on a "
            "check state: refused"
        )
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
        read: The job's milestone, the task (c2-evaluate), the tick's anchor and the state.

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
