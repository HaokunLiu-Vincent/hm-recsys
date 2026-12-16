"""The label sets of the T weeks for the depth-1,500 follow-up (v2-s5-m3; docs/proposal.md §5.16).

The user's decision 3 of 2026-12-15 (docs/decisions.md, 2026-12-16, "v2-s5-m3 starts") is the
user's word for ONE added evaluation on the T weeks' labels, of a configuration that is not the
lock: the pre-ranker at depth 1,500. That experiment reads the label sets of T1-T4 through this
door and through no other:

    training     the label sets of every T week but the last (T1, T2, T3), as training labels
                 of later weeks: the pre-ranker's and the ranker's samples. The last T week (T4)
                 is refused: no window of the experiment holds it.
    evaluation   the label sets of every T week (T1-T4), for the one added evaluation only. It is
                 refused once the experiment's T result table exists, so it runs once.

Before anything is read or recorded, the door refuses every week that is not a T week, every job
that is not a job of v2-s5-m3 (HMREC_V2_MILESTONE, set by infra/operate.sh v2-submit), and the
refusals above. Then it records the read FIRST in the given table, with the purpose of its use,
and builds the answers with the function of stage 1, hmrec.data.queries.build_fold_queries (the
only caller of the label week is hmrec.data.queries, AGENTS.md §3.1).

m1's doors (hmrec.eval.t_train_labels, hmrec.eval.t_final_labels), m1's gate and its result table
are not used or touched. Only hmrec.depth_followup.answers imports this module
(tests/unit/test_depth_followup_code_rules.py).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from hmrec.data.folds import Fold, FoldManifest
from hmrec.data.queries import build_fold_queries, check_fold_queries
from hmrec.eval.label_access import (
    DEPTH_T_EVALUATION_LABELS_PURPOSE,
    DEPTH_T_TRAINING_LABELS_PURPOSE,
    record_label_access,
)

MILESTONE = "v2-s5-m3"
T_PHASE = "T"
TRAINING, EVALUATION = "training", "evaluation"
PURPOSES = {
    TRAINING: DEPTH_T_TRAINING_LABELS_PURPOSE,
    EVALUATION: DEPTH_T_EVALUATION_LABELS_PURPOSE,
}


@dataclass(frozen=True)
class DepthTAnswers:
    """What a T week's purchases say, for the follow-up's samples or its one evaluation.

    Attributes:
        queries: One row per query (query_id, fold, customer_idx, anchor), sorted.
        labels: One row per (query_id, article_idx) bought in the week (query_id, fold,
            article_idx), sorted.
    """

    queries: pl.DataFrame
    labels: pl.DataFrame


@dataclass(frozen=True)
class DepthTRead:
    """Who asks for a T week's labels, and for what.

    Attributes:
        use: "training" or "evaluation".
        milestone: The job's milestone (HMREC_V2_MILESTONE; "" outside a v2 job).
        result_table: The experiment's T result table; while it exists, the evaluation is
            refused (it runs once).
    """

    use: str
    milestone: str
    result_table: Path


def t_weeks(manifest: FoldManifest) -> tuple[str, ...]:
    """The T weeks of the manifest, in order (T1-T4).

    Raises:
        ValueError: If the manifest holds no T week.
    """
    weeks = tuple(fold.name for fold in manifest.folds if fold.phase == T_PHASE)
    if not weeks:
        raise ValueError("the manifest holds no T week")
    return weeks


def require_depth_t_read(fold: Fold, manifest: FoldManifest, read: DepthTRead) -> str:
    """The purpose of the read, after every refusal of the module docstring.

    Raises:
        ValueError: For a job that is not v2-s5-m3's, a week that is not a T week, the last T
            week as training labels, an unknown use, or an evaluation whose result table exists.
    """
    if read.milestone != MILESTONE:
        raise ValueError(f"the T weeks' labels of the depth follow-up are read only by a job of "
                         f"{MILESTONE}, not {read.milestone!r}: refused")  # fmt: skip
    if fold.phase != T_PHASE:
        raise ValueError(f"{fold.name} ({fold.phase}) is not a T week: refused")
    weeks = t_weeks(manifest)
    if read.use == TRAINING:
        if fold.name not in weeks[:-1]:
            raise ValueError(f"{fold.name} is not a training week of the follow-up "
                             f"({list(weeks[:-1])}): refused")  # fmt: skip
    elif read.use == EVALUATION:
        if read.result_table.exists():
            raise ValueError(f"the follow-up's T evaluation ran once ({read.result_table.name} "
                             "exists): refused")  # fmt: skip
    else:
        raise ValueError(f"unknown use {read.use!r} of a T week's labels: refused")
    return PURPOSES[read.use]


def load_depth_t_answers(
    transactions: pl.LazyFrame,
    catalog: pl.DataFrame,
    fold: Fold,
    manifest: FoldManifest,
    week_setup: tuple[date, int],
    access: tuple[Path, Mapping[str, str]],
    read: DepthTRead,
) -> DepthTAnswers:
    """The queries and label sets of a T week, after the read was recorded.

    Args:
        transactions: Processed transactions (scan_processed_parquet).
        catalog: The catalog C (hmrec.data.catalog.build_catalog).
        fold: The T week.
        manifest: The fold manifest.
        week_setup: (day 0 of t_dat_day, query_id_fold_offset of configs/queries.yaml).
        access: (the label-access table, the fields run_id, script and git_commit of the run;
            week, phase and purpose are filled in here).
        read: The use, the job's milestone and the T result table.

    Returns:
        queries: one row per query; labels: one row per (query_id, article_idx) bought. The
        query ids are the week's own (its place in the manifest), as m0 numbered them.

    Raises:
        ValueError: On any refusal of require_depth_t_read (nothing is read or recorded then).
    """
    purpose = require_depth_t_read(fold, manifest, read)
    table, fields = access
    record_label_access(table, {**fields, "week": fold.name, "phase": fold.phase,
                                "purpose": purpose})  # fmt: skip
    day_zero, query_id_fold_offset = week_setup
    built = build_fold_queries(
        transactions, catalog, fold, manifest, day_zero, query_id_fold_offset
    )
    check_fold_queries(built)
    return DepthTAnswers(queries=built.queries, labels=built.labels)
