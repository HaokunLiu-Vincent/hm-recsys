"""The label door of the one evaluation of T1-T4 of v2 (v2-s5-m1; docs/proposal.md §5.14).

The evaluation of stage 5 reads the label sets of the T weeks once, in m1, at m0's commit. This
door opens a T week only with a FinalTestPermit, which only hmrec.final_test.gate creates, after
it has checked, in order: the job is a job of m1; the rehearsal on V4 passed with the same
fingerprint of the code and the configs; every frozen prediction of T1-T4 has the sha256 of its
record; the evaluation's result table does not exist yet; and a row of the access table was
written FIRST.

v1's doors to T labels (hmrec.eval.final_eval, diagnostic_labels, t_eval_labels) are untouched.
Only hmrec.final_test.evaluate imports this module (tests/unit/test_final_test_code_rules.py).
Nothing that comes out of it may be used to select, tune or change anything.
"""

from dataclasses import dataclass
from datetime import date

import polars as pl

from hmrec.data.folds import Fold, FoldManifest
from hmrec.data.queries import build_fold_queries, check_fold_queries

T_PHASE = "T"


@dataclass(frozen=True)
class FinalTestPermit:
    """Proof that this process may read the labels of the T weeks for the one evaluation.

    Attributes:
        milestone: The job's milestone (v2-s5-m1).
        fingerprint: The sha256 of the code and the configs of this process, equal to the
            passed rehearsal's.
        rehearsal_checked_at: When the passed rehearsal was written.
        recorded_at: The time of the access row written before the permit.
        purpose: The recorded purpose.
    """

    milestone: str
    fingerprint: str
    rehearsal_checked_at: str
    recorded_at: str
    purpose: str


@dataclass(frozen=True)
class EvalAnswers:
    """A T week's queries and label sets for the evaluation.

    Attributes:
        queries: One row per query (query_id, fold, customer_idx, anchor), sorted.
        labels: One row per (query_id, article_idx) bought in the week, sorted.
    """

    queries: pl.DataFrame
    labels: pl.DataFrame


def require_final_test_permit(permit: FinalTestPermit | None) -> FinalTestPermit:
    """Fail unless `permit` really is a FinalTestPermit (not None, not another object).

    Raises:
        TypeError: Otherwise.
    """
    if not isinstance(permit, FinalTestPermit):
        raise TypeError("the labels of a T week are read by the evaluation of stage 5 only with "
                        "a FinalTestPermit from hmrec.final_test.gate, got "
                        f"{type(permit).__name__}")  # fmt: skip
    return permit


def load_t_eval_answers(
    transactions: pl.LazyFrame,
    catalog: pl.DataFrame,
    fold: Fold,
    manifest: FoldManifest,
    day_zero: date,
    query_id_fold_offset: int,
    permit: FinalTestPermit | None,
) -> EvalAnswers:
    """The queries and label sets of one T week, with the gate's permit.

    Raises:
        TypeError: Without a FinalTestPermit (nothing is read then).
        ValueError: For a week that is not a T week.
    """
    require_final_test_permit(permit)
    if fold.phase != T_PHASE:
        raise ValueError(f"this door opens T weeks only; {fold.name} is a {fold.phase} week")
    built = build_fold_queries(
        transactions, catalog, fold, manifest, day_zero, query_id_fold_offset
    )
    check_fold_queries(built)
    return EvalAnswers(queries=built.queries, labels=built.labels)
