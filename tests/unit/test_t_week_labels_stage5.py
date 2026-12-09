"""The two T-week label doors of stage 5 (hmrec.eval.t_train_labels, t_final_labels; v2-s5-m0).

On the asof fixture (tests/fixtures/asof/README.md), D1's label week holds three label pairs. The
same dates named as T weeks stand in for T1 and T2 of a two-week T phase:

    - the training door gives T1 (a later week trains on it) after recording the read, and
      refuses the last T week (T2 here, T4 in the manifest) and every other phase before anything
      is recorded or read;
    - the evaluation's door refuses any caller without a FinalTestPermit, and a week that is not
      a T week, before anything is read.
"""

from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from conftest import D1, D2, FIXTURE_DAY_ZERO
from hmrec.csv_records import read_rows
from hmrec.data.folds import FoldManifest
from hmrec.eval import t_final_labels, t_train_labels
from hmrec.eval.label_access import FINAL_TRAINING_LABELS_PURPOSE, LABEL_ACCESS_COLUMNS

FIELDS = {"run_id": "week-T1", "script": "v2_final_test.py", "git_commit": "c" * 40}
T1 = replace(D1, name="T1", phase="T")
T2 = replace(D2, name="T2", phase="T")
MANIFEST = FoldManifest(folds=(T1, T2))
PERMIT = t_final_labels.FinalTestPermit("v2-s5-m1", "f" * 64, "then", "now", "the test")


def catalog() -> pl.DataFrame:
    return pl.DataFrame({"article_idx": list(range(5))}, schema={"article_idx": pl.Int32})


def test_t1_is_read_for_training_after_the_read_was_recorded(
    fixture_transactions: pl.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = tmp_path / "results" / "label_access_week-T1.csv"
    recorded_first: list[bool] = []
    original = t_train_labels.build_fold_queries

    def build_and_check(*args: Any, **kwargs: Any) -> Any:
        recorded_first.append(table.is_file())
        return original(*args, **kwargs)

    monkeypatch.setattr(t_train_labels, "build_fold_queries", build_and_check)
    answers = t_train_labels.load_t_training_answers(
        fixture_transactions.lazy(), catalog(), T1, MANIFEST, FIXTURE_DAY_ZERO, 10_000_000,
        (table, FIELDS),
    )  # fmt: skip
    assert recorded_first == [True]
    assert answers.labels.select("query_id", "article_idx").rows() == [(0, 3), (0, 4), (1, 0)]
    rows = read_rows(table, LABEL_ACCESS_COLUMNS)
    assert [(r["week"], r["phase"], r["purpose"]) for r in rows] == [
        ("T1", "T", FINAL_TRAINING_LABELS_PURPOSE)
    ]


@pytest.mark.parametrize("week", [T2, D1, replace(D1, name="V1", phase="V")])
def test_the_last_t_week_and_every_other_phase_are_refused_before_anything_is_read(
    week: Any, fixture_transactions: pl.DataFrame, tmp_path: Path
) -> None:
    table = tmp_path / "label_access.csv"
    manifest = (
        FoldManifest(folds=(T1, T2)) if week.phase == "T" else FoldManifest(folds=(week, T1, T2))
    )
    with pytest.raises(ValueError, match="is refused"):
        t_train_labels.load_t_training_answers(
            fixture_transactions.lazy(), catalog(), week, manifest, FIXTURE_DAY_ZERO,
            10_000_000, (table, FIELDS),
        )  # fmt: skip
    assert not table.exists()


def test_the_training_weeks_are_every_t_week_but_the_last() -> None:
    t3 = replace(D2, name="T3", phase="T", anchor=date(2020, 3, 18), label_end=date(2020, 3, 24))
    assert t_train_labels.training_t_weeks(FoldManifest(folds=(T1, T2, t3))) == ("T1", "T2")


@pytest.mark.parametrize("permit", [None, object()])
def test_the_evaluations_door_needs_the_gates_permit(
    permit: Any, fixture_transactions: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[bool] = []
    monkeypatch.setattr(t_final_labels, "build_fold_queries", lambda *a, **k: called.append(True))
    with pytest.raises(TypeError, match="FinalTestPermit"):
        t_final_labels.load_t_eval_answers(
            fixture_transactions.lazy(), catalog(), T1, MANIFEST, FIXTURE_DAY_ZERO, 10_000_000,
            permit,
        )  # fmt: skip
    assert not called


def test_the_evaluations_door_opens_t_weeks_only(fixture_transactions: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="T weeks only"):
        t_final_labels.load_t_eval_answers(
            fixture_transactions.lazy(), catalog(), D1, FoldManifest(folds=(D1, D2)),
            FIXTURE_DAY_ZERO, 10_000_000, PERMIT,
        )  # fmt: skip
    answers = t_final_labels.load_t_eval_answers(
        fixture_transactions.lazy(), catalog(), T1, MANIFEST, FIXTURE_DAY_ZERO, 10_000_000, PERMIT
    )
    assert answers.labels.select("query_id", "article_idx").rows() == [(0, 3), (0, 4), (1, 0)]
