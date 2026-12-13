"""The label door of the Kaggle week's training (hmrec.eval.k_train_labels; v2-s5-m2).

On the asof fixture (tests/fixtures/asof/README.md), D1's label week holds three label pairs. The
same dates named as T weeks stand in for T1 and T2 of a two-week T phase (T2 is the last T week,
T4 in the manifest), and a Kaggle week K follows T2 in the view:

    - the door gives the last T week after recording the read, with the Kaggle purpose;
    - it refuses every other T week, every other phase, and a manifest without K right after the
      last T week (the plain manifest), before anything is recorded or read;
    - m0's door keeps refusing the last T week.
"""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from conftest import D1, D2, FIXTURE_DAY_ZERO
from hmrec.csv_records import read_rows
from hmrec.data.folds import FoldManifest
from hmrec.eval import k_train_labels, t_train_labels
from hmrec.eval.label_access import KAGGLE_TRAINING_LABELS_PURPOSE, LABEL_ACCESS_COLUMNS

FIELDS = {"run_id": "samples-T4", "script": "v2_kaggle.py", "git_commit": "c" * 40}
T1 = replace(D1, name="T1", phase="T")
T2 = replace(D1, name="T2", phase="T")
K = replace(D2, name="K", phase="K", anchor=D2.anchor + timedelta(days=7),
            label_end=D2.label_end + timedelta(days=7))  # fmt: skip
# The view: T1 (D2's dates; only refused here), then T2 (D1's dates, whose label week holds the
# fixture's three pairs), then K. The door reads by name and place, not by the dates' order.
VIEW = FoldManifest(folds=(replace(D2, name="T1", phase="T"), T2, K))


def catalog() -> pl.DataFrame:
    return pl.DataFrame({"article_idx": list(range(5))}, schema={"article_idx": pl.Int32})


def test_the_last_t_week_is_read_after_the_read_was_recorded(
    fixture_transactions: pl.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = tmp_path / "results" / "label_access_samples-T4.csv"
    recorded_first: list[bool] = []
    original = k_train_labels.build_fold_queries

    def build_and_check(*args: Any, **kwargs: Any) -> Any:
        recorded_first.append(table.is_file())
        return original(*args, **kwargs)

    monkeypatch.setattr(k_train_labels, "build_fold_queries", build_and_check)
    answers = k_train_labels.load_kaggle_training_answers(
        fixture_transactions.lazy(), catalog(), T2, VIEW, FIXTURE_DAY_ZERO, 10_000_000,
        (table, FIELDS),
    )  # fmt: skip
    assert recorded_first == [True]
    # T2 is the second fold of the view: its query ids start at 10,000,000.
    assert answers.labels.select("query_id", "article_idx").rows() == [
        (10_000_000, 3), (10_000_000, 4), (10_000_001, 0),
    ]  # fmt: skip
    rows = read_rows(table, LABEL_ACCESS_COLUMNS)
    assert [(r["week"], r["phase"], r["purpose"]) for r in rows] == [
        ("T2", "T", KAGGLE_TRAINING_LABELS_PURPOSE)
    ]


@pytest.mark.parametrize("week", ["T1", "K"])
def test_every_other_week_of_the_view_is_refused_before_anything_is_read(
    week: str, fixture_transactions: pl.DataFrame, tmp_path: Path
) -> None:
    table = tmp_path / "label_access.csv"
    with pytest.raises(ValueError, match="is refused"):
        k_train_labels.load_kaggle_training_answers(
            fixture_transactions.lazy(), catalog(), VIEW.get(week), VIEW, FIXTURE_DAY_ZERO,
            10_000_000, (table, FIELDS),
        )  # fmt: skip
    assert not table.exists()


def test_the_plain_manifest_keeps_the_door_shut(
    fixture_transactions: pl.DataFrame, tmp_path: Path
) -> None:
    table = tmp_path / "label_access.csv"
    plain = FoldManifest(folds=(replace(D2, name="T1", phase="T"), T2))
    with pytest.raises(ValueError, match="must follow it"):
        k_train_labels.load_kaggle_training_answers(
            fixture_transactions.lazy(), catalog(), T2, plain, FIXTURE_DAY_ZERO, 10_000_000,
            (table, FIELDS),
        )  # fmt: skip
    assert not table.exists()


def test_m0s_door_still_refuses_the_last_t_week(
    fixture_transactions: pl.DataFrame, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="is refused"):
        t_train_labels.load_t_training_answers(
            fixture_transactions.lazy(), catalog(), T2, VIEW, FIXTURE_DAY_ZERO, 10_000_000,
            (tmp_path / "label_access.csv", FIELDS),
        )  # fmt: skip
