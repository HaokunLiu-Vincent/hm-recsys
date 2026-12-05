"""The D/F-week label entry of stage 3 (hmrec.eval.df_week_labels; v2-s3-m0).

On the asof fixture (tests/fixtures/asof/README.md): D1's label week holds three label pairs.
A D or an F week is read after the read is recorded; a V or T week is refused before anything
is recorded or read.
"""

from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from conftest import D1, FIXTURE_DAY_ZERO
from hmrec.csv_records import read_rows
from hmrec.data.folds import Fold, FoldManifest
from hmrec.eval import df_week_labels
from hmrec.eval.label_access import LABEL_ACCESS_COLUMNS, PRERANK_D_LABELS_PURPOSE

FIELDS = {"run_id": "week-1", "script": "v2_prerank_week.py", "git_commit": "c" * 40,
          "purpose": PRERANK_D_LABELS_PURPOSE}  # fmt: skip
V1 = Fold(name="V1", phase="V", anchor=date(2020, 2, 26), label_end=date(2020, 3, 3))
T1 = Fold(name="T1", phase="T", anchor=date(2020, 3, 4), label_end=date(2020, 3, 10))


def catalog() -> pl.DataFrame:
    return pl.DataFrame({"article_idx": list(range(5))}, schema={"article_idx": pl.Int32})


def test_a_d_week_is_read_after_the_read_was_recorded(
    fixture_transactions: pl.DataFrame,
    fixture_manifest: FoldManifest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = tmp_path / "results" / "label_access_D1.csv"
    recorded_first: list[bool] = []
    original = df_week_labels.build_fold_queries

    def build_and_check(*args: Any, **kwargs: Any) -> Any:
        recorded_first.append(table.is_file())
        return original(*args, **kwargs)

    monkeypatch.setattr(df_week_labels, "build_fold_queries", build_and_check)
    answers = df_week_labels.load_df_week_answers(
        fixture_transactions.lazy(), catalog(), D1, fixture_manifest, FIXTURE_DAY_ZERO,
        10_000_000, (table, FIELDS),
    )  # fmt: skip
    assert recorded_first == [True]
    assert answers.labels.select("query_id", "article_idx").rows() == [(0, 3), (0, 4), (1, 0)]
    rows = read_rows(table, LABEL_ACCESS_COLUMNS)
    assert [(r["week"], r["phase"], r["purpose"]) for r in rows] == [
        ("D1", "D", PRERANK_D_LABELS_PURPOSE)
    ]


@pytest.mark.parametrize("week", [V1, T1])
def test_a_v_or_t_week_is_refused_before_anything_is_read(
    week: Fold, fixture_transactions: pl.DataFrame, fixture_manifest: FoldManifest, tmp_path: Path
) -> None:
    table = tmp_path / "label_access.csv"
    with pytest.raises(ValueError, match="D and F labels only"):
        df_week_labels.load_df_week_answers(
            fixture_transactions.lazy(), catalog(), week, fixture_manifest, FIXTURE_DAY_ZERO,
            10_000_000, (table, FIELDS),
        )  # fmt: skip
    assert not table.exists()
