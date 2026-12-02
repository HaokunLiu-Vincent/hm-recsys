"""The D-week label entry of the recall diagnosis (hmrec.eval.d_week_labels, label_access).

On the asof fixture (tests/fixtures/asof/README.md) the D1 label week is days 42..48:
customer 0 buys articles 3 and 4 (twice), customer 2 article 0.
"""

from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from conftest import D1, FIXTURE_DAY_ZERO
from hmrec.csv_records import read_rows
from hmrec.data.folds import Fold, FoldManifest
from hmrec.data.queries import build_fold_queries
from hmrec.eval import d_week_labels
from hmrec.eval.label_access import LABEL_ACCESS_COLUMNS, LABELS_PURPOSE, record_label_access

FIELDS = {"run_id": "diagnosis-1", "script": "v2_recall_diagnosis.py", "git_commit": "c" * 40}
V1 = Fold(name="V1", phase="V", anchor=date(2020, 2, 26), label_end=date(2020, 3, 3))


def catalog() -> pl.DataFrame:
    return pl.DataFrame({"article_idx": list(range(5))}, schema={"article_idx": pl.Int32})


def test_the_answers_are_stage_one_s_after_the_read_was_recorded(
    fixture_transactions: pl.DataFrame,
    fixture_manifest: FoldManifest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = tmp_path / "results" / "label_access.csv"
    recorded_first: list[bool] = []
    original = d_week_labels.build_fold_queries

    def build_and_check(*args: Any, **kwargs: Any) -> Any:
        recorded_first.append(table.is_file())
        return original(*args, **kwargs)

    monkeypatch.setattr(d_week_labels, "build_fold_queries", build_and_check)
    transactions = fixture_transactions.lazy()
    answers = d_week_labels.load_d_week_answers(
        transactions, catalog(), D1, fixture_manifest, FIXTURE_DAY_ZERO, 10_000_000, table, FIELDS
    )
    assert recorded_first == [True]
    expected = build_fold_queries(
        transactions, catalog(), D1, fixture_manifest, FIXTURE_DAY_ZERO, 10_000_000
    )
    assert answers.queries.equals(expected.queries) and answers.labels.equals(expected.labels)
    assert answers.labels.select("query_id", "article_idx").rows() == [(0, 3), (0, 4), (1, 0)]
    rows = read_rows(table, LABEL_ACCESS_COLUMNS)
    assert [(r["week"], r["phase"], r["purpose"]) for r in rows] == [("D1", "D", LABELS_PURPOSE)]


def test_a_week_that_is_not_a_d_week_is_refused_before_anything_is_read(
    fixture_transactions: pl.DataFrame, fixture_manifest: FoldManifest, tmp_path: Path
) -> None:
    table = tmp_path / "label_access.csv"
    with pytest.raises(ValueError, match="D labels only; V1 is a V week"):
        d_week_labels.load_d_week_answers(
            fixture_transactions.lazy(),
            catalog(),
            V1,
            fixture_manifest,
            FIXTURE_DAY_ZERO,
            10_000_000,
            table,
            FIELDS,
        )
    assert not table.exists()


def test_a_label_access_row_needs_exactly_its_fields(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="label access fields"):
        record_label_access(tmp_path / "t.csv", {"run_id": "x"})
