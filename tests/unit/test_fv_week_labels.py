"""The F/V-week label entry of stage 4 (hmrec.eval.fv_week_labels; v2-s4-m0).

On the asof fixture (tests/fixtures/asof/README.md): D1's label week holds three label pairs;
the same dates named as an F or a V week are read after the read is recorded. A D or a T week
is refused before anything is recorded or read.
"""

from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from conftest import D1, D2, FIXTURE_DAY_ZERO
from hmrec.csv_records import read_rows
from hmrec.data.folds import Fold, FoldManifest
from hmrec.eval import fv_week_labels
from hmrec.eval.label_access import LABEL_ACCESS_COLUMNS, RANK_PRERANK_LABELS_PURPOSE

FIELDS = {"run_id": "week-1", "script": "v2_rank_week.py", "git_commit": "c" * 40,
          "purpose": RANK_PRERANK_LABELS_PURPOSE}  # fmt: skip
T1 = Fold(name="T1", phase="T", anchor=date(2020, 3, 4), label_end=date(2020, 3, 10))


def catalog() -> pl.DataFrame:
    return pl.DataFrame({"article_idx": list(range(5))}, schema={"article_idx": pl.Int32})


@pytest.mark.parametrize("phase", ["F", "V"])
def test_an_f_or_v_week_is_read_after_the_read_was_recorded(
    phase: str, fixture_transactions: pl.DataFrame, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    week = replace(D1, name=f"{phase}1", phase=phase)
    manifest = FoldManifest(folds=(week, D2))
    table = tmp_path / "results" / "label_access_week.csv"
    recorded_first: list[bool] = []
    original = fv_week_labels.build_fold_queries

    def build_and_check(*args: Any, **kwargs: Any) -> Any:
        recorded_first.append(table.is_file())
        return original(*args, **kwargs)

    monkeypatch.setattr(fv_week_labels, "build_fold_queries", build_and_check)
    answers = fv_week_labels.load_fv_week_answers(
        fixture_transactions.lazy(), catalog(), week, manifest, FIXTURE_DAY_ZERO, 10_000_000,
        (table, FIELDS),
    )  # fmt: skip
    assert recorded_first == [True]
    assert answers.labels.select("query_id", "article_idx").rows() == [(0, 3), (0, 4), (1, 0)]
    rows = read_rows(table, LABEL_ACCESS_COLUMNS)
    assert [(r["week"], r["phase"], r["purpose"]) for r in rows] == [
        (f"{phase}1", phase, RANK_PRERANK_LABELS_PURPOSE)
    ]


@pytest.mark.parametrize("week", [D1, T1])
def test_a_d_or_t_week_is_refused_before_anything_is_read(
    week: Fold, fixture_transactions: pl.DataFrame, fixture_manifest: FoldManifest, tmp_path: Path
) -> None:
    table = tmp_path / "label_access.csv"
    with pytest.raises(ValueError, match="F and V labels only"):
        fv_week_labels.load_fv_week_answers(
            fixture_transactions.lazy(), catalog(), week, fixture_manifest, FIXTURE_DAY_ZERO,
            10_000_000, (table, FIELDS),
        )  # fmt: skip
    assert not table.exists()
