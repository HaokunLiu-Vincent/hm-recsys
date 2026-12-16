"""The T door of the depth-1,500 follow-up (hmrec.eval.depth_t_labels; v2-s5-m3).

On the asof fixture (tests/fixtures/asof/README.md), D1's label week holds three label pairs. The
same dates named as T weeks stand in for a two-week T phase: T1 (D1's dates, the first T week,
whose label week holds the fixture's three pairs) and T2 (D2's dates, the last T week):

    - training labels: T1 is given after the read was recorded with the training purpose; the
      last T week (T2) is refused;
    - evaluation labels: every T week is given after the read was recorded with the evaluation
      purpose, until the experiment's T result table exists; then it is refused;
    - every refusal comes before anything is recorded or read: a week that is not a T week, a job
      that is not v2-s5-m3's, an unknown use.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from conftest import D1, D2, FIXTURE_DAY_ZERO
from hmrec.csv_records import read_rows
from hmrec.data.folds import FoldManifest
from hmrec.eval import depth_t_labels
from hmrec.eval.depth_t_labels import EVALUATION, MILESTONE, TRAINING, DepthTRead
from hmrec.eval.label_access import (
    DEPTH_T_EVALUATION_LABELS_PURPOSE,
    DEPTH_T_TRAINING_LABELS_PURPOSE,
    LABEL_ACCESS_COLUMNS,
)

FIELDS = {"run_id": "samples-T", "script": "v2_depth.py", "git_commit": "c" * 40}
T1 = replace(D1, name="T1", phase="T")
T2 = replace(D2, name="T2", phase="T")
VIEW = FoldManifest(folds=(T1, T2))
SETUP = (FIXTURE_DAY_ZERO, 10_000_000)


def catalog() -> pl.DataFrame:
    return pl.DataFrame({"article_idx": list(range(5))}, schema={"article_idx": pl.Int32})


def read_of(use: str, tmp_path: Path, milestone: str = MILESTONE) -> DepthTRead:
    return DepthTRead(use, milestone, tmp_path / "results" / "depth_values_eval-T.csv")


USES = [
    (TRAINING, DEPTH_T_TRAINING_LABELS_PURPOSE),
    (EVALUATION, DEPTH_T_EVALUATION_LABELS_PURPOSE),
]


@pytest.mark.parametrize(("use", "purpose"), USES)
def test_t1_is_read_after_the_read_was_recorded(
    use: str, purpose: str, fixture_transactions: pl.DataFrame, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    table = tmp_path / "results" / "label_access_part.csv"
    recorded_first: list[bool] = []
    original = depth_t_labels.build_fold_queries

    def build_and_check(*args: Any, **kwargs: Any) -> Any:
        recorded_first.append(table.is_file())
        return original(*args, **kwargs)

    monkeypatch.setattr(depth_t_labels, "build_fold_queries", build_and_check)
    answers = depth_t_labels.load_depth_t_answers(
        fixture_transactions.lazy(), catalog(), T1, VIEW, SETUP, (table, FIELDS),
        read_of(use, tmp_path),
    )  # fmt: skip
    assert recorded_first == [True]
    # T1 is the first fold of the view: its query ids start at 0.
    assert answers.labels.select("query_id", "article_idx").rows() == [(0, 3), (0, 4), (1, 0)]
    rows = read_rows(table, LABEL_ACCESS_COLUMNS)
    assert [(r["week"], r["phase"], r["purpose"]) for r in rows] == [("T1", "T", purpose)]


def refused(read: DepthTRead, week: str, transactions: pl.DataFrame, tmp_path: Path,
            manifest: FoldManifest = VIEW) -> None:  # fmt: skip
    table = tmp_path / "label_access.csv"
    with pytest.raises(ValueError, match="refused"):
        depth_t_labels.load_depth_t_answers(transactions.lazy(), catalog(), manifest.get(week),
                                            manifest, SETUP, (table, FIELDS), read)  # fmt: skip
    assert not table.exists()


def test_the_last_t_week_is_refused_as_training_labels(
    fixture_transactions: pl.DataFrame, tmp_path: Path
) -> None:
    refused(read_of(TRAINING, tmp_path), "T2", fixture_transactions, tmp_path)


def test_the_evaluation_is_refused_once_the_t_result_table_exists(
    fixture_transactions: pl.DataFrame, tmp_path: Path
) -> None:
    read = read_of(EVALUATION, tmp_path)
    read.result_table.parent.mkdir(parents=True)
    read.result_table.write_text("week,depth\n", encoding="utf-8")
    refused(read, "T1", fixture_transactions, tmp_path)


@pytest.mark.parametrize("milestone", ["", "v2-s5-m1", "v2-s5-m2"])
def test_a_job_of_another_milestone_is_refused(
    milestone: str, fixture_transactions: pl.DataFrame, tmp_path: Path
) -> None:
    for use in (TRAINING, EVALUATION):
        refused(read_of(use, tmp_path, milestone), "T1", fixture_transactions, tmp_path)


def test_a_week_that_is_not_a_t_week_and_an_unknown_use_are_refused(
    fixture_transactions: pl.DataFrame, tmp_path: Path
) -> None:
    manifest = FoldManifest(folds=(D1, T1, T2))
    refused(read_of(EVALUATION, tmp_path), D1.name, fixture_transactions, tmp_path, manifest)
    refused(read_of("metric", tmp_path), "T1", fixture_transactions, tmp_path)
