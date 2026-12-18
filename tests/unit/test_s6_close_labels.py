"""Stage 6's door to T4's labels (v2-s6-m1; docs/mlops_v2.md §4.2).

It refuses, before anything is read or recorded, every week but T4, a view without K after T4,
a job that is not m1's or m2's, a task that is not c2-evaluate, c3-samples or the exact check of
§7 (c3-check, a job of v2-s6-m2 only; v2-s6-m2's phase 1), and a tick that is not the Kaggle
week's. A read it grants is recorded FIRST: the label-access row exists before stage 1's query
builder is called.
"""

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from hmrec.data.folds import Fold, FoldManifest
from hmrec.eval import s6_close_labels
from hmrec.eval.label_access import S6_CLOSE_LABELS_PURPOSE
from hmrec.eval.s6_close_labels import (
    CloseRead,
    load_close_answers,
    load_close_purchase_values,
    require_close_read,
)

T3 = Fold("T3", "T", date(2020, 9, 9), date(2020, 9, 15))
T4 = Fold("T4", "T", date(2020, 9, 16), date(2020, 9, 22))
K = Fold("K", "K", date(2020, 9, 23), date(2020, 9, 29))
VIEW = FoldManifest(folds=(T3, T4, K))
PLAIN = FoldManifest(folds=(T3, T4))
GOOD = CloseRead("v2-s6-m1", "c2-evaluate", date(2020, 9, 23))
FIELDS = {"run_id": "r", "script": "s", "git_commit": "c"}


@pytest.mark.parametrize(
    ("fold", "manifest", "read", "message"),
    [
        (T3, VIEW, GOOD, "only T4's labels"),
        (T4, PLAIN, GOOD, "must follow it"),
        (T4, VIEW, CloseRead("v2-s5-m2", "c2-evaluate", date(2020, 9, 23)), "only by a job"),
        (T4, VIEW, CloseRead("", "c2-evaluate", date(2020, 9, 23)), "only by a job"),
        (T4, VIEW, CloseRead("v2-s6-m1", "o5-shard", date(2020, 9, 23)), "only by the close"),
        (T4, VIEW, CloseRead("v2-s6-m2", "c3-samples", date(2020, 9, 16)), "only by the tick"),
        (T4, VIEW, CloseRead("v2-s6-m1", "c3-check", date(2020, 9, 23)), "of v2-s6-m2 only"),
        (T4, VIEW, CloseRead("v2-s6-m2", "c3-check", date(2020, 9, 16)), "only by the tick"),
        (T3, VIEW, CloseRead("v2-s6-m2", "c3-check", date(2020, 9, 23)), "only T4's labels"),
        (T4, PLAIN, CloseRead("v2-s6-m2", "c3-check", date(2020, 9, 23)), "must follow it"),
        (T4, VIEW, CloseRead("v2-s6-m2", "c3-checks", date(2020, 9, 23)), "only by the close"),
    ],
)
def test_every_other_read_is_refused_before_anything(
    tmp_path: Path, fold: Fold, manifest: FoldManifest, read: CloseRead, message: str
) -> None:
    table = tmp_path / "label_access_c2-evaluate.csv"
    with pytest.raises(ValueError, match=message):
        load_close_answers(pl.LazyFrame(), pl.DataFrame(), fold, manifest,
                           (date(2018, 9, 20), 1), (table, FIELDS), read)  # fmt: skip
    assert not table.exists()


def test_a_granted_read_is_recorded_before_the_answers_are_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = tmp_path / "label_access_c2-evaluate.csv"
    seen = []

    class Built:
        queries = pl.DataFrame({"query_id": [1]})
        labels = pl.DataFrame({"query_id": [1], "article_idx": [2]})

    def build(*_: object) -> Built:
        seen.append(table.exists())
        return Built()

    monkeypatch.setattr(s6_close_labels, "build_fold_queries", build)
    monkeypatch.setattr(s6_close_labels, "check_fold_queries", lambda built: None)
    answers = load_close_answers(pl.LazyFrame(), pl.DataFrame(), T4, VIEW,
                                 (date(2018, 9, 20), 1), (table, FIELDS), GOOD)  # fmt: skip
    assert seen == [True]
    assert answers.labels.height == 1
    row = table.read_text(encoding="utf-8").splitlines()[1]
    assert S6_CLOSE_LABELS_PURPOSE in row and ",T4,T," in row


def test_the_close_of_m2s_k_tick_is_granted() -> None:
    require_close_read(T4, VIEW, CloseRead("v2-s6-m2", "c3-samples", date(2020, 9, 23)))


def test_the_exact_check_of_m2_is_granted_and_recorded_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # c3-check: the exact check of docs/mlops_v2.md §7, a job of v2-s6-m2 after the K tick.
    check = CloseRead("v2-s6-m2", "c3-check", date(2020, 9, 23))
    require_close_read(T4, VIEW, check)
    table = tmp_path / "label_access_c3-check.csv"
    seen = []

    class Built:
        queries = pl.DataFrame({"query_id": [1]})
        labels = pl.DataFrame({"query_id": [1], "article_idx": [2]})

    def build(*_: object) -> Built:
        seen.append(table.exists())
        return Built()

    monkeypatch.setattr(s6_close_labels, "build_fold_queries", build)
    monkeypatch.setattr(s6_close_labels, "check_fold_queries", lambda built: None)
    load_close_answers(pl.LazyFrame(), pl.DataFrame(), T4, VIEW, (date(2018, 9, 20), 1),
                       (table, FIELDS), check)  # fmt: skip
    assert seen == [True]
    assert S6_CLOSE_LABELS_PURPOSE in table.read_text(encoding="utf-8").splitlines()[1]


def test_the_hit_values_purchases_are_read_by_c2_only_and_recorded_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # v2-s6-m2: the hit value of the closed week needs what each buyer paid (recorded only).
    table = tmp_path / "label_access_c2-evaluate.csv"
    seen = []

    def values(*_: object) -> pl.DataFrame:
        seen.append(table.exists())
        return pl.DataFrame({"customer_idx": [7], "article_idx": [2], "purchase_value": [0.5]})

    monkeypatch.setattr(s6_close_labels, "label_week_purchase_values", values)
    target = (T4, VIEW, date(2018, 9, 20))
    bought = load_close_purchase_values(
        pl.LazyFrame(),
        pl.DataFrame(),
        target,
        (table, FIELDS),
        CloseRead("v2-s6-m2", "c2-evaluate", date(2020, 9, 23)),
    )
    assert seen == [True] and bought.height == 1
    assert S6_CLOSE_LABELS_PURPOSE in table.read_text(encoding="utf-8").splitlines()[1]
    for task in ("c3-samples", "c3-check"):
        other = tmp_path / f"label_access_{task}.csv"
        with pytest.raises(ValueError, match="c2-evaluate only"):
            load_close_purchase_values(
                pl.LazyFrame(),
                pl.DataFrame(),
                target,
                (other, FIELDS),
                CloseRead("v2-s6-m2", task, date(2020, 9, 23)),
            )
        assert not other.exists()
