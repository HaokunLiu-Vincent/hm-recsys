"""Stage 6's door to T4's labels (v2-s6-m1; docs/mlops_v2.md §4.2).

Since 2026-12-22 it is open for v2-s6-m3 only (the user's decision 6): the reads of m1 and m2 are
done. It refuses, before anything is read or recorded, every week but T4, a view without K after
T4, a job that is not m3's, a task that is not c2-evaluate, c3-samples or the exact check of §7
(c3-check), a tick that is not the Kaggle week's, a state that is not m3's smoke or its copy, and
a second read of the check on one check state. A read it grants is recorded FIRST: the
label-access row exists before stage 1's query builder is called.
"""

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from hmrec.data.folds import Fold, FoldManifest
from hmrec.eval import s6_close_labels
from hmrec.eval.label_access import S6_CLOSE_LABELS_PURPOSE
from hmrec.eval.s6_close_labels import (
    CHECK_TASK,
    CLOSING_ANCHOR,
    SMOKE_STATES,
    CloseRead,
    load_close_answers,
    load_close_purchase_values,
    require_close_read,
)
from hmrec.paths import get_paths
from hmrec.tick_v2.settings import load_tick_settings

T3 = Fold("T3", "T", date(2020, 9, 9), date(2020, 9, 15))
T4 = Fold("T4", "T", date(2020, 9, 16), date(2020, 9, 22))
K = Fold("K", "K", date(2020, 9, 23), date(2020, 9, 29))
VIEW = FoldManifest(folds=(T3, T4, K))
PLAIN = FoldManifest(folds=(T3, T4))
M3, AT_K, AT_T4 = "v2-s6-m3", date(2020, 9, 23), date(2020, 9, 16)
WORK, CHECK = "s6m3-smoke-20200923-a1", "s6m3-smoke-check"
GOOD = CloseRead(M3, "c2-evaluate", AT_K, WORK)
FIELDS = {"run_id": "r", "script": "s", "git_commit": "c"}


@pytest.mark.parametrize(
    ("fold", "manifest", "read", "message"),
    [
        (T3, VIEW, GOOD, "only T4's labels"),
        (T4, PLAIN, GOOD, "must follow it"),
        (T4, VIEW, CloseRead("v2-s5-m2", "c2-evaluate", AT_K, WORK), "only by a job"),
        (T4, VIEW, CloseRead("", "c2-evaluate", AT_K, WORK), "only by a job"),
        # The milestones whose reads are done: another one of theirs needs the user's word.
        (T4, VIEW, CloseRead("v2-s6-m1", "c2-evaluate", AT_K, WORK), "only by a job of v2-s6-m3"),
        (T4, VIEW, CloseRead("v2-s6-m2", "c3-check", AT_K, CHECK), "only by a job of v2-s6-m3"),
        (T4, VIEW, CloseRead(M3, "o5-shard", AT_K, WORK), "only by the close"),
        (T4, VIEW, CloseRead(M3, "c3-checks", AT_K, CHECK), "only by the close"),
        (T4, VIEW, CloseRead(M3, "c3-samples", AT_T4, WORK), "only by the tick"),
        (T4, VIEW, CloseRead(M3, "c3-check", AT_T4, CHECK), "only by the tick"),
        (T3, VIEW, CloseRead(M3, "c3-check", AT_K, CHECK), "only T4's labels"),
        (T4, PLAIN, CloseRead(M3, "c3-check", AT_K, CHECK), "must follow it"),
        # Another state: the pipeline's, m2's smoke, a state of m3 that is not a smoke, the smoke's
        # T4 attempt, its pipeline state; the check outside a check state and a task inside one.
        (T4, VIEW, CloseRead(M3, "c3-samples", AT_K, "s6m2-pipeline-20200923-a2"), "only for the"),
        (T4, VIEW, CloseRead(M3, "c2-evaluate", AT_K, "s6m2-smoke-20200923-a1"), "only for the"),
        (T4, VIEW, CloseRead(M3, "c3-samples", AT_K, "s6m3-move"), "only for the"),
        (T4, VIEW, CloseRead(M3, "c2-evaluate", AT_K, "s6m3-smoke-20200916-a1"), "only for the"),
        (T4, VIEW, CloseRead(M3, "c3-samples", AT_K, "s6m3-smoke"), "only for the"),
        (T4, VIEW, CloseRead(M3, "c3-check", AT_K, WORK), "only for the"),
        (T4, VIEW, CloseRead(M3, "c3-samples", AT_K, CHECK), "only for the"),
        (T4, VIEW, CloseRead(M3, "c3-check", AT_K, "s6m2-pipeline-check"), "only for the"),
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


def test_the_doors_states_are_the_configs_and_every_attempt_of_their_k_tick_may_read() -> None:
    # The door lies below the tick's code and spells the names out; the config's are the same.
    settings = load_tick_settings(get_paths().tick_config_file)
    smokes = [state for state in settings.states.values() if state.milestone == M3]
    assert tuple(state.name for state in smokes) == SMOKE_STATES
    assert settings.replay_anchors[-1] == CLOSING_ANCHOR
    for state in smokes:
        names = settings.names(state.name)
        for attempt in (1, 2, 12):  # a superseded attempt's successor closes T4 again
            work = names.work_key(CLOSING_ANCHOR, attempt).split("/")[1]
            for task in ("c2-evaluate", "c3-samples"):
                require_close_read(T4, VIEW, CloseRead(M3, task, AT_K, work))
        check = names.check_key().split("/")[1]
        require_close_read(T4, VIEW, CloseRead(M3, CHECK_TASK, AT_K, check))


def test_the_exact_check_reads_once_on_a_check_state_and_is_recorded_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # c3-check: the exact check of docs/mlops_v2.md §7, a job of its own after the K tick.
    check = CloseRead(M3, CHECK_TASK, AT_K, CHECK)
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
    first = table.read_text(encoding="utf-8")
    assert S6_CLOSE_LABELS_PURPOSE in first.splitlines()[1]
    # The user allowed one read on a check state: a second one is refused and not recorded.
    with pytest.raises(ValueError, match="one read is allowed on a check state"):
        load_close_answers(pl.LazyFrame(), pl.DataFrame(), T4, VIEW, (date(2018, 9, 20), 1),
                           (table, FIELDS), check)  # fmt: skip
    assert seen == [True] and table.read_text(encoding="utf-8") == first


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
        GOOD,
    )
    assert seen == [True] and bought.height == 1
    assert S6_CLOSE_LABELS_PURPOSE in table.read_text(encoding="utf-8").splitlines()[1]
    for task, state in (("c3-samples", WORK), ("c3-check", CHECK)):
        other = tmp_path / f"label_access_{task}.csv"
        with pytest.raises(ValueError, match="c2-evaluate only"):
            load_close_purchase_values(
                pl.LazyFrame(),
                pl.DataFrame(),
                target,
                (other, FIELDS),
                CloseRead(M3, task, AT_K, state),
            )
        assert not other.exists()
