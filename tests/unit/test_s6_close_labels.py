"""Stage 6's door to T4's labels (v2-s6-m1; docs/mlops_v2.md §4.2).

Since 2026-12-24 it is open for v2-s6-m5 only, for its smoke (the user's decision 2): the reads of
m1, m2 and m3 are done. It refuses, before anything is read or recorded, every week but T4, a view
without K after T4, a job that is not m5's, a task that is not c2-evaluate or c3-samples (the exact
check of §7, c3-check, too), a tick that is not the Kaggle week's, and a state that is not an
attempt of the smoke's K tick (m5's drill, too). A read it grants is recorded FIRST: the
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
    CLOSE_TASKS,
    CLOSING_ANCHOR,
    MILESTONE,
    SMOKE_STATE,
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
M5, AT_K, AT_T4 = "v2-s6-m5", date(2020, 9, 23), date(2020, 9, 16)
WORK, CHECK = "s6m5-smoke-20200923-a1", "s6m5-smoke-check"
GOOD = CloseRead(M5, "c2-evaluate", AT_K, WORK)
FIELDS = {"run_id": "r", "script": "s", "git_commit": "c"}


@pytest.mark.parametrize(
    ("fold", "manifest", "read", "message"),
    [
        (T3, VIEW, GOOD, "only T4's labels"),
        (T4, PLAIN, GOOD, "must follow it"),
        (T4, VIEW, CloseRead("v2-s5-m2", "c2-evaluate", AT_K, WORK), "only by a job"),
        (T4, VIEW, CloseRead("", "c2-evaluate", AT_K, WORK), "only by a job"),
        # The milestones whose reads are done (another one of theirs needs the user's word), and m4,
        # which never had one.
        (T4, VIEW, CloseRead("v2-s6-m1", "c2-evaluate", AT_K, WORK), "only by a job of v2-s6-m5"),
        (T4, VIEW, CloseRead("v2-s6-m2", "c3-samples", AT_K, WORK), "only by a job of v2-s6-m5"),
        (T4, VIEW, CloseRead("v2-s6-m3", "c3-samples", AT_K, WORK), "only by a job of v2-s6-m5"),
        (T4, VIEW, CloseRead("v2-s6-m4", "c3-samples", AT_K, WORK), "only by a job of v2-s6-m5"),
        # Another task, the exact check of §7 among them, also on the smoke's own check state.
        (T4, VIEW, CloseRead(M5, "o5-shard", AT_K, WORK), "only by the close"),
        (T4, VIEW, CloseRead(M5, "c3-check", AT_K, WORK), "only by the close"),
        (T4, VIEW, CloseRead(M5, "c3-check", AT_K, CHECK), "only by the close"),
        (T4, VIEW, CloseRead(M5, "c3-samples", AT_T4, WORK), "only by the tick"),
        # Another state: the pipeline's, the smokes of m2 and m3, m5's drill, the smoke's T4
        # attempt, its pipeline state and its check state.
        (T4, VIEW, CloseRead(M5, "c3-samples", AT_K, "s6m2-pipeline-20200923-a2"), "only for an"),
        (T4, VIEW, CloseRead(M5, "c2-evaluate", AT_K, "s6m2-smoke-20200923-a1"), "only for an"),
        (T4, VIEW, CloseRead(M5, "c2-evaluate", AT_K, "s6m3-smoke-20200923-a1"), "only for an"),
        (T4, VIEW, CloseRead(M5, "c3-samples", AT_K, "s6m5-drill-10-20200923-a1"), "only for an"),
        (T4, VIEW, CloseRead(M5, "c2-evaluate", AT_K, "s6m5-smoke-20200916-a1"), "only for an"),
        (T4, VIEW, CloseRead(M5, "c3-samples", AT_K, "s6m5-smoke"), "only for an"),
        (T4, VIEW, CloseRead(M5, "c3-samples", AT_K, CHECK), "only for an"),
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


def test_the_doors_state_is_the_configs_and_every_attempt_of_its_k_tick_may_read() -> None:
    # The door lies below the tick's code and spells the name out; the config's is the same.
    settings = load_tick_settings(get_paths().tick_config_file)
    assert (MILESTONE, CLOSE_TASKS) == (M5, ("c2-evaluate", "c3-samples"))
    mine = {state.name for state in settings.states.values() if state.milestone == M5}
    assert {name for name in mine if not settings.is_drill(name)} == {SMOKE_STATE}
    assert settings.replay_anchors[-1] == CLOSING_ANCHOR
    names = settings.names(SMOKE_STATE)
    for attempt in (1, 2, 12):  # a superseded attempt's successor closes T4 again
        work = names.work_key(CLOSING_ANCHOR, attempt).split("/")[1]
        for task in CLOSE_TASKS:
            require_close_read(T4, VIEW, CloseRead(M5, task, AT_K, work))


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
    other = tmp_path / "label_access_c3-samples.csv"
    with pytest.raises(ValueError, match="c2-evaluate only"):
        load_close_purchase_values(
            pl.LazyFrame(),
            pl.DataFrame(),
            target,
            (other, FIELDS),
            CloseRead(M5, "c3-samples", AT_K, WORK),
        )
    assert not other.exists()
