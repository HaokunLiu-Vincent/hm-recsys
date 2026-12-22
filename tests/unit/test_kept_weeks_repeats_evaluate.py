"""What R12's repeats change on V4, and decision 4, by hand (v2-s6-m3, part C3).

The made-up V4 (tests/unit/r12_repeats_example.py) with the labels 11 of buyer 1 and 21 of buyer 2:
the record's MAP@12 is 1.5 / 2 = 0.75 by either arm and by the blend, 0.5 by the pre-ranker and RRF.
"""

import math
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from r12_repeats_example import DOTS, LOCK, SCORES, SETTINGS, record_view, repeat_run, write_path

from hmrec.csv_records import append_rows, read_rows
from hmrec.kept_weeks import repeats_evaluate
from hmrec.kept_weeks.repeats_context import RepeatRun
from hmrec.kept_weeks.repeats_evaluate import (
    DECISION_COLUMNS,
    SPREAD_COLUMNS,
    VALUES_COLUMNS,
    column_agreement,
    decision_rows,
    map_condition,
    seed_spreads,
    spread_rows,
    time_condition,
)
from hmrec.kept_weeks.repeats_job import REFUSED, TENSOR_COLUMNS, TRAINED, UPDATE_COLUMNS
from hmrec.paths import get_paths
from hmrec.recall_search.measure import WeekLabels, pair_keys
from hmrec.tick_v2.settings import load_tick_settings

RULE = SETTINGS.decision
RECORDED = "results/v2_s6_m3/state_records/s6m3-r12/results"
TODAY, DETERMINISTIC = ("today1", "today2", "today3"), ("det1", "det2")
PAIR = {"query_id": pl.Int32, "article_idx": pl.Int32, "x": pl.Float32}
QUERY = np.array([1, 2], dtype=np.int32)
LABELS = WeekLabels(
    query_ids=QUERY, label_query=QUERY,
    label_keys=pair_keys(QUERY, np.array([11, 21], dtype=np.int32)),
    label_rows=np.array([0, 1], dtype=np.int64),
    new_article=np.array([False, False]), no_history=np.array([False, False]),
)  # fmt: skip
LABEL_FRAME = pl.DataFrame(
    {"query_id": [1, 2], "fold": ["V4", "V4"], "article_idx": [11, 21]},
    schema_overrides={"query_id": pl.Int32, "article_idx": pl.Int32},
)
RECORD_SUMS = {"blend": 1.5, "lightgbm": 1.5, "dcnv2": 1.5, "prerank": 1.0, "rrf": 1.0}


def rows_of(*rows: tuple[int, int, float]) -> pl.DataFrame:
    """Pairs with one value."""
    return pl.DataFrame(rows, schema=PAIR, orient="row")


def update(seconds: float, fit: float, outcome: str = TRAINED) -> dict[str, str]:
    """The clocks of an update's row."""
    return {"seconds": repr(seconds), "fit_seconds": repr(fit), "outcome": outcome,
            "message": "no implementation"}  # fmt: skip


# ---------------------------------------------------------------- the measures


def test_a_column_is_compared_on_the_rows_both_runs_hold() -> None:
    record = rows_of((1, 10, 1.0), (1, 11, 2.0), (1, 12, 3.0), (2, 20, float("nan")))
    # The same rows: differences 0, 0.5, 0 over |1| + |2| + |3| = 6.
    mine = rows_of((1, 10, 1.0), (1, 11, 2.5), (1, 12, 3.0), (2, 20, float("nan")))
    found = column_agreement(mine, record, "x")
    assert found["mean_abs_relative"] == pytest.approx(0.5 / 6.0)
    assert (found["largest_abs"], found["rows"], found["missing_in_one"]) == (0.5, 3.0, 0.0)
    # Other rows: only (1, 10) and (1, 12) are in both, and they are equal.
    other = rows_of((1, 12, 3.0), (1, 10, 1.0), (1, 99, 7.0))
    found = column_agreement(other, record, "x")
    assert (found["rows"], found["mean_abs_relative"], found["correlation"]) == (2.0, 0.0, 1.0)


def test_the_seed_spread_is_the_locks_and_v4s_own() -> None:
    pooled, week = seed_spreads(LOCK, 3)
    assert pooled == SETTINGS.seed_noise
    # V4 of the three seeds in the lock: 0.037219782, 0.036909803, 0.037160965.
    assert week == pytest.approx((0.037219782 - 0.036909803) / 0.037219782)


def test_the_spread_is_over_the_updates_made_as_today() -> None:
    maps = {"today1": {"blend": 0.99}, "today2": {"blend": 1.02}, "today3": {"blend": 1.00}}
    row = spread_rows(maps, {"blend": 1.0}, (0.0048, 0.0083))[0]
    assert tuple(row) == SPREAD_COLUMNS
    assert float(row["spread_relative"]) == pytest.approx(0.03)
    assert float(row["largest_change_relative"]) == pytest.approx(0.02)
    assert (row["lowest"], row["highest"], row["seed_spread_pooled"]) == ("0.99", "1.02", "0.0048")


# ---------------------------------------------------------------- decision 4


@pytest.mark.parametrize(
    ("second", "holds"),
    [
        ((60.0, 45.0), True),  # exactly 3 times on both clocks
        ((60.1, 45.0), False),  # the whole update takes more than 3 times
        ((40.0, 45.1), False),  # the training alone does
    ],
)
def test_the_slower_run_and_both_clocks_decide_the_time(
    second: tuple[float, float], holds: bool
) -> None:
    # As today: 19, 20 and 21 s for the update (mean 20), 15 s for its training.
    updates = {name: update(seconds, 15.0)
               for name, seconds in zip(TODAY, (19.0, 20.0, 21.0), strict=True)}  # fmt: skip
    updates |= {"det1": update(30.0, 20.0), "det2": update(*second)}
    assert time_condition(updates, (TODAY, DETERMINISTIC), RULE)[1] is holds


def test_the_map_may_be_half_a_percent_below_the_record() -> None:
    assert map_condition(0.9951, 1.0, RULE)[1]
    assert not map_condition(0.9949, 1.0, RULE)[1]
    assert map_condition(1.2, 1.0, RULE)[1]
    assert not map_condition(None, 1.0, RULE)[1]


def test_the_setting_is_adopted_only_if_all_three_hold() -> None:
    good = {"tensors": ("", True), "time": ("", True), "map": ("", True)}
    assert [row["holds"] for row in decision_rows(good, RULE)] == ["yes"] * 4
    slow = decision_rows({**good, "time": ("", False)}, RULE)
    assert [row["holds"] for row in slow] == ["yes", "no", "yes", "no"]
    assert slow[-1]["condition"] == "adopted" and "stop and ask" in slow[-1]["rule"]


# ---------------------------------------------------------------- the part


@pytest.fixture
def measured_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RepeatRun:
    """V4's record and the updates' tables; every read of the labels is counted."""
    run = repeat_run(tmp_path)
    write_path(record_view(run))
    reads: list[str] = []

    def answers(_: object, week: str, part: str) -> SimpleNamespace:
        reads.append(f"{week}:{part}")
        return SimpleNamespace(labels=LABELS)

    sums = {order: (total, 2) for order, total in RECORD_SUMS.items()}
    monkeypatch.setattr(repeats_evaluate, "recorded_sums", lambda _: sums)
    monkeypatch.setattr(repeats_evaluate, "repeats_answers", answers)
    monkeypatch.setattr(repeats_evaluate, "slice_labels", lambda *_: LABEL_FRAME)
    monkeypatch.setattr(run.views["kept"].__class__, "label_reads", reads, raising=False)
    return run


def write_updates(run: RepeatRun, refused: tuple[str, ...] = ()) -> None:
    """The updates' rows and the tensors' table."""
    for name in (*TODAY, *DETERMINISTIC):
        fields = update(20.0, 15.0, REFUSED if name in refused else TRAINED)
        row = {**dict.fromkeys(UPDATE_COLUMNS, ""), "variant": name, **fields}
        append_rows(run.table_file(f"update_{name}"), UPDATE_COLUMNS, [row])
    tensors: dict[str, str] = {}
    tensors.update(zip(TENSOR_COLUMNS, ("det1", "det2", "18", "18", "0.0"), strict=True))
    append_rows(run.table_file("tensors"), TENSOR_COLUMNS, [tensors])


def values(run: RepeatRun) -> dict[tuple[str, str, str], float]:
    """(variant, measure, name) -> value."""
    rows = read_rows(run.table_file("values"), VALUES_COLUMNS)
    return {(row["variant"], row["measure"], row["name"]): float(row["value"]) for row in rows}


def decision(run: RepeatRun) -> Mapping[str, str]:
    """Condition -> yes or no."""
    rows = read_rows(run.table_file("decision"), DECISION_COLUMNS)
    return {row["condition"]: row["holds"] for row in rows}


def test_the_evaluation_of_four_checkpoints(measured_run: RepeatRun) -> None:
    run = measured_run
    write_updates(run)
    for name in ("today2", "today3", "det1"):
        write_path(run.views[name])
    # today1: seq_dot of one pair moves by 0.1, and LightGBM puts buyer 1's 11 first.
    write_path(run.views["today1"], lightgbm=(1.0, 3.0, 2.0, *SCORES[3:]),
               dots=(0.1, 0.2, 0.4, *DOTS[3:]))  # fmt: skip
    repeats_evaluate.run_evaluate(run, "evaluate")
    found = values(run)
    assert found["record", "map_at_12", "lightgbm"] == 0.75
    # 11 is first for buyer 1 and 21 for buyer 2: (1 + 1) / 2.
    assert found["today1", "map_at_12", "lightgbm"] == 1.0
    assert found["today1", "identical_in_order", "lightgbm"] == 0.5
    assert found["today1", "identical_as_sets", "lightgbm"] == 1.0
    # Both buyers' panels hold their label: the recall at 300 is 1.
    assert found["today1", "panel", "recall_300"] == found["today1", "panel", "pairs_kept"] == 1.0
    assert found["today1", "seq_dot", "largest_abs"] == pytest.approx(0.1)
    assert found["today1", "seq_dot", "mean_abs_relative"] == pytest.approx(0.1 / 1.0, rel=1e-6)
    assert found["det1", "seq_dot", "largest_abs"] == 0.0
    assert decision(run) == dict.fromkeys(("tensors", "time", "map", "adopted"), "yes")
    spread = {row["order"]: row for row in read_rows(run.table_file("spread"), SPREAD_COLUMNS)}
    # LightGBM's three updates as today: 1.0, 0.75, 0.75 against the record's 0.75.
    assert float(spread["lightgbm"]["spread_relative"]) == pytest.approx(1.0 / 3.0)
    assert float(spread["dcnv2"]["spread_relative"]) == 0.0
    # V4's labels were opened once.
    assert run.views["kept"].label_reads == ["V4:evaluate"]  # type: ignore[attr-defined]  # set by the fixture


def test_the_ticks_setting_follows_the_recorded_decision() -> None:
    """configs/v2/tick.yaml, r12_update, against the table V4's measurement wrote (2026-12-22)."""
    paths = get_paths()
    table = paths.project_root / RECORDED / "repeats_decision.csv"
    holds = {row["condition"]: row["holds"] for row in read_rows(table, DECISION_COLUMNS)}
    assert list(holds) == ["tensors", "time", "map", "adopted"]
    adopted = holds["adopted"] == "yes"
    assert adopted == (set(holds.values()) == {"yes"})
    assert load_tick_settings(paths.tick_config_file).r12_deterministic == adopted


def test_a_refused_deterministic_update_means_stop_and_ask(measured_run: RepeatRun) -> None:
    run = measured_run
    write_updates(run, refused=DETERMINISTIC)
    for name in TODAY:
        write_path(run.views[name])
    repeats_evaluate.run_evaluate(run, "evaluate")
    assert decision(run) == dict.fromkeys(("tensors", "time", "map", "adopted"), "no")
    assert {variant for variant, _, _ in values(run)} == {"record", *TODAY}
    assert not math.isnan(values(run)["today1", "map_at_12", "blend"])
