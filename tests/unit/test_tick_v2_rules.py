"""What a signal raises against its history (v2-s6-m3; configs/v2/tick_monitoring.yaml).

The history is written by the tick's own writer (monitoring.write_signals); the numbers of the rules
are the committed config's. A mean over 4 weeks of the value 100 is 100, so a percentage is read off
the value.
"""

import json
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

from hmrec.csv_records import read_rows
from hmrec.paths import get_paths
from hmrec.tick_v2.monitoring import (
    LABELLED,
    MONITORING_COLUMNS,
    MONITORING_TABLE,
    NOTHING,
    SAME_WEEK,
    Signal,
    write_signals,
)
from hmrec.tick_v2.rules import (
    counts,
    earlier_weeks,
    emit_quality_alerts,
    judged,
    read_rules,
)

RAW = yaml.safe_load(get_paths().tick_monitoring_config_file.read_text(encoding="utf-8"))
RULES = read_rules(RAW, 0.10)
ANCHOR = date(2020, 9, 23)
BUYERS, FULL = "buyers", "full-customer"


def write_week(
    results: Path, weeks_before: int, values: Mapping[str, float], layer: str = SAME_WEEK,
    mode: str = FULL, raised: str = NOTHING,
) -> None:  # fmt: skip
    """The rows of an earlier tick, `weeks_before` weeks before ANCHOR."""
    anchor = ANCHOR - timedelta(weeks=weeks_before)
    signals = [Signal(layer, name, value, (), raised) for name, value in values.items()]
    write_signals(results, {"anchor": anchor.isoformat(), "week": "w", "mode": mode}, signals, "t")


def judge(
    results: Path, values: Mapping[str, float], layer: str = SAME_WEEK, mode: str = FULL
) -> dict[str, Signal]:
    """This week's signals, judged against the state's earlier ticks."""
    signals = [Signal(layer, name, value, (), NOTHING) for name, value in values.items()]
    result = judged(signals, earlier_weeks(results, mode, ANCHOR), RULES)
    return {signal.name: signal for signal in result}


def four_weeks(results: Path, names: Sequence[str], layer: str = SAME_WEEK) -> None:
    """Four earlier weeks in which every signal was 100."""
    for weeks in (4, 3, 2, 1):
        write_week(results, weeks, dict.fromkeys(names, 100.0), layer)


def test_the_rules_are_the_committed_configs() -> None:
    assert (RULES.history_weeks, RULES.missing_rate_change, RULES.wide_mean_change) == (
        4, 0.05, 0.50)  # fmt: skip
    assert (RULES.score_mean_change, RULES.output_change, RULES.alert_weeks) == (0.50, 0.25, 3)
    assert (RULES.channel_drop, RULES.union_drop, RULES.panel_drop, RULES.strength_drop) == (
        0.10, 0.10, 0.10, 0.10)  # fmt: skip


@pytest.mark.parametrize(
    ("name", "near", "far"),
    [
        # 25% for an output signal, both sides; 50% for a wide mean and a score mean.
        ("popularity_share", 124.0, 126.0),
        ("candidates_per_query_800", 76.0, 74.0),
        ("rows_per_query:r2_repurchase", 124.0, 126.0),
        ("wide_mean:seq_dot", 149.0, 151.0),
        ("lightgbm_score_mean", 51.0, 49.0),
        # 0.05 absolute for a missing rate (the mean is 100 here, only the difference counts).
        ("wide_missing_rate:seq_dot", 100.04, 100.06),
    ],
)
def test_a_same_week_signal_is_judged_against_the_mean_of_four_weeks(
    tmp_path: Path, name: str, near: float, far: float
) -> None:
    four_weeks(tmp_path, [name])
    assert judge(tmp_path, {name: near})[name].raised == NOTHING
    flagged = judge(tmp_path, {name: far})[name]
    assert flagged.raised.startswith("flag") and flagged.history == (100.0,) * 4


@pytest.mark.parametrize(
    "name",
    ["channel:r1_popularity", "stage:union_recall_800", "stage:panel_recall_300",
     "strength:seq_dot"],
)  # fmt: skip
def test_a_labelled_signal_is_flagged_more_than_ten_percent_below_only(
    tmp_path: Path, name: str
) -> None:
    four_weeks(tmp_path, [name], LABELLED)
    assert judge(tmp_path, {name: 90.5}, LABELLED)[name].raised == NOTHING
    assert judge(tmp_path, {name: 200.0}, LABELLED)[name].raised == NOTHING
    assert judge(tmp_path, {name: 89.5}, LABELLED)[name].raised.startswith("flag: -10.5%")


def test_what_has_no_rule_and_what_is_no_number_raise_nothing(tmp_path: Path) -> None:
    four_weeks(tmp_path, ["queries"])
    four_weeks(tmp_path, ["order:blend", "hit_value:blend"], LABELLED)
    assert judge(tmp_path, {"queries": 1.0})["queries"].raised == NOTHING
    labelled = judge(tmp_path, {"order:blend": 1.0, "hit_value:blend": 1.0}, LABELLED)
    assert {signal.raised for signal in labelled.values()} == {NOTHING}
    four_weeks(tmp_path / "other", ["wide_mean:seq_dot"])
    empty = judge(tmp_path / "other", {"wide_mean:seq_dot": float("nan")})
    assert empty["wide_mean:seq_dot"].raised == NOTHING


def test_fewer_than_four_weeks_record_and_raise_nothing(tmp_path: Path) -> None:
    for weeks in (3, 2, 1):
        write_week(tmp_path, weeks, {"popularity_share": 100.0})
    signal = judge(tmp_path, {"popularity_share": 1.0})["popularity_share"]
    assert (signal.history, signal.raised) == ((100.0,) * 3, NOTHING)


def test_only_the_same_population_before_the_anchor_is_history(tmp_path: Path) -> None:
    name = "popularity_share"
    write_week(tmp_path, 2, {name: 1.0})
    write_week(tmp_path, 1, {name: 2.0})
    write_week(tmp_path, 1, {name: 3.0})  # a second attempt at the same anchor: the last one counts
    write_week(tmp_path, 1, {name: 7.0}, mode=BUYERS)  # another population
    write_week(tmp_path, 0, {name: 8.0})  # this anchor's earlier attempt
    write_week(tmp_path, -1, {name: 9.0})  # a later week (a state that went back)
    write_week(tmp_path, 1, {name: 6.0}, layer=LABELLED)  # another layer
    assert judge(tmp_path, {name: 5.0})[name].history == (1.0, 3.0)
    assert judge(tmp_path, {name: 5.0}, mode=BUYERS)[name].history == (7.0,)


def test_the_last_four_of_a_tables_weeks_and_the_states_are_the_history(tmp_path: Path) -> None:
    # T1-T3 come from the result table, T4 from the state's own earlier tick.
    write_week(tmp_path, 1, {"stage:union_recall_800": 0.40}, LABELLED, BUYERS)
    past = earlier_weeks(tmp_path, BUYERS, ANCHOR)
    own = Signal(LABELLED, "stage:union_recall_800", 0.30, (0.44, 0.44, 0.44), NOTHING)
    longer = Signal(LABELLED, "stage:union_recall_800", 0.42, (9.0, 0.44, 0.44, 0.44), NOTHING)
    signals = judged([own, longer], past, RULES)
    # The mean is (3 x 0.44 + 0.40) / 4 = 0.43: 0.30 is 30.2% below it, 0.42 is 2.3% below.
    assert signals[0].history == (0.44, 0.44, 0.44, 0.40) == signals[1].history
    assert signals[0].raised.startswith("flag: -30.2%") and signals[1].raised == NOTHING


def test_the_third_week_in_a_row_is_a_quality_alert(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    name = "strength:seq_dot"
    for weeks in (6, 5, 4, 3):
        write_week(tmp_path, weeks, {name: 100.0}, LABELLED)
    write_week(tmp_path, 2, {name: 50.0}, LABELLED, raised="flag: before")
    second = judge(tmp_path, {name: 40.0}, LABELLED)[name]
    assert second.raised.startswith("flag")  # the second week in a row
    write_week(tmp_path, 1, {name: 50.0}, LABELLED, raised="flag: before")
    third = judge(tmp_path, {name: 40.0}, LABELLED)
    assert third[name].raised.startswith("alert quality_alert: raised in 3 consecutive weeks; flag")
    signals = list(third.values())
    assert counts(signals) == {"signals": 1, "flags": 0, "alerts": 1}
    capsys.readouterr()
    assert emit_quality_alerts(signals, {"anchor": "2020-09-23", "attempt": 1, "run": "7"}) == 1
    line = json.loads(capsys.readouterr().out)
    assert (line["hmrec_alert"], line["signal"], line["attempt"]) == ("quality_alert", name, 1)
    # A week without the flag ends the row.
    write_week(tmp_path, 0, {name: 100.0}, LABELLED)
    later = judged(
        [Signal(LABELLED, name, 40.0, (), NOTHING)],
        earlier_weeks(tmp_path, FULL, ANCHOR + timedelta(weeks=1)),
        RULES,
    )
    assert later[0].raised.startswith("flag")


def test_a_same_week_flag_never_becomes_a_quality_alert(tmp_path: Path) -> None:
    for weeks in (4, 3, 2, 1):
        write_week(tmp_path, weeks, {"popularity_share": 100.0}, raised="flag: before")
    assert judge(tmp_path, {"popularity_share": 1.0})["popularity_share"].raised.startswith("flag")


def test_the_signals_of_a_task_are_one_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every append to a table of the mounted bucket uploads the whole table again.
    opened = []
    real = Path.open

    def counted(path: Path, mode: str = "r", *args: object, **kwargs: object) -> object:
        if mode != "r":
            opened.append((path.name, mode))
        return real(path, mode, *args, **kwargs)  # pyright: ignore[reportCallIssue, reportArgumentType] (a pass-through of open's own arguments)

    monkeypatch.setattr(Path, "open", counted)
    signals = [Signal(SAME_WEEK, f"signal_{n}", float(n), (), NOTHING) for n in range(207)]
    write_signals(tmp_path, {"anchor": "2020-09-23", "week": "K", "mode": FULL}, signals, "t")
    assert opened == [(MONITORING_TABLE, "a")]
    rows = read_rows(tmp_path / MONITORING_TABLE, MONITORING_COLUMNS)
    assert len(rows) == 207 and rows[-1]["value"] == "206.0"
