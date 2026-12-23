"""configs/v2/drills.yaml and its reader (hmrec.drills.settings)."""

import copy
import math
from typing import Any

import pytest
import yaml

from hmrec.drills.settings import (
    drills_config_file,
    expected_written,
    is_drill_state,
    load_drills,
    parse_drills,
)
from hmrec.drills.written import POINTER, REWOUND
from hmrec.paths import get_paths
from hmrec.tick_v2.alerts import TICK_ALERT_KINDS
from hmrec.tick_v2.settings import load_tick_settings

PATHS = get_paths()
SETTINGS = load_drills(drills_config_file(PATHS))
TICK = load_tick_settings(PATHS.tick_config_file)
DOCUMENT: dict[str, Any] = yaml.safe_load(drills_config_file(PATHS).read_text(encoding="utf-8"))


def changed(*path: Any, value: Any) -> dict[str, Any]:
    """The committed config with one value changed."""
    document = copy.deepcopy(DOCUMENT)
    place: Any = document
    for step in path[:-1]:
        place = place[step]
    place[path[-1]] = value
    return document


def test_every_drill_state_is_one_the_tick_knows() -> None:
    assert SETTINGS.milestone == TICK.raw["drills"]["milestone"]
    names = [drill.state(number) for drill in SETTINGS.drills.values() for number in (1, 2, 3)]
    assert set(names) == set(TICK.drills.names)
    # Drill 2's second form takes drill 2's names, the tick_cost check drill 3's; every other drill
    # has its own.
    assert SETTINGS.drill("2b").state(2) == SETTINGS.drill("2").state(2) == "s6m4-drill-2-r2"
    assert SETTINGS.drill("cost").state(2) == SETTINGS.drill("3").state(2) == "s6m4-drill-3-r2"
    with pytest.raises(ValueError, match="3 names"):
        SETTINGS.drill("2").state(4)
    with pytest.raises(ValueError, match="no drill"):
        SETTINGS.drill("10")


def test_what_a_drill_writes_its_copy_leaves_out() -> None:
    for drill in SETTINGS.drills.values():
        for state in drill.copies:
            for key in (*state.written, state.object_key):
                assert not key or not state.rule.takes(key), (drill.key, key)
    # Every drill before a publish at K rewinds the same four files.
    for key in ("2", "2b", "3", "4", "6", "9a", "9b", "cost"):
        assert set(REWOUND) <= set(expected_written(SETTINGS.drill(key).copies)[""])
    # Drill 5's service starts before the pointer is written, so the copy leaves only that out.
    assert SETTINGS.drill("5").copy_of("").written == (POINTER,)


def test_a_remake_may_have_a_corrected_rule_and_the_tries_before_it_keep_theirs() -> None:
    corrected = [(drill.key, copy.suffix, number) for drill in SETTINGS.drills.values()
                 for copy in drill.copies for number in (2, 3)
                 if drill.on_try(number).copy_of(copy.suffix) != copy]  # fmt: skip
    assert corrected == [("2b", "-20200923-a1", 3)]
    drill = SETTINGS.drill("2b")
    first, second, third = (drill.on_try(number).copy_of("-20200923-a1") for number in (1, 2, 3))
    assert first == second and first.rule_name == "one-shard-work"
    assert third.rule_name == "one-shard-work-again"
    # They differ in one thing: S03's LightGBM order, which o5-shard wrote and not o6-dcn.
    order = "final_test/top12-lightgbm-alone/S03"
    for key in (f"{order}.json", f"{order}/part-00000.parquet"):
        assert not second.rule.takes(key) and third.rule.takes(key)
    for name in ("blend", "dcnv2", "lightgbm", "prerank", "rrf"):
        for key in (f"final_test/top12-{name}/S03.json", f"final_test/top12-{name}/S03/part-0"):
            assert not second.rule.takes(key) and not third.rule.takes(key)
    pattern = "final_test/top12-*/S03**"
    named = set(third.rule.leave_out) - set(second.rule.leave_out)
    assert set(second.rule.leave_out) - set(third.rule.leave_out) == {pattern}
    assert named == {f"final_test/top12-{name}/S03**"
                     for name in ("blend", "dcnv2", "lightgbm", "prerank", "rrf")}  # fmt: skip


@pytest.mark.parametrize(
    ("value", "problem"),
    [({1: "one-shard-work-again"}, "try 2 to 3"), ({4: "one-shard-work-again"}, "try 2 to 3"),
     ({3: "no-such-rule"}, "no copy rule")],
)  # fmt: skip
def test_a_wrong_correction_is_refused(value: dict[int, str], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        parse_drills(changed("drills", "2b", "copies", 1, "rule_on_try", value=value))


def test_the_limit_of_drill_5_guards_its_plan() -> None:
    watch = SETTINGS.watch
    assert (watch.poll_seconds, watch.planned_load_seconds) == (60, 19.6)
    # The poll period and three times the measured load, rounded up: 118.8 s, so two minutes.
    limit = watch.poll_seconds + 3 * watch.planned_load_seconds
    assert watch.follow_seconds == 60 * math.ceil(limit / 60) == 120


def test_the_control_is_the_smoke_and_its_names_are_the_ticks() -> None:
    control = SETTINGS.control
    names = TICK.names(control.pipeline)
    k, t4 = (TICK.weeks[week].anchor for week in ("K", "T4"))
    assert names.work_key(k, 1) == f"states/{control.k_work}"
    assert names.work_key(t4, 1) == f"states/{control.t4_work}"
    assert (control.release, control.previous) == (f"{k}-a1", f"{t4}-a1")
    assert SETTINGS.scan.anchor == k


def test_every_alert_kind_has_the_policy_that_opens_its_incident() -> None:
    kinds = set(SETTINGS.policies)
    assert set(TICK_ALERT_KINDS) <= kinds and "failed_run" in kinds and len(kinds) == 9
    assert all(name.startswith("hmrec: ") for name in SETTINGS.policies.values())


def test_the_scan_goes_from_the_least_stale_checkpoint_to_the_base() -> None:
    scan = SETTINGS.scan
    weeks = [checkpoint.predicts for checkpoint in scan.checkpoints]
    assert weeks == [f"{phase}{number}" for phase in "TVFD" for number in (4, 3, 2, 1)]
    # A checkpoint is updated on the week before the one it predicts.
    assert [checkpoint.after for checkpoint in scan.checkpoints] == [*weeks[1:], "the base"]
    assert len({checkpoint.sha256 for checkpoint in scan.checkpoints}) == 16
    assert (scan.source, scan.deviations) == ("r12", 1.0)
    for checkpoint in scan.checkpoints:
        # The vectors are those of the week the checkpoint predicts.
        assert all(f"/{checkpoint.predicts}/" in folder for folder in checkpoint.vectors.values())


def test_only_a_drill_state_may_be_written() -> None:
    assert is_drill_state("states/s6m4-drill-3-r2-20200923-a1")
    for key in ("states/s6m2-pipeline", "states/s6m4-drill-", "scratch/s6m4-drill-3",
                "states/s6m4-drill-3/x", "states/s6m4-drill-3..", "inputs/"):  # fmt: skip
        assert not is_drill_state(key), key


def test_a_malformed_config_is_refused() -> None:
    cases = [
        (
            changed("copy_rules", "boot-record", value={"keep": [], "leave_out": []}),
            "names keep or",
        ),
        (changed("drills", "3", "copies", 0, "rule", value="none"), "no copy rule"),
        (changed("drills", "3", "copies", 1, "written", value=["../x"]), "plain key"),
        (changed("drills", "3", "copies", 1, "written", value=["a", "a"]), "twice"),
        (changed("drills", "3", "runs", 0, "kind", value="hand"), "pipeline run or a job"),
        (changed("drills", "3", "copies", 0, "source", value="s1m1-v1-after-v4"), "not one of"),
        (changed("images", "gpu", value="latest"), "digests"),
        (changed("scan", "checkpoints", 0, "sha256", value="47d2"), "no sha256"),
    ]
    for document, message in cases:
        with pytest.raises(ValueError, match=message):
            parse_drills(document)
