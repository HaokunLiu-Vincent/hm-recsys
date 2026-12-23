"""o8-publish on a light copy: what drills 3, 4, 9a and the cost check leave out is not read.

Drills 3, 4 and 9a copy about 0.5 GiB of the smoke's 10 GiB of a K work state. What they leave out
must be what a refused publish does not open; otherwise the drill would fail for a reason of its
own. So the REAL publish runs here on the made-up tick of test_tick_v2_degraded after every file
that the rule `publish-work` leaves out was deleted, first undisturbed, then with each drill's
doctored file. A publish that passes opens more (the serving form, the training windows): the
tick_cost check has a rule of its own, `publish-work-passes`, and the publish passes on it here.
Drill 2's second form publishes the LightGBM arm alone on its copy: o7-decide and the publish run
here on what each of its two rules leaves.

The made-up tick is a T4 tick, the drills' is a K tick: the names of the tick's own week are read as
K's before the rule is asked.
"""

import re
from collections.abc import Callable
from pathlib import Path

import pytest
from test_tick_v2_degraded import (
    PART,
    SHARDS,
    Tick,
    alert_lines,
    made_tick,
)
from tick_v2_example import IDENTITY, PIPELINE, T4, pipeline_state

from hmrec.drills.copies import CopyRule
from hmrec.drills.settings import drills_config_file, load_drills
from hmrec.drills.written import (
    BLEND_PART,
    BLEND_RECORD,
    PANEL_RECORD,
    TABLE_RECORD,
    VECTORS_RECORD,
    WIDE_RECORD,
    Originals,
    read_record,
    record_bytes,
    refused_by_rows,
    refused_by_trace,
    with_fields,
)
from hmrec.paths import get_paths
from hmrec.serving_release import load_current
from hmrec.tick_v2.guard import decide
from hmrec.tick_v2.steps_plain import decide as decide_order

SETTINGS = load_drills(drills_config_file(get_paths()))
K_WORK = "-20200923-a1"
RULE = SETTINGS.drill("4").copy_of(K_WORK).rule
RULE_TO_PASS = SETTINGS.drill("cost").copy_of(K_WORK).rule
DOCTORED = "S02"  # the made-up tick has two shards; the drills doctor S03 of five


def as_k(key: str) -> str:
    """A key of the made-up T4 tick with K's names, as the rule knows them."""
    return re.sub(r"(?<=/)T4(?=/|\.json)", "K", key)


def as_k_s03(key: str) -> str:
    """The same, with the doctored shard under the name of the drills' one, S03."""
    return as_k(key).replace(DOCTORED, "S03")


def light_copy(
    tick: Tick, rule: CopyRule = RULE, named: Callable[[str], str] = as_k
) -> list[str]:  # fmt: skip
    """Delete from the made-up work state what the rule leaves out; the keys deleted."""
    root, gone = tick.work.state_root, []
    for path in sorted(root.rglob("*")):
        key = path.relative_to(root).as_posix()
        if path.is_file() and not rule.takes(named(key)):
            path.unlink()
            gone.append(key)
    return gone


def refused(tick: Tick, capsys: pytest.CaptureFixture[str]) -> list[str]:
    """Publish the blend, which must be refused; the checks that failed."""
    outcome = tick.publish("blend")
    assert not outcome["published"], outcome
    kinds = [line["hmrec_alert"] for line in alert_lines(capsys)]
    assert kinds == ["publish_refused"]
    state = pipeline_state(tick.tmp_path, PIPELINE)
    assert not state.release_dir("2020-09-16-a1").exists()
    assert decide(tick.settings, PIPELINE, state, IDENTITY).attempt == 2
    return outcome["failed"]


def test_the_light_copy_drops_the_large_files_and_keeps_every_record(tmp_path: Path) -> None:
    tick = made_tick(tmp_path, tuple(SHARDS))
    gone = light_copy(tick)
    assert f"prerank/S01/table/{PART}" in gone and f"ranking/S02/wide/{PART}" in gone
    assert "prerank/S02/r12_vectors/user_vectors.npy" in gone
    assert "prerank/S01/r12_vectors/user_vectors.npy" not in gone
    assert not [key for key in gone if key.endswith(".json")]


@pytest.mark.parametrize("key", ["3", "4", "9a"])
def test_a_refused_publish_reads_nothing_the_light_copy_left_out(
    key: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tick = made_tick(tmp_path, tuple(SHARDS))
    work, name = tick.work, tick.work.state_root.name
    light_copy(tick)
    # The drill's own functions, on this tick's files under the drill's shard name.
    originals = as_shard_s03(tick, tmp_path / "originals")
    if key == "3":
        files = refused_by_rows(originals, name)
    elif key == "4":
        files = {
            PANEL_RECORD: with_fields(originals.read(name, PANEL_RECORD), model_sha256="d" * 64)
        }
    else:
        files = refused_by_trace(originals, name, SETTINGS.scan.checkpoints[0])
    for changed, content in files.items():
        (work.state_root / changed.replace("S03", DOCTORED)).write_bytes(content)
    assert refused(tick, capsys) == [SETTINGS.drill(key).raw["refused_by"]]


def as_shard_s03(tick: Tick, folder: Path) -> Originals:
    """The files of the doctored shard, at the names of shard S03, as downloaded originals."""
    state = tick.work.state_root
    for key in (BLEND_PART, BLEND_RECORD, PANEL_RECORD, VECTORS_RECORD, TABLE_RECORD, WIDE_RECORD):
        content = (state / key.replace("S03", DOCTORED)).read_bytes()
        if key == VECTORS_RECORD:  # a real vectors record names the checkpoint's file too
            content = record_bytes({"model": "T4/T4.pt", **read_record(content)})
        target = folder / state.name / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return Originals((folder,), folder)


def test_without_a_doctored_file_the_light_copy_passes_every_check(tmp_path: Path) -> None:
    """The checks pass on the light copy; what a PUBLISHED release reads more is left out.

    So a drill whose doctoring failed to be refused stops there, before the pointer moves.
    """
    tick = made_tick(tmp_path, tuple(SHARDS))
    light_copy(tick)
    with pytest.raises((FileNotFoundError, ValueError)) as stopped:
        tick.publish("blend")
    # The fallback list of the serving form is read from R1's lists, which the copy leaves out.
    assert "r1_popularity" in str(stopped.value)
    state = pipeline_state(tmp_path, PIPELINE)
    assert not state.pointer_file.exists()
    assert not (state.attempt_dir(T4, 1) / "refused.json").exists()
    checks = state.results / "release_checks.csv"
    assert not checks.exists() or ",no," not in checks.read_text(encoding="utf-8")


def test_a_publish_that_passes_reads_nothing_its_light_copy_left_out(tmp_path: Path) -> None:
    tick = made_tick(tmp_path, tuple(SHARDS))
    gone = light_copy(tick, RULE_TO_PASS)
    assert f"prerank/S01/table/{PART}" in gone and f"ranking/S02/wide/{PART}" in gone
    assert not [key for key in gone if key.endswith(".json") or "r1_popularity" in key]
    outcome = tick.publish("blend")
    assert outcome["published"], outcome
    loaded = load_current(pipeline_state(tmp_path, PIPELINE).root)
    assert (loaded.info.release_id, loaded.info.ranker) == ("2020-09-16-a1", "blend")


@pytest.mark.parametrize(("number", "answer"), [(2, "stop"), (3, "lightgbm")])
def test_the_second_form_of_drill_2_publishes_what_its_corrected_copy_holds(
    number: int, answer: str, tmp_path: Path
) -> None:
    """Only S03's o6-dcn runs, and it fails before its Top-12s; the rest comes from the copy.

    The rule of the second name also left out S03's LightGBM order, which o5-shard had written:
    o7-decide then answers "stop", as it did on 2026-12-23. The rule of the third name keeps it.
    """
    tick = made_tick(tmp_path, tuple(SHARDS))
    rule = SETTINGS.drill("2b").on_try(number).copy_of(K_WORK).rule
    gone = light_copy(tick, rule, as_k_s03)
    assert f"final_test/top12-blend/{DOCTORED}/{PART}" in gone
    assert "final_test/top12-blend/S01.json" not in gone
    alone = [key for key in gone if "top12-lightgbm-alone" in key]
    assert bool(alone) == (answer == "stop")
    assert decide_order(tick.view, tuple(SHARDS)) == answer
    if answer == "lightgbm":
        outcome = tick.publish("lightgbm")
        assert outcome["published"] and outcome["state"] == "degraded", outcome
        loaded = load_current(pipeline_state(tmp_path, PIPELINE).root)
        assert (loaded.info.state, loaded.info.ranker) == ("degraded", "lightgbm")


@pytest.mark.parametrize("key", ["cost", "2b"])
def test_the_copies_hold_the_samples_that_a_k_release_names_as_its_window(key: str) -> None:
    # K's window is T1 to T4: three weeks lie in the bootstrap, T4's in the K tick's work state.
    drill = SETTINGS.drill(key)
    for kind in ("prerank", "ranking"):
        for week in ("T1", "T2", "T3"):
            assert drill.copy_of("-boot").rule.takes(f"{kind}/{week}/samples/{PART}")
        assert drill.copy_of(K_WORK).rule.takes(f"{kind}/T4/samples/{PART}")
