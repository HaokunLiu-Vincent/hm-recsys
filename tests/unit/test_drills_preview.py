"""guard's answer on each drill's copy, from the smoke's committed records (hmrec.drills.preview).

The copies are made here as the drill's commands make them: the rule of configs/v2/drills.yaml
applied to the smoke's own records (results/v2_s6_m3/state_records), then the files the drill
writes. guard is the tick's own code. The last tests hold the doctored records against the checks of
a release that must refuse them.
"""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from hmrec.drills.preview import Preview, guard_answer, task_command
from hmrec.drills.settings import Drill, drills_config_file, load_drills
from hmrec.drills.written import SHARD, Chosen, Originals, write_out, written_files
from hmrec.paths import RecallDiagnosisPaths, get_paths
from hmrec.tick_v2 import release_trace
from hmrec.tick_v2.guard import decode_plan
from hmrec.tick_v2.settings import load_tick_settings

PATHS = get_paths()
SETTINGS = load_drills(drills_config_file(PATHS))
TICK = load_tick_settings(PATHS.tick_config_file)
SMOKE_RECORDS = PATHS.results_root / "v2_s6_m3" / "state_records"
K_WORK = "-20200923-a1"
CLOSE_HALF = ("c1-ingest", "c2-evaluate", "c3-samples", "c4-chain-r12", "c4-chain-r6")
SHARDS = ("S01", "S02", "S03", "S04", "S05")
WHEN = "2026-12-24T00:00:00+00:00"


def copied(tmp_path: Path, drill: Drill, suffix: str) -> Path:
    """The records of one copied state, by the drill's rule (the control's committed records)."""
    entry = drill.copy_of(suffix)
    source = SMOKE_RECORDS / entry.source
    target = tmp_path / f"{drill.state(1)}{suffix}"
    for path in sorted(source.rglob("*")):
        key = path.relative_to(source).as_posix()
        if path.is_file() and entry.rule.takes(key):
            (target / key).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target / key)
    return target


def drill_state(tmp_path: Path, key: str, chosen: Chosen | None = None) -> tuple[Drill, Path]:
    """A drill's pipeline state and work state as its commands make them (records only)."""
    drill = SETTINGS.drill(key)
    originals = Originals((SMOKE_RECORDS,), tmp_path / "fetched")
    files = written_files(drill, SETTINGS, originals, WHEN, chosen)
    for entry in drill.copies:
        if entry.source.endswith("-boot"):
            continue
        copied(tmp_path, drill, entry.suffix)
        name = f"{drill.state(1)}{entry.suffix}"
        write_out(tmp_path, name, files.get(entry.suffix, {}))
    return drill, tmp_path / drill.state(1)


def answer(tmp_path: Path, key: str, chosen: Chosen | None = None) -> Preview:
    """Guard's answer on the drill's copy."""
    drill, records = drill_state(tmp_path, key, chosen)
    return guard_answer(TICK, drill.state(1), records, SETTINGS.images)


def loop_units(*shards: str) -> tuple[str, ...]:
    """The two loop units of these shards."""
    return tuple(f"{task}-{shard.lower()}" for task in ("o5-shard", "o6-dcn") for shard in shards)


@pytest.mark.parametrize("key", ["4", "9a", "cost"])
def test_a_drill_of_the_publish_continues_the_attempt_with_only_o8_publish_left(
    key: str, tmp_path: Path
) -> None:
    seen = answer(tmp_path, key)
    assert seen.plan.decision() == "open: continues attempt 1"
    # The attempt's record names the smoke's work state; guard gives the drill's own.
    assert seen.plan.work_state == f"states/{SETTINGS.drill(key).state(1)}-20200923-a1"
    assert seen.previous == "2020-09-16-a1" and seen.plan.shards == ()
    opened = ("o1-base", "o2-prerank", "o3-lgb", "o4-dcn", *loop_units(*SHARDS))
    assert set(seen.finished) == {*CLOSE_HALF, *opened}
    command = task_command(seen, "o8-publish", SETTINGS.images, {"--served": "blend"})
    assert decode_plan(command[command.index("--plan") + 1]) == seen.plan
    assert command[-2:] == ["--served", "blend"]
    row = seen.row("before the job")
    assert (row["decision"], row["shards_to_run"]) == ("open: continues attempt 1", "")


def test_drill_6_leaves_c2_evaluate_too(tmp_path: Path) -> None:
    seen = answer(tmp_path, "6")
    assert seen.plan.decision() == "open: continues attempt 1"
    assert "c2-evaluate" not in seen.finished and "o8-publish" not in seen.finished
    assert set(CLOSE_HALF) - set(seen.finished) == {"c2-evaluate"}


@pytest.mark.parametrize("key", ["2", "9b"])
def test_the_open_half_runs_again_after_the_copied_close_half(key: str, tmp_path: Path) -> None:
    chosen = Chosen(SETTINGS.scan.checkpoints[-1], 35288621) if key == "9b" else None
    seen = answer(tmp_path, key, chosen)
    assert seen.plan.decision() == "open: continues attempt 1" and seen.plan.shards == SHARDS
    assert seen.finished == tuple(sorted(CLOSE_HALF))


def test_the_second_form_of_drill_2_runs_one_shards_dcnv2_only(tmp_path: Path) -> None:
    seen = answer(tmp_path, "2b")
    assert seen.plan.shards == (SHARD,) and "o6-dcn-s03" not in seen.finished
    assert {"o5-shard-s03", "o4-dcn", "o6-dcn-s02"} <= set(seen.finished)


def test_a_finished_state_has_nothing_to_do_until_its_release_is_withdrawn(tmp_path: Path) -> None:
    drill, records = drill_state(tmp_path, "7")
    before = guard_answer(TICK, drill.state(1), records, SETTINGS.images)
    assert before.plan.decision() == "nothing to do" and before.finished == ()
    with pytest.raises(ValueError, match="nothing to do"):
        task_command(before, "o8-publish", SETTINGS.images, {})
    withdrawn = records / "releases" / "2020-09-23-a1" / "withdrawn.json"
    withdrawn.write_text("{}", encoding="utf-8")
    after = guard_answer(TICK, drill.state(1), records, SETTINGS.images)
    # Attempt 2, on the drill's own work state, from the T4 release: its chains' parents.
    assert after.plan.decision() == "open: opened attempt 2"
    assert after.plan.work_state == "states/s6m4-drill-7-20200923-a2"
    assert after.previous == "2020-09-16-a1"
    # guard wrote attempt 2's record in the temporary copy only.
    assert not (records / "weeks" / "2020-09-23" / "a2").exists()


def test_other_images_cannot_continue_the_copied_attempt(tmp_path: Path) -> None:
    drill, records = drill_state(tmp_path, "4")
    other = replace(SETTINGS.images, commit="0" * 40)
    with pytest.raises(ValueError, match="opened"):
        guard_answer(TICK, drill.state(1), records, other)
    with pytest.raises(FileNotFoundError):
        guard_answer(TICK, drill.state(1), tmp_path / "nothing", SETTINGS.images)


# ---------------------------------------------------------------- the checks see what was doctored


def work_paths(root: Path) -> RecallDiagnosisPaths:
    """The paths of a work state whose records lie in a folder."""
    return RecallDiagnosisPaths(project_root=PATHS.project_root, data_root=root,
                                artifacts_root=root, results_root=PATHS.results_root,
                                inputs_root=root, state_root=root)  # fmt: skip


def models_named(root: Path) -> dict[str, str]:
    """The models a release of this work state would name, from the smoke's K records."""
    record = json.loads((root / "prerank" / "S01" / "table.json").read_text(encoding="utf-8"))
    return {name: entry["model_sha256"] for name, entry in record["sources"].items()
            if "model_sha256" in entry}  # fmt: skip


def test_the_trace_sees_only_the_doctored_shard_of_drill_9a(tmp_path: Path) -> None:
    drill, _ = drill_state(tmp_path, "9a")
    root = tmp_path / f"{drill.state(1)}{K_WORK}"
    models = models_named(root)
    problems = {shard: release_trace.shard_problems(work_paths(root), shard, models)
                for shard in SHARDS}  # fmt: skip
    assert problems == {**dict.fromkeys(SHARDS, []), SHARD: ["S03's table", "S03's wide table"]}


def test_only_one_panel_names_another_pre_ranker_in_drill_4(tmp_path: Path) -> None:
    drill, _ = drill_state(tmp_path, "4")
    root = tmp_path / f"{drill.state(1)}{K_WORK}"
    named = {shard: json.loads((root / f"prerank_search/m0-panels/{shard}.json").read_text("utf-8"))
             ["model_sha256"] for shard in SHARDS}  # fmt: skip
    k_models = json.loads((root / "prerank_search/m0-models/K.json").read_text("utf-8"))["files"]
    (true,) = [sha256 for name, sha256 in k_models.items() if name.startswith("model")]
    assert {shard for shard, sha256 in named.items() if sha256 != true} == {SHARD}


def test_the_records_of_drill_9b_agree_with_one_another(tmp_path: Path) -> None:
    checkpoint = SETTINGS.scan.checkpoints[-1]
    drill, records = drill_state(tmp_path, "9b", Chosen(checkpoint, 35288621))
    work = tmp_path / f"{drill.state(1)}{K_WORK}"
    record = json.loads((work / "chains/r12/T4.json").read_text(encoding="utf-8"))
    assert record["files"] == {"T4.pt": checkpoint.sha256} and record["predicts"] == "K"
    # The parent and the loss are the true update's: nothing in the records looks wrong.
    assert record["parent_sha256"] == SETTINGS.scan.checkpoints[0].sha256
    assert record["fine_tune"]["mean_train_loss"] == pytest.approx(6.152198659522235)
    task = json.loads((records / "weeks/2020-09-23/a1/c4-chain-r12/task.json").read_text("utf-8"))
    assert [entry["sha256"] for entry in task["files"]][0] == checkpoint.sha256
