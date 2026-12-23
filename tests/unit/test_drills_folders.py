"""The folders of two ticks side by side (hmrec.drills.folders), on m3's committed records.

m3's smoke has two attempts (T4, K) and its K week was trained a second time on a copy. The kinds
are held against the records: every committed folder has one, and a task's own record (task.json)
names the folders it committed, so the writer in KINDS is checked where the tick recorded it.
"""

import json
from pathlib import Path

import pytest
from drill_example import PATHS, SMOKE_RECORDS

from hmrec.drills.folders import (
    CPU,
    GPU,
    KINDS,
    LIGHTGBM_LISTS,
    MODELS,
    NOT_NAMED,
    NOT_REPEATED,
    SideBySide,
    committed_folders,
    folder_rows,
    kind_of,
)
from hmrec.tick_v2.settings import load_tick_settings

T4, K = "s6m3-smoke-20200916-a1", "s6m3-smoke-20200923-a1"
REPEAT = "s6m3-smoke2-20200923-a1"
CLOSED = {"T4": "T3", "K": "T4"}


def test_every_folder_of_m3s_smoke_has_a_kind() -> None:
    for week, state, folders, kinds in (("T4", T4, 116, 28), ("K", K, 133, 45)):
        found = committed_folders(SMOKE_RECORDS / state)
        named = {kind_of(key, week, CLOSED[week]) for key in found}
        assert (len(found), len(named)) == (folders, kinds) and named <= set(KINDS), week


def test_the_writers_are_those_that_the_ticks_own_records_name() -> None:
    checked = set()
    for week, anchor in (("T4", "2020-09-16"), ("K", "2020-09-23")):
        attempt = SMOKE_RECORDS / "s6m3-smoke" / "weeks" / anchor / "a1"
        for path in sorted(attempt.glob("*/task.json")):
            task = path.parent.name.split("-s0")[0]
            for entry in json.loads(path.read_text(encoding="utf-8"))["files"]:
                key = entry["key"].split("/", 2)[2]  # without states/<work state>/
                kind = kind_of(key.rpartition("/")[0], week, CLOSED[week])
                if kind in KINDS:
                    assert KINDS[kind][0] == task, key
                    checked.add(kind)
    # The tasks name their main folders; a shard's sources are the ones they do not name.
    assert {"chains/r12/{closed}", "final_test/dcn_model/{week}", *MODELS, LIGHTGBM_LISTS,
            "prerank/{shard}/table", "ranking/{closed}/samples"} <= checked  # fmt: skip


def test_what_is_computed_on_a_gpu_is_what_depends_on_one() -> None:
    # o4-dcn and both chains run on the T4 machine; o6-dcn runs there too, but a CPU made the scores
    # behind three of its five orders.
    tasks = load_tick_settings(PATHS.tick_config_file).tasks
    machines = {task: tasks[task].machine for task, _ in KINDS.values()}
    for kind, (task, computed_by) in KINDS.items():
        on_gpu = machines[task] != machines["o5-shard"]
        if computed_by == GPU:
            assert on_gpu or "{closed}" in kind, kind
        else:
            assert not on_gpu or task == "o6-dcn", kind
    of_a_cpu = {kind for kind, (task, by) in KINDS.items() if (task, by) == ("o6-dcn", CPU)}
    orders = ("lightgbm", "prerank", "rrf")
    assert of_a_cpu == {f"final_test/top12-{order}/{{shard}}" for order in orders}


def test_m3s_two_trainings_of_k_differ_where_a_gpu_trained() -> None:
    first, second = (committed_folders(SMOKE_RECORDS / state) for state in (K, REPEAT))
    rows = folder_rows(SideBySide("K", "T4", second, first, second))
    assert sum(int(row["folders"]) for row in rows) == 133
    assert sum(int(row["equal_folders"]) for row in rows) == 122
    different = {row["kind"]: row["different"] for row in rows if row["different"]}
    assert set(different) == {
        "chains/r12/{closed}", "chains/r6/{closed}", "final_test/dcn_model/{week}",
        "final_test/dcn_scores/{shard}", "final_test/top12-dcnv2/{shard}",
    }  # fmt: skip
    assert different["final_test/top12-dcnv2/{shard}"] == (
        "final_test/top12-dcnv2/S02 final_test/top12-dcnv2/S04 final_test/top12-dcnv2/S05"
    )
    assert {row["computed_by"] for row in rows if row["different"]} == {GPU}
    # The third tick is counted against the control, like the first.
    assert all(row["repeat_equal_folders"] == row["equal_folders"] for row in rows)


def put(root: Path, key: str, files: dict[str, str]) -> None:
    """A folder's record."""
    path = root / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"files": files}), encoding="utf-8")


def test_a_folder_that_one_tick_lacks_and_one_of_no_known_kind_are_shown(tmp_path: Path) -> None:
    mine, theirs = tmp_path / "mine", tmp_path / "theirs"
    for shard in ("S01", "S02"):
        put(theirs, f"ranking/{shard}/wide", {"a": "1" * 64, "b": "2" * 64})
    put(mine, "ranking/S01/wide", {"a": "1" * 64, "b": "3" * 64})
    put(mine, "something/new", {"a": "4" * 64})
    # A record whose files are no names with a sha256 is no folder's (a task's record has a list).
    (mine / "task.json").write_text(json.dumps({"files": [{"key": "x"}]}), encoding="utf-8")
    (mine / "list.json").write_text("[1]", encoding="utf-8")
    ticks = SideBySide("T4", "T3", committed_folders(mine), committed_folders(theirs))
    wide, new = folder_rows(ticks)
    assert wide == {
        "week": "T4", "kind": "ranking/{shard}/wide", "task": "o5-shard", "computed_by": CPU,
        "folders": "2", "equal_folders": "0", "files": "2", "equal_files": "1",
        "different": "ranking/S01/wide ranking/S02/wide", "repeat_equal_folders": NOT_REPEATED,
    }  # fmt: skip
    assert (new["kind"], new["task"], new["computed_by"]) == ("something/new", NOT_NAMED, NOT_NAMED)
    with pytest.raises(FileNotFoundError, match="no downloaded records"):
        committed_folders(tmp_path / "never-downloaded")
