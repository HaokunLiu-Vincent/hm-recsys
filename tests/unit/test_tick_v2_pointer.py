"""Rollback and withdrawal of a release (v2-s6-m2; docs/mlops_v2.md §9.2-§9.4; tick_v2.pointer).

The state is built by tick_v2_example.py with the real writers: guard opens each tick (its
attempt.json), o8-publish's manifest_of writes the manifest and move_pointer moves the pointer.
With the committed config whose replay ticks T3 as well (settings_with_anchors), three releases
exist and the pointer names the last one:

    2020-09-09-a1 (T3)    2020-09-16-a1 (T4)    2020-09-23-a1 (K, current)

So "previous" from the current release is 2020-09-16-a1, "previous" again 2020-09-09-a1, and
"next" from there 2020-09-16-a1: the release ids sort by anchor (then attempt). Every move is a row
of pointer_moves.csv with the mover's name ("o8-publish", "rollback").
"""

from pathlib import Path

import pytest
from tick_v2_example import (
    PIPELINE,
    SETTINGS,
    SMOKE,
    T3,
    T4,
    K,
    pipeline_state,
    settings_with_anchors,
    tick_and_publish,
)

from hmrec.csv_records import read_rows
from hmrec.serving_release import load_release, read_pointer
from hmrec.serving_set import TOP_ARTICLES_FILE
from hmrec.tick_v2.guard import (
    RunIdentity,
    decide,
    previous_release,
    release_work_state,
    tick_done,
)
from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.pointer import NEXT, PREVIOUS, Who, rollback, servable, withdraw
from hmrec.tick_v2.publish import POINTER_COLUMNS, POINTER_MOVES_TABLE
from hmrec.tick_v2.records import read_json
from hmrec.tick_v2.settings import file_sha256

THREE = settings_with_anchors((T3, T4, K))
A, B, C = "2020-09-09-a1", "2020-09-16-a1", "2020-09-23-a1"
WHO = Who("job-1", "b" * 40, allow_rehearsal=False)
REASON = "a made-up reason: its K Top-12 were built from a wrong file"


def three_releases(tmp_path: Path) -> PipelineState:
    """The pipeline state with releases A, B and C, all published; the pointer names C."""
    for _ in range(3):
        tick_and_publish(tmp_path, THREE, PIPELINE)
    return pipeline_state(tmp_path, PIPELINE)


def moves(state: PipelineState) -> list[tuple[str, str, str]]:
    """(release, by, run) of every row of pointer_moves.csv."""
    rows = read_rows(state.results / POINTER_MOVES_TABLE, POINTER_COLUMNS)
    return [(row["release"], row["by"], row["run"]) for row in rows]


def files_of(root: Path) -> dict[str, bytes]:
    """Every file below a folder, by its path, with its bytes."""
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(root.rglob("*")) if path.is_file()}  # fmt: skip


def test_three_releases_and_the_chains_parent_is_the_previous_release(tmp_path: Path) -> None:
    state = three_releases(tmp_path)
    assert state.releases() == [A, B, C]
    assert read_pointer(state.root)["release"] == C
    assert moves(state) == [(A, "o8-publish", "run-1"), (B, "o8-publish", "run-1"),
                            (C, "o8-publish", "run-1")]  # fmt: skip
    # manifest_of names guard's previous_release as each chain's parent release (§9.4).
    parents = [read_json(state.manifest_file(release))["chains"]["r6"]["parent_release"]
               for release in (A, B, C)]  # fmt: skip
    assert parents == ["bootstrap", A, B]
    for release in (A, B, C):
        assert load_release(state.root, release).info.state == "published"


def test_rollback_moves_only_the_pointer_previous_next_and_by_id(tmp_path: Path) -> None:
    state = three_releases(tmp_path)
    releases = {name: state.manifest_file(name).read_bytes() for name in (A, B, C)}
    assert rollback(state, PREVIOUS, WHO) == {"from": C, "to": B, "state": "published"}
    pointer = read_pointer(state.root)
    assert (pointer["release"], pointer["by"], pointer["run"]) == (B, "rollback", "job-1")
    assert pointer["manifest_sha256"] == file_sha256(state.manifest_file(B))
    assert rollback(state, PREVIOUS, WHO)["to"] == A
    with pytest.raises(ValueError, match="no servable release before"):
        rollback(state, PREVIOUS, WHO)
    assert rollback(state, NEXT, WHO)["to"] == B
    assert rollback(state, C, WHO)["to"] == C
    with pytest.raises(ValueError, match="no servable release after"):
        rollback(state, NEXT, WHO)
    assert moves(state)[3:] == [(B, "rollback", "job-1"), (A, "rollback", "job-1"),
                                (B, "rollback", "job-1"), (C, "rollback", "job-1")]  # fmt: skip
    # The releases are untouched, and which tick is next does not depend on the pointer.
    assert {name: state.manifest_file(name).read_bytes() for name in (A, B, C)} == releases
    assert decide(THREE, PIPELINE, state, RunIdentity("run-2", "a" * 40, "", "")).anchor is None


def test_a_missing_current_or_withdrawn_target_is_refused(tmp_path: Path) -> None:
    state = three_releases(tmp_path)
    withdraw(state, B, REASON, WHO)
    pointer = state.pointer_file.read_bytes()
    refusals = {
        "2020-09-30-a1": "does not exist",
        C: "is the current release already",
        B: "is withdrawn: it is never a rollback target",
    }
    for target, message in refusals.items():
        with pytest.raises(ValueError, match=message):
            rollback(state, target, WHO)
    assert state.pointer_file.read_bytes() == pointer
    # "previous" skips the withdrawn release.
    assert not servable(state, B, allow_rehearsal=False)
    assert rollback(state, PREVIOUS, WHO)["to"] == A


def test_a_rehearsal_release_is_refused_in_a_served_state(tmp_path: Path) -> None:
    tick_and_publish(tmp_path, THREE, PIPELINE)
    tick_and_publish(tmp_path, THREE, PIPELINE, forced_state="rehearsal")
    tick_and_publish(tmp_path, THREE, PIPELINE)
    state = pipeline_state(tmp_path, PIPELINE)
    assert rollback(state, PREVIOUS, WHO)["to"] == A  # B is not servable here
    with pytest.raises(ValueError, match="cannot be served"):
        rollback(state, B, WHO)
    assert read_pointer(state.root)["release"] == A


def test_the_smokes_rehearsal_releases_roll_back_only_where_allowed(tmp_path: Path) -> None:
    for _ in range(2):  # the smoke ticks T4, then K; its releases are rehearsals
        tick_and_publish(tmp_path, SETTINGS, SMOKE)
    state = pipeline_state(tmp_path, SMOKE)
    assert read_json(state.manifest_file(B))["state"] == "rehearsal"
    with pytest.raises(ValueError, match="no servable release before"):
        rollback(state, PREVIOUS, WHO)
    rehearsal = Who("job-2", "b" * 40, allow_rehearsal=True)
    assert rollback(state, PREVIOUS, rehearsal) == {"from": C, "to": B, "state": "rehearsal"}
    assert rollback(state, NEXT, rehearsal)["to"] == C


def test_a_target_whose_files_differ_is_refused(tmp_path: Path) -> None:
    state = three_releases(tmp_path)
    pointer = state.pointer_file.read_bytes()
    manifest = read_json(state.manifest_file(B))
    top12 = state.root.parent.parent / manifest["files"][0]["key"]
    top12.write_bytes(top12.read_bytes() + b"x")
    with pytest.raises(ValueError, match="files differ from the manifest"):
        rollback(state, B, WHO)
    serving = state.release_dir(A) / "serving" / TOP_ARTICLES_FILE
    serving.write_bytes(serving.read_bytes()[:-1] + b"\x07")
    with pytest.raises(ValueError, match="cannot be served"):
        rollback(state, A, WHO)
    assert state.pointer_file.read_bytes() == pointer


def test_withdraw_writes_its_record_once_and_nothing_else(tmp_path: Path) -> None:
    state = three_releases(tmp_path)
    before = files_of(tmp_path)
    assert withdraw(state, B, REASON, WHO) == {"withdrawn": B, "rolled_back": {}}
    after = files_of(tmp_path)
    mark = f"bucket/states/{PIPELINE}/releases/{B}/withdrawn.json"
    assert sorted(set(after) - set(before)) == [mark]
    assert all(after[name] == content for name, content in before.items())
    record = read_json(state.release_dir(B) / "withdrawn.json")
    assert set(record) == {"release", "reason", "withdrawn_at_utc", "git_commit"}
    assert (record["release"], record["reason"], record["git_commit"]) == (B, REASON, "b" * 40)
    with pytest.raises(ValueError, match="withdrawn already"):
        withdraw(state, B, REASON, WHO)
    with pytest.raises(ValueError, match="needs a reason"):
        withdraw(state, C, "  ", WHO)
    with pytest.raises(ValueError, match="does not exist"):
        withdraw(state, "2020-09-30-a1", REASON, WHO)
    assert not (state.release_dir(C) / "withdrawn.json").exists()


def test_withdrawing_the_current_release_rolls_back_first(tmp_path: Path) -> None:
    state = three_releases(tmp_path)
    done = withdraw(state, C, REASON, WHO)
    assert done["rolled_back"] == {"from": C, "to": B, "state": "published"}
    assert (state.release_dir(C) / "withdrawn.json").exists()
    assert moves(state)[-1] == (B, "rollback", "job-1")
    # Its week is unpublished for guard: the next run makes it again as attempt 2.
    assert not tick_done(state, K, "open")
    plan = decide(THREE, PIPELINE, state, RunIdentity("run-2", "a" * 40, "", ""))
    assert (plan.anchor, plan.attempt, plan.opened) == (K, 2, True)
    assert previous_release(state, K) == B


def test_the_only_release_cannot_be_withdrawn(tmp_path: Path) -> None:
    tick_and_publish(tmp_path, THREE, PIPELINE)
    state = pipeline_state(tmp_path, PIPELINE)
    pointer = state.pointer_file.read_bytes()
    with pytest.raises(ValueError, match="no servable release before"):
        withdraw(state, A, REASON, WHO)
    assert not (state.release_dir(A) / "withdrawn.json").exists()
    assert state.pointer_file.read_bytes() == pointer


def test_a_withdrawn_release_is_skipped_as_the_chains_parent(tmp_path: Path) -> None:
    state = three_releases(tmp_path)
    assert previous_release(state, K) == B
    withdraw(state, B, REASON, WHO)
    # The latest release before K that is not withdrawn is A: the chains continue from it (§9.4).
    assert previous_release(state, K) == A
    assert release_work_state(state, A) == f"states/{PIPELINE}-20200909-a1"
    # guard makes B's week again as attempt 2, whose chains' parent release is A.
    remade = tick_and_publish(tmp_path, THREE, PIPELINE)
    assert (remade.plan.anchor, remade.plan.attempt) == (T4, 2)
    assert remade.manifest["chains"]["r12"]["parent_release"] == A
    assert previous_release(state, K) == "2020-09-16-a2"
