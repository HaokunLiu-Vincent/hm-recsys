"""The supersede command (v2-s6-m1; docs/mlops_v2.md §6.3, added on 2026-12-18).

Each rule of the user's decision has a test: superseded.json is written once with the reason and
the two commits; a published attempt is refused (a release is withdrawn, never superseded); a
closed attempt and an empty reason are refused; nothing else of the state changes but one
monitoring row; guard treats the attempt as closed and opens the next one from nothing, with the
new code.
"""

import csv
import json
from datetime import date
from pathlib import Path

import pytest

from hmrec.paths import get_paths
from hmrec.tick_v2.compare import closed_attempt
from hmrec.tick_v2.guard import (
    FIRST_TASKS,
    REFUSED_FILE,
    SUPERSEDED_FILE,
    RunIdentity,
    decide,
    tick_done,
)
from hmrec.tick_v2.layout import PipelineState, release_id
from hmrec.tick_v2.monitoring import MONITORING_TABLE
from hmrec.tick_v2.settings import load_tick_settings
from hmrec.tick_v2.supersede import SIGNAL, SupersedeRequest, supersede_attempt

SETTINGS = load_tick_settings(get_paths().tick_config_file)
STATE = "s6m1-rehearsal"
T4, K = date(2020, 9, 16), date(2020, 9, 23)
OLD = RunIdentity("101", "a" * 40, "sha256:" + "1" * 64, "sha256:" + "2" * 64)
NEW = RunIdentity("job-key", "b" * 40, "sha256:" + "3" * 64, "")
REASON = "its guard passed the plan as JSON; fixed in 1733cff"


def opened(tmp_path: Path) -> PipelineState:
    """A pipeline state whose first run opened attempt 1 at T4 with the old code."""
    state = PipelineState(tmp_path / "states" / STATE)
    plan = decide(SETTINGS, STATE, state, OLD)
    assert (plan.anchor, plan.attempt) == (T4, 1)
    return state


def files_of(root: Path) -> dict[str, bytes]:
    """Every file below a folder, by its path, with its bytes."""
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(root.rglob("*")) if path.is_file()}  # fmt: skip


def test_an_open_attempt_is_superseded_once_with_its_reason_and_both_commits(
    tmp_path: Path,
) -> None:
    state = opened(tmp_path)
    finished = state.task_file(T4, 1, "c1-ingest")
    finished.parent.mkdir(parents=True)
    finished.write_text("{}", encoding="utf-8")
    record = supersede_attempt(SETTINGS, state, SupersedeRequest(T4, 1, REASON), NEW)
    written = json.loads((state.attempt_dir(T4, 1) / SUPERSEDED_FILE).read_text(encoding="utf-8"))
    assert written == record
    assert (written["reason"], written["opened_by_commit"], written["superseded_by_commit"]) == (
        REASON, OLD.git_commit, NEW.git_commit)  # fmt: skip
    assert written["finished_units"] == ["c1-ingest"] and written["superseded_at_utc"]
    with pytest.raises(ValueError, match="closed already"):
        supersede_attempt(SETTINGS, state, SupersedeRequest(T4, 1, REASON), NEW)


def test_a_published_attempt_is_withdrawn_never_superseded(tmp_path: Path) -> None:
    state = opened(tmp_path)
    manifest = state.manifest_file(release_id(T4, 1))
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="withdrawn, never superseded"):
        supersede_attempt(SETTINGS, state, SupersedeRequest(T4, 1, REASON), NEW)
    assert not (state.attempt_dir(T4, 1) / SUPERSEDED_FILE).exists()


def test_a_closed_or_missing_attempt_and_an_empty_reason_are_refused(tmp_path: Path) -> None:
    state = opened(tmp_path)
    with pytest.raises(ValueError, match="names its reason"):
        supersede_attempt(SETTINGS, state, SupersedeRequest(T4, 1, "  "), NEW)
    with pytest.raises(ValueError, match="no attempt 2"):
        supersede_attempt(SETTINGS, state, SupersedeRequest(T4, 2, REASON), NEW)
    (state.attempt_dir(T4, 1) / REFUSED_FILE).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="closed already"):
        supersede_attempt(SETTINGS, state, SupersedeRequest(T4, 1, REASON), NEW)


def test_a_finished_close_only_attempt_is_closed_already(tmp_path: Path) -> None:
    state = opened(tmp_path)
    manifest = state.manifest_file(release_id(T4, 1))
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"work_state": "states/s6m1-rehearsal-20200916-a1"}))
    plan = decide(SETTINGS, STATE, state, OLD)
    assert (plan.anchor, plan.kind) == (K, "close-only")
    for task in FIRST_TASKS:
        state.task_file(K, 1, task).parent.mkdir(parents=True)
        state.task_file(K, 1, task).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="closed already"):
        supersede_attempt(SETTINGS, state, SupersedeRequest(K, 1, REASON), NEW)


def test_nothing_else_changes_but_one_monitoring_row(tmp_path: Path) -> None:
    state = opened(tmp_path)
    work = tmp_path / "states" / "s6m1-rehearsal-20200916-a1" / "recall"
    work.mkdir(parents=True)
    (work / "queries.parquet").write_bytes(b"made up")
    before = files_of(tmp_path)
    supersede_attempt(SETTINGS, state, SupersedeRequest(T4, 1, REASON), NEW)
    after = files_of(tmp_path)
    superseded = f"states/{STATE}/weeks/2020-09-16/a1/{SUPERSEDED_FILE}"
    monitoring = f"states/{STATE}/results/{MONITORING_TABLE}"
    assert sorted(set(after) - set(before)) == sorted([superseded, monitoring])
    assert all(after[name] == content for name, content in before.items())
    with (state.results / MONITORING_TABLE).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [(row["signal"], row["value"], row["anchor"]) for row in rows] == [
        (SIGNAL, "1", "2020-09-16")]  # fmt: skip
    assert REASON in rows[0]["source"]


def test_guard_opens_the_next_attempt_from_nothing_with_the_new_code(tmp_path: Path) -> None:
    state = opened(tmp_path)
    with pytest.raises(ValueError, match="continues only with it"):
        decide(SETTINGS, STATE, state, NEW)
    supersede_attempt(SETTINGS, state, SupersedeRequest(T4, 1, REASON), NEW)
    assert not tick_done(state, T4, "open")
    plan = decide(SETTINGS, STATE, state, NEW)
    assert (plan.anchor, plan.attempt, plan.work_state) == (
        T4, 2, "states/s6m1-rehearsal-20200916-a2")  # fmt: skip
    assert plan.shards == ("T4",)
    attempt_two = json.loads(state.attempt_file(T4, 2).read_text(encoding="utf-8"))
    assert attempt_two["git_commit"] == NEW.git_commit


def test_the_comparisons_never_take_a_superseded_attempt(tmp_path: Path) -> None:
    state = opened(tmp_path)
    supersede_attempt(SETTINGS, state, SupersedeRequest(T4, 1, REASON), NEW)
    with pytest.raises(ValueError, match="no attempt at 2020-09-16 is closed"):
        closed_attempt(SETTINGS, state, T4)
    decide(SETTINGS, STATE, state, NEW)
    manifest = state.manifest_file(release_id(T4, 2))
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}", encoding="utf-8")
    assert closed_attempt(SETTINGS, state, T4).attempt == 2
