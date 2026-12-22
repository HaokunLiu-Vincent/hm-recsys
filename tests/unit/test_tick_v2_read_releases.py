"""m2's two published releases, read with m3's code (v2-s6-m3; hmrec.tick_v2.read_releases).

Two sources:

    m2's own records   results/v2_s6_m2/state_records/s6m2-pipeline: the pointer, the two manifests
                       and the two serving records as the bucket holds them. The model files, the
                       Top-12s and the serving arrays are not in the repository, so what needs them
                       is checked by the reading's job on the bucket (docs/mlops_v2.md §8.4)
    a made-up state    two releases built by the real writers (tick_v2_example), for the job itself:
                       three customers with two articles each

The numbers of m2's releases below are those of results/v2_s6_m2 (docs/final_report.md §10.3).
"""

import shutil
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from tick_v2_example import PIPELINE, SETTINGS, pipeline_state, state_paths, tick_and_publish

from hmrec.csv_records import read_rows
from hmrec.paths import get_paths
from hmrec.serving_release import (
    ReleaseError,
    file_sha256,
    read_manifest,
    read_pointer,
    release_info,
)
from hmrec.serving_set import SERVING_RECORD_FILE, read_serving_record
from hmrec.tick_v2 import read_releases, retention
from hmrec.tick_v2.guard import NOTHING, RunIdentity, decide, previous_release, release_work_state
from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.pointer import NEXT, PREVIOUS, current_release, resolve_target, servable
from hmrec.tick_v2.publish import move_pointer
from hmrec.tick_v2.read_releases import (
    COLUMNS,
    POINTER,
    TABLE,
    read_release_reading,
    reading_rows,
    run_release_reading,
)

READING = read_release_reading(SETTINGS.raw)
M2 = get_paths().results_root / "v2_s6_m2" / "state_records" / "s6m2-pipeline"
T4_RELEASE, K_RELEASE = "2020-09-16-a1", "2020-09-23-a1"
CUSTOMERS, FILES, SHARDS = 1_371_980, 618, 18


def test_the_reading_names_m2s_two_releases() -> None:
    assert READING.releases == (T4_RELEASE, K_RELEASE)
    assert READING.pipeline == f"states/{PIPELINE}" and READING.state == "states/s6m3-releases"


# ---------------------------------------------------------------- m2's own records


@pytest.mark.parametrize("release", [T4_RELEASE, K_RELEASE])
def test_m2s_manifest_and_serving_record_pass_the_loaders_checks(release: str) -> None:
    info, folder, record_sha256 = release_info(M2, release, allow_rehearsal=False)
    assert (info.release_id, info.state, info.ranker) == (release, "published", "blend")
    # The serving record is the one the manifest names, and it is a serving record of this code.
    assert folder == M2 / "releases" / release / "serving"
    assert file_sha256(folder / SERVING_RECORD_FILE) == record_sha256
    record = read_serving_record(folder)
    assert (record.n_customers, record.top_k) == (CUSTOMERS, 12)
    assert record.description.anchor == info.anchor
    manifest, _ = read_manifest(M2 / "releases" / release / "manifest.json")
    assert (len(manifest["files"]), len(manifest["shards"])) == (FILES, SHARDS)


def test_m2s_pointer_names_the_k_release_by_its_manifests_sha256() -> None:
    pointer = read_pointer(M2)
    info, _, _ = release_info(M2, pointer["release"], allow_rehearsal=False)
    assert (pointer["release"], pointer["state"]) == (K_RELEASE, "published")
    assert pointer["manifest_sha256"] == info.manifest_sha256


def test_the_release_commands_find_their_targets_in_m2s_state(tmp_path: Path) -> None:
    # A copy, because the test moves the pointer as a rollback does; the files a rollback's last
    # check reads are not here (the job checks them).
    copy = tmp_path / "bucket" / "states" / PIPELINE
    shutil.copytree(M2, copy)
    state = PipelineState(copy)
    assert state.releases() == [T4_RELEASE, K_RELEASE]
    assert all(servable(state, release, False) for release in state.releases())
    assert resolve_target(state, PREVIOUS, False) == T4_RELEASE
    move_pointer(state, T4_RELEASE, "published", "job-1", "rollback")
    assert current_release(state) == T4_RELEASE
    assert resolve_target(state, NEXT, False) == K_RELEASE


def test_what_m3s_guard_and_retention_read_of_m2s_state() -> None:
    state = PipelineState(M2)
    # Both ticks are done, so a run would have nothing to do (and guard refuses m3's jobs there).
    assert decide(SETTINGS, PIPELINE, state, RunIdentity("run-2", "a" * 40, "", "")) == NOTHING
    assert previous_release(state, date(2020, 9, 23)) == T4_RELEASE
    assert release_work_state(state, T4_RELEASE) == f"states/{PIPELINE}-20200916-a1"
    # Retention lists T4: its release is published and the K tick has closed the week.
    release = retention.week_release(state, date(2020, 9, 16), retention.SERVED_STATES)
    assert release == T4_RELEASE
    retention.require_closed(state, date(2020, 9, 23))


# ---------------------------------------------------------------- the job on a made-up state


def made(tmp_path: Path) -> PipelineState:
    """The pipeline state with the releases of T4 and K; the pointer names K's."""
    for _ in range(2):
        tick_and_publish(tmp_path, SETTINGS, PIPELINE)
    return pipeline_state(tmp_path, PIPELINE)


def test_a_release_whose_file_changed_cannot_be_read(tmp_path: Path) -> None:
    state = made(tmp_path)
    rows = reading_rows(state, READING.releases)
    assert [row["read"] for row in rows] == [T4_RELEASE, K_RELEASE, POINTER]
    assert [row["readable"] for row in rows] == ["yes"] * 3
    assert [row["release"] for row in rows] == [T4_RELEASE, K_RELEASE, K_RELEASE]
    assert {row["customers"] for row in rows} == {"3"}
    assert {row["articles_per_customer"] for row in rows} == {"2"}
    # One served Top-K file changes: the rollback's check refuses T4's release, K's stays readable.
    work = state_paths(tmp_path, f"{PIPELINE}-20200916-a1")
    part = work.final_test_dir("top12-blend", "S01") / "part-00000.parquet"
    part.write_bytes(part.read_bytes() + b"x")
    rows = reading_rows(state, READING.releases)
    assert [row["readable"] for row in rows] == ["no", "yes", "yes"]
    assert rows[0]["detail"].startswith("ValueError: 2020-09-16-a1: files differ from the manifest")
    assert rows[0]["release"] == ""


def test_the_job_writes_its_table_then_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = made(tmp_path)
    paths = state_paths(tmp_path, READING.state)
    process = SimpleNamespace(paths=paths)
    monkeypatch.setattr(read_releases, "load_v2_process", lambda *_: process)
    before = {path: path.read_bytes() for path in state.root.rglob("*") if path.is_file()}
    assert run_release_reading(get_paths(), {}) == 0
    table = paths.state_root / "results" / TABLE
    assert [row["readable"] for row in read_rows(table, COLUMNS)] == ["yes"] * 3
    # The pipeline's state is read, never written.
    assert {path: path.read_bytes() for path in state.root.rglob("*") if path.is_file()} == before

    # A withdrawn release is never readable as a rollback's target; the table is still written.
    (state.release_dir(T4_RELEASE) / "withdrawn.json").write_text("{}", encoding="utf-8")
    table.unlink()
    with pytest.raises(RuntimeError, match=r"\['2020-09-16-a1'\] of states/s6m2-pipeline cannot"):
        run_release_reading(get_paths(), {})
    assert [row["readable"] for row in read_rows(table, COLUMNS)] == ["no", "yes", "yes"]


def test_the_job_runs_only_on_its_own_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    process = SimpleNamespace(paths=state_paths(tmp_path, PIPELINE))
    monkeypatch.setattr(read_releases, "load_v2_process", lambda *_: process)
    with pytest.raises(ValueError, match="are read on states/s6m3-releases, not on s6m2-pipeline"):
        run_release_reading(get_paths(), {})


def test_a_pointer_with_another_sha256_cannot_be_read(tmp_path: Path) -> None:
    state = made(tmp_path)
    text = state.pointer_file.read_text(encoding="utf-8")
    sha = read_pointer(state.root)["manifest_sha256"]
    state.pointer_file.write_text(text.replace(sha, "0" * 64), encoding="utf-8")
    rows = reading_rows(state, READING.releases)
    assert [row["readable"] for row in rows] == ["yes", "yes", "no"]
    assert rows[2]["detail"].startswith(ReleaseError.__name__)
