"""Tests for hmrec.tracking.v2_releases: v2's release manifests in the registry of the view.

The input is a COPY of m1's real records (tracking_v2_example.py): the rehearsal state holds one
release, 2020-09-16-a3, and its pointer. A withdrawal is added with the keys of the withdraw
command. The manifest's file is the record; its sha256 is computed here from the copy and must
equal the one o8-publish wrote into pointer/current.json.

MLflow is in the dependency group "tracking": reading the manifests is tested everywhere, the
registry only where MLflow is installed (`make test-tools`), as in test_tracking_registry.py.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from tracking_v2_example import (
    RELEASE,
    STATE,
    STATE_KEY,
    WITHDRAWN_AT,
    WITHDRAWN_BY,
    empty_project,
    project_with_records,
    state_copy,
    write_withdrawal,
)

from hmrec.tracking.registry import (
    CURRENT_ALIAS,
    PATH_TAG,
    REMOTE_SOURCE_SCHEME,
    read_alias,
    read_versions,
)
from hmrec.tracking.store import load_mlflow, mlflow_is_installed, open_client
from hmrec.tracking.v2_releases import (
    WITHDRAWN_TAG,
    ReleasePointer,
    check_release_registry,
    release_view,
    sync_release_registry,
    version_tags,
)

MODEL = f"v2-release-{STATE}"
MANIFEST_KEY = f"{STATE_KEY}/releases/{RELEASE}/manifest.json"


def _manifest_sha256(state_folder: Path) -> str:
    """sha256 of the copied manifest, computed here on its own."""
    content = (state_folder / "releases" / RELEASE / "manifest.json").read_bytes()
    return hashlib.sha256(content).hexdigest()


def test_without_copied_records_there_is_no_release(tmp_path: Path) -> None:
    assert release_view(empty_project(tmp_path)) == ([], [])


def test_a_release_manifest_is_one_version_by_its_key_and_sha256(tmp_path: Path) -> None:
    paths = project_with_records(tmp_path)
    versions, pointers = release_view(paths)
    assert [(version.model, version.release) for version in versions] == [(MODEL, RELEASE)]
    version = versions[0]
    # The key below the v2 bucket, never a mount path or a bucket name.
    assert version.key == MANIFEST_KEY
    sha256 = _manifest_sha256(state_copy(paths))
    pointer = json.loads((state_copy(paths) / "pointer" / "current.json").read_text())
    # o8-publish recorded the manifest's sha256 in the pointer; the copy has the same bytes.
    assert version.sha256 == sha256 == pointer["manifest_sha256"]
    assert pointers == [ReleasePointer(MODEL, RELEASE, sha256)]
    # The stable fields of releases/2020-09-16-a3/manifest.json.
    assert version.fields == {
        "hmrec.release": RELEASE,
        "hmrec.anchor": "2020-09-16",
        "hmrec.week": "T4",
        "hmrec.attempt": "3",
        "hmrec.mode": "buyers",
        "hmrec.release_state": "rehearsal",
        "hmrec.ranker_served": "blend",
        "hmrec.git_commit": "c68bf58aa08363169b32e747586a8002b49762fb",
        "hmrec.pipeline_run": "6679895496540028928",
        "hmrec.pipeline_digest": (
            "sha256:1451620b752a13532c81fbbcef99de1a9d86a48e221452067b48d56aeb40255a"
        ),
        "hmrec.gpu_digest": (
            "sha256:b98738053b75730fb4a9a3c53c38c5c178aa00595631d78cd08e809dda646926"
        ),
    }
    tags = version_tags(version)
    assert (tags[PATH_TAG], tags[WITHDRAWN_TAG]) == (MANIFEST_KEY, "false")


def test_a_withdrawn_release_keeps_its_version_and_says_why(tmp_path: Path) -> None:
    paths = project_with_records(tmp_path)
    before = release_view(paths)[0][0]
    write_withdrawal(paths, RELEASE)
    after = release_view(paths)[0][0]
    # The manifest is not touched: the same version, now marked.
    assert (after.key, after.sha256, after.fields) == (before.key, before.sha256, before.fields)
    assert after.withdrawal == {
        WITHDRAWN_TAG: "true",
        "hmrec.withdrawn_reason": "built from a wrong input (a test)",
        "hmrec.withdrawn_at_utc": WITHDRAWN_AT,
        "hmrec.withdrawn_by_commit": WITHDRAWN_BY,
        "hmrec.withdrawn_record": f"{STATE_KEY}/releases/{RELEASE}/withdrawn.json",
    }
    assert version_tags(after)[WITHDRAWN_TAG] == "true"


def test_a_withdrawal_that_names_another_release_is_refused(tmp_path: Path) -> None:
    paths = project_with_records(tmp_path)
    write_withdrawal(paths, "2020-09-16-a2")
    with pytest.raises(ValueError, match="names release '2020-09-16-a2'"):
        release_view(paths)


def test_the_registry_mirrors_the_manifests_and_marks_a_withdrawal(tmp_path: Path) -> None:
    paths = project_with_records(tmp_path)
    versions, pointers = release_view(paths)
    if not mlflow_is_installed():
        # The pipeline image: MLflow is not installed; the code says how to get it.
        with pytest.raises(RuntimeError, match="dependency group 'tracking'"):
            load_mlflow()
        with pytest.raises(RuntimeError, match="dependency group 'tracking'"):
            open_client(tmp_path / "mlflow" / "mlflow.db")
        return
    client = open_client(tmp_path / "mlflow" / "mlflow.db")
    summary = sync_release_registry(client, versions, pointers)
    assert (summary.registered, summary.present) == (((MODEL, RELEASE),), ())
    assert summary.aliases == {MODEL: "1"}
    # The version is a pointer to the manifest's key; no bucket is named.
    sources = {item.source for item in client.search_model_versions(f"name = '{MODEL}'")}
    assert sources == {f"{REMOTE_SOURCE_SCHEME}{MANIFEST_KEY}"}
    assert read_alias(client, MODEL) == versions[0].sha256
    assert check_release_registry(client, versions, pointers) == []
    # A second sync creates nothing.
    again = sync_release_registry(client, versions, pointers)
    assert (again.registered, again.present, again.withdrawn) == ((), ((MODEL, RELEASE),), ())
    # The release is withdrawn after its version was made: the check finds the version
    # unmarked, and the sync marks it, deletes nothing and makes no other version.
    write_withdrawal(paths, RELEASE)
    withdrawn_versions, pointers = release_view(paths)
    problems = check_release_registry(client, withdrawn_versions, pointers)
    assert any("hmrec.withdrawn='false', the records say 'true'" in line for line in problems)
    marked = sync_release_registry(client, withdrawn_versions, pointers)
    assert (marked.registered, marked.withdrawn) == ((), ((MODEL, RELEASE),))
    stored = read_versions(client, MODEL)
    assert list(stored) == [versions[0].sha256]
    assert stored[versions[0].sha256]["hmrec.withdrawn_reason"] == (
        "built from a wrong input (a test)"
    )
    assert check_release_registry(client, withdrawn_versions, pointers) == []
    # A pointer that names another manifest than the downloaded one is found, with the alias.
    moved = [replace(pointers[0], manifest_sha256="0" * 64)]
    assert len(check_release_registry(client, withdrawn_versions, moved)) == 2
    assert CURRENT_ALIAS == "current"
