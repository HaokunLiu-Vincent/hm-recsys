"""v2's releases (stage 6) in the model registry of the local MLflow view (docs/mlops_v2.md §16.1).

o8-publish writes a release's manifest once, releases/<release id>/manifest.json of the pipeline
state (docs/mlops_v2.md §8.1); it names every file of the release by its key and sha256. The
registry mirrors the manifests, as hmrec.tracking.cloud mirrors the model files of v1's replay on
Cloud Run:

    registered model "v2-release-<state>"   one version per release manifest of that state

A version is a POINTER, not a copy. Its source is the manifest's key below the v2 bucket behind
"pipeline-state:" (states/<state>/releases/<id>/manifest.json; no bucket is named), and its tags
hold the manifest's sha256, computed here from the downloaded copy, with the manifest's stable
fields: the release (id, anchor, week, attempt, mode), its state (published, degraded or
rehearsal), the ranker it serves, and its code (commit, pipeline run, the two image digests). The
manifest gains fields in m2; only these are read.

A withdrawn release (releases/<id>/withdrawn.json, written once by `scripts/v2_release.py
withdraw`, docs/mlops_v2.md §9.3) keeps its version: the sync sets the version's tag
"hmrec.withdrawn" to "true", with the reason, the time and the commit of the withdrawal. Nothing
is deleted. The alias "current" points to the version of the manifest pointer/current.json names
(the pointer is moved by o8-publish, rollback and withdrawal, docs/mlops_v2.md §9).

The registry is a mirror: the pipeline, the service and the rollback read the state's pointer and
manifests, never MLflow, and the registry can be deleted with the store and rebuilt by
`make mlflow-sync`. This module needs MLflow only through the client it is given; the reading
functions need none. Neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hmrec.data_manifest import hash_file
from hmrec.paths import ProjectPaths
from hmrec.tracking.registry import (
    CURRENT_ALIAS,
    MIRROR_NOTE,
    MIRROR_TAG,
    PATH_TAG,
    REMOTE_SOURCE_SCHEME,
    SHA256_TAG,
    ensure_registered_model,
    read_alias,
    read_versions,
)
from hmrec.tracking.v2_ticks import (
    FALSE_TEXT,
    MANIFEST_FILE,
    POINTER_DIR,
    POINTER_FILE,
    RELEASES_DIR,
    TRUE_TEXT,
    WITHDRAWN_FILE,
    PipelineStateRecords,
    pipeline_states,
    read_json_object,
    read_optional_json,
    required,
    tag_text,
)

RELEASE_MODEL_PREFIX = "v2-release-"
WITHDRAWN_TAG = "hmrec.withdrawn"


@dataclass(frozen=True)
class ReleaseVersion:
    """One release manifest, as the registry shows it.

    Attributes:
        model: The registered model of its state ("v2-release-<state>").
        release: The release id ("2020-09-16-a3").
        key: The manifest's key below the v2 bucket (states/<state>/releases/<id>/manifest.json).
        sha256: sha256 of the downloaded manifest.
        fields: The manifest's stable fields, as tags.
        withdrawal: The tags of its withdrawal ({} if it was not withdrawn).
    """

    model: str
    release: str
    key: str
    sha256: str
    fields: dict[str, str]
    withdrawal: dict[str, str]


@dataclass(frozen=True)
class ReleasePointer:
    """The release a pipeline state serves now (pointer/current.json).

    Attributes:
        model: The registered model of the state.
        release: The release id the pointer names.
        manifest_sha256: The sha256 of that release's manifest, as the pointer recorded it.
    """

    model: str
    release: str
    manifest_sha256: str


@dataclass(frozen=True)
class ReleaseRegistrySummary:
    """What a sync of the releases' registry did.

    Attributes:
        registered: (model, release) of the versions that were created.
        present: (model, release) of the versions that were already there.
        withdrawn: (model, release) of the versions this sync marked as withdrawn.
        aliases: Model -> the version number the alias "current" points to now.
    """

    registered: tuple[tuple[str, str], ...]
    present: tuple[tuple[str, str], ...]
    withdrawn: tuple[tuple[str, str], ...]
    aliases: dict[str, str]


# ---------------------------------------------------------------- reading (no MLflow)


def release_model_name(state: PipelineStateRecords) -> str:
    """The registered model of a pipeline state's releases: "v2-release-<state>"."""
    return f"{RELEASE_MODEL_PREFIX}{state.name}"


def manifest_fields(manifest: Mapping[str, Any], where: str) -> dict[str, str]:
    """The stable fields of a release manifest, as tags (docs/mlops_v2.md §8.1).

    Raises:
        ValueError: If one of them is missing.
    """
    release = required(manifest, "release", where)
    code = required(manifest, "code", where)
    return {
        "hmrec.release": str(required(release, "id", where)),
        "hmrec.anchor": str(required(release, "anchor", where)),
        "hmrec.week": str(required(release, "week", where)),
        "hmrec.attempt": str(required(release, "attempt", where)),
        "hmrec.mode": str(required(release, "mode", where)),
        "hmrec.release_state": str(required(manifest, "state", where)),
        "hmrec.ranker_served": str(required(manifest, "ranker_served", where)),
        "hmrec.git_commit": str(required(code, "git_commit", where)),
        "hmrec.pipeline_run": str(required(code, "run", where)),
        "hmrec.pipeline_digest": str(required(code, "pipeline_digest", where)),
        "hmrec.gpu_digest": str(required(code, "gpu_digest", where)),
    }


def withdrawal_tags(withdrawn: Mapping[str, Any] | None, key: str, where: str) -> dict[str, str]:
    """The tags of a withdrawal record (withdrawn.json), or {} if there is none.

    Args:
        withdrawn: The record: release, reason, withdrawn_at_utc, git_commit.
        key: The record's key below the bucket.
        where: The record's name for an error message.
    """
    if withdrawn is None:
        return {}
    return {
        WITHDRAWN_TAG: TRUE_TEXT,
        "hmrec.withdrawn_reason": tag_text(str(required(withdrawn, "reason", where))),
        "hmrec.withdrawn_at_utc": str(required(withdrawn, "withdrawn_at_utc", where)),
        "hmrec.withdrawn_by_commit": str(required(withdrawn, "git_commit", where)),
        "hmrec.withdrawn_record": key,
    }


def read_release(state: PipelineStateRecords, release: str) -> ReleaseVersion:
    """The version of one release of a state, from its downloaded manifest.

    Raises:
        ValueError: If the manifest names another release than its folder, or a withdrawal
            record names another release.
    """
    folder = state.release_dir(release)
    manifest_file = folder / MANIFEST_FILE
    manifest = read_json_object(manifest_file)
    where = f"{state.name} {RELEASES_DIR}/{release}/{MANIFEST_FILE}"
    fields = manifest_fields(manifest, where)
    if fields["hmrec.release"] != release:
        raise ValueError(f"{where}: the manifest names release {fields['hmrec.release']!r}")
    withdrawn = read_optional_json(folder / WITHDRAWN_FILE)
    withdrawn_where = f"{state.name} {RELEASES_DIR}/{release}/{WITHDRAWN_FILE}"
    if withdrawn is not None and required(withdrawn, "release", withdrawn_where) != release:
        raise ValueError(f"{withdrawn_where}: the record names release {withdrawn['release']!r}")
    withdrawn_key = state.bucket_key(f"{RELEASES_DIR}/{release}/{WITHDRAWN_FILE}")
    return ReleaseVersion(
        model=release_model_name(state),
        release=release,
        key=state.bucket_key(f"{RELEASES_DIR}/{release}/{MANIFEST_FILE}"),
        sha256=hash_file(manifest_file)[1],
        fields=fields,
        withdrawal=withdrawal_tags(withdrawn, withdrawn_key, withdrawn_where),
    )


def state_releases(state: PipelineStateRecords) -> list[ReleaseVersion]:
    """Every release of a state whose manifest was downloaded, in the order of their ids."""
    folders = sorted((state.folder / RELEASES_DIR).glob(f"*/{MANIFEST_FILE}"))
    return [read_release(state, manifest.parent.name) for manifest in folders]


def state_pointer(state: PipelineStateRecords) -> ReleasePointer | None:
    """The release pointer/current.json names; None before the state's first publish."""
    pointer = read_optional_json(state.folder / POINTER_DIR / POINTER_FILE)
    if pointer is None:
        return None
    where = f"{state.name} {POINTER_DIR}/{POINTER_FILE}"
    return ReleasePointer(
        model=release_model_name(state),
        release=str(required(pointer, "release", where)),
        manifest_sha256=str(required(pointer, "manifest_sha256", where)),
    )


def release_view(paths: ProjectPaths) -> tuple[list[ReleaseVersion], list[ReleasePointer]]:
    """The release manifests the registry should mirror, and each state's pointer.

    Empty where nothing of stage 6 was copied into the repository.
    """
    versions: list[ReleaseVersion] = []
    pointers: list[ReleasePointer] = []
    for state in pipeline_states(paths):
        versions.extend(state_releases(state))
        pointer = state_pointer(state)
        if pointer is not None:
            pointers.append(pointer)
    return versions, pointers


def version_tags(version: ReleaseVersion) -> dict[str, str]:
    """Every tag a version should have: what identifies the manifest, its fields, the withdrawal."""
    return {
        SHA256_TAG: version.sha256,
        PATH_TAG: version.key,
        MIRROR_TAG: MIRROR_NOTE,
        **version.fields,
        WITHDRAWN_TAG: FALSE_TEXT,
        **version.withdrawal,
    }


# ---------------------------------------------------------------- the registry (an MLflow client)


def _sync_model(
    client: Any, name: str, versions: Sequence[ReleaseVersion]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Create the missing versions of one registered model; mark the withdrawn ones.

    Returns:
        (registered, present, withdrawn by this sync), as (model, release).
    """
    ensure_registered_model(client, name)
    existing = read_versions(client, name)
    registered: list[tuple[str, str]] = []
    present: list[tuple[str, str]] = []
    marked: list[tuple[str, str]] = []
    for version in versions:
        logged = existing.get(version.sha256)
        if logged is None:
            source = f"{REMOTE_SOURCE_SCHEME}{version.key}"
            client.create_model_version(name, source, tags=version_tags(version))
            registered.append((name, version.release))
            continue
        present.append((name, version.release))
        if version.withdrawal and logged.get(WITHDRAWN_TAG) != TRUE_TEXT:
            # A release withdrawn after its version was created: the version is marked, never
            # deleted or replaced (docs/mlops_v2.md §9.3).
            for key, value in version.withdrawal.items():
                client.set_model_version_tag(name, logged["version"], key, value)
            marked.append((name, version.release))
    return registered, present, marked


def _point_current(client: Any, pointers: Sequence[ReleasePointer]) -> dict[str, str]:
    """Point each state's alias "current" to the version of the manifest its pointer names.

    A pointer whose manifest has no version gets no alias; the check reports it.
    """
    aliases: dict[str, str] = {}
    for pointer in sorted(pointers, key=lambda item: item.model):
        version = read_versions(client, pointer.model).get(pointer.manifest_sha256)
        if version is None:
            continue
        client.set_registered_model_alias(pointer.model, CURRENT_ALIAS, version["version"])
        aliases[pointer.model] = version["version"]
    return aliases


def sync_release_registry(
    client: Any, versions: Sequence[ReleaseVersion], pointers: Sequence[ReleasePointer]
) -> ReleaseRegistrySummary:
    """Create the missing versions, mark the withdrawn ones, and point the alias "current".

    A version that is already there (same registered model, same sha256) is not replaced; a
    withdrawal adds its tags to it. The alias is moved, because the pointer moves.

    Args:
        client: An MlflowClient (hmrec.tracking.store.open_client).
        versions: The release manifests the registry should mirror (release_view).
        pointers: Each state's pointer (release_view).
    """
    registered: list[tuple[str, str]] = []
    present: list[tuple[str, str]] = []
    marked: list[tuple[str, str]] = []
    for name in sorted({version.model for version in versions}):
        of_model = [version for version in versions if version.model == name]
        created, there, withdrawn = _sync_model(client, name, of_model)
        registered.extend(created)
        present.extend(there)
        marked.extend(withdrawn)
    aliases = _point_current(client, pointers)
    return ReleaseRegistrySummary(tuple(registered), tuple(present), tuple(marked), aliases)


def _version_problems(client: Any, name: str, versions: Sequence[ReleaseVersion]) -> list[str]:
    """The differences between one registered model and the release manifests of its state."""
    logged = read_versions(client, name)
    wanted = {version.sha256: version for version in versions}
    problems = [
        f"{name}: version with sha256 {sha256!r} is not a downloaded release manifest"
        for sha256 in sorted(set(logged) - set(wanted))
    ]
    for sha256, version in sorted(wanted.items()):
        entry = logged.get(sha256)
        if entry is None:
            problems.append(f"{name}: release {version.release} ({sha256}) has no version")
            continue
        for key, value in sorted(version_tags(version).items()):
            if entry.get(key) != value:
                problems.append(
                    f"{name}: version {entry['version']} has {key}={entry.get(key)!r}, "
                    f"the records say {value!r}"
                )
    return problems


def _pointer_problems(
    client: Any, pointer: ReleasePointer, versions: Sequence[ReleaseVersion]
) -> list[str]:
    """The differences between a state's pointer, its downloaded manifest and the alias."""
    named = [
        version
        for version in versions
        if version.model == pointer.model and version.release == pointer.release
    ]
    if not named:
        return [f"{pointer.model}: the pointer names {pointer.release}, whose manifest is missing"]
    problems: list[str] = []
    if named[0].sha256 != pointer.manifest_sha256:
        problems.append(
            f"{pointer.model}: the pointer names {pointer.release} with manifest sha256 "
            f"{pointer.manifest_sha256}, the downloaded manifest has {named[0].sha256}"
        )
    alias = read_alias(client, pointer.model)
    if alias != pointer.manifest_sha256:
        problems.append(
            f"{pointer.model}: alias {CURRENT_ALIAS!r} points to {alias!r}, "
            f"expected {pointer.manifest_sha256}"
        )
    return problems


def check_release_registry(
    client: Any, versions: Sequence[ReleaseVersion], pointers: Sequence[ReleasePointer]
) -> list[str]:
    """Compare the registry with the downloaded release manifests and the states' pointers.

    For every manifest: a version with its sha256 exists and every tag equals the records (the
    key, the fields, whether and why it was withdrawn); no version names a manifest that is not
    downloaded. For every pointer: its manifest's sha256 is the downloaded manifest's, and the
    alias "current" points to that version. The manifests' files are in the bucket and are not
    hashed here.

    Returns:
        One line per difference; empty if the registry mirrors the records.
    """
    problems: list[str] = []
    for name in sorted({version.model for version in versions}):
        of_model = [version for version in versions if version.model == name]
        problems.extend(_version_problems(client, name, of_model))
    for pointer in sorted(pointers, key=lambda item: item.model):
        problems.extend(_pointer_problems(client, pointer, versions))
    return problems
