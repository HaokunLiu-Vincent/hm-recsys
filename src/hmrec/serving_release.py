"""A release of v2's pipeline as the service loads it (docs/mlops_v2.md §8, §9, §11; v2-s6-m2).

A pipeline state of stage 6 holds the pointer and the releases:

    pointer/current.json                  names one release: "release" (its id), "state", and
                                          "manifest_sha256" (the sha256 of its manifest)
    releases/<id>/manifest.json           the release's manifest, written once by o8-publish
    releases/<id>/withdrawn.json          written once, only if the release is withdrawn
    releases/<id>/serving/                the serving form (hmrec.serving_set): the Top-12 of the
                                          served order for every customer, the article ids, the
                                          fallback list; its record serving.json is written last

The manifest names the serving form by its folder relative to the pipeline state and by the
sha256 of its record ("serving": {"folder", "record_sha256"}), and the served order by
"ranker_served" ("blend" or "lightgbm").

This is THE loader of a release: the service of v2 (hmrec.serving_v2) loads what the pointer names
with it, and o8-publish and the rollback command (hmrec.tick_v2) check with it that a release
loads, so the check and the service cannot disagree. It checks everything and returns nothing of a
release that fails one check (ReleaseError):

    - the pointer has exactly its keys and names a release id ("<anchor>-a<n>"), and the
      manifest's sha256 is the pointer's (checked BEFORE the serving form is read);
    - the manifest is a JSON object; its sha256 is computed from the very bytes that are parsed;
    - the release is not withdrawn, and its state is one the caller may serve (published or
      degraded; a rehearsal release only where the caller allows it: a rehearsal state's own
      checks and drills, never the service);
    - the manifest's id is the release's and its anchor the id's; its served order is "blend" or
      "lightgbm", a published release serves "blend" and a degraded one "lightgbm"
      (docs/mlops_v2.md §8.2, §10);
    - the serving folder lies inside the state, its record has the recorded sha256, and the
      serving form loads with every check of hmrec.serving_set.

This module is at the bottom layer: it imports the standard library, numpy (through
hmrec.serving_set) and hmrec.serving_set only, so the service's small image can hold it.
"""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from hmrec.serving_set import SERVING_RECORD_FILE, ServingSet, ServingSetError, load_serving_set

POINTER_DIR, POINTER_FILE = "pointer", "current.json"
RELEASES_DIR, MANIFEST_FILE = "releases", "manifest.json"
WITHDRAWN_FILE = "withdrawn.json"
SERVING_DIR = "serving"
POINTER_KEYS = ("release", "state", "manifest_sha256", "moved_at_utc", "by", "run")
PUBLISHED, DEGRADED, REHEARSAL = "published", "degraded", "rehearsal"
SERVABLE = (PUBLISHED, DEGRADED)
BLEND, LIGHTGBM = "blend", "lightgbm"
# A release id, "<anchor>-a<n>" (the same pattern as hmrec.tick_v2.layout.RELEASE_ID, which this
# bottom-layer module may not import). It is also a plain folder name: an id read from the
# pointer can never lead outside releases/.
RELEASE_ID = re.compile(r"^(\d{4}-\d{2}-\d{2})-a([1-9][0-9]*)$")


class ReleaseError(ValueError):
    """A release cannot be served (or checked as servable): a file is missing or a check failed."""


@dataclass(frozen=True)
class ReleaseInfo:
    """What a loaded release says about itself (the service's answers carry it).

    Attributes:
        release_id: "<anchor>-a<n>".
        anchor: The anchor of the predicted week (ISO date).
        state: "published", "degraded" or (a rehearsal state only) "rehearsal".
        ranker: The served order, "blend" or "lightgbm".
        manifest_sha256: sha256 of the release's manifest.
    """

    release_id: str
    anchor: str
    state: str
    ranker: str
    manifest_sha256: str


@dataclass(frozen=True)
class LoadedRelease:
    """A release in memory: its info and its checked serving form."""

    info: ReleaseInfo
    serving: ServingSet


def file_sha256(path: Path) -> str:
    """sha256 of a file's bytes, read in blocks of 1 MiB.

    Raises:
        ReleaseError: If the file cannot be read.
    """
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError as error:
        raise ReleaseError(f"{path} cannot be read: {error}") from error
    return digest.hexdigest()


def read_json_file(path: Path) -> Any:
    """A JSON file's content.

    Raises:
        ReleaseError: If it is missing or not JSON.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ReleaseError(f"{path} cannot be read as JSON: {error}") from error


def read_manifest(path: Path) -> tuple[dict[str, Any], str]:
    """A manifest's content and the sha256 of the bytes that were parsed.

    The file is read ONCE: the sha256 that is compared with the pointer is the sha256 of exactly
    the content that is checked and used.

    Raises:
        ReleaseError: If the file cannot be read, is not JSON, or is not a JSON object.
    """
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ReleaseError(f"{path} cannot be read: {error}") from error
    try:
        # UnicodeDecodeError and json.JSONDecodeError are both ValueErrors.
        content = json.loads(data.decode("utf-8"))
    except ValueError as error:
        raise ReleaseError(f"{path} cannot be read as JSON: {error}") from error
    if not isinstance(content, dict):
        raise ReleaseError(f"{path} does not hold a JSON object")
    return content, hashlib.sha256(data).hexdigest()


def pointer_file(state_root: Path) -> Path:
    """{state}/pointer/current.json."""
    return state_root / POINTER_DIR / POINTER_FILE


def manifest_file(state_root: Path, release_id: str) -> Path:
    """{state}/releases/<id>/manifest.json."""
    return state_root / RELEASES_DIR / release_id / MANIFEST_FILE


def read_pointer_text(state_root: Path) -> str:
    """The exact text of the pointer (the service compares it with the text it loaded last).

    Raises:
        ReleaseError: If the pointer cannot be read.
    """
    path = pointer_file(state_root)
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, ValueError) as error:
        raise ReleaseError(f"{path} cannot be read: {error}") from error


def parse_pointer(text: str) -> dict[str, str]:
    """The pointer's fields from its text.

    Raises:
        ReleaseError: If the text is not JSON, its keys are not exactly POINTER_KEYS, or the
            release it names is not a release id.
    """
    try:
        raw = json.loads(text)
    except ValueError as error:
        raise ReleaseError(f"the pointer is not JSON: {error}") from error
    if not isinstance(raw, dict) or set(raw) != set(POINTER_KEYS):
        raise ReleaseError(f"the pointer must have exactly the keys {POINTER_KEYS}")
    pointer = {key: str(raw[key]) for key in POINTER_KEYS}
    if RELEASE_ID.fullmatch(pointer["release"]) is None:
        raise ReleaseError(f"the pointer names {pointer['release']!r}, not a release id")
    return pointer


def read_pointer(state_root: Path) -> dict[str, str]:
    """The pointer's fields.

    Raises:
        ReleaseError: If the pointer is missing, or is not a pointer (see parse_pointer).
    """
    return parse_pointer(read_pointer_text(state_root))


def serving_folder(state_root: Path, manifest: dict[str, Any]) -> tuple[Path, str]:
    """The serving folder the manifest names (inside the state) and its record's sha256.

    Raises:
        ReleaseError: If the manifest names none, or the folder leaves the state (an absolute
            path, a "..", or the state root itself).
    """
    serving = manifest.get("serving")
    if not isinstance(serving, dict) or set(serving) != {"folder", "record_sha256"}:
        raise ReleaseError("the manifest names no serving form ({folder, record_sha256})")
    relative = PurePosixPath(str(serving["folder"]))
    # PurePosixPath("") is "." and has no parts: it would name the state root itself.
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ReleaseError(f"the serving folder {relative} is not a folder inside the state")
    return state_root.joinpath(*relative.parts), str(serving["record_sha256"])


def check_served_order(release_id: str, state: str, ranker: str) -> None:
    """Fail unless the served order fits the release's state (docs/mlops_v2.md §8.2, §10).

    A published release has both arms and serves the blend; a degraded one serves the LightGBM
    arm alone; a rehearsal release may serve either.

    Raises:
        ReleaseError: If it does not.
    """
    if ranker not in (BLEND, LIGHTGBM):
        raise ReleaseError(f"{release_id} serves {ranker!r}, not {BLEND!r} or {LIGHTGBM!r}")
    if (state == PUBLISHED and ranker != BLEND) or (state == DEGRADED and ranker != LIGHTGBM):
        raise ReleaseError(f"{release_id} ({state}) serves {ranker!r}")


def release_info(
    state_root: Path, release_id: str, allow_rehearsal: bool
) -> tuple[ReleaseInfo, Path, str]:
    """A release's info, its serving folder and its record's sha256, after the manifest's checks.

    Raises:
        ReleaseError: See the module docstring.
    """
    if RELEASE_ID.fullmatch(release_id) is None:
        raise ReleaseError(f"{release_id!r} is not a release id (<anchor>-a<n>)")
    manifest, manifest_sha256 = read_manifest(manifest_file(state_root, release_id))
    if (state_root / RELEASES_DIR / release_id / WITHDRAWN_FILE).exists():
        raise ReleaseError(f"{release_id} is withdrawn: it is never served")
    allowed = (*SERVABLE, REHEARSAL) if allow_rehearsal else SERVABLE
    state = str(manifest.get("state"))
    if state not in allowed:
        raise ReleaseError(f"{release_id} is {state!r}; only {allowed} may be loaded here")
    release = manifest.get("release")
    if not isinstance(release, dict) or release.get("id") != release_id:
        raise ReleaseError(f"the manifest of {release_id} names another release")
    anchor = str(release.get("anchor"))
    if not release_id.startswith(f"{anchor}-a"):
        raise ReleaseError(f"the manifest of {release_id} names the anchor {anchor}")
    ranker = str(manifest.get("ranker_served"))
    check_served_order(release_id, state, ranker)
    folder, record_sha256 = serving_folder(state_root, manifest)
    info = ReleaseInfo(release_id, anchor, state, ranker, manifest_sha256)
    return info, folder, record_sha256


def load_checked_serving(info: ReleaseInfo, folder: Path, record_sha256: str) -> ServingSet:
    """The serving form of a release, after its record's sha256 and every check of serving_set.

    Raises:
        ReleaseError: If the record is not the manifest's, the form does not load, or it is the
            form of another week.
    """
    actual = file_sha256(folder / SERVING_RECORD_FILE)
    if actual != record_sha256:
        raise ReleaseError(f"{info.release_id}: the serving record's sha256 is not the manifest's")
    try:
        serving = load_serving_set(folder)
    except ServingSetError as error:
        raise ReleaseError(f"{info.release_id}: the serving form does not load: {error}") from error
    if serving.record.description.anchor != info.anchor:
        raise ReleaseError(
            f"{info.release_id}: the serving form is of {serving.record.description.anchor}"
        )
    return serving


def load_release(state_root: Path, release_id: str, allow_rehearsal: bool = False) -> LoadedRelease:
    """Load one release of a pipeline state and check all of it (see the module docstring).

    Args:
        state_root: The pipeline state's root (a mount, or a test folder).
        release_id: The release.
        allow_rehearsal: True only for a rehearsal state's own checks; the service passes False.

    Raises:
        ReleaseError: If a file is missing or a check fails.
    """
    info, folder, record_sha256 = release_info(state_root, release_id, allow_rehearsal)
    return LoadedRelease(info, load_checked_serving(info, folder, record_sha256))


def load_pointed(
    state_root: Path, pointer: Mapping[str, str], allow_rehearsal: bool = False
) -> LoadedRelease:
    """Load the release a pointer (as parse_pointer returns it) names, with the pointer's checks.

    The manifest's sha256 and state are compared with the pointer's BEFORE the serving form is
    read, so a release the pointer does not name exactly is refused without loading it.

    Raises:
        ReleaseError: If the manifest's sha256 or state is not the pointer's, or the release does
            not load.
    """
    release_id = pointer["release"]
    info, folder, record_sha256 = release_info(state_root, release_id, allow_rehearsal)
    if info.manifest_sha256 != pointer["manifest_sha256"]:
        raise ReleaseError(f"the manifest of {release_id} is not the one the pointer names")
    if info.state != pointer["state"]:
        raise ReleaseError(f"the pointer says {pointer['state']}, the manifest {info.state}")
    return LoadedRelease(info, load_checked_serving(info, folder, record_sha256))


def load_current(state_root: Path, allow_rehearsal: bool = False) -> LoadedRelease:
    """Load the release the pointer names, with the pointer's checks.

    Raises:
        ReleaseError: If the pointer is missing or wrong, its manifest's sha256 is not the
            pointer's, or the release does not load.
    """
    return load_pointed(state_root, read_pointer(state_root), allow_rehearsal)
