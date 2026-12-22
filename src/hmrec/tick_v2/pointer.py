"""Rollback and withdrawal of a release (docs/mlops_v2.md §9.2, §9.3; v2-s6-m2).

The pointer (pointer/current.json of the pipeline state) has three writers: o8-publish, the
rollback, and the withdrawal. The two commands here are a person's, each run as one recorded job
on the pipeline state (scripts/v2_release.py through infra/operate.sh v2-submit) while no run of
the state runs. Every move is a row of results/pointer_moves.csv.

    rollback   moves the pointer to another release as a whole (its models, predictions and
               serving form together): "previous" (the latest servable release before the current
               one), "next" (the earliest servable one after it: a roll forward), or a release id.
               It refuses a target that does not exist, is the current one, is withdrawn, is a
               rehearsal release (except in a state whose releases are all rehearsals: the smoke,
               a drill), fails its manifest's sha256 or a file's sha256, or whose serving form
               does not load with the service's own loader (hmrec.serving_release)
    withdraw   writes releases/<id>/withdrawn.json once (the release, the reason, the time, the
               commit). If the release is the current one, it first rolls the pointer back to the
               latest earlier servable release; it refuses when there is none (the service would
               have nothing to answer from: a person decides). It changes nothing else: the
               release's files and manifest stay, and nothing is deleted. A withdrawn release is
               never served and never a rollback target, and its week is unpublished for guard,
               so the next run makes it again as attempt n + 1, whose chains continue from the
               latest release before it that is not withdrawn (§9.4; hmrec.tick_v2.view).

Which tick is next does not depend on the pointer (guard, §6.4): a rollback changes only what is
served. This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.serving_release import (
    REHEARSAL,
    SERVABLE,
    ReleaseError,
    load_release,
    read_manifest,
    read_pointer,
)
from hmrec.tick_v2.guard import WITHDRAWN_FILE, withdrawn
from hmrec.tick_v2.layout import PipelineState, release_attempt
from hmrec.tick_v2.publish import move_pointer
from hmrec.tick_v2.records import utc_now, write_new_json
from hmrec.tick_v2.settings import file_sha256

PREVIOUS, NEXT = "previous", "next"
ROLLBACK, WITHDRAW = "rollback", "withdraw"


@dataclass(frozen=True)
class Who:
    """Who moves the pointer.

    Attributes:
        run: The job's key.
        git_commit: The commit of the job's image.
        allow_rehearsal: True in a state whose releases are rehearsals (the smoke, a drill).
    """

    run: str
    git_commit: str
    allow_rehearsal: bool


def servable(state: PipelineState, release: str, allow_rehearsal: bool) -> bool:
    """True if the release exists, is not withdrawn, and its state may be served here."""
    if not state.manifest_file(release).exists() or withdrawn(state, release):
        return False
    manifest, _ = read_manifest(state.manifest_file(release))
    allowed = (*SERVABLE, REHEARSAL) if allow_rehearsal else SERVABLE
    return str(manifest.get("state")) in allowed


def current_release(state: PipelineState) -> str:
    """The release the pointer names.

    Raises:
        ReleaseError: If there is no pointer (nothing was published).
    """
    return read_pointer(state.root)["release"]


def resolve_target(state: PipelineState, to: str, allow_rehearsal: bool) -> str:
    """The release "previous", "next" or an id names (see the module docstring).

    Raises:
        ValueError: If no release fits.
    """
    current = current_release(state)
    candidates = [name for name in state.releases() if servable(state, name, allow_rehearsal)]
    if to == PREVIOUS:
        earlier = [name for name in candidates if release_attempt(name) < release_attempt(current)]
        if not earlier:
            raise ValueError(f"no servable release before {current}")
        return earlier[-1]
    if to == NEXT:
        later = [name for name in candidates if release_attempt(name) > release_attempt(current)]
        if not later:
            raise ValueError(f"no servable release after {current}")
        return later[0]
    return to


def changed_files(state: PipelineState, manifest: Mapping[str, Any]) -> list[str]:
    """The keys of a release's files whose sha256 is no longer the manifest's ([] if none).

    Raises:
        FileNotFoundError: If a file the manifest names does not exist.
    """
    bucket = state.root.parent.parent
    return [
        str(entry["key"])
        for entry in manifest.get("files", [])
        if file_sha256(bucket / str(entry["key"])) != str(entry["sha256"])
    ]


def check_target(state: PipelineState, target: str, allow_rehearsal: bool) -> str:
    """Every check of a rollback's target; its state.

    Raises:
        ValueError: If a check fails (see the module docstring).
    """
    if not state.manifest_file(target).exists():
        raise ValueError(f"the release {target} does not exist")
    if withdrawn(state, target):
        raise ValueError(f"the release {target} is withdrawn: it is never a rollback target")
    manifest, _ = read_manifest(state.manifest_file(target))
    differing = changed_files(state, manifest)
    if differing:
        raise ValueError(f"{target}: files differ from the manifest: {differing[:5]}")
    try:
        loaded = load_release(state.root, target, allow_rehearsal)
    except ReleaseError as error:
        raise ValueError(f"{target} cannot be served: {error}") from error
    return loaded.info.state


def rollback(state: PipelineState, to: str, who: Who) -> dict[str, Any]:
    """Move the pointer to another release, after every check of its target; what was done.

    Raises:
        ValueError: If the target is refused (the pointer does not move).
    """
    current = current_release(state)
    target = resolve_target(state, to, who.allow_rehearsal)
    if target == current:
        raise ValueError(f"{target} is the current release already")
    target_state = check_target(state, target, who.allow_rehearsal)
    move_pointer(state, target, target_state, who.run, ROLLBACK)
    return {"from": current, "to": target, "state": target_state}


def withdraw(state: PipelineState, release: str, reason: str, who: Who) -> dict[str, Any]:
    """Withdraw a release (see the module docstring); what was done.

    Raises:
        ValueError: For a release that does not exist or is withdrawn, an empty reason, or a
            current release with no earlier servable one (nothing is written then).
    """
    if not reason.strip():
        raise ValueError("a withdrawal needs a reason")
    if not state.manifest_file(release).exists():
        raise ValueError(f"the release {release} does not exist")
    if withdrawn(state, release):
        raise ValueError(f"the release {release} is withdrawn already")
    moved: dict[str, Any] = {}
    if state.pointer_file.exists() and current_release(state) == release:
        moved = rollback(state, PREVIOUS, who)
    write_new_json(
        state.release_dir(release) / WITHDRAWN_FILE,
        {
            "release": release,
            "reason": reason,
            "withdrawn_at_utc": utc_now(),
            "git_commit": who.git_commit,
        },
    )
    return {"withdrawn": release, "rolled_back": moved}


def release_record(state: PipelineState, release: str) -> Path:
    """releases/<id>/withdrawn.json (for the job's log)."""
    return state.release_dir(release) / WITHDRAWN_FILE
