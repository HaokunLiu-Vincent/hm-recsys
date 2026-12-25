"""The proof that the keep list carries a rollback, on a copy of the state (v2-s7-m0).

A mirror is a folder outside the repository, laid out like the bucket, with the files of the keep
list that a rollback of the live state reads: the pipeline's state whole, and the files that the two
releases' manifests name. The release command of `main` runs on it twice, back to the T4 release and
forward to the K release, in a sandbox without a network. This module says which files those are,
builds the sandbox, takes the picture of the folder before and after, and judges the rows that the
config committed before the run.

Nothing here calls the cloud. This module imports neither polars, torch nor lightgbm.
"""

import base64
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hmrec.stage6_close.bucket import NamedFiles
from hmrec.stage7_cleanup.lists import Listed
from hmrec.stage7_cleanup.settings import MirrorRules

MIRROR_COLUMNS = ("row", "rule", "seen", "passed")
POINTER = "pointer/current.json"
CASTAGNOLI = 0x82F63B78  # the polynomial of CRC-32C, its bits reversed
MOVES = "results/pointer_moves.csv"
# macOS's own sandbox: everything is allowed but the network.
SANDBOX = ("/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)(deny network*)")
# A path of the runs: the system's own commands (git), nothing that the user installed.
SYSTEM_PATH = "/usr/bin:/bin"
# The digest a process outside an image gives where a job gives its image's: it is of no image.
NO_IMAGE = "sha256:" + "0" * 64
# A connection that a run in the sandbox must not be able to make: an address, so that no name has
# to be resolved first.
PROBE = "import socket; socket.create_connection(('8.8.8.8', 443), timeout=5); print('connected')"


@dataclass(frozen=True)
class Run:
    """What one process of the proof said: its exit code and its last line."""

    status: int
    last_line: str


@dataclass(frozen=True)
class Evidence:
    """What was seen of the two moves.

    Attributes:
        moves: The two runs of the release command, in their order.
        probe: The connection that was tried in the same sandbox.
        environment: The variables of the runs.
        gcloud_found: True if a gcloud lay on the runs' path.
        before: The files of the mirror before the first move: key -> (size, sha256).
        after: The same after the second.
        pointer_before: The pointer's content before the first move.
        pointer_after: And after the second.
        moves_added: How many rows pointer_moves.csv holds more than before.
        wrong_files: The files that did not have the size and the hash of their object.
    """

    moves: tuple[Run, ...]
    probe: Run
    environment: Mapping[str, str]
    gcloud_found: bool
    before: Mapping[str, tuple[int, str]]
    after: Mapping[str, tuple[int, str]]
    pointer_before: Mapping[str, str]
    pointer_after: Mapping[str, str]
    moves_added: int
    wrong_files: Sequence[str]


def mirror_objects(
    stays: Sequence[Listed], named: NamedFiles, rules: MirrorRules
) -> tuple[list[Listed], list[Listed]]:
    """(the files of the mirror, the markers left out): objects of the keep list only.

    A marker is a zero-byte object whose name ends with a slash; on a disk it is a folder.

    Raises:
        ValueError: If a file that a manifest names is not on the keep list.
    """
    wanted = {key for files in named.values() for key in files}
    missing = sorted(wanted - {one.key for one in stays})
    if missing:
        raise ValueError(f"the keep list lacks {len(missing)} files of a rollback: {missing[0]}")
    found = [one for one in stays if one.key in wanted or one.key.startswith(f"{rules.state}/")]
    return (
        [one for one in found if not one.key.endswith("/")],
        [one for one in found if one.key.endswith("/")],
    )


def picture(folder: Path) -> dict[str, tuple[int, str]]:
    """Every file below a folder: its path inside it -> (its size, its sha256)."""
    found = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            content = path.read_bytes()
            found[path.relative_to(folder).as_posix()] = (
                len(content),
                hashlib.sha256(content).hexdigest(),
            )
    return found


def crc32c_table() -> tuple[int, ...]:
    """The 256 steps of CRC-32C (Castagnoli), the checksum Cloud Storage keeps of every object."""
    steps = []
    for number in range(256):
        value = number
        for _ in range(8):
            value = (value >> 1) ^ (CASTAGNOLI if value & 1 else 0)
        steps.append(value)
    return tuple(steps)


def crc32c_of(content: bytes) -> str:
    """The CRC-32C of some bytes, as a listing writes it (base64 of its four bytes)."""
    table, value = crc32c_table(), 0xFFFFFFFF
    for byte in content:
        value = (value >> 8) ^ table[(value ^ byte) & 0xFF]
    return base64.b64encode((value ^ 0xFFFFFFFF).to_bytes(4, "big")).decode("ascii")


def same_content(path: Path, one: Listed) -> bool:
    """True if the file is the object: its size and its md5, or its CRC-32C if it has no md5.

    An object that was written in parts has no md5. The CRC-32C is computed here in plain Python, a
    few seconds for ten megabytes, so it is not used where there is an md5.
    """
    if not path.is_file() or path.stat().st_size != one.size:
        return False
    content = path.read_bytes()
    if not one.md5:
        return crc32c_of(content) == one.crc32c
    digest = hashlib.md5(content, usedforsecurity=False).digest()
    return base64.b64encode(digest).decode("ascii") == one.md5


def wrong_files(folder: Path, wanted: Sequence[Listed]) -> list[str]:
    """The files that are missing, or are not the object that the list names."""
    return [one.key for one in wanted if not same_content(folder / one.key, one)]


def run_environment(mirror: Path, checkout: Path, home: Path, rules: MirrorRules) -> dict[str, str]:
    """The whole environment of a run of the release command on the mirror.

    The names are those a v2 job gets; the values name folders of this laptop, no bucket, no
    account and no project.
    """
    return {
        "PATH": SYSTEM_PATH,
        "HOME": str(home),
        "CLOUDSDK_CONFIG": str(home),
        "PYTHONPATH": str(checkout / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HMREC_PIPELINE_STATE_ROOT": str(mirror / rules.state),
        "HMREC_PIPELINE_INPUTS_ROOT": str(mirror / "inputs"),
        "HMREC_V2_THREADS": "6",
        "HMREC_V2_MACHINE_TYPE": "c4-highcpu-16",
        "HMREC_IMAGE_DIGEST": NO_IMAGE,
    }


def changed(
    before: Mapping[str, tuple[int, str]], after: Mapping[str, tuple[int, str]]
) -> set[str]:
    """The files that changed, came or went between two pictures."""
    return {key for key in {*before, *after} if before.get(key) != after.get(key)}


def pointer_text(pointer: Mapping[str, str]) -> str:
    """What a pointer names, in words."""
    return f"{pointer.get('release')} ({pointer.get('state')}), {pointer.get('manifest_sha256')}"


def mirror_rows(
    evidence: Evidence, wanted: Sequence[Listed], stays: Sequence[Listed], rules: MirrorRules
) -> list[dict[str, str]]:
    """The rows of the proof, judged by the rules that were committed before the run.

    Args:
        evidence: What was seen.
        wanted: The files that were copied into the mirror.
        stays: The keep list.
        rules: The mirror block of the config.
    """
    kept, size = {one.key for one in stays}, sum(one.size for one in wanted)
    outside = sorted({*evidence.before, *evidence.after} - kept)
    names = ("release", "state", "manifest_sha256")
    first, last = evidence.pointer_before, evidence.pointer_after
    expected = {f"{rules.state}/{name}" for name in rules.written}
    touched = changed(evidence.before, evidence.after)
    refused = evidence.probe.status != 0 and "connected" not in evidence.probe.last_line
    judged = {
        "both_moves": (
            [run.status for run in evidence.moves] == [0, 0]
            and rules.back_to in evidence.moves[0].last_line
            and rules.forward_to in evidence.moves[1].last_line,
            "; ".join(f"exit code {run.status}: {run.last_line}" for run in evidence.moves),
        ),
        "the_pointer": (
            all(first.get(name) == last.get(name) for name in names)
            and last.get("release") == rules.forward_to
            and last.get("manifest_sha256") == rules.manifest_sha256,
            f"before: {pointer_text(first)}; after: {pointer_text(last)}",
        ),
        "only_kept_files": (
            not outside and set(evidence.before) == {one.key for one in wanted},
            f"{len(evidence.before)} files before, {len(evidence.after)} after; "
            f"{len(outside)} not on the keep list; no other file was fetched",
        ),
        "whole_files": (
            not evidence.wrong_files,
            f"{len(wanted)} files, {size} bytes; {len(evidence.wrong_files)} differ from their "
            f"object (compared by md5; the {sum(not one.md5 for one in wanted)} without one by "
            "crc32c)",
        ),
        "nothing_else_changed": (
            touched == expected and evidence.moves_added == 2,
            f"changed: {', '.join(sorted(touched))}; {evidence.moves_added} rows more",
        ),
        "no_way_to_the_bucket": (
            refused and not evidence.gcloud_found,
            f"the connection tried in the sandbox: exit code {evidence.probe.status}, "
            f"{evidence.probe.last_line}; gcloud on the path: "
            f"{'yes' if evidence.gcloud_found else 'no'}; variables: "
            f"{' '.join(sorted(evidence.environment))}",
        ),
    }
    return [
        {"row": name, "rule": rule, "seen": judged[name][1], "passed": str(judged[name][0])}
        for name, rule in rules.rows.items()
    ]


def read_pointer(folder: Path, rules: MirrorRules) -> dict[str, str]:
    """The pointer of the mirror."""
    text = (folder / rules.state / POINTER).read_text(encoding="utf-8")
    return {name: str(value) for name, value in json.loads(text).items()}


def count_moves(folder: Path, rules: MirrorRules) -> int:
    """The rows of the mirror's pointer_moves.csv."""
    return len((folder / rules.state / MOVES).read_text(encoding="utf-8").splitlines()) - 1
