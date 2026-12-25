"""The proof of a rollback on a copy of the state: its files, its sandbox, its rows (v2-s7-m0)."""

import base64
import hashlib
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from hmrec.stage7_cleanup import mirror
from hmrec.stage7_cleanup.lists import Listed
from hmrec.stage7_cleanup.mirror import Evidence, Run
from hmrec.stage7_cleanup.settings import load_stage7_cleanup

REPO = Path(__file__).resolve().parents[2]
RULES = load_stage7_cleanup(REPO / "configs" / "v2").mirror
POINTER, MOVES = (f"{RULES.state}/{name}" for name in (mirror.POINTER, mirror.MOVES))
CONTENT = b"123456789"
MD5 = base64.b64encode(hashlib.md5(CONTENT, usedforsecurity=False).digest()).decode()
# The check value of CRC-32C for these nine bytes is E3069283 (the CRC catalogue's "check").
CRC32C = base64.b64encode(bytes.fromhex("E3069283")).decode()


def listed(key: str, md5: str = MD5, size: int = 9) -> Listed:
    """An object with the made-up content."""
    return Listed(key, size, md5, CRC32C)


WANTED = [listed(POINTER), listed(MOVES), listed("states/other/model.txt", md5="")]
BEFORE = {one.key: (9, "sha") for one in WANTED}
NAMES = {"release": RULES.forward_to, "state": "published",
         "manifest_sha256": RULES.manifest_sha256}  # fmt: skip
GOOD = Evidence(
    moves=(Run(0, f"the pointer names {RULES.back_to}"), Run(0, f"it names {RULES.forward_to}")),
    probe=Run(1, "PermissionError: [Errno 1] Operation not permitted"),
    environment={"PATH": mirror.SYSTEM_PATH},
    gcloud_found=False,
    before=BEFORE,
    after={**BEFORE, POINTER: (9, "new"), MOVES: (12, "new")},
    pointer_before={**NAMES, "moved_at_utc": "then"},
    pointer_after={**NAMES, "moved_at_utc": "now"},
    moves_added=2,
    wrong_files=[],
)


def failed(evidence: Evidence) -> set[str]:
    """The rows that did not pass."""
    rows = mirror.mirror_rows(evidence, WANTED, WANTED, RULES)
    assert [row["row"] for row in rows] == list(RULES.rows)
    return {row["row"] for row in rows if row["passed"] != "True"}


def test_every_row_passes_when_only_the_pointer_moved() -> None:
    assert failed(GOOD) == set()


@pytest.mark.parametrize(
    ("change", "row"),
    [
        ({"moves": (Run(1, RULES.back_to), Run(0, RULES.forward_to))}, "both_moves"),
        ({"moves": (Run(0, RULES.forward_to), Run(0, RULES.forward_to))}, "both_moves"),
        ({"pointer_after": {**NAMES, "manifest_sha256": "0" * 64}}, "the_pointer"),
        ({"pointer_after": {**NAMES, "release": RULES.back_to}}, "the_pointer"),
        ({"wrong_files": [POINTER]}, "whole_files"),
        ({"moves_added": 1}, "nothing_else_changed"),
        ({"after": BEFORE}, "nothing_else_changed"),
        ({"probe": Run(0, "connected")}, "no_way_to_the_bucket"),
        ({"gcloud_found": True}, "no_way_to_the_bucket"),
        ({"before": {POINTER: (9, "sha")}, "after": {POINTER: (9, "new"), MOVES: (9, "new")}},
         "only_kept_files"),
    ],
)  # fmt: skip
def test_each_row_fails_for_its_own_reason(change: dict, row: str) -> None:
    assert failed(replace(GOOD, **change)) == {row}


def test_a_file_that_no_list_keeps_fails_two_rows() -> None:
    stranger = {**GOOD.after, "states/x/unknown.json": (1, "sha")}
    assert failed(replace(GOOD, after=stranger)) == {"only_kept_files", "nothing_else_changed"}


def test_the_mirror_takes_the_state_and_the_files_that_the_manifests_name() -> None:
    stays = [listed(POINTER), listed(f"{RULES.state}/", size=0), listed("states/a/model.pt"),
             listed("states/a/other.pt")]  # fmt: skip
    files, markers = mirror.mirror_objects(stays, {RULES.back_to: {"states/a/model.pt": 9}}, RULES)
    assert [one.key for one in files] == [POINTER, "states/a/model.pt"]
    assert [one.key for one in markers] == [f"{RULES.state}/"]
    with pytest.raises(ValueError, match="the keep list lacks 1 files"):
        mirror.mirror_objects(stays, {RULES.back_to: {"states/a/gone.pt": 9}}, RULES)


def test_a_file_is_its_object_by_size_and_hash(tmp_path: Path) -> None:
    for name, content in (("a", CONTENT), ("b", CONTENT), ("c", b"12345678X"), ("d", b"1")):
        (tmp_path / name).write_bytes(content)
    objects = [listed("a"), listed("b", md5=""), listed("c", md5=""), listed("d"), listed("e")]
    # c has the size but another CRC-32C, d another size, e is not there.
    assert mirror.wrong_files(tmp_path, objects) == ["c", "d", "e"]
    assert mirror.picture(tmp_path)["d"] == (1, hashlib.sha256(b"1").hexdigest())


def test_the_runs_get_folders_and_no_name_of_the_project(tmp_path: Path) -> None:
    environment = mirror.run_environment(tmp_path / "m", tmp_path / "c", tmp_path / "h", RULES)
    assert environment["HMREC_PIPELINE_STATE_ROOT"] == str(tmp_path / "m" / RULES.state)
    assert not [name for name in environment if "BUCKET" in name or "PROJECT" in name]
    assert not [name for name in environment if "ACCOUNT" in name or "CREDENTIALS" in name]
    # No job key: the release command then writes no job record into the state.
    assert "HMREC_V2_JOB_KEY" not in environment


def test_the_sandbox_lets_no_connection_out() -> None:
    if sys.platform != "darwin":
        # The proof runs on the laptop only: the sandbox is macOS's own.
        assert not Path(mirror.SANDBOX[0]).exists()
        return
    result = subprocess.run([*mirror.SANDBOX, sys.executable, "-c", mirror.PROBE],
                            capture_output=True, text=True, check=False)  # fmt: skip
    assert result.returncode != 0 and "connected" not in result.stdout
    assert "Operation not permitted" in result.stderr
    allowed = subprocess.run([*mirror.SANDBOX, sys.executable, "-c", "print('runs')"],
                             capture_output=True, text=True, check=False)  # fmt: skip
    assert allowed.stdout.strip() == "runs"
