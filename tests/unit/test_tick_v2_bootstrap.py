"""The bootstrap state (v2-s6-m1; docs/mlops_v2.md §6.2).

A made-up bucket with a frozen state that holds a committed folder (a record <folder>.json with
each file's sha256) and a step's file (a record <stem>.json with its sha256). The copy keeps every
file at its place, checks it, writes the record last, and is written once.
"""

import hashlib
import json
from pathlib import Path

import pytest

from hmrec.tick_v2.bootstrap import (
    BOOTSTRAP_RECORD,
    bootstrap_complete,
    build_bootstrap,
    check_bootstrap,
)
from hmrec.tick_v2.settings import FrozenEntry


def sha(content: bytes) -> str:
    """The sha256 of bytes."""
    return hashlib.sha256(content).hexdigest()


def frozen_bucket(root: Path) -> list[FrozenEntry]:
    """A frozen state with a folder (chains/r6/T3) and a step's file (recall/T4/queries)."""
    frozen = root / "states" / "s5m0-test"
    folder = frozen / "chains" / "r6" / "T3"
    folder.mkdir(parents=True)
    (folder / "T3.pt").write_bytes(b"weights")
    (frozen / "chains" / "r6" / "T3.json").write_text(
        json.dumps({"predicts": "T4", "files": {"T3.pt": sha(b"weights")}}), encoding="utf-8"
    )
    queries = frozen / "recall" / "T4"
    queries.mkdir(parents=True)
    (queries / "queries.parquet").write_bytes(b"queries")
    (queries / "queries.json").write_text(json.dumps({"sha256": sha(b"queries")}), encoding="utf-8")
    return [
        FrozenEntry("states/s5m0-test", "chains/r6/T3", False),
        FrozenEntry("states/s5m0-test", "recall/T4/queries.parquet", True),
    ]


def test_every_file_is_copied_to_its_place_and_the_record_written_last(tmp_path: Path) -> None:
    entries = frozen_bucket(tmp_path)
    target = tmp_path / "states" / "s6m1-rehearsal-boot"
    record = build_bootstrap(entries, tmp_path, target, {"state": "states/s6m1-rehearsal"})
    assert (target / "chains" / "r6" / "T3" / "T3.pt").read_bytes() == b"weights"
    assert (target / "chains" / "r6" / "T3.json").exists()
    assert (target / "recall" / "T4" / "queries.json").exists()
    keys = [entry["key"] for entry in record["files"]]
    assert "states/s6m1-rehearsal-boot/chains/r6/T3/T3.pt" in keys
    assert all(not key.startswith("/") for key in keys)
    assert bootstrap_complete(target) and check_bootstrap(target, tmp_path) == []
    with pytest.raises(FileExistsError, match="written once"):
        build_bootstrap(entries, tmp_path, target, {})


def test_a_frozen_file_that_is_not_its_records_is_refused_before_any_copy(tmp_path: Path) -> None:
    entries = frozen_bucket(tmp_path)
    (tmp_path / "states" / "s5m0-test" / "chains" / "r6" / "T3" / "T3.pt").write_bytes(b"other")
    target = tmp_path / "states" / "s6m1-rehearsal-boot"
    with pytest.raises(ValueError, match="not its record's"):
        build_bootstrap(entries, tmp_path, target, {})
    assert not (target / BOOTSTRAP_RECORD).exists()


def test_a_copy_that_stopped_is_finished_by_a_rerun(tmp_path: Path) -> None:
    entries = frozen_bucket(tmp_path)
    target = tmp_path / "states" / "s6m1-rehearsal-boot"
    (target / "chains" / "r6" / "T3").mkdir(parents=True)
    (target / "chains" / "r6" / "T3" / "T3.pt").write_bytes(b"weights")
    build_bootstrap(entries, tmp_path, target, {})
    assert check_bootstrap(target, tmp_path) == []


def test_a_different_file_in_place_is_never_replaced(tmp_path: Path) -> None:
    entries = frozen_bucket(tmp_path)
    target = tmp_path / "states" / "s6m1-rehearsal-boot"
    (target / "chains" / "r6" / "T3").mkdir(parents=True)
    (target / "chains" / "r6" / "T3" / "T3.pt").write_bytes(b"something else")
    with pytest.raises(ValueError, match="nothing is replaced"):
        build_bootstrap(entries, tmp_path, target, {})
    assert (target / "chains" / "r6" / "T3" / "T3.pt").read_bytes() == b"something else"
