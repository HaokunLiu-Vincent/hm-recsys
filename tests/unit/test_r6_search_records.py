"""Outputs of the search of R6: complete only with their record (hmrec.r6_search.records)."""

from pathlib import Path

import pytest

from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import (
    commit_folder,
    output_is_done,
    output_record,
    verified_folder,
)


def _staged(root: Path) -> Path:
    staged = root / ".staging" / "run" / "model"
    staged.mkdir(parents=True)
    (staged / "epoch_1.pt").write_bytes(b"one")
    (staged / "epoch_2.pt").write_bytes(b"two")
    return staged


def test_a_folder_is_moved_file_by_file_and_its_record_is_written_last(tmp_path: Path) -> None:
    target = tmp_path / "models" / "baseline"
    assert not output_is_done(target)
    record = commit_folder(_staged(tmp_path), target, {"option": "baseline"})
    assert sorted(path.name for path in target.iterdir()) == ["epoch_1.pt", "epoch_2.pt"]
    assert record["option"] == "baseline" and set(record["files"]) == {"epoch_1.pt", "epoch_2.pt"}
    assert RecallDiagnosisPaths.r6_record_file(target) == tmp_path / "models" / "baseline.json"
    assert output_is_done(target) and output_record(target) == record
    assert verified_folder(target) == target
    # An output is never replaced.
    with pytest.raises(FileExistsError, match="never replaced"):
        commit_folder(_staged(tmp_path / "again"), target, {})


def test_a_changed_file_or_a_folder_without_its_record_stops_a_reader(tmp_path: Path) -> None:
    target = tmp_path / "vectors" / "D1"
    commit_folder(_staged(tmp_path), target, {})
    (target / "epoch_2.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differ from their record"):
        verified_folder(target)
    half = tmp_path / "vectors" / "D2"
    half.mkdir()
    with pytest.raises(FileExistsError, match="half-finished"):
        output_is_done(half)
    staged = tmp_path / "nested"
    (staged / "sub").mkdir(parents=True)
    with pytest.raises(ValueError, match="files only"):
        commit_folder(staged, tmp_path / "out", {})
