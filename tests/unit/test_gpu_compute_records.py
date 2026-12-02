"""Outputs of the benchmark steps: written once, record last, checked on read (v2-s1-m2)."""

from pathlib import Path

import pytest

from hmrec.gpu_compute.records import (
    commit_output,
    output_is_done,
    verified_output_dir,
    verified_output_file,
)


def test_an_output_is_complete_with_its_record_and_is_never_written_again(tmp_path: Path) -> None:
    staged, output = tmp_path / "staging" / "x", tmp_path / "gpu_bench" / "x"
    staged.mkdir(parents=True)
    (staged / "candidates.parquet").write_bytes(b"rows")
    assert not output_is_done(output)
    commit_output(staged, output, {"step": "score:D1:r5_wals:cpu:numpy"})
    assert output_is_done(output)
    assert verified_output_file(output, "candidates.parquet").read_bytes() == b"rows"
    assert verified_output_dir(output) == output
    staged.mkdir(exist_ok=True)
    (staged / "candidates.parquet").write_bytes(b"other rows")
    with pytest.raises(FileExistsError, match="never written again"):
        commit_output(staged, output, {"step": "again"})


def test_a_changed_or_incomplete_output_is_refused(tmp_path: Path) -> None:
    staged, output = tmp_path / "staging" / "y", tmp_path / "gpu_bench" / "y"
    staged.mkdir(parents=True)
    (staged / "vectors.npy").write_bytes(b"1234")
    commit_output(staged, output, {"step": "r5_fit:D1:r5_wals:cpu:"})
    (output / "vectors.npy").write_bytes(b"4321")
    with pytest.raises(ValueError, match="sha256 differs"):
        verified_output_dir(output)
    with pytest.raises(FileNotFoundError, match="not complete"):
        verified_output_file(tmp_path / "gpu_bench" / "missing", "candidates.parquet")
