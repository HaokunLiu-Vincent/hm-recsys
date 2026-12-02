"""The inputs of a batch job on the local disk (hmrec.local_inputs; v2-s1-m2, part C)."""

from pathlib import Path

import pytest

from hmrec.data_manifest import FileEntry, hash_file
from hmrec.local_inputs import copy_inputs, needed_inputs, read_seconds

REPO = Path(__file__).resolve().parents[2]


def entries_of(root: Path, files: dict[str, bytes]) -> list[FileEntry]:
    """Write the files below root and return their manifest entries."""
    entries = []
    for key, content in files.items():
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        size, sha256, md5 = hash_file(path)
        entries.append(FileEntry(path=key, size_bytes=size, sha256=sha256, md5=md5))
    return entries


def test_the_copy_is_checked_and_a_checked_file_is_not_copied_again(tmp_path: Path) -> None:
    source, target = tmp_path / "gcs" / "inputs", tmp_path / "local"
    files = {"data/processed/a.parquet": b"a" * 1000, "v1_r6_chain/x/D1.pt": b"model"}
    entries = entries_of(source, files)
    report = copy_inputs(source, target, entries)
    assert (report.files, report.bytes, report.copied) == (2, 1005, 2)
    assert (target / "data/processed/a.parquet").read_bytes() == files["data/processed/a.parquet"]
    assert not list(target.rglob("*.partial"))
    again = copy_inputs(source, target, entries)
    assert again.copied == 0 and again.copy_seconds == 0.0
    assert set(read_seconds(target, entries)) == set(files)


def test_a_copy_that_differs_from_its_manifest_is_refused_and_not_kept(tmp_path: Path) -> None:
    source, target = tmp_path / "gcs" / "inputs", tmp_path / "local"
    entries = entries_of(source, {"data/bootstrap/m.pt": b"weights"})
    (source / "data/bootstrap/m.pt").write_bytes(b"changed")  # same size, another sha256
    with pytest.raises(ValueError, match="sha256"):
        copy_inputs(source, target, entries)
    assert not (target / "data/bootstrap/m.pt").exists()
    assert not list(target.rglob("*.partial"))
    with pytest.raises(ValueError, match="outside the inputs"):
        copy_inputs(source, source / "local", entries)


def test_the_needed_inputs_are_the_pipelines_inputs_and_the_r6_chain_models() -> None:
    entries = needed_inputs(
        REPO / "configs" / "data_manifest.json", REPO / "configs" / "v2" / "r6_chain_manifest.json"
    )
    prefixes = {entry.path.split("/")[0] + "/" + entry.path.split("/")[1] for entry in entries}
    assert prefixes == {
        "data/processed",
        "data/bootstrap",
        "artifacts/features",
        "v1_r6_chain/835ef201ee4d",
    }
    # The 35 inputs of the copy of v2-s1-m0 and the 3 chain models of v2-s1-m1.
    assert len(entries) == 35 + 3
