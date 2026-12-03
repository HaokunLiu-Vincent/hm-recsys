"""The rows of the inputs benchmark (hmrec.gpu_compute.inputs_bench; v2-s1-m2, part C).

The loading of the shared tables is replaced by a function that does nothing, so the
tests need no data: they check what a row holds. The path of the inputs is never written,
because on a job it is the mount of the bucket, whose name no tracked record may hold
(found in the first copy of the table, 2026-12-03).
"""

from pathlib import Path

import pytest

from hmrec.config import PreprocessConfig
from hmrec.data_manifest import FileEntry
from hmrec.gpu_compute import inputs_bench
from hmrec.gpu_compute.inputs_bench import file_rows, load_tables_row
from hmrec.paths import RecallDiagnosisPaths, get_paths, recall_diagnosis_paths

ENTRIES = (
    FileEntry(path="data/processed/a.parquet", size_bytes=10, sha256="0" * 64, md5="0" * 32),
    FileEntry(path="data/processed/b.parquet", size_bytes=20, sha256="1" * 64, md5="1" * 32),
)


def test_one_row_per_file_with_its_size() -> None:
    rows = file_rows("read-mount", {"data/processed/a.parquet": 0.5}, ENTRIES)
    assert rows == [
        {
            "what": "read-mount",
            "file": "data/processed/a.parquet",
            "bytes": "10",
            "seconds": "0.5",
            "detail": "",
        }
    ]


def test_the_load_row_names_its_source_in_words_never_the_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[Path] = []

    def fake_load(paths: RecallDiagnosisPaths, _preprocess: PreprocessConfig) -> None:
        loaded.append(paths.inputs_root)

    monkeypatch.setattr(inputs_bench, "load_shared_tables", fake_load)
    mount = Path("/gcs/a-private-bucket-name/inputs")
    environment = {
        "HMREC_PIPELINE_INPUTS_ROOT": str(mount),
        "HMREC_PIPELINE_STATE_ROOT": "/gcs/a-private-bucket-name/scratch/x",
    }
    paths = recall_diagnosis_paths(get_paths(), environment)
    row = load_tables_row(
        "load-tables-mount", paths, PreprocessConfig.__new__(PreprocessConfig), "the mount"
    )
    assert loaded == [mount]
    assert row["what"] == "load-tables-mount" and row["detail"] == "the mount"
    assert "a-private-bucket-name" not in "".join(row.values())
    assert float(row["seconds"]) >= 0.0
