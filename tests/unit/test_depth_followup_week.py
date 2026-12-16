"""The copy of a source folder of v2-s5-m3 (hmrec.depth_followup.week.copy_folder; §5.16).

A source folder of a frozen state is copied with its files and every field of its record (its
readers read them: R4's source's n_articles), plus where it came from; the copy's files have the
source record's sha256. The first control-check job stopped because a copy's record held no
n_articles (docs/decisions.md, 2026-12-17).
"""

from pathlib import Path

import pytest

from hmrec.depth_followup.week import copy_folder, state_key
from hmrec.r6_search.records import commit_folder, output_record, verified_folder


def source_folder(tmp_path: Path, fields: dict[str, object]) -> Path:
    staged = tmp_path / "staged-source"
    staged.mkdir()
    (staged / "seeds.parquet").write_bytes(b"seeds")
    (staged / "neighbors.parquet").write_bytes(b"neighbors")
    source = tmp_path / "states" / "s4m0-ranking" / "prerank" / "V4" / "r4_source"
    commit_folder(staged, source, fields)
    return source


def test_the_copy_keeps_the_records_fields_and_says_where_it_came_from(tmp_path: Path) -> None:
    source = source_folder(tmp_path, {"fold": "V4", "n_articles": 105542, "run_id": "m0-run"})
    staged = tmp_path / "staged-copy"
    staged.mkdir()
    target = tmp_path / "states" / "s5m3-depth" / "prerank" / "V4" / "r4_source"
    key = state_key(tmp_path / "states" / "s4m0-ranking", source)
    assert key == "states/s4m0-ranking/prerank/V4/r4_source"
    copy_folder(source, target, staged, (key, "m3-run"))
    copied = output_record(verified_folder(target))
    assert copied["n_articles"] == 105542 and copied["run_id"] == "m0-run"
    assert copied["copied_from"] == key and copied["copied_by_run"] == "m3-run"
    assert copied["files"] == output_record(source)["files"]
    assert (target / "seeds.parquet").read_bytes() == b"seeds"


def test_a_source_with_a_subfolder_or_a_copy_field_is_refused(tmp_path: Path) -> None:
    source = source_folder(tmp_path, {"fold": "V4", "copied_from": "elsewhere"})
    staged = tmp_path / "staged-copy"
    staged.mkdir()
    with pytest.raises(ValueError, match="already names"):
        copy_folder(source, tmp_path / "target", staged, ("states/x/y", "m3-run"))
    other = tmp_path / "other"
    other.mkdir()
    (other / "sub").mkdir()
    (other.parent / "other.json").write_text('{"files": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="files only"):
        copy_folder(other, tmp_path / "target2", staged, ("states/x/z", "m3-run"))
