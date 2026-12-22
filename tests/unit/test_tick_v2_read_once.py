"""Each file of a committed folder read once, several at a time, in order (v2-s6-m3, part B1).

The files are committed with stage 2-5's own commit_folder (tick_v2_example.commit).
"""

import threading
from pathlib import Path

import polars as pl
import pytest
from tick_v2_example import commit

from hmrec.tick_v2.read_once import (
    in_order,
    read_checked,
    read_columns,
    read_part,
    recorded_files,
)


def folder_of(tmp_path: Path, parts: int) -> Path:
    """A committed folder of `parts` parts; part i holds the one value i."""
    frames = {f"part-{i:05d}.parquet": pl.DataFrame({"value": [i]}) for i in range(parts)}
    return commit(tmp_path / "folder", frames, {"week": "T4"})


def test_the_bytes_that_are_checked_are_the_bytes_that_are_parsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = recorded_files(folder_of(tmp_path, 2))
    assert [file.path.name for file in files] == ["part-00000.parquet", "part-00001.parquet"]
    reads: list[str] = []
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: reads.append(path.name) or real(path))
    frame, size = read_part(files[1])
    assert frame["value"].to_list() == [1] and size == files[1].path.stat().st_size
    assert reads == ["part-00001.parquet"]  # one read, not one for the hash and one for the rows


def test_other_bytes_or_other_files_than_the_record_names_are_refused(tmp_path: Path) -> None:
    folder = folder_of(tmp_path, 2)
    files = recorded_files(folder)
    pl.DataFrame({"value": [7]}).write_parquet(files[0].path)
    with pytest.raises(ValueError, match=r"differ from their record \(part-00000.parquet\)"):
        read_checked(files[0])
    (folder / "part-00002.parquet").write_bytes(b"not in the record")
    with pytest.raises(ValueError, match="the files differ from their record"):
        recorded_files(folder)


def test_some_columns_of_every_part_in_the_parts_order(tmp_path: Path) -> None:
    frames = {
        f"part-{i:05d}.parquet": pl.DataFrame(
            {"key": [i, i + 10], "other": ["a", "b"], "value": [i / 2, i / 4]}
        )
        for i in range(3)
    }
    folder = commit(tmp_path / "folder", frames, {"week": "T4"})
    frame = read_columns(folder, ["value", "key"], readers=2)
    assert frame.columns == ["value", "key"]
    assert frame["key"].to_list() == [0, 10, 1, 11, 2, 12]
    assert frame["value"].to_list() == [0.0, 0.0, 0.5, 0.25, 1.0, 0.5]
    frames["part-00001.parquet"].write_parquet(folder / "part-00002.parquet")
    with pytest.raises(ValueError, match="differ from their record"):
        read_columns(folder, ["key"], readers=2)


def test_the_results_keep_the_items_order_whichever_thread_ends_first() -> None:
    # Item 0 may end only after item 2 has: with 3 readers the results still come as 0, 1, 2, 3.
    third_done = threading.Event()

    def work(item: int) -> int:
        if item == 0:
            assert third_done.wait(timeout=10)
        if item == 2:
            third_done.set()
        return item * 10

    assert list(in_order(work, range(4), readers=3)) == [0, 10, 20, 30]


def test_no_more_items_are_taken_than_the_readers_can_hold() -> None:
    taken: list[int] = []

    def items():
        for item in range(100):
            taken.append(item)
            yield item

    results = in_order(lambda item: item, items(), readers=4)
    assert next(results) == 0
    # At most readers + 1 items were taken before the first result was used: memory is bounded.
    assert len(taken) == 5
    assert list(results) == list(range(1, 100))


def test_an_error_stops_the_reading() -> None:
    def work(item: int) -> int:
        if item == 1:
            raise ValueError("item 1 is broken")
        return item

    results = in_order(work, range(50), readers=2)
    assert next(results) == 0
    with pytest.raises(ValueError, match="item 1 is broken"):
        list(results)
    with pytest.raises(ValueError, match="at least one reader"):
        list(in_order(work, [1], readers=0))
