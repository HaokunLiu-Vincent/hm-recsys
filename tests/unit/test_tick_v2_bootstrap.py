"""The bootstrap state (v2-s6-m1; docs/mlops_v2.md §6.2).

A made-up bucket with a frozen state that holds a committed folder (a record <folder>.json with
each file's sha256, written by stage 2-5's commit_folder) and a step's file (a query list with its
record <stem>.json, written by o1-base's writer, tick_v2_example.write_queries). The copy keeps
every file at its place, checks it, writes the record last, and is written once.
"""

from pathlib import Path

import pytest
from tick_v2_example import bucket_root, commit, state_paths, write_queries

from hmrec.tick_v2.bootstrap import (
    BOOTSTRAP_RECORD,
    bootstrap_complete,
    build_bootstrap,
    check_bootstrap,
)
from hmrec.tick_v2.settings import FrozenEntry


def frozen_bucket(tmp_path: Path) -> list[FrozenEntry]:
    """A frozen state with a folder (chains/r6/T3) and a step's file (recall/T4/queries)."""
    frozen = state_paths(tmp_path, "s5m0-test")
    commit(frozen.state_root / "chains" / "r6" / "T3", {"T3.pt": b"weights"}, {"predicts": "T4"})
    write_queries(frozen, "T4", [2, 5, 9], 170_000_000)
    return [
        FrozenEntry("states/s5m0-test", "chains/r6/T3", False),
        FrozenEntry("states/s5m0-test", "recall/T4/queries.parquet", True),
    ]


def test_every_file_is_copied_to_its_place_and_the_record_written_last(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="hmrec.tick_v2.bootstrap")
    entries = frozen_bucket(tmp_path)
    root = bucket_root(tmp_path)
    target = root / "states" / "s6m1-rehearsal-boot"
    record = build_bootstrap(entries, root, target, {"state": "states/s6m1-rehearsal"})
    assert (target / "chains" / "r6" / "T3" / "T3.pt").read_bytes() == b"weights"
    assert (target / "chains" / "r6" / "T3.json").exists()
    assert (target / "recall" / "T4" / "queries.json").exists()
    keys = [entry["key"] for entry in record["files"]]
    assert "states/s6m1-rehearsal-boot/chains/r6/T3/T3.pt" in keys
    assert all(not key.startswith("/") for key in keys)
    assert bootstrap_complete(target) and check_bootstrap(target, root) == []
    # A line an entry (v2-s6-m3): the file and its record of the folder, then of the query list.
    lines = [message for message in caplog.messages if message.startswith("bootstrap: ")]
    assert [line.split(", ")[0] for line in lines] == [
        "bootstrap: states/s5m0-test/chains/r6/T3: 2 files",
        "bootstrap: states/s5m0-test/recall/T4/queries.parquet: 2 files",
    ]
    with pytest.raises(FileExistsError, match="written once"):
        build_bootstrap(entries, root, target, {})


def test_a_frozen_file_that_is_not_its_records_is_refused_before_any_copy(tmp_path: Path) -> None:
    entries = frozen_bucket(tmp_path)
    root = bucket_root(tmp_path)
    (root / "states" / "s5m0-test" / "chains" / "r6" / "T3" / "T3.pt").write_bytes(b"other")
    target = root / "states" / "s6m1-rehearsal-boot"
    with pytest.raises(ValueError, match="not its record's"):
        build_bootstrap(entries, root, target, {})
    assert not (target / BOOTSTRAP_RECORD).exists()


def test_a_copy_that_stopped_is_finished_by_a_rerun(tmp_path: Path) -> None:
    entries = frozen_bucket(tmp_path)
    root = bucket_root(tmp_path)
    target = root / "states" / "s6m1-rehearsal-boot"
    (target / "chains" / "r6" / "T3").mkdir(parents=True)
    (target / "chains" / "r6" / "T3" / "T3.pt").write_bytes(b"weights")
    build_bootstrap(entries, root, target, {})
    assert check_bootstrap(target, root) == []


def test_a_different_file_in_place_is_never_replaced(tmp_path: Path) -> None:
    entries = frozen_bucket(tmp_path)
    root = bucket_root(tmp_path)
    target = root / "states" / "s6m1-rehearsal-boot"
    (target / "chains" / "r6" / "T3").mkdir(parents=True)
    (target / "chains" / "r6" / "T3" / "T3.pt").write_bytes(b"something else")
    with pytest.raises(ValueError, match="nothing is replaced"):
        build_bootstrap(entries, root, target, {})
    assert (target / "chains" / "r6" / "T3" / "T3.pt").read_bytes() == b"something else"
