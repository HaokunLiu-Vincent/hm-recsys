"""The parts of the fast suite (tests/run_parts.py; v2-s6-m3): every test file runs, once."""

import importlib
from pathlib import Path

import pytest

# tests/ is on the import path through tests/conftest.py. The names are imported by text because
# the type checker looks only next to this file.
runner = importlib.import_module("run_parts")
is_lightgbm_side = importlib.import_module("suite_sides").is_lightgbm_side

FILES = sorted(Path(__file__).resolve().parent.glob("test_*.py"))


@pytest.mark.parametrize("counts", [(5, 2), (1, 1), (3, 4)])
def test_every_file_is_in_exactly_one_part_of_its_side(counts: tuple[int, int]) -> None:
    parts = runner.plan(FILES, *counts)
    assert len(parts) == sum(counts)
    assert sorted(path for part in parts for path in part.files) == FILES
    for part in parts:
        assert part.files and {is_lightgbm_side(path) for path in part.files} == {part.lightgbm}
        assert ("--lightgbm-side" in runner.command(part)) == part.lightgbm


def test_the_slowest_files_go_to_the_least_loaded_part() -> None:
    # 14.7 -> part 1; 10.3 -> part 2; 6.1 -> part 2 (10.3 < 14.7); 0.4 -> part 1 (14.7 < 16.4).
    names = (
        "test_quick.py",
        "test_weekly_driver.py",
        "test_ranking_dcn_search_job.py",
        "test_ranking_final_dcn.py",
    )
    groups = runner.balanced([Path(name) for name in names], 2)
    assert [[path.name for path in group] for group in groups] == [
        ["test_quick.py", "test_ranking_final_dcn.py"],
        ["test_ranking_dcn_search_job.py", "test_weekly_driver.py"],
    ]
    assert len(runner.balanced([Path("test_one.py")], 5)) == 1


def test_the_runner_reads_this_folder_and_its_measured_files_exist() -> None:
    assert Path(__file__).resolve().parent == runner.UNIT_TESTS
    assert set(runner.SLOW_SECONDS) <= {path.name for path in FILES}


def test_a_failing_part_fails_the_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good, bad = tmp_path / "test_good.py", tmp_path / "test_bad.py"
    good.write_text("def test_one() -> None:\n    assert True\n", encoding="utf-8")
    bad.write_text("def test_two() -> None:\n    assert 1 == 2\n", encoding="utf-8")
    empty = tmp_path / "test_empty.py"
    empty.write_text("", encoding="utf-8")
    parts = [runner.Part(path.stem, False, (path,)) for path in (good, bad, empty)]
    # A part that collects no test fails too (pytest's status 5).
    assert runner.run(parts) == ["test_bad", "test_empty"]
    printed = capsys.readouterr().out
    assert "assert 1 == 2" in printed and "test_good: 1 passed" in printed
