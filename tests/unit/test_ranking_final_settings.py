"""Tests for v2-s4-m3's settings and walk (hmrec.ranking.final_settings, final_plan).

The committed config is loaded and its checks tried on broken copies; the walk runs over made-up
finished parts and a made-up book of the DCNv2 means (the expected decisions are worked out in
the comments).
"""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from hmrec.config import SelectionRule, load_selection_rule
from hmrec.paths import get_paths
from hmrec.ranking.dcn_search_records import SearchBook, training_run
from hmrec.ranking.dcn_search_settings import DcnConfig
from hmrec.ranking.final_plan import require_runnable, resolve
from hmrec.ranking.final_settings import load_final_settings

PROJECT = get_paths()
RULE = load_selection_rule(PROJECT.selection_rule_file)
TARGETS = ("V1", "V2", "V3", "V4")
C = (0.031, 0.032, 0.035, 0.036)


def settings():
    """The committed config."""
    return load_final_settings(PROJECT.ranking_final_file, PROJECT.project_root, RULE)


def test_the_committed_config() -> None:
    loaded = settings()
    assert len(loaded.parts) == 17 and loaded.cap_usd == 7.0
    assert loaded.parts_of("lightgbm") == ["diag-f012", "diag-f013", "seed43", "seed44"]
    assert loaded.parts_of("dcnv2")[:4] == ["cid-V1", "cid-V2", "cid-V3", "cid-V4"]
    assert loaded.dcn_config("C-attention") == DcnConfig(3, 0.0005, 3, True, True)
    assert loaded.lightgbm_runs["S2-f1-seed43"].max_trees == 600
    assert loaded.parts["catt-unit"].seeds == (42,) and loaded.parts["catt-V1"].seeds == (43, 44)
    assert loaded.sources["dcnv2"].run == "C-combined" and loaded.lock.dcn_sum_tolerance == 1e-5


def test_the_configs_checks(tmp_path: Path) -> None:
    raw = yaml.safe_load(PROJECT.ranking_final_file.read_text(encoding="utf-8"))
    raw["sources"]["blend"]["sha256"] = "0" * 64
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        load_final_settings(path, PROJECT.project_root, RULE)
    other = SelectionRule(**{**RULE.__dict__, "min_folds_better": 2})
    with pytest.raises(ValueError, match="selection_rule"):
        load_final_settings(PROJECT.ranking_final_file, PROJECT.project_root, other)


def put(book: SearchBook, run: str, weeks: tuple[float, ...]) -> None:
    """Every seed of a run at epoch 3: 1,000 queries a week."""
    for seed in (42, 43, 44):
        for target, week in zip(TARGETS, weeks, strict=True):
            book.sums[(training_run(run, seed), target, 3, "all")] = (1000, week * 1000)


def scaled(factor: float) -> tuple[float, ...]:
    """C's weeks times a factor."""
    return tuple(week * factor for week in C)


def walk(finished: set[str], book: SearchBook, lock: bool = False):
    """The walk over the committed config."""
    return resolve(settings(), finished, book, (RULE, lock))


def test_the_walk() -> None:
    loaded = settings()
    book = SearchBook()
    put(book, "C-combined", C)
    status = walk(set(), book)
    # At the start: the four LightGBM parts, the four C-id parts and C-attention's unit time.
    assert status.runnable == ("diag-f012", "diag-f013", "seed43", "seed44", "cid-V1", "cid-V2",
                               "cid-V3", "cid-V4", "catt-unit")  # fmt: skip
    with pytest.raises(ValueError, match="not runnable"):
        require_runnable(status, "catt-V2")
    done = {"catt-unit"}
    assert "catt-V2" in walk(done, book).runnable
    # Every DCNv2 part finished; C-id 0.5% above C (no), C-attention 0.8% (no): m3 goes on.
    done = set(loaded.parts_of("dcnv2")) | set(loaded.parts_of("lightgbm"))
    put(book, "C-id", scaled(1.005))
    put(book, "C-attention", scaled(1.008))
    status = walk(done, book)
    assert not status.stopped and status.runnable == ("arms",)
    assert [item.beats for item in status.checks] == [False, False]
    assert status.reported is not None and status.reported.candidate == "C-attention"
    # The lock's parts wait for arms and the lock; lock-blend for both lock parts.
    assert walk(done | {"arms"}, book).runnable == ()
    assert walk(done | {"arms"}, book, lock=True).runnable == ("lock-lgb", "lock-dcn")
    final = walk(done | {"arms", "lock-lgb", "lock-dcn"}, book, lock=True)
    assert final.runnable == ("lock-blend",)
    assert walk(done | {"arms", "lock-lgb", "lock-dcn", "lock-blend"}, book, True).is_finished


def test_an_added_run_that_beats_c_stops_m3() -> None:
    loaded = settings()
    book = SearchBook()
    put(book, "C-combined", C)
    put(book, "C-id", scaled(1.005))
    put(book, "C-attention", scaled(1.02))  # +2% in every week: it beats C
    done = set(loaded.parts_of("dcnv2")) | set(loaded.parts_of("lightgbm"))
    status = walk(done, book, lock=True)
    assert status.stopped and status.runnable == ()
    with pytest.raises(ValueError, match="stops before the lock"):
        require_runnable(status, "arms")
    assert replace(status, stopped=False).runnable == ()
