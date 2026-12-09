"""Tests for the lock of the ranker (hmrec.ranking.final_lock; v2-s4-m3).

A made-up repository root holds every table and record the lock reads (results/v2_s4_m1, _m2,
_m3, the ranker lock and the blend's config copied from the repository), with values chosen so
that the decision is known: S2-f1 at 600 trees 0.0340 a week on 1,000 queries, the blends 0.0346
(+1.76%, in every week), C 0.0336 and the added runs below C. Nothing reads a real label.
"""

import csv
import json
import shutil
from pathlib import Path

import pytest

from hmrec.config import load_selection_rule
from hmrec.paths import get_paths
from hmrec.ranking.dcn_search_settings import load_dcn_search_settings
from hmrec.ranking.final_lock import build_lock, lock_model, read_lock, write_lock
from hmrec.ranking.final_settings import load_final_settings

PROJECT = get_paths()
RULE = load_selection_rule(PROJECT.selection_rule_file)
TARGETS = ("V1", "V2", "V3", "V4")
SLICES = ("all", "no_history", "new_article")
SUM_COLUMNS = ("run", "target", "point", "slice", "queries", "ap_sum")


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    """A CSV table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def sums(run: str, point: int, value: float) -> list[dict[str, str]]:
    """Sums rows of a run at a point: the value in every week and slice, 1,000 queries."""
    return [{"run": run, "target": target, "point": str(point), "slice": name,
             "queries": "1000", "ap_sum": repr(value * 1000)}
            for target in TARGETS for name in SLICES]  # fmt: skip


def fake_root(tmp_path: Path, added: float = 0.0335) -> Path:
    """A repository root with the files the lock reads (see the module docstring)."""
    root = tmp_path / "repo"
    for name in ("configs/locks/ranker.lock.yaml", "configs/v2/ranking.yaml"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(PROJECT.project_root / name, root / name)
    results = root / "results"
    for target in TARGETS:
        record = {"features": ["a", "b"], "config": {"learning_rate": 0.05, "num_leaves": 31,
                                                     "min_data_in_leaf": 500, "negatives": 40,
                                                     "groups": ["f0", "f1"]},
                  "files": {"model.txt": f"{target}-lgb-sha"}}  # fmt: skip
        path = results / f"v2_s4_m1/state_records/s4m1-lgb/ranking_search/S2-f1/{target}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record), encoding="utf-8")
    write_csv(results / "v2_s4_m1/search_sums_S2-f1.csv", SUM_COLUMNS, sums("S2-f1", 600, 0.034))
    for seed, value in ((43, 0.0341), (44, 0.0339)):
        write_csv(results / f"v2_s4_m3/search_sums_seed{seed}.csv", SUM_COLUMNS,
                  sums(f"S2-f1-seed{seed}", 600, value))  # fmt: skip
    write_csv(results / "v2_s4_m1/search_timing_S2-f1.csv", ("run", "point", "cost_usd"),
              [{"run": "S2-f1", "point": "600", "cost_usd": "0.06"}])  # fmt: skip
    for target in TARGETS:
        rows = [row for seed in (42, 43, 44) for row in sums(f"C-combined-seed{seed}", 3, 0.0336)
                if row["target"] == target]  # fmt: skip
        write_csv(results / f"v2_s4_m2/dcn_search_sums_c-{target}.csv", SUM_COLUMNS, rows)
        write_csv(results / f"v2_s4_m2/dcn_search_models_c-{target}.csv",
                  ("run", "target", "folder", "file", "sha256", "bytes"),
                  [{"run": "C-combined-seed42", "target": target, "file": "model.pt",
                    "folder": f"ranking_dcn_search/C-combined-seed42/{target}",
                    "sha256": f"{target}-dcn-sha", "bytes": "1"}])  # fmt: skip
        write_csv(results / f"v2_s4_m2/dcn_search_timing_c-{target}.csv",
                  ("run", "epoch", "cost_usd"),
                  [{"run": f"C-combined-seed{seed}", "epoch": "3", "cost_usd": "0.08"}
                   for seed in (42, 43, 44)])  # fmt: skip
    write_csv(results / "v2_s4_m2/dcn_search_sums_blends.csv", SUM_COLUMNS,
              [row for seed in (42, 43, 44) for row in sums(f"blend-C-combined-seed{seed}", 0,
                                                            0.0346)])  # fmt: skip
    settings = load_final_settings(PROJECT.ranking_final_file, PROJECT.project_root, RULE)
    for part in settings.parts_of("dcnv2"):
        run = settings.part(part).runs[0]
        write_csv(results / f"v2_s4_m3/dcn_search_sums_{part}.csv", SUM_COLUMNS,
                  [row for seed in settings.part(part).seeds
                   for row in sums(f"{run}-seed{seed}", 3, added)
                   if row["target"] in settings.part(part).targets])  # fmt: skip
    return root


def built(root: Path) -> dict:
    """The lock of a fake root."""
    settings = load_final_settings(PROJECT.ranking_final_file, PROJECT.project_root, RULE)
    phase_b = load_dcn_search_settings(PROJECT.ranking_dcn_search_file, PROJECT.project_root, RULE)
    return build_lock(root, settings, phase_b, RULE)


def test_the_lock_from_committed_tables(tmp_path: Path) -> None:
    root = fake_root(tmp_path)
    lock = built(root)
    # The blends' mean 0.0346 against S2-f1's 0.0340: +1.76% in every week, so the blend serves.
    assert lock["serve"] == "blend" and lock["decision"]["weeks_higher"] == 4
    assert lock["decision"]["relative_difference"] == pytest.approx(0.0006 / 0.034)
    assert lock["measured"]["lightgbm"]["spread"]["absolute"] == pytest.approx(0.0002)
    assert lock["measured"]["dcnv2"]["mean"]["pooled"] == pytest.approx(0.0336)
    assert lock["lightgbm"]["trees"] == 600 and lock["dcnv2"]["training"]["epochs"] == 3
    assert lock_model(lock, "dcnv2", "V2") == (
        "states/s4m2-dcn/ranking_dcn_search/C-combined-seed42/V2/model.pt",
        "V2-dcn-sha",
    )
    assert (
        lock_model(lock, "lightgbm", "V1")[0] == "states/s4m1-lgb/ranking_search/S2-f1/V1/model.txt"
    )
    assert lock["cost_per_week_usd"]["blend"] == pytest.approx(0.14)
    assert lock["added_runs"]["C-id"]["beats_c"] is False
    assert all(not source["path"].startswith("/") for source in lock["sources"])
    # Written once; read again with every source checked.
    path = root / "configs/v2/rank.lock.yaml"
    write_lock(path, lock)
    with pytest.raises(FileExistsError, match="written once"):
        write_lock(path, lock)
    assert read_lock(root, path)["serve"] == "blend"
    (root / "results/v2_s4_m1/search_sums_S2-f1.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed since the lock was written"):
        read_lock(root, path)


def test_no_lock_if_an_added_run_beats_c(tmp_path: Path) -> None:
    root = fake_root(tmp_path, added=0.0345)  # +2.7% over C in every week
    with pytest.raises(ValueError, match="beats C"):
        built(root)
