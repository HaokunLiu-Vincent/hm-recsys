"""Part C's steps, the resume of a chain and the check's counts (hmrec.frozen_candidates).

Hand-made outputs in a temporary state: a chain resumes from its last committed week and only
from a prefix of its weeks; the model that predicts a week is the one updated on the week before
and must say so; an output without its record stops a week's step. The check's counts are
computed by hand on frames of a few rows.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import polars as pl
import pytest

from hmrec.data.folds import load_fold_manifest
from hmrec.frozen_candidates.chains import chain_start
from hmrec.frozen_candidates.check import channel_summary, files_status, union_pairs
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.lock import ChainModel, RecallLock
from hmrec.frozen_candidates.settings import load_frozen_settings
from hmrec.frozen_candidates.steps import (
    R12_VECTORS_STEP,
    model_name,
    predicted_week,
    trained_week,
    week_model,
    week_steps,
)
from hmrec.frozen_candidates.week import require_week, step_is_done
from hmrec.locks import file_sha256
from hmrec.paths import (
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    get_paths,
    recall_diagnosis_paths,
)
from hmrec.r6_search.records import commit_folder

PATHS = get_paths()
MANIFEST = load_fold_manifest(PATHS.fold_manifest_file)
SETTINGS = load_frozen_settings(PATHS.frozen_candidates_config_file)


def lock(with_r12: bool, start_sha256: str = "") -> RecallLock:
    """A lock of R1, R6 (and R12) whose chains start from start.pt."""
    quotas = {"r1_popularity": 200, "r6_twotower": 500}
    chains = {"r6": ChainModel("r6", "h50@2", "", "", "search/D4/m/start.pt", start_sha256, {})}
    if with_r12:
        quotas["r12_sequential"] = 300
        chains["r12"] = ChainModel("r12", "g@5", "", "", "search/D4/n/start.pt", start_sha256, {})
    return RecallLock(1000, quotas, {}, chains, "states/s2m0-recall", {})


def fake_run(tmp_path: Path, recall_lock: RecallLock) -> FrozenRun:
    """The parts of a FrozenRun the steps read: paths, the stage-2 paths, settings, manifest."""
    environment = {
        PIPELINE_INPUTS_ROOT_VARIABLE: str(tmp_path / "inputs"),
        PIPELINE_STATE_ROOT_VARIABLE: str(tmp_path / "state"),
    }
    paths = recall_diagnosis_paths(PATHS, environment)
    stage2 = replace(paths, state_root=tmp_path / "stage2")
    run = SimpleNamespace(
        paths=paths, stage2=stage2, settings=SETTINGS, manifest=MANIFEST, lock=recall_lock
    )
    return cast(FrozenRun, run)


def commit_model(run: FrozenRun, chain: str, week: str, predicts: str) -> str:
    """Commit a model folder of the chain for `week`; returns the model's sha256."""
    staged = run.paths.state_root / "staged" / f"{chain}-{week}"
    staged.mkdir(parents=True)
    (staged / model_name(week)).write_bytes(f"{chain} {week}".encode())
    record = commit_folder(staged, run.paths.chain_model_dir(chain, week), {"predicts": predicts})
    return str(record["files"][model_name(week)])


def test_the_steps_and_the_weeks_around_a_week() -> None:
    assert week_steps(lock(False)) == ["queries", "r6v2_vectors", "r1_popularity", "r6_twotower"]
    assert week_steps(lock(True))[2] == R12_VECTORS_STEP
    assert predicted_week(MANIFEST, "V3") == "V4" and trained_week(MANIFEST, "F1") == "D4"


def test_a_chain_starts_from_the_lock_and_resumes_from_its_last_week(tmp_path: Path) -> None:
    start = tmp_path / "stage2" / "search" / "D4" / "m" / "start.pt"
    start.parent.mkdir(parents=True)
    start.write_bytes(b"the model that predicts D4")
    run = fake_run(tmp_path, lock(False, file_sha256(start)))
    first = chain_start(run, run.lock.chains["r6"])
    assert first.model_file == start and first.from_lock and len(first.weeks) == 8
    assert first.weeks[0] == "D4"
    commit_model(run, "r6", "D4", "F1")
    sha_f1 = commit_model(run, "r6", "F1", "F2")
    resumed = chain_start(run, run.lock.chains["r6"])
    assert resumed.sha256 == sha_f1 and not resumed.from_lock
    assert resumed.weeks == ("F2", "F3", "F4", "V1", "V2", "V3")
    assert week_model(run, "r6", "F2") == (run.paths.chain_model_dir("r6", "F1") / "F1.pt", sha_f1)


def test_a_wrong_start_or_a_gap_stops_the_chain(tmp_path: Path) -> None:
    start = tmp_path / "stage2" / "search" / "D4" / "m" / "start.pt"
    start.parent.mkdir(parents=True)
    start.write_bytes(b"another model")
    run = fake_run(tmp_path, lock(False, "0" * 64))
    with pytest.raises(ValueError):
        chain_start(run, run.lock.chains["r6"])
    commit_model(run, "r6", "F1", "F2")  # F1 without D4: not a prefix of the weeks
    with pytest.raises(ValueError):
        chain_start(run, run.lock.chains["r6"])


def test_the_model_of_a_week_must_predict_it(tmp_path: Path) -> None:
    run = fake_run(tmp_path, lock(False))
    commit_model(run, "r6", "F1", "F3")
    with pytest.raises(ValueError, match="predicts F3"):
        week_model(run, "r6", "F2")


def test_a_week_step_without_its_record_stops(tmp_path: Path) -> None:
    run = fake_run(tmp_path, lock(False))
    assert require_week(run, "V4").name == "V4"
    for week in ("D4", "T1"):
        with pytest.raises(ValueError):
            require_week(run, week)
    assert not step_is_done(run, "F1", "r1_popularity")
    output = run.paths.search_output_file("F1", "r1_popularity")
    output.parent.mkdir(parents=True)
    output.write_bytes(b"half")
    with pytest.raises(FileExistsError):
        step_is_done(run, "F1", "r1_popularity")
    run.paths.search_record_file("F1", "r1_popularity").write_text("{}")
    assert step_is_done(run, "F1", "r1_popularity")


def test_the_checks_counts_by_hand() -> None:
    # Queries 1, 2, 3 of the week; a channel with 2 rows for query 1, 1 for query 4 (outside).
    queries = pl.DataFrame({"query_id": [1, 2, 3]})
    channel = pl.DataFrame({"query_id": [1, 1, 4], "article_idx": [10, 11, 10]})
    summary = channel_summary(channel, queries)
    assert (summary.rows, summary.queries_with_rows, summary.longest_list) == (3, 2, 2)
    assert summary.outside_queries == 1
    other = pl.DataFrame({"query_id": [1, 2], "article_idx": [11, 12]})
    # (1, 10), (1, 11), (4, 10) and (2, 12): (1, 11) is in both.
    assert union_pairs([channel.lazy(), other.lazy()]) == 4
    assert files_status({"a": "1"}, {"a": "1"}) == "ok"
    assert files_status({"a": "1"}, {"a": "2"}) == "differs"
