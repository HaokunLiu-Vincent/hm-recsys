"""Part C's steps, the resume of a chain and the check's counts (hmrec.frozen_candidates).

Hand-made outputs in a temporary state: a chain resumes from its last committed week and only
from a prefix of its weeks; the model that predicts a week is the one updated on the week before
and must say so; an output without its record stops a week's step. A copied D week is part A's
second run's parts cut at the locked quota. The check's counts are computed by hand on frames of
a few rows.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import polars as pl
import pytest

from hmrec.data.folds import load_fold_manifest
from hmrec.frozen_candidates.chains import chain_start
from hmrec.frozen_candidates.check import channel_summary, files_status, union_counts
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.lock import ChainModel, LockDepth, RecallLock
from hmrec.frozen_candidates.settings import load_frozen_settings
from hmrec.frozen_candidates.steps import (
    R5_FACTORS_STEP,
    R12_VECTORS_STEP,
    model_name,
    predicted_week,
    trained_week,
    week_model,
    week_steps,
)
from hmrec.frozen_candidates.week import (
    copied_queries_step,
    copy_step,
    require_week,
    step_is_done,
)
from hmrec.locks import file_sha256
from hmrec.paths import (
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    get_paths,
    recall_diagnosis_paths,
)
from hmrec.r6_search.records import commit_folder, output_record
from hmrec.recall.r2_repurchase import REP_SPEC
from hmrec.recall.twotower.infer import TWOTOWER_SPEC
from hmrec.recall_search.records import write_record
from hmrec.run_records import RunStamp
from hmrec.union_search.parts import AlignedPartWriter, part_files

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
    with_r5 = RecallLock(1000, {"r5_wals": 100, "r6_twotower": 900}, {}, {}, "s", {})
    assert week_steps(with_r5)[2] == R5_FACTORS_STEP
    assert week_steps(with_r5, copied=True) == ["queries", "r5_wals", "r6_twotower"]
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
    assert require_week(run, "D4").name == "D4"  # a copied week
    for week in ("D0", "T1"):
        with pytest.raises((KeyError, ValueError)):
            require_week(run, week)
    assert not step_is_done(run, "F1", "r1_popularity")
    output = run.paths.search_week_dir("F1") / "r1_popularity"
    output.mkdir(parents=True)
    (output / "part-00000.parquet").write_bytes(b"half")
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
    # Two nested depths: {a 1, b 1} and {a 2, b 2}. Channel a: query 1: 10@1, 11@2; channel
    # b: query 1: 11@1, 12@2; query 2: 13@1. Depth 1: (1, 10), (1, 11), (2, 13) = 3 pairs; depth
    # 2 adds (1, 12) only, as (1, 11) is in both channels: 4 pairs.
    a = pl.DataFrame({"query_id": [1, 1], "article_idx": [10, 11], "rank": [1, 2]})
    b = pl.DataFrame({"query_id": [1, 1, 2], "article_idx": [11, 12, 13], "rank": [1, 2, 1]})
    depths = [LockDepth(2, {"a": 1, "b": 1}), LockDepth(4, {"a": 2, "b": 2})]
    assert union_counts({"a": a.lazy(), "b": b.lazy()}, depths).tolist() == [3, 4]
    assert files_status({"a": "1"}, {"a": "1"}) == "ok"
    assert files_status({"a": "1"}, {"a": "2"}) == "differs"


def candidates(spec_channel: str, rows: list[tuple[int, int]]) -> pl.DataFrame:
    """A channel's valid rows from (query, article), ranked in the order given per query."""
    frame = pl.DataFrame(
        {"query_id": [q for q, _ in rows], "article_idx": [a for _, a in rows]},
        schema={"query_id": pl.Int32, "article_idx": pl.Int32},
    )
    frame = frame.with_columns(
        pl.lit(spec_channel).alias("channel"),
        (pl.int_range(pl.len()).over("query_id") + 1).cast(pl.Int32).alias("rank"),
    )
    # Scores fall with the rank, so the order is (score DESC, article_idx ASC).
    return frame.with_columns((100.0 - pl.col("rank")).cast(pl.Float32).alias("score"))


def test_a_copied_week_is_the_second_runs_parts_cut_at_the_quota(tmp_path: Path) -> None:
    bucket = tmp_path / "bucket"
    environment = {
        PIPELINE_INPUTS_ROOT_VARIABLE: str(bucket / "inputs"),
        PIPELINE_STATE_ROOT_VARIABLE: str(bucket / "states" / "s2m3-candidates"),
    }
    paths = recall_diagnosis_paths(PATHS, environment)
    stage2 = replace(paths, state_root=paths.other_state_root("states/s2m0-recall"))
    ceiling = replace(paths, state_root=paths.other_state_root("scratch/s2m3-ceiling"))
    # The stage-2 query list of D1 with its record: queries 11, 12, 13 (chunks of 2).
    queries = pl.DataFrame({"query_id": [13, 11, 12], "customer_idx": [3, 1, 2]},
                           schema={"query_id": pl.Int32, "customer_idx": pl.Int32})  # fmt: skip
    stage2.diagnosis_queries_file("D1").parent.mkdir(parents=True)
    queries.write_parquet(stage2.diagnosis_queries_file("D1"))
    write_record(stage2.diagnosis_record_file("D1", "queries"),
                 {"sha256": file_sha256(stage2.diagnosis_queries_file("D1"))})  # fmt: skip
    # The second run's R6 at depth 4 and R2 at depth 3 (R2 has one row for query 12).
    deep = {
        "r6_twotower": (TWOTOWER_SPEC, 4, [(q, a) for q in (11, 12, 13) for a in (5, 6, 7, 8)]),
        "r2_repurchase": (REP_SPEC, 3, [(11, 1), (11, 2), (11, 3), (12, 4)]),
    }
    ids = np.array([11, 12, 13], dtype=np.int32)
    for channel, (spec, depth, rows) in deep.items():
        staged = tmp_path / "staged" / channel
        writer = AlignedPartWriter(ids, 2, staged, spec, depth)
        writer.add(candidates(spec.channel, rows))
        writer.close()
        commit_folder(staged, ceiling.ceiling_channel_dir("D1", channel), {"channel": channel})
    recall_lock = RecallLock(
        5, {"r2_repurchase": 2, "r6_twotower": 3}, {}, {}, "states/s2m0-recall", {},
        ceiling_state="scratch/s2m3-ceiling",
    )  # fmt: skip
    run = cast(FrozenRun, SimpleNamespace(
        paths=paths, stage2=stage2, manifest=MANIFEST, lock=recall_lock, run_id="test",
        settings=replace(SETTINGS, query_chunk_size=2), stamp=RunStamp("abc", False),
    ))  # fmt: skip
    fold = MANIFEST.get("D1")
    (tmp_path / "steps").mkdir()
    listed = copied_queries_step(run, fold, tmp_path / "steps")
    assert pl.read_parquet(listed.output)["query_id"].to_list() == [11, 12, 13]
    write_record(paths.diagnosis_record_file("D1", "queries"),
                 {"sha256": file_sha256(listed.output)})  # fmt: skip
    for channel, quota in recall_lock.quotas.items():
        output = copy_step(run, fold, channel, tmp_path / "steps")
        parts = part_files(output.output)
        assert len(parts) == 2 and output.quota == quota
        copied = pl.concat([pl.read_parquet(part) for part in parts])
        source = pl.concat([pl.read_parquet(part) for part in
                            part_files(ceiling.ceiling_channel_dir("D1", channel))])  # fmt: skip
        assert copied.equals(source.filter(pl.col("rank") <= quota))
        assert output_record(output.output)["quota"] == quota
    assert step_is_done(run, "D1", "r6_twotower")
