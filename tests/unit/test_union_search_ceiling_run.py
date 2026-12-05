"""Part A's second run end to end on a tiny workspace (hmrec.union_search; v2-s2-m3).

The workspace of tests/unit/test_union_search_run.py (4 customers, 8 articles, D1 and D2: the
frozen files of v2-s1-m1, random R6 vectors, stand-ins of the searched files) with random R12
vectors and the taxonomy and departments of tests/unit/test_frozen_candidates_run.py. The run
uses a ceiling of 8 (every article), chunks of 2 queries, steps of 2 and R2 and R3 whole at 2.

What is checked against an independent computation:
    - R1-R5 generated chunk by chunk equal v1's frozen files of the same week in their first
      rows (the prefix check reports 0 differing queries): the chunked generation changes no
      candidate. (R6's and the searched files are stand-ins here, so they differ.)
    - Table 1's pooled recall@K of every channel equals a direct polars computation from the
      channel's whole parts and the label sets.
    - The union's material counted chunk by chunk equals the first run's material from a
      week's whole pairs (allocate.week_material over build_week_pairs of the same files).
    - Table 2's channel alone has its RRF Recall@top equal to its recall@top of Table 1.
Every label read is recorded first, with the second run's purpose. The new code adds no date
filter: the channels read the history through their own code, whose poison-row tests are their
own (test_recall_r*.py, test_recall_v2_*.py).
"""

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_frozen_candidates_run import write_tables
from test_r6_search_run import FOLDS, freeze_stage2, stand_in, write_two_tower_tables
from test_recall_diagnosis_generate import RUNTIME, STAMP
from test_union_search_run import SEARCHED, add_vectors, tiny_settings
from weekly_example import build_workspace

from hmrec.config import load_base_config, load_preprocess_config
from hmrec.csv_records import read_rows
from hmrec.data.folds import load_fold_manifest
from hmrec.eval.label_access import CEILING_LABELS_PURPOSE, LABEL_ACCESS_COLUMNS
from hmrec.paths import (
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    recall_diagnosis_paths,
)
from hmrec.r6_search.records import commit_folder, part_table_file, verified_folder
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_search.measure import WeekLabels
from hmrec.recall_v2.sequential.infer import save_sequence_vectors
from hmrec.union_search.allocate import channel_bands, week_material
from hmrec.union_search.ceiling_context import CeilingRun
from hmrec.union_search.ceiling_generate import generate_step
from hmrec.union_search.ceiling_measure import ceiling_answers, measure_week
from hmrec.union_search.ceiling_run import run_ceiling_tables
from hmrec.union_search.ceiling_settings import (
    CeilingChannel,
    allocation_settings,
    load_ceiling_settings,
    week_steps,
)
from hmrec.union_search.material import load_material
from hmrec.union_search.pairs import build_week_pairs
from hmrec.union_search.parts import part_files
from hmrec.union_search.settings import load_union_settings
from hmrec.v2_runtime import with_v2_runtime
from hmrec.vectors import UserItemVectors

CEILING, CHUNK, K_GRID = 8, 2, (1, 2, 4, 6, 8)
V1_CHANNELS = ("r1_popularity", "r2_repurchase", "r3_sibling", "r4_itemcf", "r5_wals")


def add_r12_vectors(stage2, fold: str, run_id: str) -> None:  # noqa: ANN001  (the stage-2 paths)
    """Random R12 vectors of the week's customers but the first (no history) and every article."""
    customers = np.sort(read_week_queries(stage2, fold)["customer_idx"].unique().to_numpy())[1:]
    rng = np.random.default_rng(10 + len(fold))
    vectors = UserItemVectors(
        customers.astype(np.int32), rng.normal(size=(customers.size, 4)).astype(np.float32),
        np.arange(8, dtype=np.int32), rng.normal(size=(8, 4)).astype(np.float32),
    )  # fmt: skip
    staged = stage2.search_staging_dir(run_id) / f"r12-{fold}"
    save_sequence_vectors(vectors, staged / "files", fold)
    commit_folder(staged / "files", stage2.search_week_dir(fold) / "r12_vectors", {"fold": fold})


def tiny_ceiling(loaded, local: Path):  # noqa: ANN001, ANN201  (CeilingSettings)
    """The committed settings at a ceiling of 8 with tiny chunks, budgets and checks."""
    channels = tuple(
        CeilingChannel(
            item.channel,
            item.how,
            item.vectors,
            replace(item.compare, max_cutoff=min(item.compare_max, CEILING)),
            min(item.compare_max, CEILING),
        )  # fmt: skip
        for item in loaded.channels
    )
    return replace(
        loaded, folds=FOLDS, ceiling=CEILING, query_chunk_size=CHUNK, k_grid=K_GRID, map_k=2,
        channels=channels, whole={"r2_repurchase": 2, "r3_sibling": 2}, stop_above=10,
        budgets=(4, 6, 8, 10), decided_budgets=(6, 8), single_budgets=(4, 6),
        check_values={"r6_twotower": (4, 0.0)}, refit_depths=(4, 8), local_folder=str(local),
    )  # fmt: skip


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CeilingRun:
    repo = build_workspace(tmp_path / "repo")
    preprocess = load_preprocess_config(repo.preprocess_config_file)
    write_two_tower_tables(repo, preprocess)
    bucket = tmp_path / "gcs" / "v2-bucket"
    (bucket / "inputs").mkdir(parents=True)
    repo.data_root.rename(bucket / "inputs" / "data")
    environment = {
        PIPELINE_INPUTS_ROOT_VARIABLE: str(bucket / "inputs"),
        PIPELINE_STATE_ROOT_VARIABLE: str(bucket / "scratch" / "s2m3-ceiling"),
    }
    paths = recall_diagnosis_paths(repo, environment)
    write_tables(paths, bucket)
    base = with_v2_runtime(load_base_config(paths.base_config_file), RUNTIME)
    union = replace(
        tiny_settings(load_union_settings(paths.union_search_config_file), tmp_path / "u"),
        rrf_top=4,
    )
    ceiling = tiny_ceiling(load_ceiling_settings(paths.union_ceiling_config_file), tmp_path / "c")
    stage2 = replace(paths, state_root=paths.other_state_root(ceiling.stage2_state))
    freeze_stage2(stage2, base, preprocess, monkeypatch)
    for fold in FOLDS:
        for name in (*SEARCHED, "r6_twotower.v2_1000"):
            stand_in(stage2, fold, name)
        add_vectors(stage2, fold, "setup")
        add_r12_vectors(stage2, fold, "setup")
    return CeilingRun(
        paths=paths, stage2=stage2, base=base, runtime=RUNTIME, preprocess=preprocess,
        union=union, ceiling=ceiling, allocation=allocation_settings(union, ceiling),
        manifest=load_fold_manifest(paths.fold_manifest_file), stamp=STAMP,
        run_id="test-run", script="v2_ceiling_test.py",
    )  # fmt: skip


def whole_channel(run: CeilingRun, fold: str, channel: str) -> pl.DataFrame:
    """A channel's parts of a week as one table (the test only: the run never does this)."""
    return pl.concat([pl.read_parquet(part) for part in part_files(
        verified_folder(run.paths.ceiling_channel_dir(fold, channel)))])  # fmt: skip


def direct_recall(candidates: pl.DataFrame, labels: WeekLabels, k: int) -> float:
    """Sum over the week's queries of (labels at rank <= k) / |L(q)|, by polars."""
    answers = pl.DataFrame({
        "query_id": labels.label_query,
        "article_idx": (labels.label_keys & 0xFFFFFFFF).astype(np.int32),
    })  # fmt: skip
    sizes = answers.group_by("query_id").len()
    hits = (
        candidates.filter(pl.col("rank") <= k)
        .join(answers, on=["query_id", "article_idx"])
        .group_by("query_id").len().rename({"len": "hits"})
        .join(sizes, on="query_id")
    )  # fmt: skip
    return float((hits["hits"] / hits["len"]).sum())


def test_generation_measures_and_tables(run: CeilingRun) -> None:
    for fold in FOLDS:
        for step in week_steps(run.ceiling):
            if step == "measure":
                assert measure_week(run, fold)
            else:
                assert generate_step(run, fold, step) is not None
    assert generate_step(run, "D1", "r6_twotower") is None  # committed: skipped
    assert not measure_week(run, "D1")
    check_generation(run)
    labels = {fold: ceiling_answers(replace(run, run_id="check"), fold, "check") for fold in FOLDS}
    check_material(run, labels)
    check_gate_stops(run)
    run_ceiling_tables(run)
    check_tables(run, labels)


def check_gate_stops(run: CeilingRun) -> None:
    """A check value off by more than its rounding stops the tables before the allocation.

    R1 is not exempt: a wrong expected value stops the run after Table 1 and the checks are
    written, and nothing of the union is. (On a copy of the state: the real run follows.)
    """
    copy = run.paths.state_root.parent / "gate-copy"
    shutil.copytree(run.paths.state_root, copy)
    gated = replace(
        run,
        paths=replace(run.paths, state_root=copy),
        ceiling=replace(run.ceiling, check_values={"r1_popularity": (4, 0.9999)}),
    )
    with pytest.raises(RuntimeError, match="check value of r1_popularity"):
        run_ceiling_tables(gated)
    assert gated.paths.diagnosis_table_file("channel_checks").exists()
    assert gated.paths.diagnosis_table_file("ceiling_refit").exists()
    assert not gated.paths.diagnosis_table_file("ceiling_curve").exists()


def check_generation(run: CeilingRun) -> None:
    """Every channel has one part per chunk; R1-R5 equal their frozen files in the first rows."""
    for fold in FOLDS:
        queries = read_week_queries(run.stage2, fold).height
        rows = {
            row["channel"]: row
            for row in read_rows(
                part_table_file(run.paths, "ceiling_generation", fold),
                tuple(pl.read_csv(part_table_file(run.paths, "ceiling_generation", fold)).columns),
            )
        }
        for channel in run.ceiling.channel_names:
            folder = run.paths.ceiling_channel_dir(fold, channel)
            assert len(part_files(folder)) == -(-queries // CHUNK)
            assert int(rows[channel]["max_rows"]) <= CEILING
        for channel in V1_CHANNELS:
            assert rows[channel]["queries_differing"] == "0", (fold, channel)
            assert rows[channel]["old_rows"] == rows[channel]["old_rows_kept"], (fold, channel)
        assert rows["r12_sequential"]["pool"] == "active"


def check_material(run: CeilingRun, labels: dict[str, WeekLabels]) -> None:
    """The chunked material equals the first run's material from the week's whole pairs."""
    bands = channel_bands(run.allocation)
    for fold in FOLDS:
        chunked = load_material(verified_folder(run.paths.ceiling_material_dir(fold)), fold, bands)
        files = {}
        for channel in run.ceiling.channel_names:
            file = run.paths.state_root.parent / f"whole-{fold}-{channel}.parquet"
            whole_channel(run, fold, channel).write_parquet(file)
            files[channel] = file
        depths = {channel: run.ceiling.depth(channel) for channel in files}
        whole = week_material(build_week_pairs(fold, files, depths, labels[fold], 100), bands)
        for name in ("sig_keys", "sig_counts", "label_bands", "label_query", "label_weight",
                     "label_new", "no_history"):  # fmt: skip
            assert np.array_equal(getattr(chunked, name), getattr(whole, name)), (fold, name)


def check_tables(run: CeilingRun, labels: dict[str, WeekLabels]) -> None:
    """Table 1 against a direct computation; the union tables' shapes; Table 2's channel alone."""
    table = lambda name: pl.read_csv(run.paths.diagnosis_table_file(name))  # noqa: E731
    recall = table("channel_recall_at_k")
    assert recall.height == 12 * len(K_GRID) * 3
    queries = sum(labels[fold].query_ids.size for fold in FOLDS)
    for channel in run.ceiling.channel_names:
        for k in K_GRID:
            direct = sum(
                direct_recall(whole_channel(run, fold, channel), labels[fold], k) for fold in FOLDS
            )
            cell = recall.filter(
                (pl.col("channel") == channel) & (pl.col("k") == k) & (pl.col("scope") == "pooled")
            )["recall"][0]
            assert cell is None or cell == pytest.approx(direct / queries, rel=1e-12)
    curve = table("ceiling_curve")
    assert curve["step"].to_list() == list(range(curve.height))
    assert (curve["q_r2_repurchase"] == 2).all() and curve["q_r6_twotower"][0] == 0
    assert curve["gain_per_100"][0] is None and curve["candidates"].is_sorted()
    assert table("ceiling_reach").height == 12 and table("ceiling_budgets").height == 4
    assert table("ceiling_leave_one_out").height == 2 * 12
    assert table("single_vs_union").height == 2 * 4
    alone = table("single_vs_union").filter(pl.col("kind") == "alone")
    at_top = recall.filter((pl.col("k") == 4) & (pl.col("scope") == "pooled"))
    for row in alone.iter_rows(named=True):
        expected = at_top.filter(pl.col("channel") == row["channel"])["recall"][0]
        assert row["rrf_recall"] == pytest.approx(expected, rel=1e-12)
    assert table("ceiling_channels").height % 12 == 0 and table("ceiling_reference").height == 1
    assert table("channel_whole_gain")["cap"].to_list() == [2, 2]
    # The test fits R5 twice on the same data with the same seed: old and new are equal.
    refit = table("ceiling_refit").filter(pl.col("scope") == "pooled")
    assert refit["passes"].to_list() == ["yes", "yes"] and (refit["relative"] == 0.0).all()
    accesses = read_rows(part_table_file(run.paths, "label_access", "tables"), LABEL_ACCESS_COLUMNS)
    assert [(row["week"], row["purpose"]) for row in accesses] == [
        ("D1", CEILING_LABELS_PURPOSE), ("D2", CEILING_LABELS_PURPOSE),
    ]  # fmt: skip
