"""The union search end to end on a tiny workspace (hmrec.union_search; v2-s2-m3).

The workspace of tests/unit/test_r6_search_run.py: 4 customers, 8 articles, D1 and D2. The
stage-2 state holds the frozen files of v2-s1-m1 (R6 a stand-in), v2's R6 vectors (random),
its file at "700" (a stand-in) and stand-ins of the other searched files (copies of frozen
files). The union runs with steps of 2 and maxima of 4, so the pairs of a query are a handful.

The reference (v1's six channels at v1's quotas) is computed by the new code and compared with
v2-s1-m1's own measuring code (hmrec.recall_diagnosis.measure.measure_week) on the same files
and labels: the union recall, the candidates and the RRF hits must be equal.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_r6_search_run import FOLDS, freeze_stage2, stand_in, write_two_tower_tables
from test_recall_diagnosis_generate import RUNTIME, STAMP
from weekly_example import build_workspace

from hmrec.config import load_base_config, load_preprocess_config
from hmrec.csv_records import read_rows
from hmrec.data.folds import load_fold_manifest
from hmrec.eval.label_access import LABEL_ACCESS_COLUMNS, UNION_LABELS_PURPOSE
from hmrec.paths import (
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    recall_diagnosis_paths,
)
from hmrec.r6_search.records import commit_folder, part_table_file
from hmrec.recall_diagnosis.measure import Scenario, WeekInputs, measure_week
from hmrec.recall_diagnosis.records import read_week_queries, verified_step_file
from hmrec.recall_search.records import verified_output
from hmrec.union_search.context import UnionRun, stage2_paths
from hmrec.union_search.r6_deep import r6_deep_week
from hmrec.union_search.run import channel_path, run_curve, week_answers
from hmrec.union_search.settings import ChannelFile, load_union_settings
from hmrec.v2_runtime import with_v2_runtime
from hmrec.vectors import UserItemVectors, save_vectors

SEARCHED = (
    "r1_popularity", "r6_twotower.v2", "r7_coldstart.r6.fresh14.r6v2",
    "r8_category_pop.department.d365", "r9_content_active.image_heavy.tau7",
    "r10_transition.channel_directed.d180", "r11_trending.momentum_3d.global", "r12_sequential",
)  # fmt: skip


def add_vectors(stage2, fold: str, run_id: str) -> None:  # noqa: ANN001  (the stage-2 paths)
    """Random R6 vectors of the week's query customers and the 8 articles, with their record."""
    customers = np.sort(read_week_queries(stage2, fold)["customer_idx"].unique().to_numpy())
    rng = np.random.default_rng(len(fold))
    vectors = UserItemVectors(
        customers.astype(np.int32), rng.normal(size=(customers.size, 4)).astype(np.float32),
        np.arange(8, dtype=np.int32), rng.normal(size=(8, 4)).astype(np.float32),
    )  # fmt: skip
    staged = stage2.search_staging_dir(run_id) / f"vectors-{fold}"
    save_vectors(vectors, staged, "twotower", fold, None, overwrite=False)
    commit_folder(staged, stage2.search_week_dir(fold) / "r6v2_vectors", {"fold": fold})


def tiny_settings(loaded, local: Path):  # noqa: ANN001, ANN201  (UnionSettings)
    """The committed settings with steps of 2, maxima of 4 and budgets of a few candidates."""
    channels = tuple(
        ChannelFile(item.channel, item.source, item.name, 100 if item.whole else 4, item.whole)
        for item in loaded.channels
    )
    return replace(
        loaded, folds=FOLDS, channels=channels, step=2, budgets=(8, 9, 10, 11),
        r6_shallow_max=2, local_folder=str(local), min_weeks=2,
    )  # fmt: skip


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> UnionRun:
    repo = build_workspace(tmp_path / "repo")
    preprocess = load_preprocess_config(repo.preprocess_config_file)
    write_two_tower_tables(repo, preprocess)
    bucket = tmp_path / "gcs" / "v2-bucket"
    (bucket / "inputs").mkdir(parents=True)
    repo.data_root.rename(bucket / "inputs" / "data")
    environment = {
        PIPELINE_INPUTS_ROOT_VARIABLE: str(bucket / "inputs"),
        PIPELINE_STATE_ROOT_VARIABLE: str(bucket / "states" / "s2m0-recall"),
    }
    paths = recall_diagnosis_paths(repo, environment)
    base = with_v2_runtime(load_base_config(paths.base_config_file), RUNTIME)
    settings = tiny_settings(
        load_union_settings(paths.union_search_config_file), tmp_path / "local"
    )
    stage2 = stage2_paths(paths, settings)
    freeze_stage2(stage2, base, preprocess, monkeypatch)
    for fold in FOLDS:
        for name in SEARCHED:
            stand_in(stage2, fold, name)
        add_vectors(stage2, fold, "setup")
    return UnionRun(
        paths=paths, stage2=stage2, base=base, runtime=RUNTIME, preprocess=preprocess,
        settings=settings, manifest=load_fold_manifest(paths.fold_manifest_file),
        stamp=STAMP, run_id="test-run", script="v2_union_test.py",
    )  # fmt: skip


def test_r6_at_the_deeper_cutoff(run: UnionRun) -> None:
    rows = [r6_deep_week(run, fold) for fold in FOLDS]
    assert all(row is not None and row["file"] == "r6_twotower.v2_1000" for row in rows)
    deep = pl.read_parquet(verified_output(run.stage2, "D1", "r6_twotower.v2_1000"))
    assert deep["rank"].to_numpy().max() <= 4
    assert r6_deep_week(run, "D1") is None  # recorded: skipped


def test_the_whole_curve(run: UnionRun) -> None:
    for fold in FOLDS:
        r6_deep_week(run, fold)
    scratch = replace(
        run, paths=replace(run.paths, state_root=run.paths.other_state_root("scratch/s2m3-union"))
    )
    run_curve(scratch)
    table = lambda name: pl.read_csv(scratch.paths.diagnosis_table_file(name))  # noqa: E731
    curve = table("union_curve")
    # The start holds R2 and R3 whole; every later step adds 2 to one channel.
    assert curve["step"].to_list() == list(range(curve.height))
    assert (curve["q_r2_repurchase"] == 100).all() and curve["q_r6_twotower"][0] == 0
    assert curve["candidates"].is_sorted() and (curve["recall"].diff().drop_nulls() >= 0).all()
    assert table("union_budgets").height == 4
    assert table("union_leave_one_out").height == 4 * 12
    added = table("union_add_one_in")
    assert set(added["added"].fill_null("").to_list()) <= {"", *run.settings.inclusion_candidates}
    assert table("union_overlap_channels").height == 4 * 12
    accesses = read_rows(
        part_table_file(scratch.paths, "label_access", "union"), LABEL_ACCESS_COLUMNS
    )
    assert [(row["week"], row["purpose"]) for row in accesses] == [
        ("D1", UNION_LABELS_PURPOSE), ("D2", UNION_LABELS_PURPOSE),
    ]  # fmt: skip
    check_reference(scratch, table("union_reference"))


def check_reference(run: UnionRun, reference: pl.DataFrame) -> None:
    """The reference's values equal v2-s1-m1's measuring code on the same files and labels."""
    quotas = run.settings.reference_quotas
    hits = candidates = rrf_hits = 0.0
    queries = 0
    for fold in FOLDS:
        labels = week_answers(replace(run, run_id="check"), fold)
        files = {
            item.channel: channel_path(run, fold, item) for item in run.settings.reference_files
        }
        inputs = WeekInputs(
            fold=fold, query_ids=labels.query_ids, label_query_ids=labels.label_query,
            label_articles=(labels.label_keys & 0xFFFFFFFF).astype(np.int32),
            candidate_files=files, max_cutoffs=dict(quotas),
        )  # fmt: skip
        measured = measure_week(inputs, [Scenario("v1", dict(quotas), rrf=True)], (60, 300), 2)
        hits += float(np.sum(measured.query_hits["v1"] / measured.n_labels))
        rrf_hits += float(np.sum(measured.rrf_hits["v1"] / measured.n_labels))
        candidates += float(measured.query_candidates["v1"].sum())
        queries += labels.query_ids.size
    row = reference.row(0, named=True)
    assert row["recall"] == pytest.approx(hits / queries, rel=1e-12)
    assert row["candidates"] == pytest.approx(candidates / queries, rel=1e-12)
    assert row["rrf_recall"] == pytest.approx(rrf_hits / queries, rel=1e-12)
    assert verified_step_file(run.stage2, "D1", "r6_twotower").exists()
