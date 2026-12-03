"""Parts B and C of v2-s1-m1 on tiny data: one D week from generation to the tables.

The workspace is a copy of the repository's configs/ with tiny data/processed/ tables
(weekly_example.write_processed). As in a v2 job, the inputs lie in
{tmp}/gcs/v2-bucket/inputs/ and the state in {tmp}/gcs/v2-bucket/states/s1m1/.

D1's anchor 2020-06-03 is day A. Purchase lines: customers 0-3 buy articles 0-7 in the
four weeks before A; customers 0, 1 and 2 buy in the label week [A, A + 6]; a poison
line on A + 9 (after the label week) changes nothing. R6 needs a trained model, so in
the end-to-end test it is replaced by a stand-in with the same output declaration; its
choice of model is tested on its own (test_r6_predicts_each_week_with_the_chain_s_model).
"""

import sys
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from weekly_example import build_workspace, write_processed

from hmrec.config import (
    load_base_config,
    load_catalog_config,
    load_preprocess_config,
    load_queries_config,
)
from hmrec.csv_records import read_rows
from hmrec.data.catalog import build_catalog
from hmrec.data.day_index import date_to_day_index
from hmrec.data.folds import load_fold_manifest
from hmrec.data.metadata import scan_processed_parquet
from hmrec.data.queries import build_fold_queries
from hmrec.data_manifest import read_data_manifest
from hmrec.eval.label_access import LABEL_ACCESS_COLUMNS, LABELS_PURPOSE, QUERY_LIST_PURPOSE
from hmrec.eval.metrics import query_weighted_mean, recall_at_k, union_recall
from hmrec.locks import ALL_CHANNELS, R6_CHANNEL, STATISTICAL_CHANNELS
from hmrec.paths import (
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    RecallDiagnosisPaths,
    recall_diagnosis_paths,
)
from hmrec.recall.base import RecallInputs, rank_candidates
from hmrec.recall.build import build_statistical_channel
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall.locked import load_locked_recall
from hmrec.recall.r5_wals import WalsChannel
from hmrec.recall.twotower.infer import TWOTOWER_SPEC
from hmrec.recall_diagnosis import generate
from hmrec.recall_diagnosis.evaluate import DiagnosisRun, run_diagnosis
from hmrec.recall_diagnosis.generate import GenerationRun, run_generation_step
from hmrec.recall_diagnosis.records import read_record
from hmrec.recall_diagnosis.settings import load_recall_diagnosis_settings
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import (
    ProcessResources,
    V2Runtime,
    load_v2_runtime_config,
    runtime_from,
    with_v2_runtime,
)

STAMP = RunStamp("a" * 40, False)
# The fixture replaces R6 by a stand-in; its model choice is tested with the real function.
REAL_TWOTOWER_FOR_WEEK = generate.twotower_for_week
ANCHOR = date(2020, 6, 3)


def _runtime() -> V2Runtime:
    """The v2 runtime of a job on c4-highcpu-16 with 2 threads."""
    runtime = runtime_from(
        {
            "HMREC_V2_THREADS": "2",
            "HMREC_V2_MACHINE_TYPE": "c4-highcpu-16",
            "HMREC_IMAGE_DIGEST": "sha256:" + "ab" * 32,
        },
        load_v2_runtime_config(),
        ProcessResources(logical_cpus=4, usable_cpus=4, cpu_quota=None, memory_total_gb=8.0),
    )
    assert runtime is not None
    return runtime


RUNTIME = _runtime()


def purchase_lines(anchor_day: int) -> list[tuple[int, int, int]]:
    """History before the anchor, the label week, and one poison line after it."""
    history = [
        (customer, article, anchor_day - 1 - day)
        for customer in range(4)
        for article in range(8)
        for day in range(0, 28, 3)
        if (customer + article + day) % 3 != 0
    ]
    label_week = [
        (0, 1, anchor_day),
        (0, 6, anchor_day + 3),
        (1, 2, anchor_day + 1),
        (2, 7, anchor_day + 6),
        (2, 1, anchor_day + 6),
    ]
    return [*history, *label_week, (3, 5, anchor_day + 9)]


def stand_in_r6(run: GenerationRun, locked: Any, fold: Any) -> tuple[Any, str]:
    """An R6 with R6's output declaration: every active article, scored by -article_idx."""

    def generate_lists(queries: pl.DataFrame, inputs: Any) -> pl.DataFrame:
        scored = queries.select("query_id").join(
            inputs.active_pool.select("article_idx"), how="cross"
        )
        scored = scored.with_columns((-pl.col("article_idx")).cast(pl.Float32).alias("score"))
        return rank_candidates(scored, TWOTOWER_SPEC, run.settings.max_cutoffs[R6_CHANNEL])

    return SimpleNamespace(output_spec=TWOTOWER_SPEC, generate=generate_lists), "stand-in"


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenerationRun:
    repo = build_workspace(tmp_path / "repo")
    preprocess = load_preprocess_config(repo.preprocess_config_file)
    write_processed(repo, purchase_lines(date_to_day_index(ANCHOR, preprocess.day_zero)), 4, 8)
    pl.DataFrame(
        {
            "article_idx": list(range(8)),
            "product_code": [0, 0, 1, 1, 2, 2, 3, 3],
            "product_type_no": [5, 5, 5, 5, 6, 6, 6, 6],
        },
        schema={"article_idx": pl.Int32, "product_code": pl.Int32, "product_type_no": pl.Int16},
    ).write_parquet(repo.articles_file)
    bucket = tmp_path / "gcs" / "v2-bucket"
    (bucket / "inputs").mkdir(parents=True)
    repo.data_root.rename(bucket / "inputs" / "data")
    environment = {
        PIPELINE_INPUTS_ROOT_VARIABLE: str(bucket / "inputs"),
        PIPELINE_STATE_ROOT_VARIABLE: str(bucket / "states" / "s1m1"),
    }
    paths = recall_diagnosis_paths(repo, environment)
    monkeypatch.setattr(generate, "twotower_for_week", stand_in_r6)
    return GenerationRun(
        paths=paths,
        base=with_v2_runtime(load_base_config(paths.base_config_file), RUNTIME),
        runtime=RUNTIME,
        preprocess=preprocess,
        settings=replace(
            load_recall_diagnosis_settings(paths.recall_diagnosis_config_file), folds=("D1",)
        ),
        manifest=load_fold_manifest(paths.fold_manifest_file),
        stamp=STAMP,
        run_id="generate-test",
        script="v2_recall_generate.py",
    )


def label_rows(paths: RecallDiagnosisPaths) -> list[dict[str, str]]:
    return read_rows(paths.diagnosis_table_file("label_access"), LABEL_ACCESS_COLUMNS)


def test_the_query_list_is_stage_one_s_and_its_read_is_recorded(run: GenerationRun) -> None:
    row = run_generation_step(run, "D1", "queries")
    assert row is not None and row["rows"] == "3"
    paths = run.paths
    transactions = scan_processed_parquet(
        paths.transactions_file, paths.processed_metadata_file, run.preprocess
    )
    catalog = build_catalog(
        scan_processed_parquet(paths.articles_file, paths.processed_metadata_file, run.preprocess)
    )
    offset = load_queries_config(paths.queries_config_file).query_id_fold_offset
    expected = build_fold_queries(
        transactions, catalog, run.manifest.get("D1"), run.manifest, run.preprocess.day_zero, offset
    ).queries
    assert pl.read_parquet(paths.diagnosis_queries_file("D1")).equals(expected)
    assert [(r["week"], r["purpose"]) for r in label_rows(paths)] == [("D1", QUERY_LIST_PURPOSE)]
    assert read_record(paths.diagnosis_record_file("D1", "queries"))["sha256"] == row["sha256"]
    # Done once: a second run skips the step and reads nothing.
    assert run_generation_step(run, "D1", "queries") is None
    assert len(label_rows(paths)) == 1
    with pytest.raises(ValueError, match="D weeks only; V1 is a V week"):
        run_generation_step(run, "V1", "queries")
    assert len(label_rows(paths)) == 1


QUOTAS = (1, 2, 3)
# Two lists of R5 may keep different items only in a near-tie at the cutoff: every item in
# one list and not in the other has a stored score within this of the cutoff score.
NEAR_TIE = 1e-5


def test_a_smaller_quota_is_a_rank_prefix_of_the_file(run: GenerationRun) -> None:
    # R1-R4 order every scored article, then cut (rank_candidates): the prefix at k IS the
    # run at quota k. R5 (and R6) first select by a float32 matrix product at the cutoff
    # (hmrec.recall.vector_scoring) and then rank by the stored score (dot_pairs), a second
    # computation of the same dot products. In a near-tie at place k a run at quota k can
    # keep other articles than the prefix, and when three or more are tied within float32
    # rounding, the one that drops out need not be the k-th: every item that differs is
    # within NEAR_TIE of the cutoff score (assert_differences_near_the_cutoff;
    # docs/decisions.md, 2026-12-03, "the R5 prefix test corrected"). R5 has one branch per
    # platform, because its fit repeats bit for bit only on macOS (docs/decisions.md,
    # 2026-12-02, "two R5 fits on Linux").
    run_generation_step(run, "D1", "queries")
    paths = run.paths
    queries = pl.read_parquet(paths.diagnosis_queries_file("D1"))
    locked = load_locked_recall(paths)
    tables = load_shared_tables(paths, run.preprocess)
    inputs = build_recall_inputs(
        tables,
        run.manifest.get("D1"),
        run.preprocess,
        load_catalog_config(paths.catalog_config_file),
    )
    for channel in STATISTICAL_CHANNELS:
        row = run_generation_step(run, "D1", channel)
        assert row is not None and row["cutoff"] == str(run.settings.max_cutoffs[channel])
        written = pl.read_parquet(paths.diagnosis_candidates_file("D1", channel))
        assert written.height > 0
        raw = dict(locked.channel(channel).config)
        if channel != "r5_wals":
            for quota in QUOTAS:
                direct = build_statistical_channel(
                    channel, {**raw, "quota": quota}, run.base
                ).generate(queries, inputs)
                assert written.filter(pl.col("rank") <= quota).equals(direct), (channel, quota)
        elif sys.platform == "darwin":
            # macOS: implicit has no OpenMP there and fits on one thread, so a second fit
            # is bit-identical to the file's: the file's prefix is compared with a run at
            # each quota. Here, at k = 3, query 2's articles 3 (0.9999964) and 6 (0.9999963)
            # are a near-tie: the file's prefix keeps 3, the run at quota 3 keeps 6.
            for quota in QUOTAS:
                direct = build_statistical_channel(
                    channel, {**raw, "quota": quota}, run.base
                ).generate(queries, inputs)
                assert_differences_near_the_cutoff(written.filter(pl.col("rank") <= quota), direct)
        else:
            # Linux: the fit runs on several OpenMP threads, and two fits with the same
            # settings and seed are not bit-identical. R5 is fitted once; its list at the
            # maximum cutoff and its list at each quota come from that one fit.
            maximum = run.settings.max_cutoffs[channel]
            assert_r5_quota_is_a_prefix_of_one_fit(raw, maximum, run, queries, inputs)


def assert_r5_quota_is_a_prefix_of_one_fit(
    raw: dict[str, Any],
    maximum: int,
    run: GenerationRun,
    queries: pl.DataFrame,
    inputs: RecallInputs,
) -> None:
    """Fit R5 once; the list at each quota is the prefix of the list at the maximum cutoff.

    Both lists are selected from the same fitted vectors, so only the selection at the
    cutoff can differ, in a near-tie (assert_differences_near_the_cutoff).
    """
    deepest_channel = build_statistical_channel("r5_wals", {**raw, "quota": maximum}, run.base)
    assert isinstance(deepest_channel, WalsChannel)
    vectors = deepest_channel.fit(inputs)
    deepest = deepest_channel.candidates_from_vectors(queries, inputs, vectors)
    for quota in QUOTAS:
        channel = build_statistical_channel("r5_wals", {**raw, "quota": quota}, run.base)
        assert isinstance(channel, WalsChannel)
        direct = channel.candidates_from_vectors(queries, inputs, vectors)
        assert_differences_near_the_cutoff(deepest.filter(pl.col("rank") <= quota), direct)


def assert_differences_near_the_cutoff(prefix: pl.DataFrame, direct: pl.DataFrame) -> None:
    """Same list length per query; every item that differs is near the cutoff score.

    The cutoff score of a query is the stored score of the prefix's last item (its k-th
    item). R5 selects the top items by one computation of the dot products (the float32
    matrix product of select_top_items) and ranks them by another (dot_pairs), and float32
    rounding differs between the two, and between CPUs. So in a near-tie at the cutoff the
    two lists can keep different items, and with three or more items tied within rounding
    the item that drops out need not be the last one (seen in ci: at quota 2, the prefix's
    first item, 0.999997, was not kept). The property that holds is the one checked here.

    Args:
        prefix: The first k items per query of the deeper list; query_id, article_idx,
            rank, score.
        direct: The list of a run at quota k; the same columns.
    """
    assert (
        prefix["query_id"]
        .value_counts()
        .sort("query_id")
        .equals(direct["query_id"].value_counts().sort("query_id"))
    )
    pair = ["query_id", "article_idx"]
    only_prefix = prefix.join(direct, on=pair, how="anti").select("query_id", "score")
    only_direct = direct.join(prefix, on=pair, how="anti").select("query_id", "score")
    differing = pl.concat([only_prefix, only_direct])
    cutoff = prefix.group_by("query_id").agg(
        pl.col("score").sort_by("rank").last().alias("cutoff_score")
    )
    gaps = differing.join(cutoff, on="query_id", how="left").select(
        (pl.col("score") - pl.col("cutoff_score")).abs().alias("gap")
    )
    assert gaps["gap"].null_count() == 0
    assert (gaps["gap"] < NEAR_TIE).all(), differing


def _ranked(rows: list[tuple[int, int, int, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "query_id": pl.Int32,
            "article_idx": pl.Int32,
            "rank": pl.Int32,
            "score": pl.Float32,
        },
        orient="row",
    )


def test_the_near_tie_property_takes_the_ci_case_and_refuses_a_real_difference() -> None:
    # The ci case, rebuilt: at quota 2, articles 6, 4 and 9 of query 1 are tied within
    # float32 rounding. The prefix keeps 6 (rank 1) and 4; the run at quota 2 keeps 4 and 9.
    prefix = _ranked([(0, 1, 1, 0.9), (0, 2, 2, 0.8), (1, 6, 1, 0.999997), (1, 4, 2, 0.9999969)])
    direct = _ranked([(0, 1, 1, 0.9), (0, 2, 2, 0.8), (1, 4, 1, 0.999997), (1, 9, 2, 0.9999968)])
    assert_differences_near_the_cutoff(prefix, direct)
    # A differing item far from the cutoff score is refused.
    far = _ranked([(0, 1, 1, 0.9), (0, 2, 2, 0.8), (1, 4, 1, 0.999997), (1, 9, 2, 0.98)])
    with pytest.raises(AssertionError):
        assert_differences_near_the_cutoff(prefix, far)
    # A list of another length is refused.
    with pytest.raises(AssertionError):
        assert_differences_near_the_cutoff(prefix, direct.head(3))


def test_a_half_finished_step_and_a_peak_above_the_line_stop_the_run(
    run: GenerationRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_generation_step(run, "D1", "queries")
    stray = run.paths.diagnosis_candidates_file("D1", "r3_sibling")
    stray.write_bytes(b"half written")
    with pytest.raises(FileExistsError, match="half-finished"):
        run_generation_step(run, "D1", "r3_sibling")
    big = SimpleNamespace(process_max_rss_gb=RUNTIME.memory_limit_gb + 1.0)
    monkeypatch.setattr(generate, "read_process_peak_memory", lambda: big)
    with pytest.raises(RuntimeError, match="above the memory line"):
        run_generation_step(run, "D1", "r2_repurchase")
    # The step was recorded before the run stopped.
    assert run.paths.diagnosis_record_file("D1", "r2_repurchase").is_file()


def test_one_week_from_generation_to_the_tables(run: GenerationRun) -> None:
    for step in ("queries", *ALL_CHANNELS):
        run_generation_step(run, "D1", step)
    paths = run.paths
    diagnosis = DiagnosisRun(
        paths=paths,
        runtime=RUNTIME,
        preprocess=run.preprocess,
        settings=run.settings,
        manifest=run.manifest,
        stamp=STAMP,
        run_id="diagnosis-test",
        script="v2_recall_diagnosis.py",
    )
    tables = run_diagnosis(diagnosis)
    assert set(tables) == {
        "recall_depth",
        "recall_profiles",
        "recall_overlap",
        "recall_slices",
        "recall_misses",
    }
    assert [r["purpose"] for r in label_rows(paths)] == [QUERY_LIST_PURPOSE, LABELS_PURPOSE]
    # An independent check with hmrec.eval.metrics on the same files and labels.
    transactions = scan_processed_parquet(
        paths.transactions_file, paths.processed_metadata_file, run.preprocess
    )
    catalog = build_catalog(
        scan_processed_parquet(paths.articles_file, paths.processed_metadata_file, run.preprocess)
    )
    labels = build_fold_queries(
        transactions,
        catalog,
        run.manifest.get("D1"),
        run.manifest,
        run.preprocess.day_zero,
        10_000_000,
    ).labels
    files = {c: pl.read_parquet(paths.diagnosis_candidates_file("D1", c)) for c in ALL_CHANNELS}
    depth = {
        (r["channel"], r["cutoff"], r["week"]): r
        for r in read_rows(tables["recall_depth"], list(generate_columns(tables)))
    }
    for channel in ALL_CHANNELS:
        cutoff = run.settings.max_cutoffs[channel]
        expected = query_weighted_mean(recall_at_k(files[channel], labels, cutoff))
        assert float(depth[(channel, str(cutoff), "pooled")]["recall"]) == expected
    union = query_weighted_mean(
        union_recall(pl.concat(list(files.values()), how="diagonal_relaxed"), labels)
    )
    profiles = [
        r
        for r in read_rows(tables["recall_profiles"], list(profile_columns(tables)))
        if r["profile"] == "max_cutoffs" and r["week"] == "pooled"
    ]
    assert float(profiles[0]["union_recall"]) == union
    with pytest.raises(FileExistsError, match="written once"):
        run_diagnosis(diagnosis)


def generate_columns(tables: dict[str, Path]) -> list[str]:
    return tables["recall_depth"].read_text(encoding="utf-8").splitlines()[0].split(",")


def profile_columns(tables: dict[str, Path]) -> list[str]:
    return tables["recall_profiles"].read_text(encoding="utf-8").splitlines()[0].split(",")


def test_r6_predicts_each_week_with_the_chain_s_model(
    run: GenerationRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The loaders are replaced by spies: the test checks WHICH files are checked and
    # loaded, and with which hash, not the weights (hmrec.recall.locked has its own tests).
    hashed: list[tuple[Path, str]] = []
    loaded: list[tuple[Path, str]] = []
    resources = SimpleNamespace(model=SimpleNamespace(eval=lambda: None), identity={})
    monkeypatch.setattr(generate, "check_file_sha256", lambda p, s: hashed.append((p, s)))
    monkeypatch.setattr(generate, "load_twotower_resources", lambda *args: resources)
    monkeypatch.setattr(
        generate, "load_verified_checkpoint", lambda m, p, s, i: loaded.append((p, s))
    )
    locked = load_locked_recall(run.paths)
    base = locked.twotower.checkpoints["base"]
    entries = {e.path: e for e in read_data_manifest(run.paths.r6_chain_manifest_file)}
    for week, trained_on in (("D1", None), ("D2", "D1"), ("D3", "D2"), ("D4", "D3")):
        hashed.clear()
        loaded.clear()
        channel, model = REAL_TWOTOWER_FOR_WEEK(run, locked, run.manifest.get(week))
        assert channel.config.quota == 500
        # The locked base model is always checked first, in the inputs' bootstrap folder.
        bootstrap = run.paths.inputs_root / "data" / "bootstrap" / "models" / "twotower" / "base"
        assert hashed == [(bootstrap / "epoch_4.pt", base.sha256)]
        if trained_on is None:
            assert loaded == [] and model.startswith("locked base epoch_4.pt")
            continue
        entry = entries[f"v1_r6_chain/835ef201ee4d/{trained_on}.pt"]
        assert loaded == [(run.paths.inputs_root / entry.path, entry.sha256)]
        assert model == f"{entry.path} (sha256 {entry.sha256})"
