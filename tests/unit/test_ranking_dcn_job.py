"""Tests for the DCNv2 jobs and the gate on a tiny fake m0 state (v2-s4-m2; torch side).

hmrec.ranking.dcn_inputs, dcn_job, dcn_gate and dcn_report, on ranking_dcn_fake's run: the
inputs come from the training weeks alone (a poisoned target week changes nothing); the unit
parts, the four ref parts and the gate run on the CPU with a small model; lgb600's kept scores are
made here (its job is on the LightGBM side, tests/unit/test_ranker_dcn_rescore.py). The labels are
the fake's (monkeypatched); nothing reads a real label.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from ranking_dcn_fake import fake_dcn_run

from hmrec.csv_records import read_rows
from hmrec.preranking.answers import WeekAnswers
from hmrec.preranking.cold_timing import transform
from hmrec.preranking.search_job import local_copies
from hmrec.r6_search.records import commit_folder, output_record
from hmrec.ranking import dcn_gate, dcn_job
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.dcn_context import DcnRun
from hmrec.ranking.dcn_inputs import (
    layout_of,
    local_index,
    model_inputs,
    prepare_training,
)
from hmrec.ranking.dcn_plan import resolve
from hmrec.ranking.dcn_records import (
    CHECK_COLUMNS,
    OVERLAP_COLUMNS,
    PART_COLUMNS,
    SUM_COLUMNS,
    TIMING_COLUMNS,
    finished_parts,
    lgb_run_name,
    load_dcn_book,
    ref_run_name,
    sum_rows,
    table_file,
)
from hmrec.ranking.dcn_report import blend_rows, dcn_rows, overlap_means, seed_spread
from hmrec.ranking.records import write_once
from hmrec.ranking.search_inputs import part_values, target_parts
from hmrec.ranking.search_measure import (
    SCORE,
    Sums,
    add_sums,
    order_by_score,
    part_labels,
    point_sums,
    week_labels,
)
from hmrec.union_search.parts import part_name


def prepared_for(run: DcnRun, target: str) -> tuple[np.ndarray, np.ndarray, tuple]:
    """The target's prepared values, flags and moments."""
    layout = layout_of(run.m0, run.settings.inputs)
    with local_copies() as copies:
        index = local_index(run.m0, run.settings.targets[target], 40, copies)
        training = prepare_training(index, layout, run.settings.inputs)
    return training.prepared.standard, training.prepared.flags, training.moments


def poison(run: DcnRun, week: str, tmp_path: Path) -> None:
    """Replace the week's committed wide parts by the same keys with extreme values."""
    folder = run.m0.paths.ranking_output_dir(week, "wide")
    frames = []
    for path in target_parts(run.m0, week):
        frame = pl.read_parquet(path)
        numeric = [name for name, dtype in frame.schema.items()
                   if dtype == pl.Float32 and name != "prerank_rank"]  # fmt: skip
        frames.append(frame.with_columns([pl.lit(1e6, dtype=pl.Float32).alias(n) for n in numeric]))
    shutil.rmtree(folder)
    folder.with_name(f"{folder.name}.json").unlink()
    staged = tmp_path / "poison"
    staged.mkdir()
    for chunk, frame in enumerate(frames):
        frame.write_parquet(staged / part_name(chunk))
    commit_folder(staged, folder, {"week": week})


def test_the_inputs_come_from_the_training_rows_only(tmp_path: Path) -> None:
    run, _ = fake_dcn_run(tmp_path / "a")
    poisoned, _ = fake_dcn_run(tmp_path / "b")
    poison(poisoned, "V2", tmp_path / "b")  # V2 is the target; it trains on F2, F3, F4, V1
    standard, flags, moments = prepared_for(run, "V2")
    standard_p, flags_p, moments_p = prepared_for(poisoned, "V2")
    assert np.array_equal(standard, standard_p) and np.array_equal(flags, flags_p)
    assert all(np.array_equal(a, b) for a, b in zip(moments, moments_p, strict=True))


def test_the_moments_and_the_transform(tmp_path: Path) -> None:
    run, _ = fake_dcn_run(tmp_path)
    layout = layout_of(run.m0, run.settings.inputs)
    assert layout.values.size == 63 and layout.categories.size == 6
    assert layout.cardinalities == (4,) * 6
    with local_copies() as copies:
        index = local_index(run.m0, run.settings.targets["V1"], 40, copies)
        training = prepare_training(index, layout, run.settings.inputs)
        raw = np.concatenate([part_values(part, layout.features, 40) for part in index.parts])
    values = raw[:, layout.values].astype(np.float64)
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    means = np.where(finite, values, 0).sum(axis=0) / count
    scales = np.sqrt(np.where(finite, (values - means) ** 2, 0).sum(axis=0) / count)
    assert np.allclose(training.moments[0], means) and np.allclose(training.moments[1], scales)
    # The prepared rows equal the scoring transform of the same raw rows.
    numeric, codes = transform(raw, model_inputs(layout, training.moments, 10.0))
    assert np.array_equal(training.prepared.standard, numeric[:, :63])
    assert np.array_equal(training.prepared.flags, numeric[:, 63:].astype(np.uint8))
    assert np.array_equal(training.prepared.codes, codes.astype(np.int16))
    assert training.unknown_codes == 0


def patched(monkeypatch: pytest.MonkeyPatch, answers: dict[str, WeekAnswers]) -> None:
    """The fake's answers in place of the label reads."""
    for module in (dcn_job, dcn_gate):
        monkeypatch.setattr(module, "target_answers",
                            lambda job, part, target: answers[target])  # fmt: skip


def fake_lgb600(run: DcnRun, answers: dict[str, WeekAnswers], tmp_path: Path) -> None:
    """lgb600's kept scores, sums and tables, as its job writes them (made-up float64 scores)."""
    rng = np.random.default_rng(5)
    name = lgb_run_name("S2-f1", 600)
    rows = []
    for target in ("V1", "V2", "V3", "V4"):
        staged = tmp_path / "lgb" / target
        staged.mkdir(parents=True)
        labels = week_labels(answers[target], target, run.slices)
        sums: Sums = {}
        for chunk, path in enumerate(target_parts(run.m0, target)):
            keys = pl.read_parquet(path, columns=[QUERY_ID, ARTICLE_IDX])
            scores = rng.normal(size=keys.height)
            keys.with_columns(pl.Series(SCORE, scores)).write_parquet(staged / part_name(chunk))
            add_sums(sums, 600, order_by_score(keys, scores, 12), part_labels(labels, keys), 12)
        commit_folder(staged, run.paths.ranking_dcn_dir(name, target), {"run": name})
        rows += sum_rows(name, target, point_sums(sums))
    write_once(table_file(run.results, "dcn_sums", "lgb600"), SUM_COLUMNS, rows)
    write_once(table_file(run.results, "dcn_parts", "lgb600"), PART_COLUMNS,
               [dict.fromkeys(PART_COLUMNS, "x") | {"part": "lgb600"}])  # fmt: skip


def test_the_parts_and_the_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, answers = fake_dcn_run(tmp_path)
    patched(monkeypatch, answers)
    with pytest.raises(ValueError, match="not runnable"):
        dcn_job.run_dcn_part(run, "ref-V1")
    dcn_job.run_dcn_part(run, "unit-gpu")
    dcn_job.run_dcn_part(run, "unit-cpu")
    # unit-cpu reads no label, keeps nothing, trains one epoch and scores one part.
    timing = read_rows(table_file(run.results, "dcn_timing", "unit-cpu"), TIMING_COLUMNS)
    assert [row["epoch"] for row in timing] == ["1"] and timing[0]["score_rows"] == "18"
    assert not table_file(run.results, "dcn_sums", "unit-cpu").exists()
    unit = output_record(run.paths.ranking_dcn_dir("unit-gpu-seed42", "V1"))
    assert sorted(unit["files"]) == ["epochs.json", "model.pt", "part-00000.parquet",
                                     "part-00001.parquet"]  # fmt: skip
    assert [row["check"] for row in unit["checks"]] == ["unknown_codes", "prerank", "all_queries"]
    for name in ("ref-V1", "ref-V2", "ref-V3", "ref-V4"):
        dcn_job.run_dcn_part(run, name)
    with pytest.raises(ValueError, match="not runnable"):
        dcn_job.run_dcn_part(run, "ref-V1")  # a finished part is not run again
    fake_lgb600(run, answers, tmp_path)
    dcn_gate.run_gate(run)
    assert resolve(run.settings, finished_parts(run.results)).is_finished
    book = load_dcn_book(run.results)
    # Every epoch of every seed is measured on every target; the cost grows with the epochs.
    for seed in (42, 43):
        for target in ("V1", "V2", "V3", "V4"):
            assert book.points(ref_run_name(seed), target) == [1, 2]
            first, second = (float(book.timing[(ref_run_name(seed), target, e)]["cost_usd"])
                             for e in (1, 2))  # fmt: skip
            assert second > first > 0
    epochs = json.loads((run.paths.ranking_dcn_dir("ref-seed42", "V3") / "epochs.json").read_text())
    assert len(epochs["rates"]) == 2 and epochs["rates"][0] == 0.001
    checks = read_rows(table_file(run.results, "dcn_checks", "gate"), CHECK_COLUMNS)
    assert {row["run"] for row in checks} == {"S2-f1-600", "ref-seed42", "ref-seed43"}
    overlap = read_rows(table_file(run.results, "dcn_overlap", "gate"), OVERLAP_COLUMNS)
    assert len(overlap) == 8 and all(row["queries"] == "6" for row in overlap)
    assert len(dcn_rows(book, run.settings, run.slices)) == 4
    assert len(blend_rows(book, run.settings, run.slices)) == 2
    spread, _ = seed_spread(book, run.settings)
    assert spread >= 0
    for mean, identical in overlap_means(book, run.settings).values():
        assert 0 <= mean <= 12 and 0 <= identical <= 1
    # The kept scores' check: the queries exactly, the sums within the tolerance of a second
    # measurement (the per-query values are summed in polars' group_by order, which is not fixed).
    queries, total = book.sums[("ref-seed42", "V1", 2, "all")]
    close: Sums = {(2, "all"): [float(queries), total * (1 + 1e-12)]}
    assert dcn_gate.equal_to_records(run, "V1", {"ref-seed42": close})[0]["passed"] == "True"
    with pytest.raises(ValueError, match="in the record"):
        far: Sums = {(2, "all"): [float(queries), total * (1 + 1e-6)]}
        dcn_gate.equal_to_records(run, "V1", {"ref-seed42": far})
    with pytest.raises(ValueError, match="queries"):
        other: Sums = {(2, "all"): [float(queries + 1), total]}
        dcn_gate.equal_to_records(run, "V1", {"ref-seed42": other})


def test_a_blend_of_equal_scores_is_the_order_of_either(tmp_path: Path) -> None:
    keys = pl.DataFrame({QUERY_ID: [1, 1, 1, 2, 2], ARTICLE_IDX: [5, 6, 7, 5, 6]})
    lightgbm = np.array([3.0, 1.0, 2.0, 4.0, 4.0])
    z = dcn_gate.within_query_z(keys, lightgbm)
    assert np.allclose(z[:3], (lightgbm[:3] - 2.0) / np.sqrt(2 / 3))
    assert np.array_equal(z[3:], [0.0, 0.0])  # all equal: 0
    blend = dcn_gate.blend_scores(keys, (lightgbm, lightgbm * 10 + 1), (0.5, 0.5))
    assert np.allclose(blend, z)
    del tmp_path
