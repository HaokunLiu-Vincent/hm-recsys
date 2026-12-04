"""The search of R12 end to end on a tiny workspace (hmrec.r12_search; v2-s2-m2).

The workspace of tests/unit/test_r6_search_run.py: 4 customers, 8 articles, 28 days of
history before D1's anchor, D1's label week (customers 0, 1, 2) and one line in D2's week
(customer 3). The stage-2 state holds the frozen files of v2-s1-m1 for D1 and D2 (R6 a
stand-in) and "v2's R6 file" (a copy of that stand-in). The search runs on the CPU with tiny
widths, history 3 or 5, 2 epochs and batches of 4, two architectures, one margin seed and
two weeks (D2 also the update week): training with a checkpoint per epoch, vectors, the week
jobs, the stages base, update and chain, the update chains between them, and part D.
"""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_r6_search_run import FOLDS, freeze_stage2, write_two_tower_tables
from test_recall_diagnosis_generate import RUNTIME, STAMP
from weekly_example import build_workspace

from hmrec.config import load_base_config, load_preprocess_config
from hmrec.csv_records import read_rows
from hmrec.data.day_index import date_to_day_index
from hmrec.data.folds import load_fold_manifest
from hmrec.eval.label_access import (
    LABEL_ACCESS_COLUMNS,
    R12_SEARCH_LABELS_PURPOSE,
    R12_UPDATE_ROWS_PURPOSE,
)
from hmrec.paths import (
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    RecallDiagnosisPaths,
    recall_diagnosis_paths,
)
from hmrec.r6_search.records import output_is_done, part_table_file
from hmrec.r6_search.stages import SELECTION_COLUMNS
from hmrec.r12_search import part_d
from hmrec.r12_search.context import R12Run, stage2_paths
from hmrec.r12_search.measure import run_week
from hmrec.r12_search.records import MEASURE_COLUMNS, MEASURE_TABLE, TIMING_COLUMNS
from hmrec.r12_search.settings import (
    base_trainings,
    load_r12_search_settings,
    training_config,
    update_options,
)
from hmrec.r12_search.stages import (
    BASE_SELECTION_TABLE,
    BASE_VALUES_TABLE,
    CHAIN_VALUES_TABLE,
    UPDATE_SELECTION_TABLE,
    UPDATE_VALUES_TABLE,
    run_base,
    run_chain,
    run_update,
)
from hmrec.r12_search.timing import run_timing
from hmrec.r12_search.train import option_vectors, train_option, training_samples
from hmrec.r12_search.update import run_update_chain
from hmrec.recall.base import validate_candidates
from hmrec.recall_diagnosis.records import verified_step_file
from hmrec.recall_search.records import file_hashes, write_record
from hmrec.recall_v2.sequential.infer import R12_SPEC
from hmrec.recall_v2.sequential.train import load_item_tables
from hmrec.v2_runtime import with_v2_runtime

ANCHOR = date(2020, 6, 3)
EPOCHS = 2


def add_v2_r6(stage2: RecallDiagnosisPaths) -> None:
    """v2's R6 file of every week: a copy of the stand-in R6, with its record."""
    for fold in FOLDS:
        target = stage2.search_output_file(fold, "r6_twotower.v2")
        target.write_bytes(verified_step_file(stage2, fold, "r6_twotower").read_bytes())
        write_record(
            stage2.search_record_file(fold, "r6_twotower.v2"), {"files": file_hashes(target)}
        )


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> R12Run:
    repo = build_workspace(tmp_path / "repo")
    preprocess = load_preprocess_config(repo.preprocess_config_file)
    write_two_tower_tables(repo, preprocess)
    bucket = tmp_path / "gcs" / "v2-bucket"
    (bucket / "inputs").mkdir(parents=True)
    repo.data_root.rename(bucket / "inputs" / "data")
    environment = {
        PIPELINE_INPUTS_ROOT_VARIABLE: str(bucket / "inputs"),
        PIPELINE_STATE_ROOT_VARIABLE: str(bucket / "scratch" / "s2m2-r12"),
    }
    paths = recall_diagnosis_paths(repo, environment)
    base = with_v2_runtime(load_base_config(paths.base_config_file), RUNTIME)
    loaded = load_r12_search_settings(paths.r12_search_config_file)
    model = replace(
        loaded.reference.model, output_dim=4, num_heads=2, ffn_dim=5, article_embedding_dim=2,
        product_code_embedding_dim=2, category_embedding_dim=2, one_hot_max_cardinality=3,
        image_projection_dim=3, text_projection_dim=3,
    )  # fmt: skip
    reference = replace(
        loaded.reference,
        history_length=3,
        model=model,
        training=replace(loaded.reference.training, epochs=EPOCHS, batch_size=4),
    )
    settings = replace(
        loaded, folds=FOLDS, update_folds=("D2",), reference=reference,
        architectures=("sasrec_id", "gru4rec_mm"), history_lengths=(3, 5),
        default=("sasrec_id", 3), reference_epoch=EPOCHS, margin_seeds=(43,),
        update_margin_seeds=(43,),
    )  # fmt: skip
    stage2 = stage2_paths(paths, settings)
    freeze_stage2(stage2, base, preprocess, monkeypatch)
    add_v2_r6(stage2)
    return R12Run(
        paths=paths, stage2=stage2, base=base, runtime=RUNTIME, preprocess=preprocess,
        settings=settings, manifest=load_fold_manifest(paths.fold_manifest_file), device="cpu",
        stamp=STAMP, run_id="test-run", script="v2_r12_test.py",
    )  # fmt: skip


def test_the_base_reads_nothing_on_or_after_d1(run: R12Run) -> None:
    training = base_trainings(run.settings)[0]
    config = training_config(run.settings, training)
    samples, seconds = training_samples(run, config, load_item_tables(run.paths, run.preprocess))
    assert samples.n_samples > 0 and seconds >= 0.0
    # The label week of D1 and the line in D2's week are never a target or a history.
    assert int(samples.t_dat_day.max()) < date_to_day_index(ANCHOR, run.preprocess.day_zero)
    assert samples.end.max() <= samples.event_articles.size


def test_the_timing_trains_the_default_for_one_epoch_and_saves_nothing(run: R12Run) -> None:
    rows = run_timing(run, "cpu", 1)
    assert [(row["option"], row["epoch"]) for row in rows] == [("sasrec_id_h3", "1")]
    assert float(rows[0]["ms_per_step"]) == pytest.approx(
        1000 * float(rows[0]["seconds"]) / int(rows[0]["steps"])
    )
    table = read_rows(part_table_file(run.paths, "r12_timing", "cpu"), TIMING_COLUMNS)
    assert len(table) == 1 and table[0]["device"] == "cpu"
    # No model, no vectors: nothing a week job could measure.
    assert not run.paths.r12_search_dir().joinpath("models").exists()
    with pytest.raises(ValueError, match="time 1 to"):
        run_timing(run, "cpu", 3)


def test_the_whole_search(run: R12Run) -> None:
    trainings = base_trainings(run.settings)
    names = [training.name for training in trainings]
    assert names == [
        "sasrec_id_h3", "sasrec_id_h5", "gru4rec_mm_h3", "gru4rec_mm_h5", "sasrec_id_h3_seed43",
    ]  # fmt: skip
    for training in trainings:
        train_option(run, training)
        option_vectors(run, training)
    folder = run.paths.r12_model_dir("sasrec_id_h3")
    assert sorted(path.name for path in folder.iterdir()) == ["epoch_1.pt", "epoch_2.pt"]
    assert all(
        output_is_done(run.paths.r12_vectors_dir("gru4rec_mm_h5", e, f))
        for e in (1, 2)
        for f in FOLDS
    )
    train_option(run, trainings[0])  # recorded: skipped
    table = pl.read_csv(part_table_file(run.paths, "r12_training", "sasrec_id_h3"))
    assert table["epoch"].to_list() == [1, 2] and (table["steps"] > 0).all()
    assert table["n_samples"].n_unique() == 1 and (table["samples_seconds"] >= 0).all()
    for fold in FOLDS:
        # 5 trainings x 2 epochs and v2's R6 file.
        assert run_week(run, fold) == 5 * EPOCHS + 1
        assert run_week(run, fold) == 0
    rows = read_rows(part_table_file(run.paths, MEASURE_TABLE, "D1"), MEASURE_COLUMNS)
    assert all(0.0 <= float(row["statistic"]) <= 1.0 for row in rows)
    assert all(int(row["hits_at_max_in_r6"]) <= int(row["hits_at_max"]) for row in rows)
    r6_row = next(row for row in rows if row["option"] == "r6_v2")
    # v2's R6 is in the base: it adds nothing, and every hit of its first 400 is its own.
    assert (
        float(r6_row["statistic"]) == 0.0 and r6_row["hits_at_max"] == r6_row["hits_at_max_in_r6"]
    )
    accesses = read_rows(part_table_file(run.paths, "label_access", "D1"), LABEL_ACCESS_COLUMNS)
    assert [row["purpose"] for row in accesses] == [R12_SEARCH_LABELS_PURPOSE]
    check_stages(run)


def check_stages(run: R12Run) -> None:
    """The stages base, update and chain, the update chains, and part D."""
    # Two weeks can never be higher in 3 of them: the default stays.
    assert run_base(run) == ("sasrec_id_h3", EPOCHS)
    values = pl.read_csv(run.paths.diagnosis_table_file(BASE_VALUES_TABLE))
    assert values.height == 5 * EPOCHS + 1
    assert {"D1", "D2", "alone_100", "alone_400", "r6_share", "new_article"} <= set(values.columns)
    selection = read_rows(run.paths.diagnosis_table_file(BASE_SELECTION_TABLE), SELECTION_COLUMNS)
    assert selection[0]["reference"] == "sasrec_id_h3@2"
    for option in update_options(run.settings):
        run_update_chain(run, option)
    updates = pl.read_csv(part_table_file(run.paths, "r12_update", "lr1e-4_e2"))
    assert updates.select("trained_week", "predicts").rows() == [("D1", "D2")]
    assert (updates["n_new"] == updates["n_replay"]).all()  # replay 0.5: as many old as new
    accesses = read_rows(
        part_table_file(run.paths, "label_access", "update_lr1e-4_e2"), LABEL_ACCESS_COLUMNS
    )
    assert [(row["week"], row["purpose"]) for row in accesses] == [("D1", R12_UPDATE_ROWS_PURPOSE)]
    assert run_week(run, "D2") == len(update_options(run.settings))
    assert run_update(run) in {option.name for option in update_options(run.settings)}
    update_values = pl.read_csv(run.paths.diagnosis_table_file(UPDATE_VALUES_TABLE))
    assert "no_update" in set(update_values["option"])
    update_selection = read_rows(
        run.paths.diagnosis_table_file(UPDATE_SELECTION_TABLE), SELECTION_COLUMNS
    )
    assert update_selection[0]["reference"] == "lr1e-4_e2"
    run_chain(run)
    chain = pl.read_csv(run.paths.diagnosis_table_file(CHAIN_VALUES_TABLE))
    assert chain["option"].to_list() == ["r12_chain", "r12_base_alone"]
    # D1 is the base's in both rows.
    assert chain["D1"][0] == chain["D1"][1]
    for fold in FOLDS:
        part_d.keep_week(run, run.stage2, fold)
        week = run.stage2.search_week_dir(fold)
        assert output_is_done(week / "r12_model") and output_is_done(week / "r12_vectors")
        kept = pl.read_parquet(run.stage2.search_output_file(fold, "r12_sequential"))
        validate_candidates(kept, R12_SPEC, run.settings.ladder_max)
        assert np.isfinite(kept["score"].to_numpy()).all()
        part_d.keep_week(run, run.stage2, fold)  # recorded: skipped
