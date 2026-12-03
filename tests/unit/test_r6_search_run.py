"""The search of R6 end to end on a tiny workspace (hmrec.r6_search; v2-s2-m1).

The workspace of tests/unit/test_recall_diagnosis_generate.py: 4 customers, 8 articles, 28
days of history before D1's anchor, D1's label week (customers 0, 1, 2) and one line in D2's
week (customer 3). The stage-2 state holds the frozen files of v2-s1-m1 for D1 and D2 (R6 a
stand-in) and v1's R6 file at 700 (a copy of that stand-in). The search runs with a tiny model
(the lock's settings with small layers, history 3, 2 epochs, batch 4), two weeks (D1, D2;
D2 also the update week), the baseline, one margin seed, two options and the ablation, on the
CPU: arrays, training with a checkpoint per epoch, vectors, the week jobs, the stages qualify,
base, update and chain, and the update chains between them.
"""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from test_recall_diagnosis_generate import RUNTIME, STAMP, purchase_lines, stand_in_r6
from test_twotower_model import TINY_MODEL
from weekly_example import build_workspace, write_processed

from hmrec.config import load_base_config, load_preprocess_config, parse_twotower_config
from hmrec.csv_records import read_rows
from hmrec.data.day_index import date_to_day_index
from hmrec.data.folds import load_fold_manifest
from hmrec.data_manifest import file_entry, write_data_manifest
from hmrec.eval.label_access import (
    LABEL_ACCESS_COLUMNS,
    R6_SEARCH_LABELS_PURPOSE,
    R6_UPDATE_ROWS_PURPOSE,
)
from hmrec.locks import ALL_CHANNELS, load_twotower_lock
from hmrec.paths import (
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    recall_diagnosis_paths,
)
from hmrec.r6_search import arrays as arrays_module
from hmrec.r6_search import part_d
from hmrec.r6_search.arrays import MATCHES_V1, NOT_COMPARED, build_arrays, run_arrays
from hmrec.r6_search.context import SearchRun, stage2_paths
from hmrec.r6_search.measure import MEASURE_COLUMNS, run_week
from hmrec.r6_search.records import MEASURE_TABLE, output_is_done, part_table_file
from hmrec.r6_search.settings import (
    V1_BASE,
    find_training,
    load_r6_search_settings,
    option_config,
    update_options,
)
from hmrec.r6_search.stages import (
    BASE_SELECTION_TABLE,
    BASE_VALUES_TABLE,
    CHAIN_SELECTION_TABLE,
    QUALIFY_COLUMNS,
    QUALIFY_TABLE,
    SELECTION_COLUMNS,
    UPDATE_SELECTION_TABLE,
    UPDATE_VALUES_TABLE,
    all_trainings,
    run_base,
    run_chain,
    run_qualify,
    run_update,
)
from hmrec.r6_search.train import option_vectors, train_option, week_inputs_of, write_week_vectors
from hmrec.r6_search.update import run_update_chain
from hmrec.recall.twotower.data import write_training_arrays
from hmrec.recall_diagnosis import generate as diagnosis_generate
from hmrec.recall_diagnosis.generate import GenerationRun, run_generation_step
from hmrec.recall_diagnosis.records import verified_step_file, write_new_table
from hmrec.recall_diagnosis.settings import load_recall_diagnosis_settings
from hmrec.recall_search.records import file_hashes, write_record
from hmrec.v2_runtime import with_v2_runtime

REPO = Path(__file__).resolve().parents[2]
ANCHOR = date(2020, 6, 3)
N_ARTICLES = 8
EPOCHS = 2
FOLDS = ("D1", "D2")


def write_two_tower_tables(repo, preprocess) -> None:  # noqa: ANN001  (the workspace's ProjectPaths)
    """Customers with v1's three profile fields, articles with the seven code columns, vectors."""
    write_processed(
        repo, purchase_lines(date_to_day_index(ANCHOR, preprocess.day_zero)), 4, N_ARTICLES
    )
    pl.DataFrame(
        {
            "customer_idx": [0, 1, 2, 3],
            "age_bucket": ["AGE_18_24", "AGE_25_34", "AGE_18_24", "AGE_35_44"],
            "club_member_status": ["ACTIVE", None, "ACTIVE", "PRE-CREATE"],
            "fashion_news_frequency": ["NONE", "Regularly", None, "NONE"],
        },
        schema_overrides={"customer_idx": pl.Int32},
    ).write_parquet(repo.customers_file)
    pl.DataFrame(
        {
            "article_idx": list(range(N_ARTICLES)),
            "product_code": [0, 0, 1, 1, 2, 2, 3, 3],
            "product_type_no": [5, 5, 5, 5, 6, 6, 6, 6],
            "product_group_name": ["a", "a", "b", "b", "a", "b", "a", "b"],
            "garment_group_no": [1] * N_ARTICLES,
            "index_group_no": [1, 1, 2, 2, 1, 1, 2, 2],
            "section_no": [1, 2, 3, 4, 5, 6, 7, 8],
            "colour_group_code": [1, 2, 3, 4, 5, 6, 7, 8],
        },
        schema_overrides={"article_idx": pl.Int32},
    ).write_parquet(repo.articles_file)
    generator = np.random.default_rng(0)
    repo.processed_embeddings_dir.mkdir(parents=True, exist_ok=True)
    for file, width in (
        (repo.image_embeddings_by_idx_file, preprocess.embeddings.image_dim),
        (repo.text_embeddings_by_idx_file, preprocess.embeddings.text_dim),
    ):
        np.save(file, generator.normal(size=(N_ARTICLES, width)).astype(np.float32))
    np.save(repo.image_embedding_mask_file, np.array([True] * 7 + [False]))
    np.save(repo.text_embedding_mask_file, np.ones(N_ARTICLES, dtype=bool))


def freeze_stage2(paths, base, preprocess, monkeypatch) -> None:  # noqa: ANN001
    """The frozen files of v2-s1-m1 for D1 and D2, and v1's R6 file at 700 of v2-s2-m0."""
    monkeypatch.setattr(diagnosis_generate, "twotower_for_week", stand_in_r6)
    diagnosis = load_recall_diagnosis_settings(paths.recall_diagnosis_config_file)
    frozen = GenerationRun(
        paths=paths, base=base, runtime=RUNTIME, preprocess=preprocess,
        settings=replace(diagnosis, folds=FOLDS),
        manifest=load_fold_manifest(paths.fold_manifest_file),
        stamp=STAMP, run_id="frozen", script="v2_recall_generate.py",
    )  # fmt: skip
    for fold in FOLDS:
        for step in ("queries", *ALL_CHANNELS):
            run_generation_step(frozen, fold, step)
        target = paths.search_output_file(fold, "r6_twotower.active")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(verified_step_file(paths, fold, "r6_twotower").read_bytes())
        write_record(
            paths.search_record_file(fold, "r6_twotower.active"), {"files": file_hashes(target)}
        )


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SearchRun:
    repo = build_workspace(tmp_path / "repo")
    preprocess = load_preprocess_config(repo.preprocess_config_file)
    write_two_tower_tables(repo, preprocess)
    bucket = tmp_path / "gcs" / "v2-bucket"
    (bucket / "inputs").mkdir(parents=True)
    repo.data_root.rename(bucket / "inputs" / "data")
    environment = {
        PIPELINE_INPUTS_ROOT_VARIABLE: str(bucket / "inputs"),
        PIPELINE_STATE_ROOT_VARIABLE: str(bucket / "scratch" / "s2m1-r6"),
    }
    paths = recall_diagnosis_paths(repo, environment)
    base = with_v2_runtime(load_base_config(paths.base_config_file), RUNTIME)
    settings = replace(
        load_r6_search_settings(paths.r6_search_config_file),
        folds=FOLDS,
        update_folds=("D2",),
        reference_epoch=EPOCHS,
        margin_seeds=(43,),
        options={"temperature_010": {"temperature": 0.1}, "history_50": {"history_length": 50}},
    )
    freeze_stage2(stage2_paths(paths, settings), base, preprocess, monkeypatch)
    lock = load_twotower_lock(paths.twotower_lock_file)
    locked = parse_twotower_config(lock.channel.config)
    tiny = replace(
        locked,
        history_length=3,
        model=TINY_MODEL,
        training=replace(locked.training, epochs=EPOCHS, batch_size=4, device="cpu"),
    )
    return SearchRun(
        paths=paths, stage2=stage2_paths(paths, settings), base=base, runtime=RUNTIME,
        preprocess=preprocess, settings=settings,
        manifest=load_fold_manifest(paths.fold_manifest_file),
        lock=lock, lock_config=tiny, device="cpu", stamp=STAMP, run_id="test-run",
        script="v2_r6_test.py",
    )  # fmt: skip


def write_v1_manifest(run: SearchRun, tmp_path: Path, wrong: bool = False) -> None:
    """A manifest of 'v1's arrays' equal to the tiny baseline's arrays (or with one wrong file)."""
    config = option_config(run.lock_config, find_training(all_trainings(run), "baseline"), "cpu")
    arrays, n_articles = build_arrays(run, config.base_window, config.history_length)
    root = tmp_path / ("v1-wrong" if wrong else "v1")
    folder = root / "artifacts" / "twotower" / "data" / "base"
    write_training_arrays(arrays, folder, {"padding_idx": n_articles})
    if wrong:
        np.save(folder / "group_id.npy", np.zeros(1, dtype=np.int32))
    names = sorted(path.name for path in folder.glob("*.npy"))
    entries = [file_entry(root, f"artifacts/twotower/data/base/{name}") for name in names]
    write_data_manifest(run.paths.r6_v1_arrays_manifest_file, entries)


def test_arrays_are_v1s_and_poison_after_the_anchor_changes_nothing(
    run: SearchRun, tmp_path: Path
) -> None:
    config = option_config(run.lock_config, find_training(all_trainings(run), "baseline"), "cpu")
    write_v1_manifest(run, tmp_path, wrong=True)
    with pytest.raises(ValueError, match="differ from v1's arrays"):
        run_arrays(run, config)
    # The failed set stays where it was staged; a new run id builds it again.
    write_v1_manifest(run, tmp_path)
    again = replace(run, run_id="test-run-2")
    row = run_arrays(again, config)
    assert row is not None and row["matches_v1"] == MATCHES_V1 and row["key"] == "w182_h3"
    assert run_arrays(again, config) is None  # recorded: skipped
    history = option_config(run.lock_config, find_training(all_trainings(run), "history_50"), "cpu")
    other = run_arrays(again, history)
    assert other is not None and other["matches_v1"] == NOT_COMPARED
    # The purchases on and after D1's anchor (D1's week, the line in D2's) are never read.
    built, _ = build_arrays(run, config.base_window, config.history_length)
    days = date_to_day_index(ANCHOR, run.preprocess.day_zero)
    assert int(built.t_dat_day.max()) < days


def test_the_whole_search(run: SearchRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_v1_manifest(run, tmp_path)
    monkeypatch.setattr(arrays_module, "compare_with_v1", lambda *_: MATCHES_V1)
    trainings = all_trainings(run)
    for option in trainings:
        config = option_config(run.lock_config, option, "cpu")
        if not output_is_done(run.paths.r6_arrays_dir(f"w182_h{config.history_length}")):
            run_arrays(run, config)
    names = [option.name for option in trainings]
    assert names == ["baseline", "temperature_010", "history_50", "baseline_seed43", "v1_profile"]
    for option in trainings:
        train_option(run, option)
        option_vectors(run, option, EPOCHS)
    # Every epoch has a checkpoint; every (epoch, week) its vectors; a second run skips both.
    folder = run.paths.r6_model_dir("baseline")
    assert sorted(path.name for path in folder.iterdir()) == ["epoch_1.pt", "epoch_2.pt"]
    assert all(
        output_is_done(run.paths.r6_vectors_dir("baseline", e, f)) for e in (1, 2) for f in FOLDS
    )
    train_option(run, trainings[0])
    training = pl.read_csv(part_table_file(run.paths, "r6_training", "baseline"))
    assert training["epoch"].to_list() == [1, 2] and (training["steps"] > 0).all()
    # The reference V1_BASE: here a stand-in (the baseline's epoch 2), with the same writer.
    stand_in = load_checkpoint_resources(run)
    write_week_vectors(
        run, stand_in[0], stand_in[1],
        lambda fold: run.paths.r6_vectors_dir(V1_BASE, EPOCHS, fold), (V1_BASE, EPOCHS),
        week_inputs_of(run),
    )  # fmt: skip
    for fold in FOLDS:
        added = run_week(run, fold, EPOCHS)
        # 5 trainings x 2 epochs, V1_BASE and v1's R6 file.
        assert added == 5 * EPOCHS + 2
        assert run_week(run, fold, EPOCHS) == 0
    rows = read_rows(part_table_file(run.paths, MEASURE_TABLE, "D1"), MEASURE_COLUMNS)
    statistics = {(row["option"], row["epoch"]): float(row["statistic"]) for row in rows}
    assert all(0.0 <= value <= 1.0 for value in statistics.values())
    accesses = read_rows(part_table_file(run.paths, "label_access", "D1"), LABEL_ACCESS_COLUMNS)
    assert [row["purpose"] for row in accesses] == [R6_SEARCH_LABELS_PURPOSE]
    run_qualify(run, EPOCHS)
    qualify = read_rows(run.paths.diagnosis_table_file(QUALIFY_TABLE), QUALIFY_COLUMNS)
    assert [row["option"] for row in qualify] == ["temperature_010", "history_50"]
    # Two weeks can never be higher in 3: nothing qualifies, no combination.
    assert all(row["qualifies"] == "no" for row in qualify)
    assert len(all_trainings(run)) == len(trainings)
    chosen = run_base(run, EPOCHS)
    assert chosen == ("baseline", EPOCHS)
    values = pl.read_csv(run.paths.diagnosis_table_file(BASE_VALUES_TABLE))
    assert values.height == 5 * EPOCHS + 1
    assert set(values.columns) >= {
        "D1",
        "D2",
        "alone_100",
        "alone_700",
        "new_article",
        "no_history",
    }
    for option in update_options(run.settings):
        run_update_chain(run, option)
    updates = pl.read_csv(part_table_file(run.paths, "r6_update", "lr1e-4_e2"))
    assert updates.select("trained_week", "predicts").rows() == [("D1", "D2")]
    assert (updates["n_new"] == updates["n_replay"]).all()  # replay 0.5: as many old rows as new
    update_accesses = read_rows(
        part_table_file(run.paths, "label_access", "update_lr1e-4_e2"), LABEL_ACCESS_COLUMNS
    )
    assert [(row["week"], row["purpose"]) for row in update_accesses] == [
        ("D1", R6_UPDATE_ROWS_PURPOSE)
    ]
    assert run_week(run, "D2", EPOCHS) == len(update_options(run.settings))
    run_update(run)
    update_values = pl.read_csv(run.paths.diagnosis_table_file(UPDATE_VALUES_TABLE))
    assert set(update_values["option"]) == {o.name for o in update_options(run.settings)} | {
        "no_update"
    }
    selection = read_rows(run.paths.diagnosis_table_file(UPDATE_SELECTION_TABLE), SELECTION_COLUMNS)
    assert selection[0]["reference"] == "lr1e-4_e2"
    replaces = run_chain(run)
    chain = read_rows(run.paths.diagnosis_table_file(CHAIN_SELECTION_TABLE), SELECTION_COLUMNS)
    # Two weeks cannot be higher in 3 of them: v1's R6 stays.
    assert not replaces and chain[0]["chosen"] == "v1_chain"
    base_selection = read_rows(
        run.paths.diagnosis_table_file(BASE_SELECTION_TABLE), SELECTION_COLUMNS
    )
    assert float(chain[0]["margin"]) == max(
        float(base_selection[0]["margin"]), float(selection[0]["margin"])
    )
    # Part D refuses while v1's R6 stays.
    with pytest.raises(ValueError, match="v1's R6 stays"):
        part_d.load_part_d(run)
    check_part_d(run, monkeypatch)


def stand_in(paths, fold: str, name: str) -> None:  # noqa: ANN001  (the stage-2 paths)
    """A configuration's file in the stage-2 state: a copy of R1's frozen file, with its record."""
    target = paths.search_output_file(fold, name)
    if paths.search_record_file(fold, name).exists():
        return
    target.write_bytes(verified_step_file(paths, fold, "r1_popularity").read_bytes())
    write_record(paths.search_record_file(fold, name), {"files": file_hashes(target)})


def check_part_d(run: SearchRun, monkeypatch: pytest.MonkeyPatch) -> None:
    """Part D as if the chain had chosen v2's R6 (the table is replaced in this test only)."""
    table = run.paths.diagnosis_table_file(CHAIN_SELECTION_TABLE)
    rows = read_rows(table, SELECTION_COLUMNS)
    table.unlink()
    write_new_table(table, SELECTION_COLUMNS, [{**rows[0], "chosen": "v2_chain"}])
    part = part_d.load_part_d(run)
    # R7 again: a stand-in file (the real channel is tested in test_recall_v2_r7.py).
    monkeypatch.setattr(
        part_d, "generate_r7",
        lambda part, fold, vectors, settings, staged: staged.write_bytes(
            verified_step_file(part.stage2, fold, "r1_popularity").read_bytes()
        ),
    )  # fmt: skip
    for fold in FOLDS:
        part_d.generate_week(part, fold)
        week = run.stage2.search_week_dir(fold)
        assert output_is_done(week / "r6v2_model") and output_is_done(week / "r6v2_vectors")
        v2 = pl.read_parquet(run.stage2.search_output_file(fold, "r6_twotower.v2"))
        assert v2["rank"].max() is not None
        # v1's R6 file is untouched.
        assert run.stage2.search_record_file(fold, "r6_twotower.active").exists()
        for name in part_d.measured_names(part):
            if not name.endswith(part_d.R6V2_SUFFIX):
                stand_in(run.stage2, fold, name)
    selection = part_d.run_evaluation_again(part)
    assert [row["channel"] for row in selection] == [
        "r7_coldstart", "r8_category_pop", "r9_content_active", "r10_transition", "r11_trending",
    ]  # fmt: skip
    assert selection[0]["measured_as"] == "r7_coldstart.r6.fresh14.r6v2"
    assert all(row["still_selected"] in ("yes", "no") for row in selection)
    accesses = read_rows(part_table_file(run.stage2, "label_access", "r6v2"), LABEL_ACCESS_COLUMNS)
    assert [row["week"] for row in accesses] == list(FOLDS)


def load_checkpoint_resources(run: SearchRun):  # noqa: ANN201  (a test helper)
    """The baseline's last epoch as a loaded model and its configuration."""
    from hmrec.r6_search.models import load_checked_model, load_model_tables  # noqa: PLC0415
    from hmrec.r6_search.records import output_record  # noqa: PLC0415

    option = find_training(all_trainings(run), "baseline")
    config = option_config(run.lock_config, option, "cpu")
    tables = load_model_tables(run.paths, run.preprocess, run.settings.v1_profile[:1])
    folder = run.paths.r6_model_dir("baseline")
    name = f"epoch_{EPOCHS}.pt"
    sha256 = output_record(folder)["files"][name]
    resources = load_checked_model(
        tables, config, run.preprocess, folder / name, sha256, torch.device("cpu")
    )
    return resources, config
