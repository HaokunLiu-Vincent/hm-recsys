"""Part C end to end on a tiny workspace (hmrec.frozen_candidates; v2-s2-m3).

The workspace of tests/unit/test_r6_search_run.py (4 customers, 8 articles, 28 days of history
before D1's anchor, D1's label week, one line in D2's week), with the taxonomy and the
departments table of tests/unit/test_recall_search_run.py. A lock of eleven channels at
small quotas (every channel but R4, which part C does not generate), with R1-R3 and R5 from
v1's lock, R7-R11 from configs/v2/recall_selected.yaml and the chains of R6 and R12 starting
from new models of their real configurations (the start of each chain is written into the
stage-2 state, its sha256 into the lock), and two nested depths.

Part C runs with the generated week D2 and the update week D1 (the real weeks have no data
here): both chains update on D1, then every step of D2 (the query list, the two vectors, R5's
factors, the eleven channels, each written as parts), then the check, which must find every
row ok. The new code adds no date
filter of its own: the chains read through the stage-1 and R12 updates and the week through
the channels, whose poison-row tests are their own (test_twotower_chain.py,
test_recall_v2_r12.py, test_recall_v2_*.py, test_recall_r*.py).
"""

import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import torch
import yaml
from test_r6_search_run import write_two_tower_tables
from test_recall_diagnosis_generate import RUNTIME, STAMP
from weekly_example import build_workspace

from hmrec.config import load_base_config, load_preprocess_config
from hmrec.csv_records import read_rows
from hmrec.data.folds import load_fold_manifest
from hmrec.data_manifest import file_entry, write_data_manifest
from hmrec.eval.label_access import (
    CHAIN_ROWS_PURPOSE,
    FV_QUERY_LIST_PURPOSE,
    LABEL_ACCESS_COLUMNS,
)
from hmrec.frozen_candidates import chains
from hmrec.frozen_candidates.chains import CHAIN_COLUMNS, FINE_TUNE_KEYS, continue_chain
from hmrec.frozen_candidates.check import run_check
from hmrec.frozen_candidates.context import FrozenRun, stage2_paths
from hmrec.frozen_candidates.lock import (
    ChainModel,
    RecallLock,
    chain_entry,
    load_recall_lock,
    lock_document,
    new_entry,
    v1_entry,
    vector_entry,
    write_lock,
)
from hmrec.frozen_candidates.lock_inputs import update_of
from hmrec.frozen_candidates.models import r6_setup, r12_config, r12_tables
from hmrec.frozen_candidates.settings import FrozenSettings
from hmrec.frozen_candidates.steps import week_steps
from hmrec.frozen_candidates.week import run_week_step
from hmrec.locks import file_sha256
from hmrec.paths import (
    ARTICLE_DEPARTMENTS_KEY,
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    RecallDiagnosisPaths,
    recall_diagnosis_paths,
)
from hmrec.r6_search.models import new_model as new_r6_model
from hmrec.r6_search.models import tables_identity as r6_identity
from hmrec.r6_search.records import output_record, part_table_file
from hmrec.r6_search.settings import find_update, load_r6_search_settings
from hmrec.r12_search.settings import find_update as find_r12_update
from hmrec.r12_search.settings import load_r12_search_settings
from hmrec.recall.twotower.train import save_checkpoint
from hmrec.recall_v2.sequential.chain import update_runtime
from hmrec.recall_v2.sequential.train import new_model, save_sequence_checkpoint, tables_identity
from hmrec.v2_runtime import with_v2_runtime

N_ARTICLES = 8
STAGE2 = "states/s2m0-recall"
QUOTAS = {
    "r1_popularity": 3, "r2_repurchase": 2, "r3_sibling": 2, "r5_wals": 3,
    "r6_twotower": 3, "r7_coldstart": 2, "r8_category_pop": 2, "r9_content_active": 2,
    "r10_transition": 2, "r11_trending": 2, "r12_sequential": 3,
}  # fmt: skip
R6_BASE, R6_UPDATE = "history_50@2", "lr3e-4_e2"
R12_BASE, R12_UPDATE = "gru4rec_mm_h50@5", "lr1e-4_e1"


def write_tables(repo: RecallDiagnosisPaths, bucket: Path) -> None:
    """The articles with the taxonomy's dtypes, and the departments table with its manifest."""
    articles = pl.read_parquet(repo.articles_file).with_columns(
        pl.col("product_type_no").cast(pl.Int16), pl.col("index_group_no").cast(pl.Int8)
    )
    articles.write_parquet(repo.articles_file)
    departments = bucket / "inputs" / ARTICLE_DEPARTMENTS_KEY
    departments.parent.mkdir(parents=True)
    pl.DataFrame(
        {"article_idx": list(range(N_ARTICLES)), "department_no": [7, 7, 8, 8, 7, 7, 8, 8]},
        schema={"article_idx": pl.Int32, "department_no": pl.Int16},
    ).write_parquet(departments)
    write_data_manifest(
        repo.article_departments_manifest_file,
        [file_entry(bucket / "inputs", ARTICLE_DEPARTMENTS_KEY)],
    )


def one_file(folder: str, file: Path) -> tuple[str, dict[str, object]]:
    """A kept model folder and its record holding one file."""
    return folder, {"files": {file.name: file_sha256(file)}}


def start_models(run: FrozenRun) -> dict[str, dict[str, object]]:
    """New models of R6's and R12's real configurations as the chains' starts.

    They are written into the stage-2 state; returns the model entries of the lock.
    """
    entries = {}
    r6_update = update_of(
        find_update(load_r6_search_settings(run.paths.r6_search_config_file), R6_UPDATE)
    )
    chain = ChainModel("r6", R6_BASE, "", "", "", "", r6_update)
    setup = r6_setup(run, chain)
    # As in v2-s2-m1: the base's checkpoint holds the model's identity, the update's does not.
    folder = run.stage2.search_week_dir("D1") / "r6v2_model"
    base_file, start_file = folder / "epoch_2.pt", folder / "D0.pt"
    model = new_r6_model(setup.tables, setup.config, run.preprocess)
    save_checkpoint(model, base_file, {"model_identity": r6_identity(setup.tables)})
    save_checkpoint(model, start_file, {"option": R6_UPDATE})
    models = {"base": one_file("search/D1/r6v2_model", base_file),
              "start": one_file("search/D1/r6v2_model", start_file)}  # fmt: skip
    entries["r6"] = chain_entry(R6_BASE, r6_update, models)
    r12_update = update_of(
        find_r12_update(load_r12_search_settings(run.paths.r12_search_config_file), R12_UPDATE)
    )
    config = r12_config(run, ChainModel("r12", R12_BASE, "", "", "", "", r12_update))
    tables = r12_tables(run)
    r12_file = run.stage2.search_week_dir("D1") / "r12_model" / "start.pt"
    identity = {"model_identity": tables_identity(config, tables)}
    save_sequence_checkpoint(new_model(config, tables, run.preprocess), r12_file, identity)
    models = {"base": one_file("search/D1/r12_model", r12_file),
              "start": one_file("search/D1/r12_model", r12_file)}  # fmt: skip
    entries["r12"] = chain_entry(R12_BASE, r12_update, models)
    return entries


def write_test_lock(run: FrozenRun, models: dict[str, dict[str, object]]) -> Path:
    """The lock of the twelve channels at QUOTAS (written once, as part B does)."""
    selected = yaml.safe_load(run.paths.recall_selected_file.read_text())["channels"]
    lock_file = run.paths.channels_lock_file
    channels: dict[str, dict[str, Any]] = {}
    for channel, quota in QUOTAS.items():
        if channel == "r6_twotower":
            channels[channel] = vector_entry(quota, "r6_twotower.v2_1000", models["r6"])
        elif channel == "r12_sequential":
            channels[channel] = vector_entry(quota, "r12_sequential", models["r12"])
        elif channel in selected:
            channels[channel] = new_entry(quota, selected[channel], selected[channel]["selected"])
        else:
            relative = str(lock_file.relative_to(run.paths.project_root))
            channels[channel] = v1_entry(quota, relative, file_sha256(lock_file))
    union = {"budget": sum(QUOTAS.values()), "form": "curve", "dropped": []}
    shallow = {channel: quota - 1 for channel, quota in QUOTAS.items() if quota > 2}
    depths = [{"budget": sum(shallow.values()), "quotas": shallow},
              {"budget": sum(QUOTAS.values()), "quotas": QUOTAS}]  # fmt: skip
    path = run.paths.state_root.parent / "recall.lock.yaml"
    write_lock(path, lock_document(union, channels, {"stage2_state": STAGE2}, depths))
    return path


@pytest.fixture
def run(tmp_path: Path) -> FrozenRun:
    repo = build_workspace(tmp_path / "repo")
    preprocess = load_preprocess_config(repo.preprocess_config_file)
    write_two_tower_tables(repo, preprocess)
    bucket = tmp_path / "gcs" / "v2-bucket"
    (bucket / "inputs").mkdir(parents=True)
    repo.data_root.rename(bucket / "inputs" / "data")
    environment = {
        PIPELINE_INPUTS_ROOT_VARIABLE: str(bucket / "inputs"),
        PIPELINE_STATE_ROOT_VARIABLE: str(bucket / "states" / "s2m3-candidates"),
    }
    paths = recall_diagnosis_paths(repo, environment)
    write_tables(paths, bucket)
    settings = FrozenSettings(("D2",), "states/s2m3-candidates", "D1", {}, query_chunk_size=2)
    # The setup needs the run's paths before the lock exists: a lock without channels first.
    empty_lock = RecallLock(0, {}, {}, {}, STAGE2, {})
    first = FrozenRun(
        paths=paths, stage2=replace(paths, state_root=paths.other_state_root(STAGE2)),
        base=with_v2_runtime(load_base_config(paths.base_config_file), RUNTIME),
        runtime=RUNTIME, preprocess=preprocess, settings=settings, lock=empty_lock,
        manifest=load_fold_manifest(paths.fold_manifest_file), device="cpu", stamp=STAMP,
        run_id="test-run", script="v2_frozen_test.py",
    )  # fmt: skip
    lock = load_recall_lock(write_test_lock(first, start_models(first)))
    return replace(first, lock=lock, stage2=stage2_paths(paths, lock))


def test_the_chains_the_week_and_the_check(run: FrozenRun) -> None:
    for chain in ("r6", "r12"):
        continue_chain(run, chain)
        continue_chain(run, chain)  # every week committed: nothing runs again
        rows = read_rows(part_table_file(run.paths, "chain", chain), CHAIN_COLUMNS)
        assert [(row["trained_week"], row["predicts"]) for row in rows] == [("D1", "D2")]
        accesses = read_rows(
            part_table_file(run.paths, "label_access", f"chain_{chain}"), LABEL_ACCESS_COLUMNS
        )
        assert [(row["week"], row["purpose"]) for row in accesses] == [("D1", CHAIN_ROWS_PURPOSE)]
        # v2-s6-m3: the committed model's record says how its update ended.
        fitted = output_record(run.paths.chain_model_dir(chain, "D1"))["fine_tune"]
        assert tuple(fitted) == FINE_TUNE_KEYS and fitted["steps"] == int(rows[0]["steps"])
        assert fitted["epochs"] >= 1 and math.isfinite(fitted["mean_train_loss"])
        # R6's fine-tune has always been deterministic on Linux and never on macOS; R12's only when
        # its caller asks.
        r6_setting = "deterministic" if sys.platform == "linux" else "none"
        assert fitted["runtime"] == (r6_setting if chain == "r6" else "none")
        # v2-s6-m5: and how many of the model's tensors the update changed.
        changed = output_record(run.paths.chain_model_dir(chain, "D1"))["changed_tensors"]
        model = torch.load(run.paths.chain_model_dir(chain, "D1") / "D1.pt", weights_only=True)
        assert changed["total"] == len(model["state_dict"])
        assert 0 < changed["differing"] <= changed["total"]
    checkpoint = torch.load(run.paths.chain_model_dir("r12", "D1") / "D1.pt", weights_only=True)
    assert checkpoint["metadata"]["fine_tune"] == fitted
    steps = week_steps(run.lock)
    assert steps[:4] == ["queries", "r6v2_vectors", "r12_vectors", "r5_factors"]
    assert len(steps) == 4 + len(QUOTAS)
    for step in steps:
        row = run_week_step(run, "D2", step)
        assert row is not None and row["step"] == step
    assert run_week_step(run, "D2", "r1_popularity") is None  # recorded: skipped
    accesses = read_rows(part_table_file(run.paths, "label_access", "D2"), LABEL_ACCESS_COLUMNS)
    assert [(row["week"], row["purpose"]) for row in accesses] == [("D2", FV_QUERY_LIST_PURPOSE)]
    # D2's only buyer is customer 3; every channel lists at most its quota for it.
    for channel, quota in QUOTAS.items():
        candidates = pl.read_parquet(
            run.paths.search_week_dir("D2") / channel / "part-00000.parquet"
        )
        longest = candidates.group_by("query_id").len()["len"].to_list()
        assert all(length <= quota for length in longest), channel
    factors = run.paths.search_week_dir("D2") / "r5_factors"
    assert (factors / "item_vectors.npy").exists()
    assert run_check(run)
    checks = pl.read_csv(run.paths.diagnosis_table_file("frozen_check"))
    assert (checks["status"] == "ok").all()
    assert checks.height == len(steps) + len(run.lock.depths)
    unions = checks.filter(pl.col("step").str.starts_with("union_"))["rows"].to_list()
    assert len(unions) == 2 and unions[0] <= unions[1]
    chain_checks = pl.read_csv(run.paths.diagnosis_table_file("chain_check"))
    assert chain_checks["chain"].to_list() == ["r6", "r12"]
    assert (chain_checks["status"] == "ok").all()


@pytest.mark.parametrize("chain", ["r6", "r12"])
def test_an_update_that_trains_nothing_is_not_committed(
    run: FrozenRun, monkeypatch: pytest.MonkeyPatch, chain: str
) -> None:
    # The locked update with an optimizer whose steps do nothing: every batch runs, and a loss is
    # recorded. The file it saves is still another file than its parent's (its metadata name the new
    # week), so only the tensors tell.
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *_: None)
    with pytest.raises(chains.UntrainedUpdateError, match="trained nothing: all .* tensors equal"):
        continue_chain(run, chain)
    folder = run.paths.chain_model_dir(chain, "D1")
    assert not folder.exists() and not folder.with_name("D1.json").exists()
    assert not part_table_file(run.paths, "chain", chain).exists()
    (saved,) = run.paths.chains_staging_dir(run.run_id).rglob("D1.pt")
    parent = run.stage2.state_root / run.lock.chains[chain].start_file
    assert file_sha256(saved) != file_sha256(parent)


def test_tensors_are_compared_bit_for_bit(tmp_path: Path) -> None:
    def saved(name: str, **tensors: torch.Tensor) -> Path:
        torch.save({"state_dict": tensors, "metadata": {}}, tmp_path / name)
        return tmp_path / name

    weights, scale = torch.tensor([[1.0, float("nan")], [0.0, 2.0]]), torch.tensor(3.0)
    parent = saved("parent.pt", weights=weights, scale=scale, ids=torch.arange(3))
    # NaN equals NaN here (torch.equal says no), so a model of NaN is no change either.
    with pytest.raises(chains.UntrainedUpdateError, match="all 3 tensors equal its parent's"):
        chains.changed_tensors(
            parent, saved("same.pt", weights=weights.clone(), scale=scale, ids=torch.arange(3))
        )
    # The smallest change of one value counts, and so does 0.0 that became -0.0.
    nudged = torch.nextafter(scale, torch.tensor(4.0))
    negative = torch.tensor([[1.0, float("nan")], [-0.0, 2.0]])
    for name, tensors, differing in (
        ("one.pt", {"weights": weights, "scale": nudged}, 1),
        ("two.pt", {"weights": negative, "scale": nudged}, 2),
    ):
        file = saved(name, ids=torch.arange(3), **tensors)
        assert chains.changed_tensors(parent, file) == {"differing": differing, "total": 3}
    for name, tensors in (
        ("names.pt", {"weights": weights, "scale": scale}),
        ("shapes.pt", {"weights": weights.flatten(), "scale": scale, "ids": torch.arange(3)}),
        ("types.pt", {"weights": weights.half(), "scale": scale, "ids": torch.arange(3)}),
    ):
        with pytest.raises(ValueError, match="the update's tensors are not those of its parent"):
            chains.changed_tensors(parent, saved(name, **tensors))


def test_r12s_update_runs_under_the_setting_its_caller_asks_for(
    run: FrozenRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On Linux the setting is torch's deterministic algorithms; here the platform is given, so the
    # laptop runs the same branch.
    monkeypatch.setattr(chains, "update_runtime", lambda asked: update_runtime(asked, "linux"))
    chains.continue_r12(run, run.lock.chains["r12"], deterministic=True)
    record = output_record(run.paths.chain_model_dir("r12", "D1"))
    assert record["fine_tune"]["runtime"] == "deterministic"
    assert not torch.are_deterministic_algorithms_enabled()
