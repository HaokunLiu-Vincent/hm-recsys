"""The recall search end to end on a tiny workspace (hmrec.recall_search; v2-s2-m0).

One D week (D1) of the workspace of tests/unit/test_recall_diagnosis_generate.py: 4
customers, 8 articles, a label week and a poison line after it. First the frozen files of
v2-s1-m1 (the query list and the six v1 channels, R6 a stand-in that scores -article_idx);
then every step of a reduced grid (17 steps: 15 configurations, R6's vectors and R1, so
the test stays fast; the full grid is
checked in test_recall_search_measure_settings.py); then the evaluation. R6's vectors are a
stand-in with the same order as v2-s1-m1's stand-in R6, so the prefix check of R6 is exact.
"""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from test_recall_diagnosis_generate import RUNTIME, STAMP, purchase_lines, stand_in_r6
from weekly_example import build_workspace, write_processed

from hmrec.config import load_base_config, load_preprocess_config, load_selection_rule
from hmrec.csv_records import read_rows
from hmrec.data.day_index import date_to_day_index
from hmrec.data.folds import load_fold_manifest
from hmrec.data_manifest import file_entry, write_data_manifest
from hmrec.eval.label_access import LABEL_ACCESS_COLUMNS, SEARCH_LABELS_PURPOSE
from hmrec.locks import ALL_CHANNELS
from hmrec.paths import (
    ARTICLE_DEPARTMENTS_KEY,
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    recall_diagnosis_paths,
)
from hmrec.recall_diagnosis import generate as diagnosis_generate
from hmrec.recall_diagnosis.generate import GenerationRun, run_generation_step
from hmrec.recall_diagnosis.settings import load_recall_diagnosis_settings
from hmrec.recall_search import generate
from hmrec.recall_search.evaluate import (
    SELECTION_COLUMNS,
    EvaluationRun,
    keep_only,
    run_evaluation,
)
from hmrec.recall_search.generate import SearchRun, run_search_step
from hmrec.recall_search.records import step_is_done
from hmrec.recall_search.settings import kept_steps, parse_search_settings, week_steps
from hmrec.v2_runtime import with_v2_runtime
from hmrec.vectors import UserItemVectors

REPO = Path(__file__).resolve().parents[2]
ANCHOR = date(2020, 6, 3)
N_ARTICLES = 8


def reduced_settings(path: Path) -> dict:
    """The repository's search settings with smaller grids and D1 only."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    grids = raw["grids"]
    keep = {
        "r7_coldstart": {"scorer": ["content", "both"], "pool": ["fresh28"]},
        "r8_category_pop": {"taxonomy": ["product_type", "hierarchical_price"], "window": ["d180"]},
        "r9_content_active": {"weights": ["balanced"], "decay": ["tau30"]},
        "r10_transition": {"kind": ["directed", "swing"], "window": ["d90"]},
        "r11_trending": {
            "signal": ["momentum_3d", "price_drop"],
            "personalisation": ["index_age_global", "global"],
        },
        "r6_twotower": {"pool": ["active", "sold28"]},
    }
    raw["grids"] = {
        channel: {
            axis: {name: grids[channel][axis][name] for name in names}
            for axis, names in axes.items()
        }
        for channel, axes in keep.items()
    }
    raw["ablations"] = {
        "r8_category_pop": {
            "hierarchical_no_price": raw["ablations"]["r8_category_pop"]["hierarchical_no_price"]
        },
        "r9_content_active": {"text_only": raw["ablations"]["r9_content_active"]["text_only"]},
    }
    raw["folds"] = ["D1"]
    return raw


def write_inputs(repo, preprocess) -> None:  # noqa: ANN001  (the workspace's ProjectPaths)
    """Processed tables with the taxonomy, small content vectors and the departments table."""
    write_processed(
        repo, purchase_lines(date_to_day_index(ANCHOR, preprocess.day_zero)), 4, N_ARTICLES
    )
    pl.DataFrame(
        {
            "article_idx": list(range(N_ARTICLES)),
            "product_code": [0, 0, 1, 1, 2, 2, 3, 3],
            "product_type_no": [5, 5, 5, 5, 6, 6, 6, 6],
            "index_group_no": [1, 1, 2, 2, 1, 1, 2, 2],
        },
        schema={
            "article_idx": pl.Int32,
            "product_code": pl.Int32,
            "product_type_no": pl.Int16,
            "index_group_no": pl.Int8,
        },
    ).write_parquet(repo.articles_file)
    generator = np.random.default_rng(0)
    repo.processed_embeddings_dir.mkdir(parents=True, exist_ok=True)
    for file, width in (
        (repo.image_embeddings_by_idx_file, 512),
        (repo.text_embeddings_by_idx_file, 384),
    ):
        vectors = generator.normal(size=(N_ARTICLES, width)).astype(np.float32)
        np.save(file, vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    np.save(repo.image_embedding_mask_file, np.array([True] * 7 + [False]))
    np.save(repo.text_embedding_mask_file, np.ones(N_ARTICLES, dtype=bool))


def stand_in_vectors(run, fold, queries, inputs):  # noqa: ANN001, ANN201  (week_vectors' signature)
    """R6's vectors that score -article_idx, for every customer and article."""
    users = np.arange(4, dtype=np.int32)
    items = np.arange(N_ARTICLES, dtype=np.int32)
    return (
        UserItemVectors(
            users, np.ones((4, 1), dtype=np.float32), items, -items[:, None].astype(np.float32)
        ),
        "stand-in",
    )


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[SearchRun, EvaluationRun]:
    repo = build_workspace(tmp_path / "repo")
    preprocess = load_preprocess_config(repo.preprocess_config_file)
    write_inputs(repo, preprocess)
    bucket = tmp_path / "gcs" / "v2-bucket"
    (bucket / "inputs").mkdir(parents=True)
    repo.data_root.rename(bucket / "inputs" / "data")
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
    environment = {
        PIPELINE_INPUTS_ROOT_VARIABLE: str(bucket / "inputs"),
        PIPELINE_STATE_ROOT_VARIABLE: str(bucket / "states" / "s2m0"),
    }
    paths = recall_diagnosis_paths(repo, environment)
    scratch = replace(paths, state_root=paths.other_state_root("scratch/s2m0-search"))
    base = with_v2_runtime(load_base_config(paths.base_config_file), RUNTIME)
    manifest = load_fold_manifest(paths.fold_manifest_file)
    monkeypatch.setattr(diagnosis_generate, "twotower_for_week", stand_in_r6)
    diagnosis = load_recall_diagnosis_settings(paths.recall_diagnosis_config_file)
    frozen = GenerationRun(
        paths=paths, base=base, runtime=RUNTIME, preprocess=preprocess,
        settings=replace(diagnosis, folds=("D1",)), manifest=manifest, stamp=STAMP,
        run_id="frozen", script="v2_recall_generate.py",
    )  # fmt: skip
    for step in ("queries", *ALL_CHANNELS):
        run_generation_step(frozen, "D1", step)
    monkeypatch.setattr(generate, "week_vectors", stand_in_vectors)
    settings = parse_search_settings(
        reduced_settings(REPO / "configs" / "v2" / "recall_search.yaml")
    )
    search = SearchRun(
        paths=paths, scratch_paths=scratch, base=base, runtime=RUNTIME, preprocess=preprocess,
        settings=settings, manifest=manifest, departments_file=departments, stamp=STAMP,
        run_id="search-D1",
    )  # fmt: skip
    evaluation = EvaluationRun(
        paths=paths, scratch_paths=scratch, settings=settings,
        rule=load_selection_rule(paths.selection_rule_file), preprocess=preprocess,
        manifest=manifest, runtime=RUNTIME, stamp=STAMP,
        run_id="search-evaluate", script="v2_search_evaluate.py",
    )  # fmt: skip
    return search, evaluation


def test_every_step_then_the_evaluation(runs: tuple[SearchRun, EvaluationRun]) -> None:
    search, evaluation = runs
    paths = search.paths
    steps = week_steps(search.settings)
    # R7 2, R8 2 + 1 ablation, R9 1 + 1, R10 2, R11 4, R6 2: 15, after R6's vectors and R1.
    assert len(steps) == 2 + 15
    kept = kept_steps(search.settings)
    for step in steps:
        row = run_search_step(search, "D1", step)
        # R6's vectors, R1 and the defaults in the kept state; the others in scratch.
        scratch = search.scratch_paths
        state, other = (paths, scratch) if step in kept else (scratch, paths)
        assert row is not None and step_is_done(state, "D1", step)
        assert not other.search_record_file("D1", step).exists()
    # A step that is recorded is skipped; an unknown week or step is refused.
    assert run_search_step(search, "D1", steps[2]) is None
    with pytest.raises(ValueError, match="not a week and step"):
        run_search_step(search, "D2", steps[2])
    swing = search.scratch_paths.search_output_file("D1", "r10_transition.swing.d90")
    generated = pl.read_parquet(swing)
    assert generated["rank"].max() is not None
    tables = run_evaluation(evaluation)
    selection = read_rows(tables["search_selection"], SELECTION_COLUMNS)
    # One week cannot be higher in 3 of 4 weeks: every default stays (or goes to the user).
    assert {row["channel"] for row in selection} == {
        "r7_coldstart", "r8_category_pop", "r9_content_active", "r10_transition",
        "r11_trending", "r6_twotower",
    }  # fmt: skip
    assert all(row["rule_choice"] == row["default"] for row in selection)
    prefix = pl.read_csv(tables["search_prefix_check"])
    # The deeper R1 and R6 (stand-ins of the same order) equal v2-s1-m1's files.
    assert (prefix["only_new"] == 0).all() and (prefix["only_frozen"] == 0).all()
    accesses = read_rows(paths.diagnosis_table_file("label_access"), LABEL_ACCESS_COLUMNS)
    assert [(row["week"], row["purpose"]) for row in accesses][-1] == ("D1", SEARCH_LABELS_PURPOSE)
    configurations = pl.read_csv(tables["search_configurations"])
    assert configurations.height == 15 and configurations["statistic"].is_not_null().all()
    # Every default stayed, so nothing was kept from scratch; a channel the user decides
    # later is kept with keep_only: its file and record are copied, checked by sha256.
    assert pl.read_csv(tables["search_kept"]).is_empty()
    rows = keep_only(evaluation, "r10_transition.swing.d90")
    assert [row["week"] for row in rows] == ["D1"]
    assert rows[0]["kept_from"] == "scratch/s2m0-search/search/D1/r10_transition.swing.d90.parquet"
    assert paths.search_record_file("D1", "r10_transition.swing.d90").exists()
    with pytest.raises(FileExistsError, match="written once"):
        keep_only(evaluation, "r10_transition.swing.d90")
