"""Part D: keep the files of the selected chain of R12 (v2-s2-m2; docs/proposal.md §5.5).

One CPU job per D week (scripts/v2_r12_part_d.py --folds Dk --search-state scratch/s2m2-r12,
--part Dk) runs on the stage-2 state (settings.stage2_state) and reads the search's state.
It writes only the week's files, each committed with its record last, under names of
their own:

    search/{fold}/r12_model/              the model that predicts the week (D1: the base at
                                          its epoch; D2-D4: the update after the week before)
    search/{fold}/r12_vectors/            its vectors of the week
    search/{fold}/r12_sequential.parquet  R12 at its maximum cutoff (400) on A(a), scored
                                          from those vectors with the torch path on the CPU

The chain is read from the selection tables of the search's state (r12_base_selection.csv,
r12_update_selection.csv). Whether R12 enters the union is decided in v2-s2-m3, not here.
Reads no label. Torch side; no lightgbm.
"""

from pathlib import Path
from typing import Any

import torch

from hmrec.config import load_catalog_config
from hmrec.gpu_compute.scoring import candidates_from_vectors_torch
from hmrec.logging_utils import get_logger
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import SOURCE_BASE, commit_folder, output_is_done, verified_folder
from hmrec.r6_search.select import NO_EPOCH
from hmrec.r12_search.context import R12Run
from hmrec.r12_search.stages import chain_parts
from hmrec.r12_search.train import checkpoint_name
from hmrec.recall.base import write_candidates
from hmrec.recall.build import twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall_diagnosis.records import move_into_place, read_week_queries
from hmrec.recall_search.records import file_hashes, write_record
from hmrec.recall_v2.sequential.infer import R12_CHANNEL, R12_SPEC, load_sequence_vectors

LOGGER = get_logger("r12_search.part_d")
MODEL_FOLDER = "r12_model"
VECTORS_FOLDER = "r12_vectors"


def week_source(search: R12Run, fold: str) -> tuple[Path, Path]:
    """(the model file, the vectors folder) of the selected chain predicting `fold`, checked.

    Raises:
        ValueError: If `fold` is not a week of the chain.
    """
    for week, source, option, epoch in chain_parts(search):
        if week != fold:
            continue
        if source == SOURCE_BASE:
            folder = verified_folder(search.paths.r12_model_dir(option))
            vectors = verified_folder(search.paths.r12_vectors_dir(option, epoch, fold))
            return folder / checkpoint_name(epoch), vectors
        if epoch != NO_EPOCH:
            raise ValueError(f"an update chain has no epoch, got {(week, source, option, epoch)}")
        models = verified_folder(search.paths.r12_update_dir(option))
        trained = search.settings.folds[search.settings.folds.index(fold) - 1]
        vectors = verified_folder(search.paths.r12_update_vectors_dir(option, fold))
        return models / f"{trained}.pt", vectors
    raise ValueError(f"{fold} is not a week of R12's chain")


def copy_folder(files: list[Path], staged: Path, target: Path, fields: dict[str, Any]) -> None:
    """Copy files into a staging folder, then commit them as one output (record last)."""
    staged.mkdir(parents=True, exist_ok=False)
    for file in files:
        (staged / file.name).write_bytes(file.read_bytes())
    commit_folder(staged, target, fields)


def write_search_file(paths: RecallDiagnosisPaths, fold: str, name: str, staged: Path) -> None:
    """Move one staged parquet into search/{fold}/{name}.parquet and write its record last."""
    target = paths.search_output_file(fold, name)
    move_into_place(staged, target)
    write_record(paths.search_record_file(fold, name), {"files": file_hashes(target)})


def keep_week(search: R12Run, stage2: RecallDiagnosisPaths, fold: str) -> None:
    """The week's model, vectors and R12 at its maximum cutoff, into the stage-2 state.

    Args:
        search: The run on the search's state (read only here).
        stage2: The stage-2 state (written).
        fold: The D week.
    """
    week_dir = stage2.search_week_dir(fold)
    staging = stage2.search_staging_dir(search.run_id) / fold
    model_file, vectors_dir = week_source(search, fold)
    if not output_is_done(week_dir / MODEL_FOLDER):
        fields = {"from": model_file.name, "fold": fold}
        copy_folder([model_file], staging / "model", week_dir / MODEL_FOLDER, fields)
    if not output_is_done(week_dir / VECTORS_FOLDER):
        files = sorted(vectors_dir.iterdir())
        copy_folder(files, staging / "vectors", week_dir / VECTORS_FOLDER, {"fold": fold})
    if stage2.search_record_file(fold, R12_CHANNEL).exists():
        LOGGER.info("%s: R12's file exists; skipped", fold)
        return
    vectors = load_sequence_vectors(verified_folder(week_dir / VECTORS_FOLDER), fold)
    inputs = build_recall_inputs(
        load_shared_tables(search.paths, search.preprocess),
        search.manifest.get(fold),
        search.preprocess,
        load_catalog_config(search.paths.catalog_config_file),
    )
    chunks = twotower_chunks(search.base)
    quota = search.settings.ladder_max
    candidates = candidates_from_vectors_torch(
        read_week_queries(stage2, fold), vectors, inputs.active_pool, quota,
        chunks.score_queries, chunks.pairs, R12_SPEC, torch.device("cpu"),
    )  # fmt: skip
    staged = staging / f"{R12_CHANNEL}.parquet"
    write_candidates(candidates, R12_SPEC, quota, staged, overwrite=False)
    write_search_file(stage2, fold, R12_CHANNEL, staged)
