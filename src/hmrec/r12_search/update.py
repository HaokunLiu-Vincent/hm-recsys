"""One weekly-update chain of part C (v2-s2-m2; docs/proposal.md §5.5; torch side).

A GPU job (scripts/v2_r12_update.py --option NAME) starts from the base of R12 (part B's
choice, read from r12_base_selection.csv) and runs the reference's weekly update
(hmrec.recall_v2.sequential.chain.fit_update) with the option's learning rate, epochs and
update seed and the reference's replay:

    update on the week of D1 -> vectors predicting D2
    update on the week of D2 -> vectors predicting D3
    update on the week of D3 -> vectors predicting D4

Each update trains on the week's purchases plus as many replay rows from the 4 weeks
before it, with a NEW Adam. The purchases of a D week are its answers, so each update's
read is recorded first (label_access_update_{option}.csv).

A chain is all or nothing: if any of its outputs exists without the whole chain's record,
the job stops (nothing is deleted).

Torch side; no lightgbm.
"""

import time
from datetime import UTC, datetime

import torch

from hmrec.config import load_catalog_config
from hmrec.csv_records import append_row
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.label_access import R12_UPDATE_ROWS_PURPOSE, record_label_access
from hmrec.gpu_compute.device import gpu_peak_memory_gb, reset_gpu_peak
from hmrec.locks import file_sha256
from hmrec.logging_utils import get_logger
from hmrec.r6_search.context import previous_fold
from hmrec.r6_search.records import commit_folder, output_is_done, part_table_file, verified_folder
from hmrec.r6_search.settings import UpdateOption
from hmrec.r12_search.context import R12Run
from hmrec.r12_search.records import LABEL_ACCESS_TABLE, UPDATE_COLUMNS, UPDATE_TABLE
from hmrec.r12_search.settings import training_config, update_config
from hmrec.r12_search.stages import chosen_base
from hmrec.r12_search.train import checkpoint_name, commit_week_vectors, load_trained
from hmrec.recall.build import twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall.twotower.data import items_to_device
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_v2.sequential.chain import WeekRows, fit_update
from hmrec.recall_v2.sequential.infer import week_vectors
from hmrec.recall_v2.sequential.train import (
    EpochResult,
    load_item_tables,
    save_sequence_checkpoint,
    tables_identity,
)

LOGGER = get_logger("r12_search.update")


def require_fresh_chain(run: R12Run, option: UpdateOption) -> bool:
    """True if the chain is complete already; False if nothing of it exists.

    Raises:
        FileExistsError: If part of the chain exists without the chain's record.
    """
    if output_is_done(run.paths.r12_update_dir(option.name)):
        return True
    for fold in run.settings.update_folds:
        folder = run.paths.r12_update_vectors_dir(option.name, fold)
        if folder.exists() or run.paths.r6_record_file(folder).exists():
            raise FileExistsError(
                f"{folder}: part of the chain {option.name} exists; nothing is deleted"
            )
    return False


def update_row(
    run: R12Run,
    option: UpdateOption,
    labels: tuple[str, str, str],
    fit: tuple[list[EpochResult], WeekRows, float],
    model_sha256: str,
) -> dict[str, str]:
    """One row of r12_update_{option}.csv.

    Args:
        run: The job.
        option: The update option.
        labels: (base, trained week, predicted week).
        fit: (the epochs, the rows, the seconds of the build of the rows).
        model_sha256: The saved model's sha256.
    """
    base, trained, predicts = labels
    results, rows, samples_seconds = fit
    return {
        "run_id": run.run_id, "option": option.name, "role": option.role, "base": base,
        "trained_week": trained, "predicts": predicts,
        "learning_rate": repr(option.learning_rate), "epochs": str(option.epochs),
        "seed": str(option.seed), "n_new": str(rows.n_new), "n_replay": str(rows.n_replay),
        "steps": str(sum(result.steps for result in results)),
        "seconds": repr(sum(result.seconds for result in results)),
        "samples_seconds": repr(samples_seconds),
        "mean_train_loss": repr(results[-1].mean_loss),
        "process_max_rss_gb": repr(results[-1].process_max_rss_gb),
        "gpu_peak_memory_gb": repr(gpu_peak_memory_gb(torch.device(run.device))),
        "model_sha256": model_sha256, **run.runtime.columns(), **run.runtime.device_columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip


def run_update_chain(run: R12Run, option: UpdateOption) -> None:
    """The option's chain from the base of R12 over the update weeks (see the docstring)."""
    if require_fresh_chain(run, option):
        LOGGER.info("%s: the chain is complete from an earlier run; skipped", option.name)
        return
    settings, device = run.settings, torch.device(run.device)
    base, epoch = chosen_base(run)
    config = update_config(training_config(settings, base), option)
    tables = load_item_tables(run.paths, run.preprocess)
    folder = verified_folder(run.paths.r12_model_dir(base.name))
    model = load_trained(run, config, tables, (folder, checkpoint_name(epoch)))
    features = items_to_device(tables.items, device)
    transactions = scan_processed_parquet(
        run.paths.transactions_file, run.paths.processed_metadata_file, run.preprocess
    )
    shared = load_shared_tables(run.paths, run.preprocess)
    catalog = load_catalog_config(run.paths.catalog_config_file)
    staged = run.paths.r12_staging_dir(run.run_id) / option.name
    staged.mkdir(parents=True, exist_ok=False)
    table = part_table_file(run.paths, UPDATE_TABLE, option.name)
    access = part_table_file(run.paths, LABEL_ACCESS_TABLE, f"update_{option.name}")
    base_text = f"{base.name}@{epoch}"
    metadata = {"option": option.name, "base": base_text, "git_commit": run.stamp.git_commit}
    for predicts in settings.update_folds:
        trained = previous_fold(run.manifest, predicts)
        week = run.manifest.get(trained)
        record_label_access(access, {
            "run_id": run.run_id, "week": trained, "phase": week.phase,
            "purpose": R12_UPDATE_ROWS_PURPOSE, "script": run.script,
            "git_commit": run.stamp.git_commit,
        })  # fmt: skip
        reset_gpu_peak(device)
        started = time.perf_counter()
        results, rows = fit_update(
            model, features, transactions, config, week, run.preprocess.day_zero, run.base.memory
        )
        samples_seconds = time.perf_counter() - started - sum(r.seconds for r in results)
        path = staged / f"{trained}.pt"
        identity = tables_identity(config, tables)
        save_sequence_checkpoint(
            model, path, {**metadata, "trained_week": trained, "model_identity": identity}
        )
        fit = (results, rows, samples_seconds)
        row = update_row(run, option, (base_text, trained, predicts), fit, file_sha256(path))
        append_row(table, UPDATE_COLUMNS, row)
        inputs = build_recall_inputs(shared, run.manifest.get(predicts), run.preprocess, catalog)
        vectors = week_vectors(
            model, features, read_week_queries(run.stage2, predicts), inputs,
            twotower_chunks(run.base).encode_queries,
        )  # fmt: skip
        target = run.paths.r12_update_vectors_dir(option.name, predicts)
        commit_week_vectors(run, vectors, target, (option.name, predicts))
        LOGGER.info("%s: updated on %s, vectors of %s written", option.name, trained, predicts)
    commit_folder(staged, run.paths.r12_update_dir(option.name), {**metadata, "run_id": run.run_id})
