"""One weekly-update chain of part C (v2-s2-m1; docs/proposal.md §5.4; torch side).

A GPU job (scripts/v2_r6_update.py --option NAME) starts from the base of v2 (part B's
choice, read from r6_base_selection.csv) and runs v1's weekly chain
(hmrec.recall.twotower.chain.TwoTowerChainChannel.fine_tune_on_week) with the option's
learning rate, epochs and seed and v1's replay:

    fine-tune on the week of D1 -> vectors predicting D2
    fine-tune on the week of D2 -> vectors predicting D3
    fine-tune on the week of D3 -> vectors predicting D4

Each fine-tune trains on the week's purchases (new rows) plus as many replay rows from the
4 weeks before it, with a NEW Adam, and the base's 1% alarm users kept out. The purchases of
a D week are its answers, so each fine-tune's read is recorded first
(label_access_update_{option}.csv). On Linux a fine-tune runs with deterministic algorithms
(hmrec.recall.twotower.fine_tune_runtime, also on CUDA).

A chain is all or nothing: if any of its outputs exists without the whole chain's record,
the job stops (nothing is deleted).

Torch side; no lightgbm.
"""

import time
from datetime import UTC, datetime

import torch

from hmrec.config import CatalogConfig, TwoTowerConfig, load_catalog_config
from hmrec.csv_records import append_row
from hmrec.eval.label_access import R6_UPDATE_ROWS_PURPOSE, record_label_access
from hmrec.gpu_compute.device import gpu_peak_memory_gb, reset_gpu_peak
from hmrec.locks import file_sha256
from hmrec.logging_utils import get_logger
from hmrec.r6_search.arrays import read_option_arrays
from hmrec.r6_search.context import SearchRun, previous_fold
from hmrec.r6_search.models import load_checked_model, load_model_tables, week_vectors
from hmrec.r6_search.records import (
    LABEL_ACCESS_TABLE,
    UPDATE_COLUMNS,
    UPDATE_TABLE,
    commit_folder,
    output_is_done,
    output_record,
    part_table_file,
    verified_folder,
)
from hmrec.r6_search.settings import (
    UpdateOption,
    option_config,
    option_profile,
    update_config,
)
from hmrec.r6_search.stages import chosen_base
from hmrec.r6_search.train import checkpoint_name
from hmrec.recall.build import twotower_chunks
from hmrec.recall.inputs import SharedTables, build_recall_inputs, load_shared_tables
from hmrec.recall.twotower.chain import TwoTowerChainChannel
from hmrec.recall.twotower.train import FineTuneResult, choose_alarm_users
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.vectors import save_vectors

LOGGER = get_logger("r6_search.update")
TWOTOWER_SOURCE = "twotower"


def require_fresh_chain(run: SearchRun, option: UpdateOption) -> bool:
    """True if the chain is complete already; False if nothing of it exists.

    Raises:
        FileExistsError: If part of the chain exists without the chain's record.
    """
    if output_is_done(run.paths.r6_update_dir(option.name)):
        return True
    for fold in run.settings.update_folds:
        folder = run.paths.r6_update_vectors_dir(option.name, fold)
        if folder.exists() or run.paths.r6_record_file(folder).exists():
            raise FileExistsError(
                f"{folder}: part of the chain {option.name} exists; nothing is deleted"
            )
    return False


def chain_row(
    run: SearchRun,
    option: UpdateOption,
    labels: tuple[str, str, str],
    result: FineTuneResult,
    counts: tuple[int, int, str],
) -> dict[str, str]:
    """One row of r6_update_{option}.csv.

    Args:
        run: The job.
        option: The update option.
        labels: (base, trained week, predicted week).
        result: The fine-tune.
        counts: (new rows, replay rows, the saved model's sha256).
    """
    base, trained, predicts = labels
    n_new, n_replay, model_sha256 = counts
    return {
        "run_id": run.run_id, "option": option.name, "role": option.role, "base": base,
        "trained_week": trained, "predicts": predicts,
        "learning_rate": repr(option.learning_rate), "epochs": str(option.epochs),
        "seed": str(option.seed), "n_new": str(n_new), "n_replay": str(n_replay),
        "steps": str(result.steps), "seconds": repr(result.seconds),
        "mean_train_loss": repr(result.mean_train_loss), "alarm_loss": repr(result.alarm_loss),
        "sampled_peak_rss_gb": repr(result.peak_rss_gb),
        "gpu_peak_memory_gb": repr(gpu_peak_memory_gb(torch.device(run.device))),
        "model_sha256": model_sha256, **run.runtime.columns(), **run.runtime.device_columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip


def run_update_chain(run: SearchRun, option: UpdateOption) -> None:
    """The option's chain from the base of v2 over the update weeks (see the module docstring)."""
    if require_fresh_chain(run, option):
        LOGGER.info("%s: the chain is complete from an earlier run; skipped", option.name)
        return
    settings, device = run.settings, torch.device(run.device)
    base, epoch = chosen_base(run)
    base_config = option_config(run.lock_config, base, run.device)
    config = update_config(base_config, option, settings.update_replay)
    tables = load_model_tables(run.paths, run.preprocess, option_profile(settings, base))
    folder = verified_folder(run.paths.r6_model_dir(base.name))
    name = checkpoint_name(epoch)
    resources = load_checked_model(
        tables, config, run.preprocess, folder / name, output_record(folder)["files"][name], device
    )
    arrays = read_option_arrays(run, base_config)
    alarm = choose_alarm_users(
        arrays.customer_idx, config.training.alarm_user_share, settings.alarm_seed
    )
    del arrays
    staged = run.paths.r6_staging_dir(run.run_id) / option.name
    staged.mkdir(parents=True, exist_ok=False)
    chain = TwoTowerChainChannel(
        config, resources, twotower_chunks(run.base), lambda fold: staged / f"{fold}.pt",
        alarm, run.base.memory,
        {"option": option.name, "base": f"{base.name}@{epoch}", "git_commit": run.stamp.git_commit},
    )  # fmt: skip
    shared = load_shared_tables(run.paths, run.preprocess)
    catalog = load_catalog_config(run.paths.catalog_config_file)
    table = part_table_file(run.paths, UPDATE_TABLE, option.name)
    access = part_table_file(run.paths, LABEL_ACCESS_TABLE, f"update_{option.name}")
    for predicts in settings.update_folds:
        trained = previous_fold(run.manifest, predicts)
        week = run.manifest.get(trained)
        record_label_access(access, {
            "run_id": run.run_id, "week": trained, "phase": week.phase,
            "purpose": R6_UPDATE_ROWS_PURPOSE, "script": run.script,
            "git_commit": run.stamp.git_commit,
        })  # fmt: skip
        reset_gpu_peak(device)
        result = chain.fine_tune_on_week(
            trained, build_recall_inputs(shared, week, run.preprocess, catalog)
        )
        n_new, n_replay = chain.fine_tune_row_counts[trained]
        counts = (n_new, n_replay, file_sha256(staged / f"{trained}.pt"))
        labels = (f"{base.name}@{epoch}", trained, predicts)
        append_row(table, UPDATE_COLUMNS, chain_row(run, option, labels, result, counts))
        write_predicting_vectors(run, option, chain, config, predicts, (shared, catalog))
    commit_folder(staged, run.paths.r6_update_dir(option.name), {
        "option": option.name, "base": f"{base.name}@{epoch}", "run_id": run.run_id,
    })  # fmt: skip


def write_predicting_vectors(
    run: SearchRun,
    option: UpdateOption,
    chain: TwoTowerChainChannel,
    config: TwoTowerConfig,
    predicts: str,
    week_tables: tuple[SharedTables, CatalogConfig],
) -> None:
    """The updated model's vectors of the week it predicts, committed with their record."""
    started = time.perf_counter()
    shared, catalog = week_tables
    inputs = build_recall_inputs(shared, run.manifest.get(predicts), run.preprocess, catalog)
    queries = read_week_queries(run.stage2, predicts)
    chunk = twotower_chunks(run.base).encode_queries
    vectors = week_vectors(chain.resources, config, queries, inputs, chunk)
    staged = run.paths.r6_staging_dir(run.run_id) / f"{option.name}-vectors-{predicts}"
    save_vectors(vectors, staged, TWOTOWER_SOURCE, predicts, None, overwrite=False)
    target = run.paths.r6_update_vectors_dir(option.name, predicts)
    commit_folder(staged, target, {"option": option.name, "fold": predicts, "run_id": run.run_id})
    LOGGER.info("%s %s: vectors in %.1f s", option.name, predicts, time.perf_counter() - started)
