"""R6's and R12's chains continued over D4-V3 (v2-s2-m3, part C; docs/proposal.md §5.6; torch).

One GPU job per chain (scripts/v2_frozen_chain.py --chain r6|r12, side by side as part jobs).
Each starts from the lock's model that predicts D4 (trained through D3), checked by the sha256
of the lock, and runs the selected weekly update on D4, F1-F4 and V1-V3 in order: the model
after the update on week w predicts the week after w, so the model that predicts week w was
trained only on purchases before w's anchor.

    R6    v1's chain (hmrec.recall.twotower.chain.TwoTowerChainChannel) with v2's R6: the base
          history_50 and the update of the lock, the age bucket as the only customer field,
          the 1% alarm users of the base arrays kept out (drawn as in v2-s2-m1: the base's
          window and history, the search's alarm seed; their counts go into every record)
    R12   hmrec.recall_v2.sequential.chain.fit_update with the update of the lock

Both updates are seeded per week (the update seed and the week's anchor day), so a chain
continued from the model that predicts D4 trains the same way as one run from the base.

Every update's record says how it ended ("fine_tune", v2-s6-m3, part C1): its epochs, steps and
seconds, the mean loss of its last epoch and torch's runtime setting. R12's loss was only in a log
line before. It also says how many of the model's tensors differ from the parent's
("changed_tensors", v2-s6-m5): an update that changed none trained nothing, and it stops before
its model is committed (docs/mlops_v2.md §8.5).

Each week's model is committed as chains/{chain}/{week}/ with its record (the parent model's
sha256, the week, the week it predicts), and a row of chain_{chain}.csv. A job that is started
again continues from the last committed week. Each update reads the purchases of its week (the
history of the week after it); the read is recorded first (label_access_chain_{chain}.csv).

Torch side; no lightgbm.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hmrec.config import load_catalog_config
from hmrec.csv_records import append_row
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.label_access import CHAIN_ROWS_PURPOSE, record_label_access
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.lock import ChainModel
from hmrec.frozen_candidates.models import (
    R6Setup,
    load_r6_model,
    load_r6_start,
    load_r12_model,
    r6_setup,
    r12_config,
    r12_tables,
)
from hmrec.frozen_candidates.steps import model_name, predicted_week
from hmrec.gpu_compute.device import gpu_peak_memory_gb, reset_gpu_peak, torch_device
from hmrec.locks import check_file_sha256
from hmrec.logging_utils import get_logger
from hmrec.r6_search.records import commit_folder, output_is_done, output_record, part_table_file
from hmrec.recall.build import twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall.twotower.chain import TwoTowerChainChannel
from hmrec.recall.twotower.data import build_window_arrays, items_to_device
from hmrec.recall.twotower.train import choose_alarm_users
from hmrec.recall_v2.sequential.chain import fit_update, update_runtime
from hmrec.recall_v2.sequential.train import (
    EpochResult,
    save_sequence_checkpoint,
    tables_identity,
)
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS

LOGGER = get_logger("frozen_candidates.chains")
CHAIN_TABLE = "chain"  # chain_{chain}.csv
LABEL_ACCESS_TABLE = "label_access"  # label_access_chain_{chain}.csv
CHAIN_COLUMNS = (
    "run_id", "chain", "trained_week", "predicts", "parent_sha256", "model_sha256", "n_new",
    "n_replay", "steps", "seconds", "gpu_peak_memory_gb", *RUNTIME_COLUMNS, *DEVICE_COLUMNS,
    "git_commit", "finished_at_utc",
)  # fmt: skip

# An update: (the week, the new model file) -> n_new, n_replay, steps, seconds, and "fine_tune":
# what the week's record says about the fit (its keys: FINE_TUNE_KEYS).
Update = Callable[[str, Path], dict[str, Any]]
FINE_TUNE = "fine_tune"
FINE_TUNE_KEYS = ("epochs", "steps", "seconds", "mean_train_loss", "runtime")
CHANGED_TENSORS = "changed_tensors"


class UntrainedUpdateError(ValueError):
    """A weekly update whose model equals its parent's in every tensor."""


@dataclass(frozen=True)
class ChainStart:
    """Where a chain resumes: the model file, its sha256 and the weeks still to update.

    from_lock is True when the chain starts from the lock's model that predicts D4 (no week
    is committed yet), False when it resumes from a model this chain committed.
    """

    model_file: Path
    sha256: str
    weeks: tuple[str, ...]
    from_lock: bool


def chain_start(run: FrozenRun, chain: ChainModel) -> ChainStart:
    """The last committed model of the chain, or the lock's start in the stage-2 state.

    Raises:
        ValueError: If the start file's sha256 is not the lock's, or a committed model's is
            not its record's.
    """
    weeks = run.settings.update_weeks(run.manifest)
    done = [week for week in weeks if output_is_done(run.paths.chain_model_dir(chain.chain, week))]
    if done != list(weeks[: len(done)]):
        raise ValueError(f"{chain.chain}: the committed weeks {done} are not a prefix of {weeks}")
    if done:
        folder = run.paths.chain_model_dir(chain.chain, done[-1])
        sha256 = str(output_record(folder)["files"][model_name(done[-1])])
        check_file_sha256(folder / model_name(done[-1]), sha256)
        return ChainStart(folder / model_name(done[-1]), sha256, weeks[len(done) :], False)
    start = run.stage2.state_root / chain.start_file
    check_file_sha256(start, chain.start_sha256)
    return ChainStart(start, chain.start_sha256, weeks, True)


def record_read(run: FrozenRun, chain: str, week: str) -> None:
    """Record, before it happens, the read of a week's purchases for an update."""
    record_label_access(part_table_file(run.paths, LABEL_ACCESS_TABLE, f"chain_{chain}"), {
        "run_id": run.run_id, "week": week, "phase": run.manifest.get(week).phase,
        "purpose": CHAIN_ROWS_PURPOSE, "script": run.script, "git_commit": run.stamp.git_commit,
    })  # fmt: skip


def chain_row(
    run: FrozenRun, chain: str, weeks: tuple[str, str], shas: tuple[str, str], fit: dict[str, Any]
) -> dict[str, str]:
    """One row of chain_{chain}.csv (weeks: trained, predicted; shas: parent, model)."""
    return {
        "run_id": run.run_id, "chain": chain, "trained_week": weeks[0], "predicts": weeks[1],
        "parent_sha256": shas[0], "model_sha256": shas[1], "n_new": str(fit["n_new"]),
        "n_replay": str(fit["n_replay"]), "steps": str(fit["steps"]),
        "seconds": repr(fit["seconds"]),
        "gpu_peak_memory_gb": repr(gpu_peak_memory_gb(torch.device(run.device))),
        **run.runtime.columns(), **run.runtime.device_columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip


def tensor_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """A tensor's values as one row of bytes, so that NaN equals NaN and 0.0 is not -0.0."""
    return tensor.contiguous().flatten().view(torch.uint8)


def changed_tensors(parent_file: Path, model_file: Path) -> dict[str, int]:
    """How many tensors of an update's model differ from its parent's, bit for bit (v2-s6-m5).

    The files' sha256 cannot say it: the metadata of a checkpoint hold the week and the measured
    seconds, so an update that trained nothing still writes another file. Both files are read on
    the CPU (about 35 MB each); the parent's is the one the update started from.

    Args:
        parent_file: The checkpoint the update started from.
        model_file: The checkpoint it saved.

    Returns:
        {"differing": the tensors that differ, "total": the model's tensors}.

    Raises:
        ValueError: If the two files do not hold tensors of the same names, types and shapes.
        UntrainedUpdateError: If no tensor differs.
    """
    parent, model = (
        torch.load(file, map_location="cpu", weights_only=True)["state_dict"]
        for file in (parent_file, model_file)
    )
    forms = [{name: (value.dtype, value.shape) for name, value in state.items()}
             for state in (parent, model)]  # fmt: skip
    if forms[0] != forms[1]:
        raise ValueError(f"{model_file.name}: the update's tensors are not those of its parent")
    differing = [name for name, value in model.items()
                 if not torch.equal(tensor_bytes(value), tensor_bytes(parent[name]))]  # fmt: skip
    if not differing:
        raise UntrainedUpdateError(
            f"the update that wrote {model_file.name} trained nothing: all {len(model)} tensors "
            "equal its parent's, bit for bit; the checkpoint is not committed"
        )
    return {"differing": len(differing), "total": len(model)}


def run_weeks(
    run: FrozenRun, chain: str, start: ChainStart, update: Update, fields: dict[str, Any]
) -> None:
    """Update on each remaining week in order and commit each model with its record.

    Args:
        run: The job.
        chain: "r6" or "r12".
        start: Where the chain resumes.
        update: Trains the model on one week and saves it to the given file.
        fields: What every record says besides the week (e.g. the alarm users of R6).

    Raises:
        UntrainedUpdateError: If an update changed no tensor; its model is not committed.
    """
    parent, parent_file = start.sha256, start.model_file
    for week in start.weeks:
        record_read(run, chain, week)
        reset_gpu_peak(torch.device(run.device))
        staged = run.paths.chains_staging_dir(run.run_id) / f"{chain}-{week}"
        staged.mkdir(parents=True, exist_ok=False)
        fit = update(week, staged / model_name(week))
        changed = changed_tensors(parent_file, staged / model_name(week))
        predicts = predicted_week(run.manifest, week)
        record = commit_folder(staged, run.paths.chain_model_dir(chain, week), {
            **fields, "chain": chain, "week": week, "predicts": predicts, "parent_sha256": parent,
            FINE_TUNE: fit[FINE_TUNE], CHANGED_TENSORS: changed, "run_id": run.run_id,
        })  # fmt: skip
        sha256 = str(record["files"][model_name(week)])
        row = chain_row(run, chain, (week, predicts), (parent, sha256), fit)
        append_row(part_table_file(run.paths, CHAIN_TABLE, chain), CHAIN_COLUMNS, row)
        LOGGER.info(
            "%s: updated on %s (predicts %s), %.1f s, %d of %d tensors changed",
            chain, week, predicts, fit["seconds"], changed["differing"], changed["total"],
        )  # fmt: skip
        parent, parent_file = sha256, run.paths.chain_model_dir(chain, week) / model_name(week)


# ---------------------------------------------------------------- R6


def r6_alarm_users(run: FrozenRun, setup: R6Setup) -> tuple[np.ndarray, dict[str, int]]:
    """The base's 1% alarm users, drawn from its arrays as in v2-s2-m1, and their counts.

    The arrays are those of the base's window and history (v2-s2-m1's r6_arrays.csv, key
    w182_h50); the counts (samples, users, alarm users) go into every record of the chain.
    """
    config = setup.config
    transactions = scan_processed_parquet(
        run.paths.transactions_file, run.paths.processed_metadata_file, run.preprocess
    )
    arrays = build_window_arrays(
        transactions, config.base_window, run.preprocess.day_zero, config.history_length,
        setup.tables.n_articles,
    )  # fmt: skip
    share, seed = config.training.alarm_user_share, setup.settings.alarm_seed
    alarm = choose_alarm_users(arrays.customer_idx, share, seed)
    counts = {
        "n_samples": int(arrays.customer_idx.size),
        "n_users": int(np.unique(arrays.customer_idx).size),
        "n_alarm_users": int(alarm.size),
    }
    LOGGER.info("r6: base arrays %s", counts)
    return alarm, counts


def r6_update(run: FrozenRun, channel: TwoTowerChainChannel, files: dict[str, Path]) -> Update:
    """The fine-tune of one week (v1's chain), saving the model to the given file."""
    shared = load_shared_tables(run.paths, run.preprocess)
    catalog = load_catalog_config(run.paths.catalog_config_file)

    def update(week: str, file: Path) -> dict[str, Any]:
        files[week] = file
        inputs = build_recall_inputs(shared, run.manifest.get(week), run.preprocess, catalog)
        result = channel.fine_tune_on_week(week, inputs)
        n_new, n_replay = channel.fine_tune_row_counts[week]
        values = (result.epochs, result.steps, result.seconds, result.mean_train_loss,
                  channel.fine_tune_runtime_settings[week])  # fmt: skip
        return {"n_new": n_new, "n_replay": n_replay, "steps": result.steps,
                "seconds": result.seconds,
                FINE_TUNE: dict(zip(FINE_TUNE_KEYS, values, strict=True))}  # fmt: skip

    return update


def continue_r6(run: FrozenRun, chain: ChainModel, start: ChainStart | None = None) -> None:
    """R6's chain over the remaining weeks (see the module docstring).

    Args:
        run: The job.
        chain: The lock's R6 chain.
        start: Where the chain resumes; by default chain_start (the last committed model of
            this state, or the lock's start). Stage 5 (hmrec.final_test.chains) passes the
            model of part C's chain that predicts V4 (or, in its rehearsal, V3).
    """
    if start is None:
        start = chain_start(run, chain)
    if not start.weeks:
        LOGGER.info("r6: every week is committed")
        return
    setup = r6_setup(run, chain)
    if start.from_lock:
        resources = load_r6_start(run, setup, chain)
    else:
        resources = load_r6_model(run, setup, start.model_file, start.sha256)
    alarm, counts = r6_alarm_users(run, setup)
    files: dict[str, Path] = {}
    # The model's identity goes into every checkpoint, so that the week jobs load each with
    # the full check (hmrec.recall.locked.load_verified_checkpoint).
    metadata = {"chain": "r6", "base": chain.base, "git_commit": run.stamp.git_commit,
                "model_identity": resources.identity}  # fmt: skip
    channel = TwoTowerChainChannel(
        setup.config, resources, twotower_chunks(run.base), lambda week: files[week], alarm,
        run.base.memory, metadata,
    )  # fmt: skip
    update = r6_update(run, channel, files)
    run_weeks(run, "r6", start, update, {"base": chain.base, "base_arrays": counts})


# ---------------------------------------------------------------- R12


def r12_fine_tune(results: list[EpochResult], runtime: str) -> dict[str, Any]:
    """What an R12 update's record says about its fit (FINE_TUNE_KEYS)."""
    values = (len(results), sum(result.steps for result in results),
              sum(result.seconds for result in results), results[-1].mean_loss,
              runtime)  # fmt: skip
    return dict(zip(FINE_TUNE_KEYS, values, strict=True))


def continue_r12(
    run: FrozenRun, chain: ChainModel, start: ChainStart | None = None, deterministic: bool = False
) -> None:
    """R12's chain over the remaining weeks (see the module docstring).

    Args:
        run: The job.
        chain: The lock's R12 chain.
        start: Where the chain resumes; by default chain_start (the last committed model of
            this state, or the lock's start). Stage 4 (hmrec.ranking.chain) passes the model of
            stage 3's chain that predicts F4.
        deterministic: True to run each update with torch's deterministic algorithms
            (hmrec.recall_v2.sequential.chain.update_runtime; v2-s6-m3).
    """
    if start is None:
        start = chain_start(run, chain)
    if not start.weeks:
        LOGGER.info("r12: every week is committed")
        return
    config = r12_config(run, chain)
    tables = r12_tables(run)
    identity = tables_identity(config, tables)
    model = load_r12_model(run, config, tables, start.model_file, start.sha256)
    features = items_to_device(tables.items, torch.device(run.device))
    transactions = scan_processed_parquet(
        run.paths.transactions_file, run.paths.processed_metadata_file, run.preprocess
    )

    def update(week: str, file: Path) -> dict[str, Any]:
        started = time.perf_counter()
        with update_runtime(deterministic) as runtime:
            results, rows = fit_update(
                model, features, transactions, config, run.manifest.get(week),
                run.preprocess.day_zero, run.base.memory,
            )  # fmt: skip
        fitted = r12_fine_tune(results, runtime)
        metadata = {"chain": "r12", "base": chain.base, "trained_week": week,
                    "model_identity": identity, "git_commit": run.stamp.git_commit,
                    FINE_TUNE: fitted}  # fmt: skip
        save_sequence_checkpoint(model, file, metadata)
        return {"n_new": rows.n_new, "n_replay": rows.n_replay, "steps": fitted["steps"],
                "seconds": time.perf_counter() - started, FINE_TUNE: fitted}  # fmt: skip

    run_weeks(run, "r12", start, update, {"base": chain.base})


def continue_chain(run: FrozenRun, chain: str) -> None:
    """Continue one chain of the lock on the job's device.

    Raises:
        ValueError: If the lock's union holds no such chain.
        RuntimeError: If the runtime asks for cuda and torch finds none.
    """
    if chain not in run.lock.chains:
        raise ValueError(f"the lock's union has no chain {chain!r}")
    torch_device(run.runtime)
    torch.set_num_threads(run.base.num_threads)
    model = run.lock.chains[chain]
    if chain == "r6":
        continue_r6(run, model)
    else:
        continue_r12(run, model)
