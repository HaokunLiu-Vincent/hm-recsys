"""The names of part C's outputs, shared by its chain, week and check jobs (v2-s2-m3).

docs/proposal.md §5.6. A chain's model after its update on week w is chains/{chain}/{w}/{w}.pt
and predicts the week after w. A generated week's steps are its query list, the vectors of the
chains, R5's factors, then the lock's channels in the lock's order; a copied D week's are its
query list and the lock's channels.

This module imports neither polars, torch nor lightgbm.
"""

from pathlib import Path

from hmrec.data.folds import FoldManifest
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.lock import R12, RecallLock
from hmrec.locks import file_sha256
from hmrec.r6_search.records import output_record

QUERIES_STEP = "queries"
R6_VECTORS_STEP = "r6v2_vectors"
R12_VECTORS_STEP = "r12_vectors"
R5_FACTORS_STEP = "r5_factors"
VECTORS_STEPS = {"r6": R6_VECTORS_STEP, "r12": R12_VECTORS_STEP}
R5 = "r5_wals"


def week_steps(lock: RecallLock, copied: bool = False) -> list[str]:
    """The steps of a week, in order.

    Args:
        lock: The lock.
        copied: True for a D week copied from part A's second run: the query list and the
            lock's channels only. Otherwise the query list, R6's vectors (R6 and R7 read
            them), R12's if R12 is in the union, R5's factors if R5 is, then the channels.
    """
    if copied:
        return [QUERIES_STEP, *lock.quotas]
    steps = [QUERIES_STEP, R6_VECTORS_STEP]
    if R12 in lock.quotas:
        steps.append(R12_VECTORS_STEP)
    if R5 in lock.quotas:
        steps.append(R5_FACTORS_STEP)
    return [*steps, *lock.quotas]


def model_name(week: str) -> str:
    """The file of a chain's model after its update on `week`, e.g. "F1.pt"."""
    return f"{week}.pt"


def predicted_week(manifest: FoldManifest, week: str) -> str:
    """The week after `week` in the manifest."""
    names = [fold.name for fold in manifest.folds]
    return names[names.index(week) + 1]


def trained_week(manifest: FoldManifest, week: str) -> str:
    """The week before `week` in the manifest: the model that predicts `week` was updated on it."""
    names = [fold.name for fold in manifest.folds]
    return names[names.index(week) - 1]


def week_model(run: FrozenRun, chain: str, week: str) -> tuple[Path, str]:
    """The committed model that predicts `week` (after the update on the week before), checked.

    Raises:
        FileNotFoundError: If that model is not committed.
        ValueError: If it does not predict `week`, or its file differs from its record.
    """
    trained = trained_week(run.manifest, week)
    folder = run.paths.chain_model_dir(chain, trained)
    record = output_record(folder)
    if record["predicts"] != week:
        raise ValueError(f"{folder}: predicts {record['predicts']}, not {week}")
    sha256 = str(record["files"][model_name(trained)])
    file = folder / model_name(trained)
    if file_sha256(file) != sha256:
        raise ValueError(f"{file}: sha256 differs from its record")
    return file, sha256
