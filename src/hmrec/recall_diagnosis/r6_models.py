"""The R6 models that predict D1-D4, and the manifest of those copied to the inputs (v2-s1-m1).

R6 is not retrained in v2 (the user's decision 3 of 2026-12-02): each D week is
predicted with the model v1's training chain predicted it with
(configs/v2/recall_diagnosis.yaml, r6_models; docs/v1/proposal.md §6.4):

    D1   the locked base model (configs/locks/twotower.lock.yaml, "base"), which the
         inputs already hold: data/bootstrap/models/twotower/base/epoch_4.pt
    D2   chain/{trial}/D1.pt   the chain model after the fine-tune on D1
    D3   chain/{trial}/D2.pt
    D4   chain/{trial}/D3.pt

The three chain models are not in the inputs copied in v2-s1-m0. They are copied from
this machine's artifacts/models/twotower/chain/{trial}/ to the v2 bucket, below
inputs/v1_r6_chain/{trial}/ (infra/operate.sh v2-upload-r6-chain), and described by
configs/v2/r6_chain_manifest.json: key below the inputs root, size, sha256 and md5, in
the format of configs/data_manifest.json. v1's lock records the sha256 of only the base
and the f1_start models, so the manifest's hashes are computed from this machine's
files; a job checks a file against the manifest before it loads it.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Sequence
from pathlib import Path

from hmrec.data_manifest import FileEntry, compare_object_listing, hash_file
from hmrec.paths import ProjectPaths
from hmrec.recall_diagnosis.settings import BASE_MODEL, RecallDiagnosisSettings

CHAIN_INPUTS_PREFIX = "v1_r6_chain"


def chain_input_key(trial_id: str, trained_on: str) -> str:
    """The key below the inputs root of a chain model, e.g. "v1_r6_chain/835ef201ee4d/D1.pt"."""
    return f"{CHAIN_INPUTS_PREFIX}/{trial_id}/{trained_on}.pt"


def chain_models_needed(settings: RecallDiagnosisSettings) -> tuple[str, ...]:
    """The D weeks whose chain model predicts a later D week, in time order (D1, D2, D3)."""
    needed = {model for model in settings.r6_predicts.values() if model != BASE_MODEL}
    return tuple(fold for fold in settings.folds if fold in needed)


def local_chain_sources(paths: ProjectPaths, settings: RecallDiagnosisSettings) -> list[Path]:
    """This machine's files of the needed chain models (artifacts/models/twotower/chain/)."""
    return [
        paths.twotower_chain_checkpoint_file(settings.r6_trial_id, fold)
        for fold in chain_models_needed(settings)
    ]


def manifest_entries(paths: ProjectPaths, settings: RecallDiagnosisSettings) -> list[FileEntry]:
    """Hash this machine's chain models: one entry per file, keyed below the inputs root.

    Raises:
        FileNotFoundError: If a model file is missing.
    """
    entries: list[FileEntry] = []
    for fold, source in zip(
        chain_models_needed(settings), local_chain_sources(paths, settings), strict=True
    ):
        size, sha256, md5 = hash_file(source)
        key = chain_input_key(settings.r6_trial_id, fold)
        entries.append(FileEntry(path=key, size_bytes=size, sha256=sha256, md5=md5))
    return sorted(entries, key=lambda entry: entry.path)


def entry_for_week(
    entries: Sequence[FileEntry], settings: RecallDiagnosisSettings, fold: str
) -> FileEntry | None:
    """The manifest entry of the chain model that predicts `fold`; None for the base model.

    Raises:
        ValueError: If the week has no model in the settings, or its chain model
            is not in the manifest.
    """
    if fold not in settings.r6_predicts:
        raise ValueError(f"{fold} has no R6 model in configs/v2/recall_diagnosis.yaml")
    model = settings.r6_predicts[fold]
    if model == BASE_MODEL:
        return None
    key = chain_input_key(settings.r6_trial_id, model)
    for entry in entries:
        if entry.path == key:
            return entry
    raise ValueError(f"{key} (the R6 model of {fold}) is not in configs/v2/r6_chain_manifest.json")


def local_problems(
    paths: ProjectPaths, settings: RecallDiagnosisSettings, entries: Sequence[FileEntry]
) -> list[str]:
    """What differs between this machine's chain models and the manifest (empty: none)."""
    expected = {entry.path: entry for entry in entries}
    problems: list[str] = []
    for entry in manifest_entries(paths, settings):
        recorded = expected.pop(entry.path, None)
        if recorded is None:
            problems.append(f"{entry.path}: not in the manifest")
        elif recorded != entry:
            problems.append(f"{entry.path}: this machine's file is not the manifest's")
    problems.extend(f"{key}: in the manifest, not needed" for key in sorted(expected))
    return problems


def listing_problems(
    entries: Sequence[FileEntry], listing: Sequence[tuple[str, int, str]], inputs_prefix: str
) -> list[str]:
    """Compare the bucket's listing of inputs/v1_r6_chain/ with the manifest (size and md5).

    Args:
        entries: The manifest.
        listing: (object name, size, md5 in base64 or hex) as the bucket lists them.
        inputs_prefix: The inputs folder of the bucket, e.g. "inputs".

    Raises:
        ValueError: If an object is not below {inputs_prefix}/v1_r6_chain/.
    """
    prefix = f"{inputs_prefix.rstrip('/')}/"
    objects: dict[str, tuple[int, str]] = {}
    for name, size, md5 in listing:
        if not name.startswith(f"{prefix}{CHAIN_INPUTS_PREFIX}/"):
            raise ValueError(f"object {name!r} is not below {prefix}{CHAIN_INPUTS_PREFIX}/")
        objects[name.removeprefix(prefix)] = (size, md5)
    return compare_object_listing(entries, objects)
