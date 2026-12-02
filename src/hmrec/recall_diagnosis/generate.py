"""Part B of v2-s1-m1: the six v1 channels on one D week at maximum cutoffs (torch side).

docs/proposal.md §5 (milestone v2-s1-m1); configs/v2/recall_diagnosis.yaml.

A batch path under the v2 runtime, not ticks. The steps of one D week, each in its own
process (scripts/v2_recall_generate.py), so that every step has its own true peak:

    queries     who buys in the week: hmrec.data.queries.build_fold_queries, the
                function of stage 1. Its label sets are dropped here, as in the
                weekly pipeline's `eval` mode; the read is recorded first
                (hmrec.eval.label_access).
    r1 ... r6   one channel, built from v1's lock files (hmrec.recall.locked) with
                ONLY the output cutoff changed (quota = the maximum cutoff), generated
                by the stage-1 code and validated (hmrec.recall.base). R6 predicts with
                the model v1's chain predicted the week with (hmrec.recall_diagnosis.
                r6_models), checked by sha256 before its weights are loaded.

A channel's list at a smaller quota k is the prefix rank <= k of its file:
rank_candidates orders every scored article, then cuts. For R5 and R6 the articles
are first selected by a matrix product at the cutoff (hmrec.recall.vector_scoring),
so in a near-tie at place k a prefix can differ from a run at quota k by its last item.

Outputs (hmrec.paths.RecallDiagnosisPaths), never replaced:
    {state}/recall/{fold}/queries.parquet, {channel}.parquet
        written below recall/.staging/{run}/ and then moved into place
    {state}/recall/{fold}/{step}.json
        the record, written LAST: an output is complete only with its record. A step
        whose record exists is skipped. A file without a record is a half-finished
        step and stops the run; nothing is deleted.
    {state}/results/recall_generation.csv   one row per step that ran

The memory line of the v2 runtime: a step whose true peak is above it is recorded
and then stops the run.
"""

import json
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import torch

from hmrec.config import (
    BaseConfig,
    PreprocessConfig,
    load_catalog_config,
    load_queries_config,
    parse_twotower_config,
)
from hmrec.csv_records import append_row
from hmrec.data.catalog import build_catalog
from hmrec.data.folds import Fold, FoldManifest
from hmrec.data.metadata import scan_processed_parquet
from hmrec.data.queries import build_fold_queries, check_fold_queries
from hmrec.data_manifest import read_data_manifest
from hmrec.eval.label_access import QUERY_LIST_PURPOSE, record_label_access
from hmrec.locks import BASE_CHECKPOINT, R6_CHANNEL, check_file_sha256, file_sha256
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.paths import RecallDiagnosisPaths
from hmrec.recall.base import QUERY_ID, RecallChannel, write_candidates
from hmrec.recall.build import build_statistical_channel, twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall.locked import (
    LockedRecall,
    load_locked_recall,
    load_verified_checkpoint,
    locked_checkpoint_file,
)
from hmrec.recall.twotower.infer import TwoTowerChannel, load_twotower_resources
from hmrec.recall_diagnosis.r6_models import entry_for_week
from hmrec.recall_diagnosis.records import (
    GENERATION_TABLE,
    LABEL_ACCESS_TABLE,
    QUERIES_STEP,
    STEPS,
    move_into_place,
    read_week_queries,
    step_is_done,
)
from hmrec.recall_diagnosis.settings import RecallDiagnosisSettings
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS, V2Runtime

LOGGER = get_logger("recall_diagnosis.generate")

D_PHASE = "D"
GENERATION_COLUMNS = (
    "run_id",
    "fold",
    "step",
    "cutoff",
    "rows",
    "queries_with_rows",
    "sha256",
    "seconds",
    "process_max_rss_gb",
    "model",
    *RUNTIME_COLUMNS,
    *DEVICE_COLUMNS,
    "git_commit",
    "finished_at_utc",
)


@dataclass(frozen=True)
class GenerationRun:
    """What every step process of one run of part B shares.

    Attributes:
        paths: The inputs, the v2 state root and the configs.
        base: configs/base.yaml with the thread count and memory line of the runtime.
        runtime: The v2 runtime of the process.
        preprocess: configs/preprocess.yaml.
        settings: configs/v2/recall_diagnosis.yaml.
        manifest: The fold manifest.
        stamp: The commit of the code (never dirty: the script refuses that).
        run_id: The run, e.g. "generate-20261202T101500Z".
        script: The script that runs the steps (for the label-access record).
    """

    paths: RecallDiagnosisPaths
    base: BaseConfig
    runtime: V2Runtime
    preprocess: PreprocessConfig
    settings: RecallDiagnosisSettings
    manifest: FoldManifest
    stamp: RunStamp
    run_id: str
    script: str


@dataclass(frozen=True)
class StepOutput:
    """What one step wrote: its file (already in place) and what its record says of it."""

    file: Path
    cutoff: int | None
    rows: int
    queries_with_rows: int
    model: str


def require_d_week(manifest: FoldManifest, name: str) -> Fold:
    """The fold of a D week.

    Raises:
        KeyError: If the manifest has no such fold.
        ValueError: If it is not a D week: part B generates D weeks only.
    """
    fold = manifest.get(name)
    if fold.phase != D_PHASE:
        raise ValueError(f"part B generates D weeks only; {name} is a {fold.phase} week")
    return fold


# ---------------------------------------------------------------- the query list


def write_week_queries(run: GenerationRun, fold: Fold) -> StepOutput:
    """The query list of a D week; the label sets that come with it are dropped.

    The read of the week's purchases is recorded BEFORE it happens.
    """
    paths = run.paths
    record_label_access(
        paths.diagnosis_table_file(LABEL_ACCESS_TABLE),
        {
            "run_id": run.run_id,
            "week": fold.name,
            "phase": fold.phase,
            "purpose": QUERY_LIST_PURPOSE,
            "script": run.script,
            "git_commit": run.stamp.git_commit,
        },
    )
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, run.preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, run.preprocess))
    offset = load_queries_config(paths.queries_config_file).query_id_fold_offset
    built = build_fold_queries(
        transactions, catalog, fold, run.manifest, run.preprocess.day_zero, offset
    )
    check_fold_queries(built)
    queries = built.queries
    staged = paths.diagnosis_staging_dir(run.run_id) / fold.name / "queries.parquet"
    staged.parent.mkdir(parents=True, exist_ok=True)
    queries.write_parquet(staged)
    target = paths.diagnosis_queries_file(fold.name)
    move_into_place(staged, target)
    return StepOutput(target, None, queries.height, queries.height, "")


# ---------------------------------------------------------------- one channel


def twotower_for_week(
    run: GenerationRun, locked: LockedRecall, fold: Fold, device: str | None = None
) -> tuple[TwoTowerChannel, str]:
    """R6 at its maximum cutoff with the model v1's chain predicted `fold` with.

    The locked base model is checked and loaded first (every chain model started
    from it); for D2-D4 its weights are then replaced by the chain model of the
    manifest, whose sha256 is checked before the weights are read.

    `device` (v2-s1-m2) puts the model and its tables on another torch device, e.g.
    "cuda"; None keeps the lock's device (the CPU), as part B ran.

    Returns:
        (the channel, a description of the model for the record).
    """
    paths, settings = run.paths, run.settings
    lock = locked.twotower
    config = replace(
        parse_twotower_config(lock.channel.config), quota=settings.max_cutoffs[R6_CHANNEL]
    )
    if device is not None:
        config = replace(config, training=replace(config.training, device=device))
    base_file = locked_checkpoint_file(paths, lock, BASE_CHECKPOINT)
    check_file_sha256(base_file, lock.checkpoints[BASE_CHECKPOINT].sha256)
    resources = load_twotower_resources(paths, run.preprocess, config)
    entries = read_data_manifest(paths.r6_chain_manifest_file)
    entry = entry_for_week(entries, settings, fold.name)
    model = f"locked base {base_file.name} (sha256 {lock.checkpoints[BASE_CHECKPOINT].sha256})"
    if entry is not None:
        load_verified_checkpoint(
            resources.model, paths.inputs_file(entry.path), entry.sha256, resources.identity
        )
        resources.model.eval()
        model = f"{entry.path} (sha256 {entry.sha256})"
    return TwoTowerChannel(config, resources, twotower_chunks(run.base)), model


def channel_at_max_cutoff(
    run: GenerationRun, locked: LockedRecall, channel: str, fold: Fold
) -> tuple[RecallChannel, str]:
    """One channel from its lock with ONLY the quota changed to its maximum cutoff."""
    if channel == R6_CHANNEL:
        return twotower_for_week(run, locked, fold)
    raw = {**locked.channel(channel).config, "quota": run.settings.max_cutoffs[channel]}
    return build_statistical_channel(channel, raw, run.base), ""


def write_week_channel(run: GenerationRun, fold: Fold, channel: str) -> StepOutput:
    """Generate one channel for a D week at its maximum cutoff and move the file into place."""
    paths = run.paths
    torch.set_num_threads(run.base.num_threads)
    queries = read_week_queries(paths, fold.name)
    locked = load_locked_recall(paths)
    recall_channel, model = channel_at_max_cutoff(run, locked, channel, fold)
    catalog_config = load_catalog_config(paths.catalog_config_file)
    tables = load_shared_tables(paths, run.preprocess)
    inputs = build_recall_inputs(tables, fold, run.preprocess, catalog_config)
    candidates = recall_channel.generate(queries, inputs)
    cutoff = run.settings.max_cutoffs[channel]
    staged = paths.diagnosis_staging_dir(run.run_id) / fold.name / f"{channel}.parquet"
    # write_candidates validates (columns, dtypes, no repeated article within a query,
    # rank 1.. consecutive, at most `cutoff` rows per query) before anything is written.
    write_candidates(candidates, recall_channel.output_spec, cutoff, staged, overwrite=False)
    target = paths.diagnosis_candidates_file(fold.name, channel)
    move_into_place(staged, target)
    queries_with_rows = candidates[QUERY_ID].n_unique()
    return StepOutput(target, cutoff, candidates.height, queries_with_rows, model)


# ---------------------------------------------------------------- the step and its record


def write_step_record(
    run: GenerationRun, fold: str, step: str, output: StepOutput, seconds: float, peak_gb: float
) -> dict[str, str]:
    """Write the step's record (last) and append its row to recall_generation.csv."""
    row = {
        "run_id": run.run_id,
        "fold": fold,
        "step": step,
        "cutoff": "" if output.cutoff is None else str(output.cutoff),
        "rows": str(output.rows),
        "queries_with_rows": str(output.queries_with_rows),
        "sha256": file_sha256(output.file),
        "seconds": repr(seconds),
        "process_max_rss_gb": repr(peak_gb),
        "model": output.model,
        **run.runtime.columns(),
        **run.runtime.device_columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    record_file = run.paths.diagnosis_record_file(fold, step)
    if record_file.exists():
        raise FileExistsError(f"{record_file} exists; a record is never replaced")
    record_file.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    append_row(run.paths.diagnosis_table_file(GENERATION_TABLE), GENERATION_COLUMNS, row)
    return row


def run_generation_step(run: GenerationRun, fold_name: str, step: str) -> dict[str, str] | None:
    """Run one step of one D week in THIS process (scripts/v2_recall_generate.py --one).

    Returns:
        The step's row, or None if its record already existed (skipped).

    Raises:
        ValueError: If the week is not a D week or the step is unknown.
        RuntimeError: If the step's true peak passed the memory line of the
            runtime (after the step was recorded): the run stops for the user.
    """
    if step not in STEPS:
        raise ValueError(f"unknown step {step!r}; expected one of {STEPS}")
    fold = require_d_week(run.manifest, fold_name)
    if step_is_done(run.paths, fold.name, step):
        LOGGER.info("%s %s: recorded by an earlier run; skipped", fold.name, step)
        return None
    started = time.perf_counter()
    if step == QUERIES_STEP:
        output = write_week_queries(run, fold)
    else:
        output = write_week_channel(run, fold, step)
    seconds = time.perf_counter() - started
    peak_gb = read_process_peak_memory().process_max_rss_gb
    row = write_step_record(run, fold.name, step, output, seconds, peak_gb)
    LOGGER.info(
        "%s %s: %d rows in %.1f s, peak %.2f GB", fold.name, step, output.rows, seconds, peak_gb
    )
    if peak_gb > run.runtime.memory_limit_gb:
        raise RuntimeError(
            f"{fold.name} {step}: true peak {peak_gb:.2f} GB is above the memory line "
            f"{run.runtime.memory_limit_gb} GB of the runtime; the run stops for the user"
        )
    return row
