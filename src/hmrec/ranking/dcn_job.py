"""The DCNv2 parts of phase A: unit-gpu, unit-cpu, ref-V1 ... ref-V4 (v2-s4-m2; torch side).

docs/proposal.md §5.12; configs/v2/ranking_dcnv2.yaml. A job runs one part that the walk
(hmrec.ranking.dcn_plan) names as runnable, on the part's machine and device. For each target of
the part:

    copies    the training weeks' wide parts and samples and the target's wide parts, copied to
              the local disk, each file's sha256 checked against its folder's record
    inputs    the training rows (m0's samples at 40 negatives per positive) of S2-f1's columns,
              transformed with the training rows' moments (hmrec.ranking.dcn_inputs)
    labels    the target's V labels, the read recorded first (not in unit-cpu, which reads none)
    train     each seed of the part (hmrec.ranking.dcn_train), every epoch's weights kept
    score     one pass over the target's panel (unit-cpu: its first score_parts parts), every
              epoch's model of every seed (hmrec.ranking.dcn_score); the last epoch's scores of
              each seed kept if the part keeps them
    checks    the pre-ranker's order against m0's record (1e-9) and every query of the week
              measured (measured parts); the codes outside their vocabulary (recorded)

Each (seed, target) is committed to {state}/ranking_dcn/{run}/{target}/ with its record last: the
epochs' rates, losses and seconds (epochs.json), the last epoch's model (model.pt, with the
transform's moments and the layout) and scores where the part keeps them. A committed seed is
not trained again when a stopped job runs again. Once every target is committed, the part's
tables are written, each once, and its parts row last (hmrec.ranking.dcn_records).

A step whose process passes the memory line stops the job.

Torch side; no lightgbm.
"""

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from hmrec.gpu_compute.device import gpu_peak_memory_gb
from hmrec.memory import read_process_peak_memory
from hmrec.preranking.search_job import LocalCopies, local_copies
from hmrec.preranking.training_rows import MEMORY_COLUMNS, tracked_step
from hmrec.r6_search.records import commit_folder, output_is_done, output_record
from hmrec.ranking.dcn_context import DcnRun, require_machine, target_answers
from hmrec.ranking.dcn_inputs import (
    Layout,
    Training,
    layout_of,
    local_index,
    local_target_parts,
    model_inputs,
    prepare_training,
)
from hmrec.ranking.dcn_model import Dcnv2, parameter_count
from hmrec.ranking.dcn_order import queries_of
from hmrec.ranking.dcn_plan import require_runnable
from hmrec.ranking.dcn_records import (
    CHECK_COLUMNS,
    CHECKS,
    COST_SECONDS,
    MEMORY,
    MODEL_COLUMNS,
    MODELS,
    PART_COLUMNS,
    PARTS,
    SUM_COLUMNS,
    SUMS,
    TIMING,
    TIMING_COLUMNS,
    finished_parts,
    run_name,
    sum_rows,
    table_file,
)
from hmrec.ranking.dcn_score import PanelClock, Scored, score_panel
from hmrec.ranking.dcn_settings import DcnPart
from hmrec.ranking.dcn_train import ModelShape, Trained, train_seed
from hmrec.ranking.records import write_once
from hmrec.ranking.search_measure import (
    PRERANK,
    Sums,
    check_all_queries,
    point_sums,
    prerank_check,
    week_labels,
)

ARM = "dcnv2"
MODEL_FILE = "model.pt"
EPOCHS_FILE = "epochs.json"


# ---------------------------------------------------------------------- one target
@dataclass
class TargetClock:
    """The shared seconds of a target (copy, index, inputs) and its counts."""

    copy: float = 0.0
    index: float = 0.0
    prepare: float = 0.0
    copied_bytes: int = 0
    train_rows: int = 0
    train_queries: int = 0


def shape_of(run: DcnRun, layout: Layout) -> ModelShape:
    """The model's shape for the layout."""
    inputs = run.settings.inputs
    return ModelShape(int(layout.values.size), layout.cardinalities, inputs.embedding_dim,
                      run.settings.model)  # fmt: skip


def read_inputs(
    run: DcnRun, target: str, copies: LocalCopies, memory: list[dict[str, str]]
) -> tuple[Layout, Training, TargetClock]:
    """The target's training rows, prepared, with the seconds of the copy, index and inputs."""
    settings = run.settings.inputs
    layout = layout_of(run.m0, settings)
    clock = TargetClock()
    started, copied = time.perf_counter(), copies.seconds
    with tracked_step(run.m0.stage3, ARM, f"{target} index", memory) as note:
        index = local_index(run.m0, run.settings.targets[target], settings.negatives, copies)
        note.rows = index.rows
    clock.index = time.perf_counter() - started - (copies.seconds - copied)
    started = time.perf_counter()
    with tracked_step(run.m0.stage3, ARM, f"{target} inputs", memory) as note:
        training = prepare_training(index, layout, settings)
        note.rows = index.rows
    clock.prepare = time.perf_counter() - started
    clock.train_rows, clock.train_queries = index.rows, int(index.groups().size)
    return layout, training, clock


def train_seeds(
    run: DcnRun, part: DcnPart, data: tuple[Training, Layout, torch.device, Sequence[int]],
    memory: list[dict[str, str]],
) -> tuple[dict[int, Trained], ModelShape]:  # fmt: skip
    """Train every seed on the shared inputs; return the trainings and the model's shape.

    Raises:
        ValueError: If the prepared rows do not have the layout's numeric columns.
    """
    training, layout, device, seeds = data
    if training.prepared.standard.shape[1] != layout.values.size:
        raise ValueError("the prepared rows do not have the layout's numeric columns")
    queries = queries_of(training.query_ids)
    trained: dict[int, Trained] = {}
    shape = shape_of(run, layout)
    for seed in seeds:
        with tracked_step(run.m0.stage3, ARM, f"seed{seed} train", memory) as note:
            trained[seed] = train_seed((training.prepared, queries), shape, run.settings.training,
                                       (seed, part.epochs, device))  # fmt: skip
            note.rows = int(training.prepared.labels.size)
    return trained, shape


def eval_model(
    shape: ModelShape, snapshot: Mapping[str, torch.Tensor], device: torch.device
) -> Dcnv2:
    """A model with the snapshot's weights, in eval mode on the device."""
    model = shape.build()
    model.load_state_dict(dict(snapshot))
    return model.to(device).eval()


def scored_models(
    part: DcnPart, trained: Mapping[int, Trained], shape: ModelShape,
    where: tuple[torch.device, Path],
) -> list[Scored]:  # fmt: skip
    """Every epoch's model of every seed; the last epoch's keeps its scores if the part does."""
    device, staging = where
    keeps_scores = "last_scores" in part.keep
    scored = []
    for seed, training in trained.items():
        for epoch, snapshot in enumerate(training.snapshots, start=1):
            last = epoch == len(training.snapshots)
            folder = staging / run_name(part.name, seed)
            folder.mkdir(parents=True, exist_ok=True)
            keep = folder if (last and keeps_scores) else None
            scored.append(Scored(seed, epoch, eval_model(shape, snapshot, device), keep))
    return scored


def target_parts_of(run: DcnRun, part: DcnPart, target: str, copies: LocalCopies) -> list[Path]:
    """The target's wide parts to score: all of them, or the first score_parts."""
    parts = local_target_parts(run.m0, target, copies)
    return parts if part.score_parts is None else parts[: part.score_parts]


def require_memory(run: DcnRun, memory: Sequence[Mapping[str, str]]) -> None:
    """Stop the job if a step's process passed the memory line.

    Raises:
        MemoryError: If a step's true peak is above the line.
    """
    limit = run.m0.base.memory.limit_gb
    for row in memory:
        if float(row["process_max_rss_gb"]) > limit:
            raise MemoryError(f"{row['step']}: {row['process_max_rss_gb']} GB, above {limit} GB")


@dataclass(frozen=True)
class TargetResult:
    """What a target's computation hands to its records."""

    layout: Layout
    training: Training
    clock: TargetClock
    trained: dict[int, Trained]
    shape: ModelShape
    scored: list[Scored]
    panel: PanelClock
    prerank: Sums
    gpu_peak_gb: float
    labels: dict[str, Any] | None


def compute_target(
    run: DcnRun, part: DcnPart, target: str, seeds: Sequence[int]
) -> tuple[TargetResult, list[dict[str, str]]]:
    """Copy, prepare, train every seed, score the panel (see the module docstring)."""
    device = torch.device(part.device)
    memory: list[dict[str, str]] = []
    staging = run.paths.ranking_dcn_staging_dir(run.m0.run_id) / target
    with local_copies() as copies:
        layout, training, clock = read_inputs(run, target, copies, memory)
        labels = (week_labels(target_answers(run, part.name, target), target, run.slices)
                  if part.measured else None)  # fmt: skip
        trained, shape = train_seeds(run, part, (training, layout, device, seeds), memory)
        scored = scored_models(part, trained, shape, (device, staging))
        inputs = model_inputs(layout, training.moments, run.settings.inputs.clip)
        parts = target_parts_of(run, part, target, copies)
        measure = run.settings.measure
        with tracked_step(run.m0.stage3, ARM, f"{target} score", memory) as note:
            prerank, panel = score_panel(
                parts, scored, (layout.features, inputs, device, measure.score_batch_rows,
                                measure.k), labels,
            )  # fmt: skip
            note.rows = panel.rows
        clock.copy, clock.copied_bytes = copies.seconds, copies.bytes
    peak = max([gpu_peak_memory_gb(device), *(item.gpu_peak_gb for item in trained.values())])
    result = TargetResult(layout, training, clock, trained, shape, scored, panel, prerank, peak,
                          labels)  # fmt: skip
    return result, memory


# ---------------------------------------------------------------------- the records
def timing_rows(
    run: DcnRun, part: DcnPart, target: str, seed: int, result: TargetResult
) -> list[dict[str, str]]:
    """One row of dcn_timing per epoch of a seed (the cost of one model up to the epoch)."""
    trained = result.trained[seed]
    clock, panel = result.clock, result.panel
    own = sorted((item for item in result.scored if item.seed == seed), key=lambda x: x.epoch)
    now = datetime.now(UTC).replace(microsecond=0).isoformat()
    parameters = parameter_count(own[0].model)
    rows, train_total, score_total = [], 0.0, 0.0
    for item in own:
        train_total += trained.seconds[item.epoch - 1]
        score_total += item.seconds
        seconds = {
            "copy_seconds": clock.copy, "index_seconds": clock.index,
            "prepare_seconds": clock.prepare, "train_seconds": train_total,
            "table_read_seconds": panel.table_read, "transform_seconds": panel.transform,
            "score_seconds": score_total,
        }  # fmt: skip
        cost = sum(seconds[name] for name in COST_SECONDS) / 3600.0 * run.usd_per_hour
        rows.append({
            "run": run_name(part.name, seed), "part": part.name, "target": target,
            "seed": str(seed), "epoch": str(item.epoch),
            "learning_rate": repr(trained.rates[item.epoch - 1]),
            "mean_loss": repr(trained.losses[item.epoch - 1]),
            "epoch_seconds": repr(trained.seconds[item.epoch - 1]),
            **{name: repr(value) for name, value in seconds.items()},
            "measure_seconds": repr(panel.measure), "train_rows": str(clock.train_rows),
            "train_queries": str(clock.train_queries), "batches": str(trained.batches),
            "score_rows": str(panel.rows), "copied_bytes": str(clock.copied_bytes),
            "parameters": str(parameters),
            "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
            "gpu_peak_memory_gb": repr(result.gpu_peak_gb),
            "machine_type": run.m0.runtime.machine_type, "device": part.device,
            "num_threads": str(run.m0.base.num_threads), "usd_per_hour": repr(run.usd_per_hour),
            "cost_usd": repr(cost), "git_commit": run.m0.stamp.git_commit,
            "finished_at_utc": now,
        })  # fmt: skip
    return [{column: row[column] for column in TIMING_COLUMNS} for row in rows]


def target_checks(run: DcnRun, part: DcnPart, target: str, result: TargetResult) -> dict[str, str]:
    """The checks of a target (they raise if they fail; the codes are recorded)."""
    checks = {"unknown_codes": f"{result.training.unknown_codes} codes outside their vocabulary "
                               "(mapped to the padding row)"}  # fmt: skip
    if result.labels is None:
        return checks
    record = table_file(run.m0_results, "baselines", "labels")
    tolerance = run.settings.measure.prerank_check_tolerance
    checks[PRERANK] = prerank_check(result.prerank, record, target, tolerance)
    if part.score_parts is None:
        for item in result.scored:
            check_all_queries(item.sums, result.labels, item.epoch)
        checks["all_queries"] = f"{target}: every query of the week measured at every epoch"
    return checks


def config_of(run: DcnRun, part: DcnPart, seed: int) -> dict[str, Any]:
    """A training's configuration as plain values (for its record and the parts row)."""
    settings = run.settings
    return {"seed": seed, "epochs_trained": part.epochs, "inputs": asdict(settings.inputs),
            "model": asdict(settings.model), "training": asdict(settings.training)}  # fmt: skip


def save_model(folder: Path, seed: int, result: TargetResult, config: Mapping[str, Any]) -> None:
    """model.pt: the last epoch's weights, the transform's moments and the layout."""
    means, scales = result.training.moments
    payload = {
        "state_dict": result.trained[seed].snapshots[-1], "seed": seed, "config": dict(config),
        "means": torch.from_numpy(means), "scales": torch.from_numpy(scales),
        "features": list(result.layout.features.raw),
        "values": torch.from_numpy(result.layout.values),
        "categories": torch.from_numpy(result.layout.categories),
        "cardinalities": list(result.layout.cardinalities),
    }  # fmt: skip
    torch.save(payload, folder / MODEL_FILE)


def seed_record(
    run: DcnRun, part: DcnPart, target: str, seed: int,
    data: tuple[TargetResult, list[dict[str, str]]],
) -> tuple[Path, dict[str, Any]]:  # fmt: skip
    """Write the seed's staged files (epochs.json, model.pt) and return (folder, record)."""
    result, memory = data
    name = run_name(part.name, seed)
    folder = run.paths.ranking_dcn_staging_dir(run.m0.run_id) / target / name
    folder.mkdir(parents=True, exist_ok=True)
    trained = result.trained[seed]
    epochs = {"rates": trained.rates, "losses": trained.losses, "seconds": trained.seconds,
              "batches": trained.batches}  # fmt: skip
    (folder / EPOCHS_FILE).write_text(json.dumps(epochs, indent=1), encoding="utf-8")
    config = config_of(run, part, seed)
    if "model" in part.keep or "models" in part.keep:
        save_model(folder, seed, result, config)
    sums: Sums = {}
    for item in result.scored:
        if item.seed == seed:
            sums.update(item.sums)
    checks = target_checks(run, part, target, result)
    record = {
        "sums": sum_rows(name, target, point_sums(sums)),
        "timing": timing_rows(run, part, target, seed, result), "memory": memory,
        "checks": [{"run": name, "target": target, "check": check, "passed": "True",
                    "detail": detail} for check, detail in checks.items()],
        "config": config,
    }  # fmt: skip
    return folder, record


# ---------------------------------------------------------------------- a part
def committed(run: DcnRun, part: DcnPart, seed: int, target: str) -> bool:
    """True if the seed's target is committed."""
    return output_is_done(run.paths.ranking_dcn_dir(run_name(part.name, seed), target))


def run_dcn_part(run: DcnRun, name: str) -> None:
    """Every target of a DCNv2 part (committed seeds are not trained again), then its tables.

    Raises:
        ValueError: If the part is not a DCNv2 part, is not runnable now, or the job runs on
            another machine or device.
    """
    part = run.settings.part(name)
    if not part.trains:
        raise ValueError(f"{name} trains no DCNv2 model")
    require_runnable(run.settings, finished_parts(run.results), name)
    require_machine(run, part)
    torch.set_num_threads(run.m0.base.num_threads)
    for target in part.targets:
        seeds = [seed for seed in part.seeds if not committed(run, part, seed, target)]
        if not seeds:
            continue
        result, memory = compute_target(run, part, target, seeds)
        require_memory(run, memory)
        for seed in seeds:
            folder, record = seed_record(run, part, target, seed, (result, memory))
            commit_folder(folder, run.paths.ranking_dcn_dir(run_name(part.name, seed), target),
                          {**record, "run": run_name(part.name, seed), "target": target,
                           "run_id": run.m0.run_id})  # fmt: skip
    write_part_tables(run, part)


def unique_rows(rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """The rows without repeats (the seeds of a target share their memory rows)."""
    seen, out = set(), []
    for row in rows:
        key = tuple(row.items())
        if key not in seen:
            seen.add(key)
            out.append(dict(row))
    return out


def model_rows(run: DcnRun, part: DcnPart) -> list[dict[str, str]]:
    """dcn_models: every committed file of the part with its sha256 and size."""
    rows = []
    for target in part.targets:
        for seed in part.seeds:
            folder = run.paths.ranking_dcn_dir(run_name(part.name, seed), target)
            for file, sha256 in sorted(output_record(folder)["files"].items()):
                rows.append({"run": run_name(part.name, seed), "target": target,
                             "folder": str(folder.relative_to(run.paths.state_root)),
                             "file": file, "sha256": sha256,
                             "bytes": str((folder / file).stat().st_size)})  # fmt: skip
    return rows


def write_part_tables(run: DcnRun, part: DcnPart) -> None:
    """The part's tables from its committed records, each once; the parts row last."""
    records = [output_record(run.paths.ranking_dcn_dir(run_name(part.name, seed), target))
               for target in part.targets for seed in part.seeds]  # fmt: skip
    tables = [(TIMING, "timing", TIMING_COLUMNS), (MEMORY, "memory", MEMORY_COLUMNS),
              (CHECKS, "checks", CHECK_COLUMNS)]  # fmt: skip
    if part.measured:
        tables.insert(0, (SUMS, "sums", SUM_COLUMNS))
    for table, key, columns in tables:
        rows = unique_rows([row for record in records for row in record[key]])
        write_once(table_file(run.results, table, part.name), columns, rows)
    write_once(table_file(run.results, MODELS, part.name), MODEL_COLUMNS, model_rows(run, part))
    configs = {run_name(part.name, seed): config_of(run, part, seed) for seed in part.seeds}
    write_once(table_file(run.results, PARTS, part.name), PART_COLUMNS,
               [part_row(run, part, configs)])  # fmt: skip


def part_row(run: DcnRun, part: DcnPart, configs: Mapping[str, Any]) -> dict[str, str]:
    """The parts row of a finished part."""
    runtime = run.m0.runtime
    return {
        "part": part.name, "runs": " ".join(sorted(configs)), "targets": " ".join(part.targets),
        "configs": json.dumps(configs, sort_keys=True), "machine_type": runtime.machine_type,
        "device": runtime.device, "num_threads": str(run.m0.base.num_threads),
        "image_digest": runtime.image_digest, "git_commit": run.m0.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip
