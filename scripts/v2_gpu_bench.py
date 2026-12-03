"""CLI for v2-s1-m2: the benchmarks of part B and the inputs measurement of part C.

A v2 job on the CPU or the GPU profile (docs/proposal.md §5.2), for example:

    ... --machine c4-highcpu-16 --state scratch/s1m2-cpu ... -- \
        python scripts/v2_gpu_bench.py --plan cpu --measure-inputs
    ... --machine n1-standard-8 --state scratch/s1m2-gpu ... -- \
        python scripts/v2_gpu_bench.py --plan gpu --vectors-state scratch/s1m2-cpu
    ... --machine c4-highcpu-16 --state scratch/s1m2-e2e-cpu ... -- \
        python scripts/v2_gpu_bench.py --plan e2e
    ... --machine c4-highcpu-16 --state scratch/s1m2-cpu ... -- \
        python scripts/v2_gpu_bench.py --plan equivalence --state cpu=scratch/s1m2-cpu \
        --state gpu=scratch/s1m2-gpu --state e2e-cpu=scratch/s1m2-e2e-cpu \
        --state e2e-gpu=scratch/s1m2-e2e-gpu

The R5 fit alone (option A of 2026-12-03): --plan fit-gpu on the GPU profile and
--plan fit-cpu on the CPU profile (only the four fits), then --plan fit-score on the
CPU profile with --vectors-state naming the fit-gpu job's state (numpy scoring of the
GPU fit's vectors), then --plan equivalence with --state gpu= naming the fit-score
state (its "fit-cuda" rows; arms that state lacks are skipped and listed).

Every job runs its plan once: a container that is started again after the work ended
exits at once (hmrec.job_once).

--without-gpu-fit keeps the R5 fit on implicit's CPU model in the gpu and e2e plans
(r5_fit_on_gpu false): for a GPU image whose smoke test found implicit's GPU module
unable to run.

Every job first copies its inputs to the local disk and checks them (part C,
hmrec.local_inputs); --measure-inputs also times reading them through the mount and
from the copy (hmrec.gpu_compute.inputs_bench, {state}/results/local_inputs.csv).
cpu, gpu, e2e and the fit plans run each step of hmrec.gpu_compute.plan in its own process
(hmrec.gpu_compute.bench); a complete output is skipped, so the same command resumes.
equivalence writes {state}/results/gpu_equivalence.csv (hmrec.gpu_compute.compare);
it reads the D weeks' labels, each read recorded first. Runs only as a v2 job, from
committed code.

Exit code 0: every step finished. 1: a step stopped (see its log).
"""

from hmrec.threads import configure_polars_threads

configure_polars_threads()

import argparse  # noqa: E402  (after the thread setup above)
import logging  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

from hmrec.config import load_preprocess_config  # noqa: E402
from hmrec.csv_records import append_row  # noqa: E402
from hmrec.data.folds import load_fold_manifest  # noqa: E402
from hmrec.git_state import git_state  # noqa: E402
from hmrec.gpu_compute.compare import EquivalenceRun, run_equivalence  # noqa: E402
from hmrec.gpu_compute.inputs_bench import local_rows, mount_rows  # noqa: E402
from hmrec.gpu_compute.plan import (  # noqa: E402
    STEP_PLANS,
    StepItem,
    plan_items,
    run_items_in_processes,
)
from hmrec.gpu_compute.records import LOCAL_INPUTS_COLUMNS, LOCAL_INPUTS_TABLE  # noqa: E402
from hmrec.gpu_compute.settings import GpuComputeSettings, load_gpu_compute_settings  # noqa: E402
from hmrec.job_once import run_once, without_job_key  # noqa: E402
from hmrec.local_inputs import needed_inputs  # noqa: E402
from hmrec.logging_utils import get_logger, setup_logging  # noqa: E402
from hmrec.paths import (  # noqa: E402
    PIPELINE_INPUTS_ROOT_VARIABLE,
    ProjectPaths,
    RecallDiagnosisPaths,
    get_paths,
)
from hmrec.recall_diagnosis.context import (  # noqa: E402
    V2Process,
    load_v2_process,
    new_run_id,
    require_committed,
    use_local_inputs,
)
from hmrec.recall_diagnosis.settings import load_recall_diagnosis_settings  # noqa: E402
from hmrec.run_records import RunStamp  # noqa: E402

LOGGER = get_logger("scripts.v2_gpu_bench")
PLAN_EQUIVALENCE = "equivalence"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The benchmarks of v2-s1-m2.")
    parser.add_argument("--plan", choices=(*STEP_PLANS, PLAN_EQUIVALENCE))
    parser.add_argument(
        "--vectors-state", default="", help="the state whose vectors a score step reads"
    )
    parser.add_argument(
        "--state", action="append", default=[], help="key=folder/name (equivalence)"
    )
    parser.add_argument(
        "--measure-inputs", action="store_true", help="time the mount against the copy"
    )
    parser.add_argument(
        "--without-gpu-fit",
        action="store_true",
        help="keep the R5 fit on implicit's CPU model (implicit's GPU module cannot run)",
    )
    parser.add_argument("--one", help="run ONE step (step:fold:channel:source:arm) in this process")
    parser.add_argument("--run-id", help="the run a --one step belongs to")
    return parser.parse_args()


def bench_settings(config_file: Path, without_gpu_fit: bool) -> GpuComputeSettings:
    """The settings of configs/v2/gpu_compute.yaml, with the GPU fit off if asked."""
    settings = load_gpu_compute_settings(config_file)
    if without_gpu_fit:
        return replace(settings, r5_fit_on_gpu=False)
    return settings


def run_one(
    item_text: str, run_id: str, stamp: RunStamp, vectors_state: str, without_gpu_fit: bool
) -> None:
    """One benchmark step in this process (torch is imported only here)."""
    import torch  # noqa: PLC0415  (torch only in a step process)

    from hmrec.gpu_compute.bench import BenchRun, run_bench_step  # noqa: PLC0415
    from hmrec.gpu_compute.device import torch_device  # noqa: PLC0415
    from hmrec.recall_diagnosis.generate import GenerationRun  # noqa: PLC0415

    project = get_paths()
    process = load_v2_process(project, os.environ)
    paths = process.paths
    generation = GenerationRun(
        paths=paths,
        base=process.base,
        runtime=process.runtime,
        preprocess=load_preprocess_config(paths.preprocess_config_file),
        settings=load_recall_diagnosis_settings(paths.recall_diagnosis_config_file),
        manifest=load_fold_manifest(paths.fold_manifest_file),
        stamp=stamp,
        run_id=run_id,
        script=Path(__file__).name,
    )
    torch.set_num_threads(process.base.num_threads)
    settings = bench_settings(project.gpu_compute_config_file, without_gpu_fit)
    run = BenchRun(generation, settings, torch_device(process.runtime), vectors_state)
    run_bench_step(run, StepItem.parse(item_text))


def record_inputs(
    table: Path, rows: list[dict[str, str]], run_id: str, process: V2Process, commit: str
) -> None:
    """Append the rows of the inputs measurement (local_inputs.csv)."""
    for row in rows:
        fields = {
            "run_id": run_id,
            **row,
            "machine_type": process.runtime.machine_type,
            "num_threads": str(process.runtime.num_threads),
            "git_commit": commit,
        }
        append_row(table, LOCAL_INPUTS_COLUMNS, fields)


def run_equivalence_plan(
    args: argparse.Namespace,
    local: RecallDiagnosisPaths,
    settings: GpuComputeSettings,
    stamp: RunStamp,
    run_id: str,
) -> int:
    """Write the equivalence table of the four benchmark states."""
    states = dict(item.split("=", 1) for item in args.state)
    run = EquivalenceRun(
        paths=local,
        settings=settings,
        diagnosis=load_recall_diagnosis_settings(local.recall_diagnosis_config_file),
        manifest=load_fold_manifest(local.fold_manifest_file),
        preprocess=load_preprocess_config(local.preprocess_config_file),
        stamp=stamp,
        run_id=run_id,
        script=Path(__file__).name,
    )
    skipped = run_equivalence(run, states)
    LOGGER.info("equivalence written; not compared: %s", skipped or "none")
    return 0


def run_step_plan(
    args: argparse.Namespace,
    local: RecallDiagnosisPaths,
    settings: GpuComputeSettings,
    process: V2Process,
    run_id: str,
) -> int:
    """Run every step of the plan in its own process; return 1 if one stopped."""
    items = plan_items(args.plan, settings)
    # The steps read the local copy of the inputs, and get no job key: only this
    # process runs through the guard of hmrec.job_once.
    environment = {
        **without_job_key(os.environ),
        PIPELINE_INPUTS_ROOT_VARIABLE: str(local.inputs_root),
    }
    extra = ["--vectors-state", args.vectors_state] if args.vectors_state else []
    if args.without_gpu_fit:
        extra.append("--without-gpu-fit")
    LOGGER.info(
        "run %s: %d steps; runtime %s", run_id, len(items), process.runtime.device_columns()
    )
    if not run_items_in_processes(Path(__file__).resolve(), run_id, items, environment, extra):
        return 1
    LOGGER.info("run %s: every step finished; state %s", run_id, process.paths.state_root)
    return 0


def run_job(args: argparse.Namespace, project: ProjectPaths, process: V2Process) -> int:
    """Copy the inputs (and measure them), then run the plan; return the exit code."""
    commit, dirty = git_state(project.project_root, project.results_root)
    stamp = RunStamp(commit, dirty)
    require_committed(stamp)
    run_id = new_run_id(f"bench-{args.plan}")
    settings = bench_settings(project.gpu_compute_config_file, args.without_gpu_fit)
    preprocess = load_preprocess_config(process.paths.preprocess_config_file)
    table = process.paths.diagnosis_table_file(LOCAL_INPUTS_TABLE)
    entries = needed_inputs(process.paths.data_manifest_file, process.paths.r6_chain_manifest_file)
    if args.measure_inputs:
        record_inputs(
            table, mount_rows(process.paths, entries, preprocess), run_id, process, commit
        )
    local, report = use_local_inputs(process.paths, settings.local_inputs_folder)
    if args.measure_inputs:
        record_inputs(
            table, local_rows(local, entries, preprocess, report), run_id, process, commit
        )
    if args.plan == PLAN_EQUIVALENCE:
        return run_equivalence_plan(args, local, settings, stamp, run_id)
    return run_step_plan(args, local, settings, process, run_id)


def main() -> int:
    """One step (--one), or the job's plan once per job (hmrec.job_once)."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    process = load_v2_process(project, os.environ)
    if args.one is not None:
        if not args.run_id:
            raise ValueError("--one needs --run-id")
        commit, dirty = git_state(project.project_root, project.results_root)
        stamp = RunStamp(commit, dirty)
        require_committed(stamp)
        run_one(args.one, args.run_id, stamp, args.vectors_state, args.without_gpu_fit)
        return 0
    if args.plan is None:
        raise ValueError("give --plan (or --one)")
    return run_once(
        process.paths.job_records_dir,
        os.environ,
        Path(__file__).name,
        lambda: run_job(args, project, process),
    )


if __name__ == "__main__":
    sys.exit(main())
