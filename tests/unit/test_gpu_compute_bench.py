"""The benchmark steps on tiny data, on the CPU (hmrec.gpu_compute.bench; v2-s1-m2).

The workspace of tests/unit/test_recall_diagnosis_generate.py (one D week, 4 customers,
8 articles; the state in {tmp}/gcs/v2-bucket/states/s1m1/). The reference state is the
same state, so the benchmark scores the query list part B wrote there. R6 needs a
trained model and is exercised by the jobs; here R5 runs: its fit, then both scoring
arms on the same saved vectors, which must give the same candidates on the CPU.
"""

from dataclasses import replace

import polars as pl
import torch
from test_recall_diagnosis_generate import run  # noqa: F401  (the fixture of the workspace)

from hmrec.csv_records import read_rows
from hmrec.gpu_compute.bench import BenchRun, run_bench_step, vectors_state_of
from hmrec.gpu_compute.plan import CANDIDATES_FILE, StepItem
from hmrec.gpu_compute.records import BENCH_COLUMNS, BENCH_TABLE, verified_output_file
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.recall_diagnosis.generate import GenerationRun, run_generation_step


def bench_of(generation: GenerationRun) -> BenchRun:
    settings = load_gpu_compute_settings(generation.paths.gpu_compute_config_file)
    return BenchRun(
        generation=generation,
        settings=replace(settings, reference_state="states/s1m1"),
        device=torch.device("cpu"),
        vectors_state="",
    )


def test_the_r5_fit_and_both_scoring_arms_on_the_same_vectors(run: GenerationRun) -> None:  # noqa: F811
    run_generation_step(run, "D1", "queries")
    bench = bench_of(run)
    fit = run_bench_step(bench, StepItem("r5_fit", "D1", "r5_wals", "cpu"))
    assert fit is not None and fit["output"] == "D1-r5_wals-vectors-cpu"
    numpy_row = run_bench_step(bench, StepItem("score", "D1", "r5_wals", "cpu", "numpy"))
    torch_row = run_bench_step(bench, StepItem("score", "D1", "r5_wals", "cpu", "torch"))
    assert numpy_row is not None and torch_row is not None
    paths = run.paths
    numpy_file = verified_output_file(paths.bench_output_dir(numpy_row["output"]), CANDIDATES_FILE)
    torch_file = verified_output_file(paths.bench_output_dir(torch_row["output"]), CANDIDATES_FILE)
    numpy_lists, torch_lists = pl.read_parquet(numpy_file), pl.read_parquet(torch_file)
    assert numpy_lists.height > 0 and torch_lists.equals(numpy_lists)
    # One row per step, with the step's device and the runtime record of the job.
    rows = read_rows(paths.diagnosis_table_file(BENCH_TABLE), BENCH_COLUMNS)
    assert [(row["benchmark"], row["arm"], row["device"]) for row in rows] == [
        ("r5_fit", "cpu", "cpu"),
        ("score", "numpy", "cpu"),
        ("score", "torch", "cpu"),
    ]
    assert all(
        row["machine_type"] == "c4-highcpu-16" and row["accelerator"] == "none" for row in rows
    )
    assert all(float(row["seconds"]) >= 0 and row["gpu_peak_memory_gb"] == "0.0" for row in rows)
    # A complete output is skipped: the same command resumes a run.
    assert run_bench_step(bench, StepItem("score", "D1", "r5_wals", "cpu", "numpy")) is None


def test_a_score_step_reads_the_gpu_fit_from_its_own_state_only_on_a_gpu_job(
    run: GenerationRun,  # noqa: F811
) -> None:
    gpu_fit = StepItem("score", "D1", "r5_wals", "cuda", "numpy")
    cpu_fit = StepItem("score", "D1", "r5_wals", "cpu", "torch")
    gpu_job = replace(bench_of(run), device=torch.device("cuda"), vectors_state="scratch/s1m2-cpu")
    # The GPU benchmark job: its own GPU fit from its own state, the CPU job's vectors
    # from --vectors-state.
    assert vectors_state_of(gpu_job, gpu_fit) == ""
    assert vectors_state_of(gpu_job, cpu_fit) == "scratch/s1m2-cpu"
    # The fit-score job (CPU): the GPU fit job's vectors from --vectors-state.
    fit_score = replace(bench_of(run), vectors_state="scratch/s1m2-fit-gpu")
    assert vectors_state_of(fit_score, gpu_fit) == "scratch/s1m2-fit-gpu"
    # A CPU job without --vectors-state reads its own state.
    assert vectors_state_of(bench_of(run), cpu_fit) == ""
