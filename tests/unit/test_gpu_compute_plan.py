"""The settings and the plan of the benchmark jobs (v2-s1-m2), and the comparisons."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from hmrec.gpu_compute.compare import comparisons
from hmrec.gpu_compute.plan import (
    PLAN_CPU,
    PLAN_E2E,
    PLAN_FIT_CPU,
    PLAN_FIT_GPU,
    PLAN_FIT_SCORE,
    PLAN_GPU,
    StepItem,
    output_name,
    plan_items,
)
from hmrec.gpu_compute.settings import load_gpu_compute_settings, parse_gpu_compute_settings

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "v2" / "gpu_compute.yaml"
SETTINGS = load_gpu_compute_settings(CONFIG)
STATES = {
    "cpu": "scratch/s1m2-cpu",
    "gpu": "scratch/s1m2-gpu",
    "e2e-cpu": "scratch/s1m2-e2e-cpu",
    "e2e-gpu": "scratch/s1m2-e2e-gpu",
}


def test_the_repository_settings() -> None:
    assert (SETTINGS.rule.max_relative_difference, SETTINGS.rule.half_time_ratio) == (0.01, 0.5)
    assert SETTINGS.rule.max_cost_ratio_at_half_time == 1.5
    assert (SETTINGS.cpu_profile, SETTINGS.gpu_profile) == ("c4-highcpu-16", "n1-standard-8")
    assert SETTINGS.folds == ("D1", "D2", "D3", "D4")
    assert (SETTINGS.fine_tune_week, SETTINGS.evaluate_week, SETTINGS.end_to_end_week) == (
        "D3",
        "D4",
        "D3",
    )
    # The R5 fit stays on the CPU: implicit 0.7.3's CUDA extension has no kernel for the
    # T4 (the third smoke test, docs/decisions.md 2026-12-03).
    assert SETTINGS.r5_fit_on_gpu is False
    assert SETTINGS.reference_state == "states/s1m1-d-recall"
    assert SETTINGS.local_inputs_folder == Path("/tmp/hmrec-v2-inputs")
    # The GPU image's library check and the driver's folders (after the first smoke test).
    assert "implicit/gpu" in SETTINGS.gpu_image.checked_folders
    assert SETTINGS.gpu_image.library_folders == ("nvidia", "librmm", "rapids_logger")
    assert SETTINGS.gpu_image.driver_library_prefixes == (
        "libcuda.so",
        "libnvidia-",
        "libcudadebugger.so",
    )
    assert SETTINGS.driver.library_folders == (
        Path("/usr/local/nvidia/lib64"),
        Path("/usr/local/nvidia/lib"),
    )
    assert SETTINGS.driver.bin_folder == Path("/usr/local/nvidia/bin")


def test_the_settings_refuse_a_week_outside_the_folds_and_a_folder_on_the_mount() -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["benchmarks"]["end_to_end_week"] = "V1"
    with pytest.raises(ValueError, match="every week must be one of"):
        parse_gpu_compute_settings(raw)
    raw["benchmarks"]["end_to_end_week"] = "D3"
    raw["local_inputs"]["folder"] = "/gcs/bucket/local"
    with pytest.raises(ValueError, match="local absolute folder"):
        parse_gpu_compute_settings(raw)


def test_the_settings_refuse_a_folder_outside_site_packages_and_a_relative_driver_folder() -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["gpu_image"]["checked_folders"] = ["torch", "../../lib"]
    with pytest.raises(ValueError, match="a folder below site-packages"):
        parse_gpu_compute_settings(raw)
    raw["gpu_image"]["checked_folders"] = ["/usr/lib"]
    with pytest.raises(ValueError, match="a folder below site-packages"):
        parse_gpu_compute_settings(raw)
    raw["gpu_image"]["checked_folders"] = ["torch"]
    raw["driver"]["library_folders"] = ["usr/local/nvidia/lib64"]
    with pytest.raises(ValueError, match="absolute folders of the container"):
        parse_gpu_compute_settings(raw)


def test_the_fit_plans_hold_only_the_r5_fit_or_its_numpy_scoring() -> None:
    folds = SETTINGS.folds
    assert plan_items(PLAN_FIT_CPU, SETTINGS) == [
        StepItem("r5_fit", fold, "r5_wals", "cpu") for fold in folds
    ]
    assert plan_items(PLAN_FIT_GPU, SETTINGS) == [
        StepItem("r5_fit", fold, "r5_wals", "cuda") for fold in folds
    ]
    # The numpy scoring of the GPU fit's vectors, on the CPU profile.
    assert plan_items(PLAN_FIT_SCORE, SETTINGS) == [
        StepItem("score", fold, "r5_wals", "cuda", "numpy") for fold in folds
    ]
    with pytest.raises(ValueError, match="fit-score"):
        plan_items("fit", SETTINGS)


def test_the_plans_of_the_three_jobs() -> None:
    cpu = plan_items(PLAN_CPU, SETTINGS)
    # Per D week: two fits, the R6 vectors, five scorings; then one fine-tune.
    assert len(cpu) == 4 * 8 + 1 and cpu[-1].step == "fine_tune"
    assert cpu[0] == StepItem("r5_fit", "D1", "r5_wals", "cpu")
    gpu = plan_items(PLAN_GPU, replace(SETTINGS, r5_fit_on_gpu=True))
    # Per D week: the GPU fit and its numpy scoring, the R6 vectors, two torch scorings.
    assert len(gpu) == 4 * 5 + 1
    assert StepItem("r5_fit", "D2", "r5_wals", "cuda") in gpu
    # Without implicit's GPU model (--without-gpu-fit, and the setting since 2026-12-03):
    # no fit on the GPU.
    without_gpu_fit = plan_items(PLAN_GPU, replace(SETTINGS, r5_fit_on_gpu=False))
    assert len(without_gpu_fit) == 4 * 3 + 1
    assert not any(item.step == "r5_fit" for item in without_gpu_fit)
    assert plan_items(PLAN_E2E, SETTINGS) == [StepItem("e2e", "D3")]
    with pytest.raises(ValueError, match="plan must be"):
        plan_items("tpu", SETTINGS)


def test_step_items_and_output_names() -> None:
    item = StepItem("score", "D1", "r5_wals", "cpu", "torch")
    assert StepItem.parse(item.text()) == item
    assert output_name(item, SETTINGS, "cuda") == "D1-r5_wals-cpu-torch-cuda"
    # The numpy arm runs on the CPU in any job.
    numpy_arm = StepItem("score", "D1", "r5_wals", "cuda", "numpy")
    assert output_name(numpy_arm, SETTINGS, "cuda") == "D1-r5_wals-cuda-numpy-cpu"
    assert (
        output_name(StepItem("r5_fit", "D1", "r5_wals", "repeat"), SETTINGS, "cpu")
        == "D1-r5_wals-vectors-repeat"
    )
    assert (
        output_name(StepItem("fine_tune", "", "r6_twotower", "cuda"), SETTINGS, "cuda")
        == "D4-r6_twotower-fine-tuned-cuda"
    )
    assert output_name(StepItem("e2e", "D3"), SETTINGS, "cpu") == "D3-e2e-cpu"
    with pytest.raises(ValueError, match="step:fold:channel:source:arm"):
        StepItem.parse("score:D1")


def test_the_comparisons_name_outputs_the_plans_write() -> None:
    # With the GPU fit in the plan: every comparison, the fit's included, names an output.
    with_gpu_fit = replace(SETTINGS, r5_fit_on_gpu=True)
    found = comparisons(with_gpu_fit, STATES)
    written = {
        (STATES["cpu"], output_name(item, with_gpu_fit, "cpu"))
        for item in plan_items(PLAN_CPU, with_gpu_fit)
    } | {
        (STATES["gpu"], output_name(item, with_gpu_fit, "cuda"))
        for item in plan_items(PLAN_GPU, with_gpu_fit)
    }
    for comparison in found:
        for side in (comparison.arm, comparison.reference):
            if side.output == "" or side.state.startswith("scratch/s1m2-e2e"):
                continue  # a frozen file of v2-s1-m1, or an e2e job's file
            assert (side.state, side.output) in written, side
    benchmarks = [comparison.benchmark for comparison in found]
    # Per week and channel: 2 scoring arms and a sanity row; 2 fit rows per week (R5);
    # one fine-tune and its sanity row; 2 e2e rows and 2 sanity rows.
    assert benchmarks.count("scoring") == 16 and benchmarks.count("fit") == 8
    assert benchmarks.count("fine_tune") == 1 and benchmarks.count("e2e") == 2
    assert benchmarks.count("sanity") == 8 + 1 + 2
