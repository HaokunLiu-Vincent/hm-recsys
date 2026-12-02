"""configs/v2/gpu_compute.yaml: the device rule and the benchmarks of v2-s1-m2.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.config import check_keys, get_float, get_mapping, get_str, get_str_list, load_yaml


@dataclass(frozen=True)
class DeviceRule:
    """The device rule (the user's decision 4 of 2026-12-02).

    Attributes:
        max_relative_difference: Largest relative difference of the recall at a
            ladder cutoff for a GPU result to count as equivalent (0.01).
        half_time_ratio: A GPU step at most this share of the CPU's run time ...
        max_cost_ratio_at_half_time: ... may cost up to this many times the CPU's.
    """

    max_relative_difference: float
    half_time_ratio: float
    max_cost_ratio_at_half_time: float


@dataclass(frozen=True)
class GpuComputeSettings:
    """configs/v2/gpu_compute.yaml.

    Attributes:
        rule: The device rule.
        cpu_profile: The machine type of the CPU profile, e.g. "c4-highcpu-16".
        gpu_profile: The machine type of the GPU profile, e.g. "n1-standard-8".
        folds: The D weeks of the scoring and R5-fit benchmarks.
        fine_tune_week: The D week the R6 fine-tune trains on.
        evaluate_week: The D week the fine-tuned model predicts.
        end_to_end_week: The D week of the end-to-end jobs.
        r5_fit_on_gpu: Whether the GPU job fits R5 with implicit's GPU model.
        local_inputs_folder: Where a job copies its inputs (a container folder).
        reference_state: The state root of v2-s1-m1 whose files are the reference
            (read only), e.g. "states/s1m1-d-recall".
    """

    rule: DeviceRule
    cpu_profile: str
    gpu_profile: str
    folds: tuple[str, ...]
    fine_tune_week: str
    evaluate_week: str
    end_to_end_week: str
    r5_fit_on_gpu: bool
    local_inputs_folder: Path
    reference_state: str


def parse_gpu_compute_settings(raw: Mapping[str, Any]) -> GpuComputeSettings:
    """Build the settings from the parsed YAML.

    Raises:
        ValueError: If a key is missing or unknown, or a value is out of range.
    """
    keys = {"device_rule", "profiles", "benchmarks", "local_inputs", "reference_state"}
    check_keys(raw, keys, "gpu_compute")
    rule_raw = get_mapping(raw, "device_rule", "gpu_compute")
    rule_keys = {"max_relative_difference", "half_time_ratio", "max_cost_ratio_at_half_time"}
    check_keys(rule_raw, rule_keys, "gpu_compute.device_rule")
    rule = DeviceRule(
        **{key: get_float(rule_raw, key, "gpu_compute.device_rule") for key in rule_keys}
    )
    if not (0 < rule.max_relative_difference < 1 and 0 < rule.half_time_ratio < 1):
        raise ValueError(f"gpu_compute.device_rule: ratios between 0 and 1, got {rule}")
    if rule.max_cost_ratio_at_half_time < 1:
        raise ValueError("gpu_compute.device_rule.max_cost_ratio_at_half_time must be at least 1")
    profiles = get_mapping(raw, "profiles", "gpu_compute")
    check_keys(profiles, {"cpu", "gpu"}, "gpu_compute.profiles")
    bench = get_mapping(raw, "benchmarks", "gpu_compute")
    bench_keys = {"folds", "fine_tune_week", "evaluate_week", "end_to_end_week", "r5_fit_on_gpu"}
    check_keys(bench, bench_keys, "gpu_compute.benchmarks")
    folds = get_str_list(bench, "folds", "gpu_compute.benchmarks")
    week_keys = bench_keys - {"folds", "r5_fit_on_gpu"}
    weeks = {key: get_str(bench, key, "gpu_compute.benchmarks") for key in week_keys}
    on_gpu = bench["r5_fit_on_gpu"]
    if not isinstance(on_gpu, bool):
        raise ValueError(f"gpu_compute.benchmarks.r5_fit_on_gpu: true or false, got {on_gpu!r}")
    if not set(weeks.values()) <= set(folds):
        raise ValueError(f"gpu_compute.benchmarks: every week must be one of {folds}, got {weeks}")
    local = get_mapping(raw, "local_inputs", "gpu_compute")
    check_keys(local, {"folder"}, "gpu_compute.local_inputs")
    folder = Path(get_str(local, "folder", "gpu_compute.local_inputs"))
    if not folder.is_absolute() or folder.parts[:2] == ("/", "gcs"):
        raise ValueError(f"gpu_compute.local_inputs.folder: a local absolute folder, got {folder}")
    return GpuComputeSettings(
        rule=rule,
        cpu_profile=get_str(profiles, "cpu", "gpu_compute.profiles"),
        gpu_profile=get_str(profiles, "gpu", "gpu_compute.profiles"),
        folds=folds,
        fine_tune_week=weeks["fine_tune_week"],
        evaluate_week=weeks["evaluate_week"],
        end_to_end_week=weeks["end_to_end_week"],
        r5_fit_on_gpu=on_gpu,
        local_inputs_folder=folder,
        reference_state=get_str(raw, "reference_state", "gpu_compute"),
    )


def load_gpu_compute_settings(path: Path) -> GpuComputeSettings:
    """Read configs/v2/gpu_compute.yaml."""
    return parse_gpu_compute_settings(load_yaml(path))
