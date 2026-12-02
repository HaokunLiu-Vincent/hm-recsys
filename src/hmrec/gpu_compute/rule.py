"""The device rule of v2 (the user's decision 4 of 2026-12-02; docs/proposal.md §4).

A step moves to the GPU only if BOTH hold:

    equivalence  on the same inputs, the recall of the channel at every cutoff of
                 its depth ladder is within 1.0% (relative) of the CPU result;
    cost         cost_gpu <= cost_cpu, or
                 time_gpu <= 0.5 x time_cpu and cost_gpu <= 1.5 x cost_cpu.

Otherwise the step stays on the CPU. The cost of a step is its run time x the price
per hour of its profile (hmrec.cloud_costs prices; an estimate, not the bill).

This module imports neither polars, torch nor lightgbm.
"""

from dataclasses import dataclass

from hmrec.gpu_compute.settings import DeviceRule

CPU = "cpu"
GPU = "gpu"


@dataclass(frozen=True)
class DeviceDecision:
    """What the rule gives for one step.

    Attributes:
        device: "gpu" or "cpu".
        equivalent: Whether the equivalence held at every cutoff.
        cost_ratio: cost_gpu / cost_cpu.
        time_ratio: time_gpu / time_cpu.
        reason: One sentence: which condition decided.
    """

    device: str
    equivalent: bool
    cost_ratio: float
    time_ratio: float
    reason: str


def step_cost_usd(seconds: float, usd_per_hour: float) -> float:
    """The computed cost of a step: seconds / 3600 x the profile's price per hour."""
    if seconds < 0 or usd_per_hour <= 0:
        raise ValueError(
            f"a step cost needs seconds >= 0 and a positive price, got {seconds}, {usd_per_hour}"
        )
    return seconds / 3600.0 * usd_per_hour


def decide_device(
    rule: DeviceRule,
    equivalent: bool,
    cpu_seconds: float,
    gpu_seconds: float,
    cpu_usd_per_hour: float,
    gpu_usd_per_hour: float,
) -> DeviceDecision:
    """Apply the device rule to one step.

    Example: CPU 100 s at 0.78 USD/h (0.0217 USD), GPU 40 s at 0.84 USD/h (0.0093 USD):
    cost ratio 0.43 <= 1, so the GPU wins if the step is equivalent.

    Raises:
        ValueError: If a run time is not positive.
    """
    if cpu_seconds <= 0 or gpu_seconds <= 0:
        raise ValueError(f"run times must be positive, got {cpu_seconds} and {gpu_seconds}")
    cost_ratio = step_cost_usd(gpu_seconds, gpu_usd_per_hour) / step_cost_usd(
        cpu_seconds, cpu_usd_per_hour
    )
    time_ratio = gpu_seconds / cpu_seconds
    cheaper = cost_ratio <= 1.0
    fast_enough = (
        time_ratio <= rule.half_time_ratio and cost_ratio <= rule.max_cost_ratio_at_half_time
    )
    if not equivalent:
        reason = "not equivalent: the recall differs by more than the rule allows at some cutoff"
        return DeviceDecision(CPU, False, cost_ratio, time_ratio, reason)
    if cheaper:
        reason = f"equivalent and not more expensive (cost ratio {cost_ratio:.3f})"
        return DeviceDecision(GPU, True, cost_ratio, time_ratio, reason)
    if fast_enough:
        reason = (
            f"equivalent, at most half the time (time ratio {time_ratio:.3f}) at no more than "
            f"{rule.max_cost_ratio_at_half_time} times the cost (cost ratio {cost_ratio:.3f})"
        )
        return DeviceDecision(GPU, True, cost_ratio, time_ratio, reason)
    reason = (
        f"equivalent but too expensive for its speed (cost ratio {cost_ratio:.3f}, "
        f"time ratio {time_ratio:.3f})"
    )
    return DeviceDecision(CPU, True, cost_ratio, time_ratio, reason)
