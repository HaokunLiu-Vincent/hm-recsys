"""The device the rule gives each benchmarked step (v2-s1-m2; docs/proposal.md §4).

Reads the benchmark tables of the jobs (gpu_bench.csv of each state, copied into the
milestone's results folder) and the equivalence table, and applies the device rule
(hmrec.gpu_compute.rule.decide_device) to every step that ran on both profiles:

    scoring     torch on the T4 against numpy and against torch on the CPU profile, per
                D week and channel; equivalence: the arm "torch-cuda" of the scoring
                comparison (against numpy, on the same vectors)
    r5_fit      implicit's GPU model against its CPU model; equivalence: the arm
                "fit-cuda" of the fit comparison
    r6_vectors  the R6 user and item vectors computed on the T4 and on the CPU; their
                equivalence is not measured (the scoring arms read the CPU job's vectors)
    fine_tune   one R6 fine-tune; equivalence: the arm "fine-tune-cuda"
    e2e         R5 fit and R6 fine-tune of one week, each job end to end; equivalence:
                the arm "e2e-cuda" for both channels

The time of a step is its step_seconds: its own process from start to end, which is
what the machine is paid for while the step runs. Its cost is that time x the price per
hour of its machine type and accelerators (configs/v2/cloud.yaml; an estimate, not the
bill). A step without an arm on the GPU, or without a measured equivalence, stays on the
CPU, and its row says why.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hmrec.cloud_costs import V2CloudConfig
from hmrec.gpu_compute.plan import R5, R6
from hmrec.gpu_compute.rule import CPU, decide_device, step_cost_usd
from hmrec.gpu_compute.settings import GpuComputeSettings

NOT_MEASURED = "not measured"
DEVICE_RULE_COLUMNS: tuple[str, ...] = (
    "step",
    "fold",
    "channel",
    "cpu_arm",
    "gpu_arm",
    "cpu_machine_type",
    "gpu_machine_type",
    "cpu_seconds",
    "gpu_seconds",
    "cpu_usd_per_hour",
    "gpu_usd_per_hour",
    "cpu_cost_usd",
    "gpu_cost_usd",
    "time_ratio",
    "cost_ratio",
    "equivalent",
    "device",
    "reason",
)

# A bench row is found by its step key (hmrec.gpu_compute.plan.StepItem.key):
# "step:fold:channel:source:arm".
BenchTable = Mapping[str, Mapping[str, str]]


@dataclass(frozen=True)
class StepPair:
    """One step on both profiles.

    Attributes:
        step: The benchmark ("scoring", "r5_fit", "r6_vectors", "fine_tune", "e2e").
        fold: The D week.
        channel: The channel, or "" for a step of both (e2e).
        cpu_arm: Which CPU run, e.g. "numpy" or "torch".
        cpu_table, cpu_key: The CPU run's table (a state key) and step key.
        gpu_table, gpu_key: The GPU run's table and step key.
        equivalence: (benchmark, fold, arm) of the equivalence rows that decide whether
            the GPU result is equivalent, one per channel; empty: not measured.
    """

    step: str
    fold: str
    channel: str
    cpu_arm: str
    cpu_table: str
    cpu_key: str
    gpu_table: str
    gpu_key: str
    equivalence: tuple[tuple[str, str, str, str], ...]


def scoring_pairs(folds: Sequence[str]) -> list[StepPair]:
    """Scoring with top-k: the T4 against numpy and torch on the CPU, per week and channel."""
    pairs: list[StepPair] = []
    for fold in folds:
        for channel in (R5, R6):
            gpu_key = f"score:{fold}:{channel}:cpu:torch"
            equivalence = (("scoring", fold, channel, "torch-cuda"),)
            for cpu_arm in ("numpy", "torch"):
                cpu_key = f"score:{fold}:{channel}:cpu:{cpu_arm}"
                pairs.append(
                    StepPair(
                        "scoring",
                        fold,
                        channel,
                        cpu_arm,
                        "cpu",
                        cpu_key,
                        "gpu",
                        gpu_key,
                        equivalence,
                    )
                )
    return pairs


def model_pairs(settings: GpuComputeSettings) -> list[StepPair]:
    """The R5 fit and the R6 vectors per week, the fine-tune and the end-to-end run."""
    pairs: list[StepPair] = []
    for fold in settings.folds:
        fit = (("fit", fold, R5, "fit-cuda"),)
        pairs.append(
            StepPair(
                "r5_fit",
                fold,
                R5,
                "implicit",
                "cpu",
                f"r5_fit:{fold}:{R5}:cpu:",
                "gpu",
                f"r5_fit:{fold}:{R5}:cuda:",
                fit,
            )
        )
        cpu_key, gpu_key = f"r6_vectors:{fold}:{R6}:cpu:", f"r6_vectors:{fold}:{R6}:cuda:"
        pairs.append(StepPair("r6_vectors", fold, R6, "torch", "cpu", cpu_key, "gpu", gpu_key, ()))
    week = settings.evaluate_week
    fine_tune = (("fine_tune", week, R6, "fine-tune-cuda"),)
    cpu_key, gpu_key = f"fine_tune::{R6}:cpu:", f"fine_tune::{R6}:cuda:"
    pairs.append(
        StepPair("fine_tune", week, R6, "torch", "cpu", cpu_key, "gpu", gpu_key, fine_tune)
    )
    e2e_week = settings.end_to_end_week
    e2e = tuple(("e2e", e2e_week, channel, "e2e-cuda") for channel in (R5, R6))
    key = f"e2e:{e2e_week}:::"
    pairs.append(StepPair("e2e", e2e_week, "", "end to end", "e2e-cpu", key, "e2e-gpu", key, e2e))
    return pairs


def usd_per_hour(row: Mapping[str, str], prices: V2CloudConfig) -> float:
    """The price per hour of the machine type and accelerators a bench row ran on.

    Raises:
        ValueError: If configs/v2/cloud.yaml has no price for one of them.
    """
    machine = prices.prices.get(row["machine_type"])
    if machine is None or machine.usd_per_hour is None:
        raise ValueError(f"configs/v2/cloud.yaml has no price for {row['machine_type']!r}")
    total = machine.usd_per_hour
    count = int(row["accelerator_count"])
    if count > 0:
        accelerator = prices.accelerators.get(row["accelerator"])
        if accelerator is None or accelerator.usd_per_hour is None:
            raise ValueError(f"configs/v2/cloud.yaml has no price for {row['accelerator']!r}")
        total += count * accelerator.usd_per_hour
    return total


def equivalence_of(pair: StepPair, equivalence: Sequence[Mapping[str, str]]) -> bool | None:
    """Whether every equivalence row of the pair is inside; None if any arm has no row."""
    if not pair.equivalence:
        return None
    for benchmark, fold, channel, arm in pair.equivalence:
        rows = [
            row
            for row in equivalence
            if (row["benchmark"], row["fold"], row["channel"], row["arm"])
            == (benchmark, fold, channel, arm)
        ]
        if not rows:
            return None
        if not all(row["inside"] == "True" for row in rows):
            return False
    return True


def undecided_row(pair: StepPair, cpu: Mapping[str, str] | None, reason: str) -> dict[str, str]:
    """A row for a step the rule cannot decide: it stays on the CPU, and says why."""
    return {
        "step": pair.step,
        "fold": pair.fold,
        "channel": pair.channel,
        "cpu_arm": pair.cpu_arm,
        "gpu_arm": "cuda",
        "cpu_machine_type": "" if cpu is None else cpu["machine_type"],
        "gpu_machine_type": "",
        "cpu_seconds": "" if cpu is None else cpu["step_seconds"],
        "gpu_seconds": "",
        "cpu_usd_per_hour": "",
        "gpu_usd_per_hour": "",
        "cpu_cost_usd": "",
        "gpu_cost_usd": "",
        "time_ratio": "",
        "cost_ratio": "",
        "equivalent": NOT_MEASURED,
        "device": CPU,
        "reason": reason,
    }


def decided_row(
    pair: StepPair,
    cpu: Mapping[str, str],
    gpu: Mapping[str, str],
    equivalent: bool,
    settings: GpuComputeSettings,
    prices: V2CloudConfig,
) -> dict[str, str]:
    """The rule applied to one step that ran on both profiles."""
    cpu_seconds, gpu_seconds = float(cpu["step_seconds"]), float(gpu["step_seconds"])
    cpu_price, gpu_price = usd_per_hour(cpu, prices), usd_per_hour(gpu, prices)
    decision = decide_device(
        settings.rule, equivalent, cpu_seconds, gpu_seconds, cpu_price, gpu_price
    )
    return {
        "step": pair.step,
        "fold": pair.fold,
        "channel": pair.channel,
        "cpu_arm": pair.cpu_arm,
        "gpu_arm": "cuda",
        "cpu_machine_type": cpu["machine_type"],
        "gpu_machine_type": gpu["machine_type"],
        "cpu_seconds": repr(cpu_seconds),
        "gpu_seconds": repr(gpu_seconds),
        "cpu_usd_per_hour": repr(cpu_price),
        "gpu_usd_per_hour": repr(gpu_price),
        "cpu_cost_usd": repr(step_cost_usd(cpu_seconds, cpu_price)),
        "gpu_cost_usd": repr(step_cost_usd(gpu_seconds, gpu_price)),
        "time_ratio": repr(decision.time_ratio),
        "cost_ratio": repr(decision.cost_ratio),
        "equivalent": str(decision.equivalent),
        "device": decision.device,
        "reason": decision.reason,
    }


def device_rows(
    settings: GpuComputeSettings,
    tables: Mapping[str, BenchTable],
    equivalence: Sequence[Mapping[str, str]],
    prices: V2CloudConfig,
) -> list[dict[str, str]]:
    """One row per step and CPU arm (columns DEVICE_RULE_COLUMNS), in the order of the steps.

    Args:
        settings: configs/v2/gpu_compute.yaml (the weeks and the rule).
        tables: State key ("cpu", "gpu", "e2e-cpu", "e2e-gpu") -> its bench rows by step key.
        equivalence: The rows of gpu_equivalence.csv.
        prices: configs/v2/cloud.yaml.

    Raises:
        ValueError: If a state key is missing, or a CPU step has no row (the CPU jobs
            run every step; a missing one means a wrong table).
    """
    missing = {"cpu", "gpu", "e2e-cpu", "e2e-gpu"} - set(tables)
    if missing:
        raise ValueError(f"the bench tables of {sorted(missing)} are missing")
    rows: list[dict[str, str]] = []
    for pair in [*scoring_pairs(settings.folds), *model_pairs(settings)]:
        cpu = tables[pair.cpu_table].get(pair.cpu_key)
        if cpu is None:
            raise ValueError(f"the CPU job has no step {pair.cpu_key!r}")
        gpu = tables[pair.gpu_table].get(pair.gpu_key)
        if gpu is None:
            rows.append(
                undecided_row(pair, cpu, "not run on the GPU: the GPU job has no such step")
            )
            continue
        equivalent = equivalence_of(pair, equivalence)
        if equivalent is None:
            rows.append(
                undecided_row(pair, cpu, "the equivalence of the GPU result is not measured")
            )
            continue
        rows.append(decided_row(pair, cpu, gpu, equivalent, settings, prices))
    return rows


def bench_table(rows: Sequence[Mapping[str, str]]) -> dict[str, Mapping[str, str]]:
    """Index the rows of one gpu_bench.csv by step key.

    Raises:
        ValueError: If a step key appears twice (a step is run once per job).
    """
    table: dict[str, Mapping[str, str]] = {}
    for row in rows:
        if row["step"] in table:
            raise ValueError(f"step {row['step']!r} appears twice in one bench table")
        table[row["step"]] = row
    return table


# ---------------------------------------------------------- the R5 fit alone (option A)

FIT_JOB_STEP = "r5_fit_job"


def fit_pair(fold: str) -> StepPair:
    """The R5 fit of one week in the fit-only jobs (plans fit-cpu and fit-gpu)."""
    return StepPair(
        "r5_fit",
        fold,
        R5,
        "implicit",
        "fit-cpu",
        f"r5_fit:{fold}:{R5}:cpu:",
        "fit-gpu",
        f"r5_fit:{fold}:{R5}:cuda:",
        (("fit", fold, R5, "fit-cuda"),),
    )


def fit_rows(
    settings: GpuComputeSettings,
    tables: Mapping[str, BenchTable],
    equivalence: Sequence[Mapping[str, str]],
    prices: V2CloudConfig,
) -> list[dict[str, str]]:
    """The rule for the R5 fit alone, one row per D week (the step of the fit-only jobs).

    Args:
        settings: configs/v2/gpu_compute.yaml.
        tables: "fit-cpu" and "fit-gpu" -> the bench rows of the two fit-only jobs.
        equivalence: The rows of the equivalence table that holds the "fit-cuda" arm.
        prices: configs/v2/cloud.yaml.

    Raises:
        ValueError: If a table is missing, or the CPU job has no fit of a week.
    """
    missing = {"fit-cpu", "fit-gpu"} - set(tables)
    if missing:
        raise ValueError(f"the bench tables of {sorted(missing)} are missing")
    rows: list[dict[str, str]] = []
    for fold in settings.folds:
        pair = fit_pair(fold)
        cpu = tables[pair.cpu_table].get(pair.cpu_key)
        if cpu is None:
            raise ValueError(f"the CPU fit job has no step {pair.cpu_key!r}")
        gpu = tables[pair.gpu_table].get(pair.gpu_key)
        equivalent = equivalence_of(pair, equivalence)
        if gpu is None:
            rows.append(
                undecided_row(pair, cpu, "not run on the GPU: the GPU job has no such step")
            )
        elif equivalent is None:
            rows.append(
                undecided_row(pair, cpu, "the equivalence of the GPU result is not measured")
            )
        else:
            rows.append(decided_row(pair, cpu, gpu, equivalent, settings, prices))
    return rows


def as_bench_row(job: Mapping[str, str]) -> dict[str, str]:
    """A row of jobs.csv in the form decided_row reads: its run time as step_seconds."""
    return {
        "step_seconds": job["wall_seconds"],
        "machine_type": job["machine_type"],
        "accelerator": job["accelerator"],
        "accelerator_count": job["accelerator_count"],
    }


def fit_job_row(
    settings: GpuComputeSettings,
    cpu_job: Mapping[str, str],
    gpu_job: Mapping[str, str],
    equivalence: Sequence[Mapping[str, str]],
    prices: V2CloudConfig,
) -> dict[str, str]:
    """The rule for a whole job that does only the four fits (rows of jobs.csv).

    The time of a job is its run time from Vertex AI's start and end times; the
    equivalence holds if every week's GPU fit is equivalent.
    """
    weeks = tuple(item for fold in settings.folds for item in fit_pair(fold).equivalence)
    pair = StepPair(FIT_JOB_STEP, "-".join(settings.folds), R5, "implicit", "", "", "", "", weeks)
    equivalent = equivalence_of(pair, equivalence)
    if equivalent is None:
        reason = "the equivalence of the GPU result is not measured"
        return undecided_row(pair, as_bench_row(cpu_job), reason)
    return decided_row(
        pair, as_bench_row(cpu_job), as_bench_row(gpu_job), equivalent, settings, prices
    )
