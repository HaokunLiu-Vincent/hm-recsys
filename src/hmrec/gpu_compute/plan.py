"""The plan of the benchmark jobs of v2-s1-m2: their steps and output names.

Which steps a job runs (plan_items), how each step and its output are named, and the
runner that starts every step in a process of its own (the parent of a job loads no
torch: it only copies the inputs and starts the steps). The steps themselves are
hmrec.gpu_compute.bench (torch side).

This module imports neither polars, torch nor lightgbm.
"""

import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hmrec.gpu_compute.settings import GpuComputeSettings
from hmrec.logging_utils import get_logger

LOGGER = get_logger("gpu_compute.plan")

R5 = "r5_wals"
R6 = "r6_twotower"
STEP_R5_FIT = "r5_fit"
STEP_R6_VECTORS = "r6_vectors"
STEP_SCORE = "score"
STEP_FINE_TUNE = "fine_tune"
STEP_E2E = "e2e"
SOURCE_CPU = "cpu"
SOURCE_REPEAT = "repeat"
SOURCE_CUDA = "cuda"
ARM_NUMPY = "numpy"
ARM_TORCH = "torch"
PLAN_CPU = "cpu"
PLAN_GPU = "gpu"
PLAN_E2E = "e2e"
# The R5 fit alone (the user's decision of 2026-12-03, option A): a job that does only the
# fit, on either profile, and a CPU job that scores the GPU fit's vectors with numpy for
# the equivalence.
PLAN_FIT_CPU = "fit-cpu"
PLAN_FIT_GPU = "fit-gpu"
PLAN_FIT_SCORE = "fit-score"
STEP_PLANS = (PLAN_CPU, PLAN_GPU, PLAN_E2E, PLAN_FIT_CPU, PLAN_FIT_GPU, PLAN_FIT_SCORE)
CANDIDATES_FILE = "candidates.parquet"
MODEL_FILE = "model.pt"


@dataclass(frozen=True)
class StepItem:
    """One step of a plan, written on the command line as "step:fold:channel:source:arm".

    Attributes:
        step: One of the STEP_* names.
        fold: The D week ("" for fine_tune).
        channel: "r5_wals" or "r6_twotower" ("" where the step has none).
        source: Which vectors: "cpu", "repeat" or "cuda" ("" where none).
        arm: "numpy" or "torch" for a score step ("" otherwise).
    """

    step: str
    fold: str = ""
    channel: str = ""
    source: str = ""
    arm: str = ""

    def text(self) -> str:
        """The command-line form."""
        return ":".join((self.step, self.fold, self.channel, self.source, self.arm))

    @staticmethod
    def parse(text: str) -> "StepItem":
        """Read the command-line form.

        Raises:
            ValueError: If it does not have five fields.
        """
        parts = text.split(":")
        if len(parts) != 5:
            raise ValueError(f"a step is step:fold:channel:source:arm, got {text!r}")
        return StepItem(*parts)


def plan_items(plan: str, settings: GpuComputeSettings) -> list[StepItem]:
    """The steps of one job of the plan of part B (docs/proposal.md §5.2).

    cpu  (c4-highcpu-16): per D week, the R5 fit twice, the R6 vectors, numpy and torch
         scoring of both channels, numpy scoring of the repeated fit; one fine-tune.
    gpu  (n1-standard-8 + T4): per D week, the R5 fit with implicit's GPU model and its
         numpy scoring, the R6 vectors on CUDA, torch scoring on CUDA of the CPU job's
         vectors; one fine-tune on CUDA.
    e2e  (either profile): R5 and R6 of end_to_end_week end to end.
    fit-cpu, fit-gpu: per D week, only the R5 fit, with implicit's CPU or GPU model.
    fit-score (c4-highcpu-16): per D week, numpy scoring of the GPU fit's vectors, read
         from the state of the fit-gpu job (--vectors-state).

    Raises:
        ValueError: For an unknown plan.
    """
    fit_plans = {PLAN_FIT_CPU: SOURCE_CPU, PLAN_FIT_GPU: SOURCE_CUDA}
    if plan in fit_plans:
        return [StepItem(STEP_R5_FIT, fold, R5, fit_plans[plan]) for fold in settings.folds]
    if plan == PLAN_FIT_SCORE:
        return [StepItem(STEP_SCORE, fold, R5, SOURCE_CUDA, ARM_NUMPY) for fold in settings.folds]
    items: list[StepItem] = []
    if plan == PLAN_CPU:
        for fold in settings.folds:
            items += [
                StepItem(STEP_R5_FIT, fold, R5, SOURCE_CPU),
                StepItem(STEP_R5_FIT, fold, R5, SOURCE_REPEAT),
                StepItem(STEP_R6_VECTORS, fold, R6, SOURCE_CPU),
                StepItem(STEP_SCORE, fold, R5, SOURCE_CPU, ARM_NUMPY),
                StepItem(STEP_SCORE, fold, R5, SOURCE_CPU, ARM_TORCH),
                StepItem(STEP_SCORE, fold, R5, SOURCE_REPEAT, ARM_NUMPY),
                StepItem(STEP_SCORE, fold, R6, SOURCE_CPU, ARM_NUMPY),
                StepItem(STEP_SCORE, fold, R6, SOURCE_CPU, ARM_TORCH),
            ]
        return [*items, StepItem(STEP_FINE_TUNE, "", R6, SOURCE_CPU)]
    if plan == PLAN_GPU:
        for fold in settings.folds:
            if settings.r5_fit_on_gpu:
                items += [
                    StepItem(STEP_R5_FIT, fold, R5, SOURCE_CUDA),
                    StepItem(STEP_SCORE, fold, R5, SOURCE_CUDA, ARM_NUMPY),
                ]
            items += [
                StepItem(STEP_R6_VECTORS, fold, R6, SOURCE_CUDA),
                StepItem(STEP_SCORE, fold, R5, SOURCE_CPU, ARM_TORCH),
                StepItem(STEP_SCORE, fold, R6, SOURCE_CPU, ARM_TORCH),
            ]
        return [*items, StepItem(STEP_FINE_TUNE, "", R6, SOURCE_CUDA)]
    if plan == PLAN_E2E:
        return [StepItem(STEP_E2E, settings.end_to_end_week)]
    raise ValueError(f"plan must be one of {', '.join(STEP_PLANS)}; got {plan!r}")


# ---------------------------------------------------------------- names of the outputs


def vectors_name(fold: str, channel: str, source: str) -> str:
    """E.g. "D1-r5_wals-vectors-cpu"."""
    return f"{fold}-{channel}-vectors-{source}"


def score_name(fold: str, channel: str, source: str, arm: str, device: str) -> str:
    """E.g. "D1-r5_wals-cpu-torch-cuda": the cpu-fit vectors scored with torch on CUDA."""
    return f"{fold}-{channel}-{source}-{arm}-{device}"


def fine_tune_name(evaluate_week: str, device: str) -> str:
    """E.g. "D4-r6_twotower-fine-tuned-cuda"."""
    return f"{evaluate_week}-{R6}-fine-tuned-{device}"


def e2e_name(fold: str, device: str) -> str:
    """E.g. "D3-e2e-cuda"."""
    return f"{fold}-e2e-{device}"


def output_name(item: StepItem, settings: GpuComputeSettings, device: str) -> str:
    """The output folder of a step."""
    if item.step in (STEP_R5_FIT, STEP_R6_VECTORS):
        return vectors_name(item.fold, item.channel, item.source)
    if item.step == STEP_SCORE:
        # The numpy arm runs on the CPU in any job; only the torch arm uses the job's device.
        where = device if item.arm == ARM_TORCH else "cpu"
        return score_name(item.fold, item.channel, item.source, item.arm, where)
    if item.step == STEP_FINE_TUNE:
        return fine_tune_name(settings.evaluate_week, device)
    if item.step == STEP_E2E:
        return e2e_name(item.fold, device)
    raise ValueError(f"unknown step {item.step!r}")


def run_items_in_processes(
    script: Path,
    run_id: str,
    items: Sequence[StepItem],
    environment: Mapping[str, str],
    extra_args: Sequence[str] = (),
) -> bool:
    """Run every step as `python script --one ITEM --run-id RUN [extra_args]`, in order.

    A step whose output is complete is skipped by the step process itself, so the
    same command resumes a run that stopped.

    Returns:
        True if every step ended without an error; False at the first that did not.
    """
    for item in items:
        command = [
            sys.executable,
            str(script),
            "--one",
            item.text(),
            "--run-id",
            run_id,
            *extra_args,
        ]
        LOGGER.info("%s: starting (%s)", item.text(), run_id)
        completed = subprocess.run(command, check=False, env=dict(environment))
        if completed.returncode != 0:
            LOGGER.error("%s: exit code %d; the run stops", item.text(), completed.returncode)
            return False
    return True
