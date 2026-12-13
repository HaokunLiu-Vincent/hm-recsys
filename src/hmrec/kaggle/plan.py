"""The walk of v2-s5-m2 and a part's start and finish (docs/proposal.md §5.15).

A part may run when every part it waits for (configs/v2/kaggle.yaml, `after`, the shards' parts
written out by hmrec.kaggle.settings) has finished and it has not. A part has finished when its
parts row exists (written last, after its checks). The rehearsal's comparison writes its parts
row only when it passed, so K's parts, which wait for it, cannot run after a failed rehearsal.
The plan check after shard K01 is the laptop's (results/v2_s5_m2/plan_checks.csv): the other
shards wait for K01's two parts here, and are submitted only after that check.

This module imports neither torch nor lightgbm.
"""

import json
from dataclasses import dataclass

from hmrec.final_test.records import PART_COLUMNS, PARTS, finished_parts, now_utc, write_rows
from hmrec.frozen_candidates.steps import QUERIES_STEP, R5_FACTORS_STEP, week_steps
from hmrec.kaggle.context import KaggleRun
from hmrec.kaggle.settings import KaggleSettings
from hmrec.memory import read_process_peak_memory

GPU_DEVICE = "cuda"
# A shard's steps by kind (scripts/v2_kaggle.py runs each in its own process): the candidates and
# the table on the torch side, the panel on the LightGBM side, the wide table on the torch side,
# S2-f1's scores on the LightGBM side; K01 also runs the check of K's R5 rows after its candidates.
WEEK_STEPS = ("r12_vectors", "r4_source", "lookups", "table")
# The six channels of the recall lock (configs/v2/recall.lock.yaml), as part C names their folders.
CHANNELS = (
    "r1_popularity",
    "r2_repurchase",
    "r3_sibling",
    "r5_wals",
    "r6_twotower",
    "r7_coldstart",
)
R5_CHECK = "r5check"


def candidate_steps(run: KaggleRun) -> list[str]:
    """R6's vectors, then the lock's channels (the query list and R5's rows are the base's)."""
    done_by_base = (QUERIES_STEP, R5_FACTORS_STEP)
    return [step for step in week_steps(run.base.m0.stage3.lock) if step not in done_by_base]


def shard_plan(run: KaggleRun, shard: str) -> list[tuple[str, list[str]]]:
    """(kind, steps) of a shard part, in order."""
    plan = [("candidates", candidate_steps(run))]
    if shard == run.settings.r5_check[0]:
        plan.append((R5_CHECK, ["r5_rows"]))
    return [
        *plan,
        ("week", list(WEEK_STEPS)),
        ("panel", ["panel"]),
        ("wide", ["wide"]),
        ("lgb", ["lgb_scores"]),
    ]


def shard_of(part: str) -> str:
    """The shard a shard part or a DCNv2 part names ("shard-K05" -> "K05", "r-dcn-R01" -> "R01")."""
    return part.rsplit("-", 1)[-1]


@dataclass(frozen=True)
class KaggleStatus:
    """Where m2 stands: its finished parts and those that may run now, in the config's order."""

    finished: tuple[str, ...]
    runnable: tuple[str, ...]


def resolve(settings: KaggleSettings, finished: set[str]) -> KaggleStatus:
    """The walk (see the module docstring)."""
    order = list(settings.parts)
    runnable = [
        name
        for name in order
        if name not in finished and set(settings.parts[name].after) <= finished
    ]
    return KaggleStatus(tuple(name for name in order if name in finished), tuple(runnable))


def start_part(run: KaggleRun, name: str) -> None:
    """Check that the part may run now and on this machine.

    Raises:
        ValueError: If it is not runnable, or its machine is not this job's.
    """
    part = run.settings.part(name)
    status = resolve(run.settings, finished_parts(run.results))
    if name not in status.runnable:
        raise ValueError(
            f"{name} is not runnable now; runnable: {list(status.runnable)}, "
            f"finished: {list(status.finished)}"
        )
    runtime = run.base.runtime
    wanted = run.settings.gpu_machine if part.machine == "gpu" else run.settings.machine
    on_gpu = runtime.device == GPU_DEVICE
    if runtime.machine_type != wanted or on_gpu != (part.machine == "gpu"):
        raise ValueError(
            f"{name} runs on {wanted} ({part.machine}), not on "
            f"{runtime.machine_type} ({runtime.device})"
        )


def finish_part(run: KaggleRun, name: str, shards: tuple[str, ...]) -> None:
    """The memory check, then the part's row (last).

    Raises:
        MemoryError: If the process passed the memory line of the runtime.
    """
    runtime = run.base.runtime
    peak = read_process_peak_memory().process_max_rss_gb
    if peak > runtime.memory_limit_gb:
        raise MemoryError(
            f"{name}: true peak {peak:.2f} GB is above the memory line "
            f"{runtime.memory_limit_gb} GB; m2 stops for the user"
        )
    write_rows(
        run.results,
        PARTS,
        name,
        PART_COLUMNS,
        [
            {
                "part": name,
                "weeks": json.dumps(list(shards)),
                "machine_type": runtime.machine_type,
                "device": runtime.device,
                "num_threads": str(run.base.base.num_threads),
                "image_digest": runtime.image_digest,
                "git_commit": run.base.stamp.git_commit,
                "run_id": run.run_id,
                "finished_at_utc": now_utc(),
            }
        ],
    )
