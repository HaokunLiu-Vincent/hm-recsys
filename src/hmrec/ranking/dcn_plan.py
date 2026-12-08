"""Which part of phase A of DCNv2 can run now (v2-s4-m2; docs/proposal.md §5.12).

The walk, from the finished parts (their parts row exists, hmrec.ranking.dcn_records):

    1. unit-gpu and unit-cpu: the unit times
    2. lgb600 and ref-V1 ... ref-V4, once both unit parts are finished. Between 1 and 2 the plan
       is recomputed on the laptop from the unit parts' times (results/v2_s4_m2/plan_checks.csv);
       the ref parts are submitted only if their realistic cost fits what the cap has left
    3. gate, once lgb600 and the four ref parts are finished
    4. finished, once gate is

A job runs only a part the walk names as runnable (hmrec.ranking.dcn_job, lgb_rescore,
dcn_gate).

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from hmrec.ranking.dcn_settings import GATE, LGB600, UNIT_CPU, UNIT_GPU, DcnSettings


@dataclass(frozen=True)
class DcnStatus:
    """Where phase A stands.

    Attributes:
        finished: The finished parts, in the config's order.
        runnable: The parts a job may run now, in the config's order.
        stage: "unit", "arms", "gate" or "finished".
    """

    finished: tuple[str, ...]
    runnable: tuple[str, ...]
    stage: str

    @property
    def is_finished(self) -> bool:
        """True once the gate part is finished."""
        return self.stage == "finished"


def resolve(settings: DcnSettings, finished: Iterable[str]) -> DcnStatus:
    """The walk of the module docstring.

    Raises:
        ValueError: If a finished part is not a part of the config.
    """
    done = set(finished)
    unknown = done - set(settings.parts)
    if unknown:
        raise ValueError(f"finished parts outside configs/v2/ranking_dcnv2.yaml: {sorted(unknown)}")
    ordered = tuple(name for name in settings.parts if name in done)
    stages = (
        ("unit", (UNIT_GPU, UNIT_CPU)),
        ("arms", (LGB600, *(part.name for part in settings.ref_parts()))),
        ("gate", (GATE,)),
    )
    for stage, names in stages:
        waiting = tuple(name for name in names if name not in done)
        if waiting:
            return DcnStatus(ordered, waiting, stage)
    return DcnStatus(ordered, (), "finished")


def require_runnable(settings: DcnSettings, finished: Iterable[str], part: str) -> None:
    """Stop a job whose part is not runnable now.

    Raises:
        ValueError: If the walk does not name the part as runnable.
    """
    status = resolve(settings, finished)
    if part not in status.runnable:
        runnable, done = list(status.runnable), list(status.finished)
        raise ValueError(f"{part} is not runnable now (stage {status.stage}; runnable: "
                         f"{runnable}; finished: {done})")  # fmt: skip
