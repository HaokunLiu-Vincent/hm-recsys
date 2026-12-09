"""The walk of v2-s4-m3 and its decision of the added DCNv2 runs (docs/proposal.md §5.13).

configs/v2/ranking_final.yaml. A part is runnable once what it needs is finished:

    LightGBM parts, cid-*, catt-unit   at the start
    catt-V1 ... catt-V4                once catt-unit is finished (the plan is recomputed on the
                                       laptop between the two)
    arms                               once every LightGBM and DCNv2 part is finished, and the
                                       decision lets m3 go on
    lock-lgb, lock-dcn                 once arms is finished and the lock exists
                                       (configs/v2/rank.lock.yaml, committed)
    lock-blend                         once lock-lgb and lock-dcn are finished

THE DECISION (the user's section G): once every DCNv2 part is finished, C-id and C-attention are
each compared with C (phase B's record, 3 epochs) by configs/selection_rule.yaml on the means of
their three seeds after their last epoch (3): at least 1% above C's mean and strictly higher in at
least 3 of 4 weeks (the weekly means). If either passes, m3 stops before the lock: nothing more
is runnable, and the user decides the DCNv2 arm. C-attention against C-id is reported only.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

from hmrec.config import SelectionRule
from hmrec.preranking.search_rule import Check, Value, check
from hmrec.ranking.dcn_search_records import SearchBook, training_run
from hmrec.ranking.final_settings import (
    ARMS,
    CATT_UNIT,
    LOCK_BLEND,
    LOCK_DCN,
    LOCK_LGB,
    FinalSettings,
)

C_NAME = "C"


@dataclass(frozen=True)
class FinalStatus:
    """Where m3 stands.

    Attributes:
        finished: The finished parts, in the config's order.
        runnable: The parts a job may run now, in the config's order.
        stopped: True if an added DCNv2 run beats C (m3 stops before the lock).
        checks: Each added run against C (once every DCNv2 part is finished).
        reported: C-attention against C-id (reported only).
    """

    finished: tuple[str, ...]
    runnable: tuple[str, ...]
    stopped: bool
    checks: tuple[Check, ...] = field(default=())
    reported: Check | None = None

    @property
    def is_finished(self) -> bool:
        """True once lock-blend is finished."""
        return LOCK_BLEND in self.finished


def run_value(book: SearchBook, settings: FinalSettings, run: str, name: str) -> Value:
    """A DCNv2 run's mean of its seeds after its last epoch (C: phase B's C-combined)."""
    runs = tuple(training_run(run, seed) for seed in settings.seeds)
    epochs = settings.dcnv2_base.epochs
    return book.mean_value(name, runs, tuple(sorted(targets_of(settings))), epochs)


def targets_of(settings: FinalSettings) -> set[str]:
    """The V weeks of the DCNv2 parts."""
    return {target for name in settings.parts_of("dcnv2")
            for target in settings.part(name).targets}  # fmt: skip


def added_checks(
    settings: FinalSettings, book: SearchBook, rule: SelectionRule
) -> tuple[tuple[Check, ...], Check]:
    """Each added run against C, and C-attention against C-id (see the module docstring)."""
    c = run_value(book, settings, settings.sources["dcnv2"].run, C_NAME)
    values = {name: run_value(book, settings, name, name) for name in settings.dcnv2_runs}
    checks = tuple(check(value, c, rule) for value in values.values())
    names = list(values)
    reported = check(values[names[-1]], values[names[0]], rule)
    return checks, reported


def resolve(
    settings: FinalSettings, finished: Iterable[str], book: SearchBook,
    rule_and_lock: tuple[SelectionRule, bool],
) -> FinalStatus:  # fmt: skip
    """The walk of the module docstring.

    Args:
        settings: configs/v2/ranking_final.yaml.
        finished: m3's finished parts.
        book: m2's and m3's DCNv2 tables (hmrec.ranking.final_records.load_final_book).
        rule_and_lock: (configs/selection_rule.yaml, True if the lock file exists).

    Raises:
        ValueError: If a finished part is not a part of the config.
    """
    rule, lock_exists = rule_and_lock
    done = set(finished)
    unknown = done - set(settings.parts)
    if unknown:
        raise ValueError(f"finished parts outside configs/v2/ranking_final.yaml: {sorted(unknown)}")
    ordered = tuple(name for name in settings.parts if name in done)
    lightgbm, dcnv2 = settings.parts_of("lightgbm"), settings.parts_of("dcnv2")
    ready = set(lightgbm) | {name for name in dcnv2
                             if not name.startswith("catt-") or name == CATT_UNIT}  # fmt: skip
    if CATT_UNIT in done:
        ready |= set(dcnv2)
    checks: tuple[Check, ...] = ()
    reported = None
    if set(dcnv2) <= done:
        checks, reported = added_checks(settings, book, rule)
        if any(item.beats for item in checks):
            return FinalStatus(ordered, (), True, checks, reported)
        if set(lightgbm) <= done:
            ready.add(ARMS)
    if ARMS in done and lock_exists:
        ready |= {LOCK_LGB, LOCK_DCN}
    if {LOCK_LGB, LOCK_DCN} <= done:
        ready.add(LOCK_BLEND)
    runnable = tuple(name for name in settings.parts if name in ready and name not in done)
    return FinalStatus(ordered, runnable, False, checks, reported)


def require_runnable(status: FinalStatus, part: str) -> None:
    """Stop a job whose part is not runnable now.

    Raises:
        ValueError: If the walk does not name the part as runnable, or m3 stopped.
    """
    if status.stopped:
        raise ValueError("an added DCNv2 run beats C: m3 stops before the lock (the user decides)")
    if part not in status.runnable:
        runnable, finished = list(status.runnable), list(status.finished)
        raise ValueError(f"{part} is not runnable now (runnable: {runnable}; finished: "
                         f"{finished})")  # fmt: skip
