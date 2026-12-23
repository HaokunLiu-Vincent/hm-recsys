"""A drill's acceptance rows (v2-s6-m4; docs/mlops_v2.md §15), and those of m5's smoke (§14.4).

The rows and their rules are those of the milestone's config (hmrec.drills.settings), committed
before the drill ran. A judge must answer exactly those rows, in the config's order: a row it
forgets, or one it adds, is an error.
The table (acceptance_<state>.csv) is written once per state; a drill made again has another state.
"""

from collections.abc import Callable, Mapping

from hmrec.drills.case import ROW_COLUMNS, Case, Outcome
from hmrec.drills.judge_check import stopped_by_check
from hmrec.drills.judge_moves import rollback_and_forward, withdrawn_release
from hmrec.drills.judge_publish import dear, quality, refused
from hmrec.drills.judge_smoke import same_as_before
from hmrec.drills.judge_ticks import degraded, failing_step, killed_task, stale_checkpoint

JUDGES: Mapping[str, Callable[[Case], dict[str, Outcome]]] = {
    "1": failing_step,
    "2": degraded,
    "2b": degraded,
    "3": refused,
    "4": refused,
    "5": rollback_and_forward,
    "6": quality,
    "7": withdrawn_release,
    "8": killed_task,
    "9a": refused,
    "9b": stale_checkpoint,
    "10": stopped_by_check,
    "cost": dear,
    "smoke": same_as_before,
}


def table_name(state: str) -> str:
    """acceptance_<state>.csv."""
    return f"acceptance_{state}.csv"


def judged_rows(case: Case) -> list[dict[str, str]]:
    """The drill's rows of ROW_COLUMNS, in the config's order.

    Raises:
        ValueError: If the judge does not answer exactly the config's rows.
    """
    outcomes = JUDGES[case.drill.key](case)
    if set(outcomes) != set(case.drill.rows):
        raise ValueError(f"drill {case.drill.key}: the judge answers {sorted(outcomes)}, the "
                         f"rules are {sorted(case.drill.rows)}")  # fmt: skip
    rows = []
    for name, rule in case.drill.rows.items():
        outcome = outcomes[name]
        values = (case.drill.key, case.name, name, rule, outcome.measured, outcome.word)
        rows.append(dict(zip(ROW_COLUMNS, values, strict=True)))
    return rows
