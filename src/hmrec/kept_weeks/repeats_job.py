"""The parts of R12's repeats and their walk (v2-s6-m3, part C3; configs/v2/r12_repeats.yaml).

A job runs one part, and only a part whose `after` parts have finished. Each step of a part runs in
a process of its own (torch and LightGBM may not share one, and each update starts fresh), records
itself when it is done (hmrec.kept_weeks.records.run_step) and is skipped when the job is resumed:

    control-week, weeks-a, weeks-b   for each variant: inputs, r12_vectors, table, panel, wide,
                                     lgb_scores
    control-dcn, dcn                 for each variant: dcn_scores, top12
    control-check                    check
    updates                          update for each variant, then tensors
    evaluate                         evaluate

A variant whose update torch refused has no checkpoint: its week is left out (with_checkpoint).

This module imports neither torch nor lightgbm.
"""

from collections.abc import Sequence

from hmrec.csv_records import read_rows
from hmrec.kept_weeks.records import finished_parts
from hmrec.kept_weeks.repeats_context import RepeatRun, require_machine
from hmrec.kept_weeks.repeats_settings import CONTROL_CHECK, NO_UPDATE, RepeatPart, RepeatSettings

INPUTS, R12_VECTORS, TABLE, PANEL = "inputs", "r12_vectors", "table", "panel"
WIDE, LGB_SCORES, DCN_SCORES, TOP12 = "wide", "lgb_scores", "dcn_scores", "top12"
UPDATE, TENSORS, CHECK, EVALUATE = "update", "tensors", "check", "evaluate"
WEEK_STEPS = (INPUTS, R12_VECTORS, TABLE, PANEL, WIDE, LGB_SCORES)
DCN_STEPS = (DCN_SCORES, TOP12)
LIGHTGBM_STEPS = (PANEL, LGB_SCORES)
UPDATES_PART, EVALUATE_PART = "updates", "evaluate"
# One row per update, in a table of its own (results/repeats_update_{variant}.csv).
UPDATE_COLUMNS = (
    "variant", "update", "outcome", "message", "runtime", "seconds", "fit_seconds", "steps",
    "mean_train_loss", "parent_sha256", "model_sha256",
)  # fmt: skip
TRAINED, REFUSED = "trained", "refused"
# One row per pair of checkpoints (results/repeats_tensors.csv).
TENSOR_COLUMNS = ("first", "second", "equal", "total", "largest_difference")


def runnable(settings: RepeatSettings, finished: set[str]) -> tuple[str, ...]:
    """The parts that may run now, in the config's order."""
    return tuple(name for name, part in settings.parts.items()
                 if name not in finished and set(part.after) <= finished)  # fmt: skip


def start_part(run: RepeatRun, name: str) -> RepeatPart:
    """The part, after the walk and the machine are checked.

    Raises:
        ValueError: If the part is not runnable now, or the job runs on another machine.
    """
    part = run.settings.part(name)
    finished = finished_parts(run.results)
    now = runnable(run.settings, finished)
    if name not in now:
        raise ValueError(f"{name} is not runnable now; runnable: {list(now)}, finished: "
                         f"{sorted(finished)}")  # fmt: skip
    require_machine(run, part)
    return part


def update_row(run: RepeatRun, variant: str) -> dict[str, str]:
    """The row of a variant's update.

    Raises:
        ValueError: If the update has no row or more than one.
    """
    rows = read_rows(run.table_file(f"update_{variant}"), UPDATE_COLUMNS)
    if len(rows) != 1:
        raise ValueError(f"{variant}: {len(rows)} rows of its update")
    return dict(rows[0])


def with_checkpoint(run: RepeatRun, variants: Sequence[str]) -> list[str]:
    """The variants that have a checkpoint: the kept one, and every update torch did not refuse."""
    return [
        name for name in variants
        if run.settings.variants[name].update == NO_UPDATE
        or update_row(run, name)["outcome"] == TRAINED
    ]  # fmt: skip


def part_steps(run: RepeatRun, part: RepeatPart) -> list[tuple[str, str]]:
    """The (item, step) processes of a part, in order (see the module docstring)."""
    if part.name == CONTROL_CHECK:
        return [(run.settings.control, CHECK)]
    if part.name == UPDATES_PART:
        return [*((name, UPDATE) for name in part.variants), (UPDATES_PART, TENSORS)]
    if part.name == EVALUATE_PART:
        return [(EVALUATE_PART, EVALUATE)]
    steps = WEEK_STEPS if part.device == "cpu" else DCN_STEPS
    return [(name, step) for name in with_checkpoint(run, part.variants) for step in steps]
