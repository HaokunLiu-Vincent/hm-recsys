"""R12's update on V3 made again, and the checkpoints compared (v2-s6-m3, part C3).

Each update is stage 5's code on the variant's state (hmrec.final_test.chains.continue_named): from
the kept checkpoint that predicts V3, one update on V3's purchases, as today or with torch's
deterministic algorithms (hmrec.recall_v2.sequential.chain.update_runtime). It must be the kept
update's: the same parent, the same new and replay rows, the same steps. Its row says how long it
took, twice: the whole update (`seconds`, what chain_r12.csv has recorded since stage 2) and the
training alone (`fit_seconds`).

torch refuses an operation that has no deterministic implementation. For a deterministic variant
that is a result, not an error of the job: its row says "refused" with torch's message, it has no
checkpoint, and decision 4's conditions cannot all hold.

    repeats_update_{variant}.csv   one row (hmrec.kept_weeks.repeats_job.UPDATE_COLUMNS)
    repeats_tensors.csv            one row per pair of checkpoints: how many tensors are equal, the
                                   largest difference; det1 against det2 is what decision 4 judges

Torch side; no lightgbm. V3's purchases are training rows of the update; each read is recorded first
in the variant's results/label_access_chain_r12.csv. No label set is read here.
"""

from itertools import combinations
from pathlib import Path

from hmrec.final_test.chains import R12, continue_named, located, update_row
from hmrec.final_test.context import frozen_view
from hmrec.frozen_candidates.chains import FINE_TUNE, ChainStart
from hmrec.frozen_candidates.steps import model_name
from hmrec.kept_weeks.history_context import write_once
from hmrec.kept_weeks.repeats_context import RepeatRun
from hmrec.kept_weeks.repeats_job import (
    REFUSED,
    TENSOR_COLUMNS,
    TRAINED,
    UPDATE_COLUMNS,
    with_checkpoint,
)
from hmrec.kept_weeks.repeats_settings import DETERMINISTIC
from hmrec.logging_utils import get_logger
from hmrec.r6_search.records import output_is_done, output_record, verified_folder
from hmrec.tick_v2.compare_chains import compare_tensors

LOGGER = get_logger("kept_weeks.repeats_chain")
# torch's words when torch.use_deterministic_algorithms(True) meets an operation it cannot do.
NO_IMPLEMENTATION = "does not have a deterministic implementation"
SAME_AS_KEPT = ("parent_sha256", "n_new", "n_replay", "steps")


def refused_by_torch(error: RuntimeError) -> bool:
    """True if torch refused an operation because it has no deterministic implementation."""
    return NO_IMPLEMENTATION in str(error)


def checkpoint_folder(run: RepeatRun, variant: str) -> Path:
    """chains/r12/V3 of the variant's state."""
    return run.views[variant].paths.chain_model_dir(R12, run.settings.update_week)


def checkpoint_file(run: RepeatRun, variant: str) -> Path:
    """A variant's checkpoint, checked against its record."""
    return verified_folder(checkpoint_folder(run, variant)) / model_name(run.settings.update_week)


def make_update(run: RepeatRun, variant: str) -> None:
    """One update on V3 from the kept checkpoint that predicts it, committed in the variant's state.

    Raises:
        ValueError: If the start does not predict the update's week.
    """
    settings, view = run.settings, run.views[variant]
    file, sha256, record = located(view, settings.start)
    if record.get("predicts") != settings.update_week:
        raise ValueError(f"{settings.start} predicts {record.get('predicts')}, not "
                         f"{settings.update_week}")  # fmt: skip
    frozen = frozen_view(view, (settings.week,), settings.update_week)
    start = ChainStart(file, sha256, (settings.update_week,), False)
    deterministic = settings.variants[variant].update == DETERMINISTIC
    continue_named(view, frozen, R12, start, deterministic)


def trained_row(run: RepeatRun, variant: str) -> dict[str, str]:
    """The row of a finished update, checked to be the kept update's (SAME_AS_KEPT).

    Raises:
        ValueError: If the update differs from the kept one in its parent, its rows or its steps.
    """
    settings, view = run.settings, run.views[variant]
    mine = update_row(view.results, R12, settings.update_week)
    kept_state = view.state(settings.kept_checkpoint.partition("/")[0]).state_root
    kept = update_row(kept_state / "results", R12, settings.update_week)
    for field in SAME_AS_KEPT:
        if mine[field] != kept[field]:
            raise ValueError(f"{variant}: the update's {field} is {mine[field]}, the kept update's "
                             f"{kept[field]}")  # fmt: skip
    fit = output_record(checkpoint_folder(run, variant))[FINE_TUNE]
    return {
        "variant": variant, "update": settings.variants[variant].update, "outcome": TRAINED,
        "message": "", "runtime": str(fit["runtime"]), "seconds": mine["seconds"],
        "fit_seconds": repr(float(fit["seconds"])), "steps": mine["steps"],
        "mean_train_loss": repr(float(fit["mean_train_loss"])),
        "parent_sha256": mine["parent_sha256"], "model_sha256": mine["model_sha256"],
    }  # fmt: skip


def run_update(run: RepeatRun, variant: str) -> None:
    """The variant's update, then its row (see the module docstring)."""
    update = run.settings.variants[variant].update
    row: dict[str, str] = {}
    try:
        if not output_is_done(checkpoint_folder(run, variant)):
            make_update(run, variant)
        row = trained_row(run, variant)
    except RuntimeError as error:
        if update != DETERMINISTIC or not refused_by_torch(error):
            raise
        message = " ".join(str(error).split())
        LOGGER.warning("%s: torch refused the deterministic update: %s", variant, message)
        row = {str(column): "" for column in UPDATE_COLUMNS}
        row |= {"variant": variant, "update": update, "outcome": REFUSED, "message": message}
    write_once(run.table_file(f"update_{variant}"), UPDATE_COLUMNS, [row])


def tensor_pairs(run: RepeatRun) -> list[tuple[str, str]]:
    """Every pair of the variants that have a checkpoint, the kept one first."""
    return list(combinations(with_checkpoint(run, tuple(run.settings.variants)), 2))


def run_tensors(run: RepeatRun, _: str) -> None:
    """repeats_tensors.csv: every pair of checkpoints, tensor by tensor."""
    rows = []
    for first, second in tensor_pairs(run):
        gap = compare_tensors(checkpoint_file(run, first), checkpoint_file(run, second))
        rows.append({"first": first, "second": second, "equal": str(gap.equal),
                     "total": str(gap.total), "largest_difference": repr(gap.largest)})  # fmt: skip
        LOGGER.info("%s against %s: %d of %d tensors equal", first, second, gap.equal, gap.total)
    write_once(run.table_file("tensors"), TENSOR_COLUMNS, rows)
