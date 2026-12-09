"""The run of one part of v2-s5-m0 (docs/proposal.md §5.14; configs/v2/final_test.yaml).

A job runs one part, and only one the walk names as runnable (hmrec.final_test.plan): every part
it waits for has finished, and a part of a T week only once the rehearsal of the evaluation has
passed. The part's side is imported inside the job only (scripts/v2_final_test.py), so a torch
part never loads lightgbm and a LightGBM part never loads torch. After the part's work: a stop if
its process passed the memory line, then its parts row (written last: a part without it has not
finished).

This module imports neither polars, torch nor lightgbm.
"""

import json

from hmrec.final_test.context import FinalTestRun, require_machine
from hmrec.final_test.plan import require_runnable, status_of
from hmrec.final_test.records import PART_COLUMNS, PARTS, now_utc, write_rows
from hmrec.final_test.settings import Part
from hmrec.memory import read_process_peak_memory


def rehearsal_table(run: FinalTestRun) -> str:
    """The rehearsal table's file name (configs/v2/final_eval.yaml, gate)."""
    return run.evaluation.gate.rehearsal_table.rsplit("/", 1)[-1]


def start_part(run: FinalTestRun, name: str) -> Part:
    """The part, after the walk and the machine are checked.

    Raises:
        ValueError: If the part is not runnable now, or the job runs on another machine.
    """
    part = run.settings.part(name)
    status = status_of(run.settings, run.results, run.results / rehearsal_table(run))
    require_runnable(status, name)
    require_machine(run, part)
    return part


def require_memory(run: FinalTestRun, name: str) -> None:
    """Stop the part if its process passed the memory line of the runtime.

    Raises:
        MemoryError: If the true peak is above the line.
    """
    peak = read_process_peak_memory().process_max_rss_gb
    if peak > run.runtime.memory_limit_gb:
        raise MemoryError(
            f"{name}: true peak {peak:.2f} GB is above the memory line "
            f"{run.runtime.memory_limit_gb} GB; the run stops for the user"
        )


def finish_part(run: FinalTestRun, name: str) -> None:
    """The memory check, then the part's row (last)."""
    require_memory(run, name)
    part = run.settings.part(name)
    runtime = run.runtime
    write_rows(run.results, PARTS, name, PART_COLUMNS, [{
        "part": name, "weeks": json.dumps(list(part.weeks)),
        "machine_type": runtime.machine_type, "device": runtime.device,
        "num_threads": str(run.base.num_threads), "image_digest": runtime.image_digest,
        "git_commit": run.stamp.git_commit, "run_id": run.run_id, "finished_at_utc": now_utc(),
    }])  # fmt: skip
