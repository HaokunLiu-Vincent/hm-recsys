"""The run of one part of v2-s5-m3 (docs/proposal.md §5.16; configs/v2/depth_followup.yaml).

A job runs one part, and only one the walk names as runnable (hmrec.depth_followup.plan). The
part's side is imported inside the job only (scripts/v2_depth.py), so a torch part never loads
lightgbm and a LightGBM part never loads torch. After the part's work: a stop if its process
passed the memory line, then its parts row in m3's own results/ (written last: a part without it
has not finished).

This module imports neither polars, torch nor lightgbm.
"""

from hmrec.depth_followup.context import DepthRun, require_machine
from hmrec.depth_followup.plan import require_runnable, status_of
from hmrec.depth_followup.records import PART_COLUMNS, PARTS, weeks_text
from hmrec.depth_followup.settings import DepthPart
from hmrec.final_test.job import require_memory
from hmrec.final_test.records import now_utc, write_rows


def start_part(run: DepthRun, name: str) -> DepthPart:
    """The part, after the walk and the machine are checked.

    Raises:
        ValueError: If the part is not runnable now, or the job runs on another machine.
    """
    part = run.settings.part(name)
    require_runnable(status_of(run.settings, run.results), name)
    require_machine(run)
    return part


def finish_part(run: DepthRun, name: str) -> None:
    """The memory check, then the part's row (last), in m3's own results/."""
    view = run.view(name)
    require_memory(view, name)
    part = run.settings.part(name)
    runtime = view.runtime
    write_rows(run.results, PARTS, name, PART_COLUMNS, [{
        "part": name, "weeks": weeks_text(part.weeks), "depth": str(part.depth),
        "machine_type": runtime.machine_type, "device": runtime.device,
        "num_threads": str(view.base.num_threads), "image_digest": runtime.image_digest,
        "git_commit": view.stamp.git_commit, "run_id": run.run_id, "finished_at_utc": now_utc(),
    }])  # fmt: skip
