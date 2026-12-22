"""V4's path for one variant of R12's repeats, the torch side's steps (v2-s6-m3, part C3).

Each step is the code a tick or stage 5 runs, on the variant's view (hmrec.kept_weeks.
repeats_context): R12's vectors of V4 from the variant's checkpoint, the pre-ranking table at depth
800, the wide table, the panel's scores by V4's kept DCNv2, and the five Top-12. Nothing is computed
by new code.

Torch side; no lightgbm. No label is read here.
"""

import torch

from hmrec.final_test.context import week_view
from hmrec.final_test.predictions import write_week
from hmrec.final_test.week import run_week_step
from hmrec.kept_weeks.repeats_context import RepeatRun
from hmrec.kept_weeks.repeats_job import DCN_SCORES, R12_VECTORS, TABLE, TOP12, WIDE
from hmrec.r6_search.records import verified_folder
from hmrec.ranking.wide import run_wide
from hmrec.tick_v2.steps_torch import saved_model_scores


def run_torch_step(run: RepeatRun, variant: str, step: str) -> None:
    """One step of the variant's week, in THIS process.

    Raises:
        ValueError: If the step is not a torch step of the week.
    """
    view, week = run.views[variant], run.settings.week
    if step in (R12_VECTORS, TABLE):
        run_week_step(view, week, step)
    elif step == WIDE:
        ranking, _ = week_view(view, week)
        torch.set_num_threads(view.base.num_threads)
        run_wide(ranking, week)
    elif step == DCN_SCORES:
        model = verified_folder(run.record_folder(run.settings.record.dcnv2_model))
        saved_model_scores(view, model, week)
    elif step == TOP12:
        write_week(view, week)
    else:
        raise ValueError(f"{step} is not a torch step of a variant's week")
