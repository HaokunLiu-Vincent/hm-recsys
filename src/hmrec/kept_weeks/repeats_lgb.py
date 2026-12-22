"""V4's path for one variant of R12's repeats, the LightGBM side's steps (v2-s6-m3, part C3).

The panel by V4's kept pre-ranker, and the panel's scores by V4's kept S2-f1 at the lock's trees:
the code of stage 5 and of a tick, on the variant's view. No model is trained and no label is read.

LightGBM side; no torch.
"""

from hmrec.final_test.context import week_view
from hmrec.final_test.lgb import MODEL_FILE
from hmrec.final_test.prerank import commit_panel
from hmrec.kept_weeks.repeats_context import RepeatRun
from hmrec.kept_weeks.repeats_job import LGB_SCORES, PANEL
from hmrec.r6_search.records import verified_folder
from hmrec.tick_v2.steps_lgb import saved_model_scores


def run_lgb_step(run: RepeatRun, variant: str, step: str) -> None:
    """One step of the variant's week, in THIS process.

    Raises:
        ValueError: If the step is not a LightGBM step of the week.
    """
    view, week, record = run.views[variant], run.settings.week, run.settings.record
    if step == PANEL:
        ranking, _ = week_view(view, week)
        model = verified_folder(run.record_folder(record.prerank_model))
        commit_panel(view, ranking, week, model)
    elif step == LGB_SCORES:
        folder = verified_folder(run.record_folder(record.lightgbm_model))
        saved_model_scores(view, folder / MODEL_FILE, week)
    else:
        raise ValueError(f"{step} is not a LightGBM step of a variant's week")
