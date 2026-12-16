"""The ranker's wide table of a panel at the view's depth (v2-s5-m3; torch side, CPU).

docs/proposal.md §5.16. Stage 4's wide table (hmrec.ranking.wide.run_wide), unchanged: its rows
are exactly the panel's pairs, with every column of configs/v2/ranking_columns.yaml, written into
ranking/{week}/wide/ of the view's state with stage 4's statistics.

    a V or T week    through stage 5's week_view: the panel and the pre-ranking table of the
                     view's state (m3's at 1,500; the control check's at 800)
    an F week        stage 4's own reading of an F week: the pre-ranking table of stage 3's state
                     (built over every depth) and the panel of the view's state (m3's at 1,500)

The control check (c-wide-V4): the wide table equals stage 4's of V4, exactly except the four
float sums (within configs/v2/final_test.yaml's float_sums).

Torch side; no lightgbm.
"""

from dataclasses import replace

from hmrec.depth_followup.context import DepthRun, DepthView
from hmrec.depth_followup.records import CHECKS, FILES
from hmrec.final_test import rehearsal
from hmrec.final_test.context import week_view
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    FILE_COLUMNS,
    check_row,
    folder_rows,
    write_rows,
)
from hmrec.logging_utils import get_logger
from hmrec.r6_search.records import verified_folder
from hmrec.ranking.context import RankingRun
from hmrec.ranking.steps import PANELS_RUN
from hmrec.ranking.wide import run_wide

LOGGER = get_logger("depth_followup.wide")
WIDE = "wide"
F_PHASE = "F"


def f_week_view(view: DepthView, week: str) -> RankingRun:
    """Stage 4's context of an F week: stage 3's table, the panel of the view's state."""
    ranking, _ = week_view(view, week)
    settings = replace(ranking.settings, f_weeks=(week,), v_weeks=(), panel_weeks=(week,))
    lock = replace(ranking.prerank_lock, panels_run=PANELS_RUN)
    return replace(ranking, settings=settings, search_paths=view.paths, prerank_lock=lock)


def wide_view(view: DepthView, week: str) -> RankingRun:
    """The context the week's wide table is built in (see the module docstring)."""
    if view.phase(week) == F_PHASE:
        return f_week_view(view, week)
    ranking, _ = week_view(view, week)
    return ranking


def control_check(view: DepthView, part: str, week: str) -> dict[str, str]:
    """c-wide-V4: the wide table against stage 4's of the week."""
    detail = rehearsal.compare_folders(
        view.paths.ranking_output_dir(week, WIDE),
        view.frozen_paths(week).ranking_output_dir(week, WIDE),
        view.m0.settings.float_sums.columns,
        view.settings.tolerances.float_sums,
    )
    return check_row(part, week, WIDE, f"equal to stage 4's: {detail}")


def run_wide_part(run: DepthRun, part: str) -> None:
    """One wide part: its week's wide table (stage 4's checks), then m3's checks."""
    view = run.view(part)
    files, checks = [], []
    for week in run.settings.part(part).weeks:
        run_wide(wide_view(view, week), week)
        folder = verified_folder(view.paths.ranking_output_dir(week, WIDE))
        files += folder_rows(part, WIDE, week, folder, run.paths.state_root)
        if view.control:
            checks.append(control_check(view, part, week))
        else:
            checks.append(check_row(part, week, WIDE, "stage 4's checks passed"))
        LOGGER.info("%s: the wide table of %s at depth %d", part, week, view.depth)
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
