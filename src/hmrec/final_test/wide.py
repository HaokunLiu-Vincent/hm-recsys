"""A week's wide table by the stage-5 path (v2-s5-m0; docs/proposal.md §5.14; torch side, CPU).

Stage 4's wide table (hmrec.ranking.wide.run_wide), unchanged, through week_view: its rows are
exactly the week's panel's pairs (m0's own panel), with every column of
configs/v2/ranking_columns.yaml, written into ranking/{week}/wide/ of m0's state with stage 4's
statistics (wide_stats_{week}.csv: each column's missing rate, min, max and mean; label-free).

The rehearsal (part r-wide, V4): the wide table against stage 4's of V4, exactly except the four
float sums (within the config's float_sums), then V4's ranker samples (hmrec.final_test.samples)
against stage 4's, exactly.

Torch side; no lightgbm.
"""

from hmrec.final_test import rehearsal
from hmrec.final_test.context import FinalTestRun, week_view
from hmrec.final_test.records import (
    CHECK_COLUMNS,
    CHECKS,
    FILE_COLUMNS,
    FILES,
    check_row,
    folder_rows,
    write_rows,
)
from hmrec.final_test.samples import ranker_samples
from hmrec.logging_utils import get_logger
from hmrec.r6_search.records import verified_folder
from hmrec.ranking.wide import run_wide

LOGGER = get_logger("final_test.wide")
WIDE, SAMPLES = "wide", "samples"


def compare_rehearsal(run: FinalTestRun, part: str) -> list[dict[str, str]]:
    """r-wide: V4's wide table and ranker samples against stage 4's."""
    week = run.settings.rehearsal_week
    rehearsal.require_rehearsal_week(run, week)
    theirs = run.state("ranking")
    sums = run.m0.settings.float_sums.columns
    wide = rehearsal.compare_folders(run.paths.ranking_output_dir(week, WIDE),
                                     theirs.ranking_output_dir(week, WIDE), sums,
                                     run.settings.tolerances.float_sums)  # fmt: skip
    samples = rehearsal.compare_folders(
        run.paths.ranking_output_dir(week, SAMPLES),
        theirs.ranking_output_dir(week, SAMPLES),
        (),
        0.0,
    )
    return [check_row(part, week, WIDE, wide), check_row(part, week, SAMPLES, samples)]


def run_wide_part(run: FinalTestRun, part: str) -> None:
    """r-wide (V4, with its ranker samples and checks) or wide-T1 ... wide-T4."""
    files, checks = [], []
    for week in run.settings.part(part).weeks:
        ranking, _ = week_view(run, week)
        run_wide(ranking, week)
        folder = verified_folder(run.paths.ranking_output_dir(week, WIDE))
        files += folder_rows(part, WIDE, week, folder, run.paths.state_root)
        if run.is_rehearsal_week(week):
            samples = ranker_samples(run, ranking, week, part)
            files += folder_rows(part, SAMPLES, week, samples, run.paths.state_root)
            checks += compare_rehearsal(run, part)
        else:
            checks.append(check_row(part, week, WIDE, "stage 4's checks passed"))
        LOGGER.info("%s: the wide table of %s", part, week)
    write_rows(run.results, FILES, part, FILE_COLUMNS, files)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
