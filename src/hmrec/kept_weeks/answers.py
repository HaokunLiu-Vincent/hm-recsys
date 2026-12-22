"""The label sets the measurements of v2-s6-m3 read: F1-V4 (history) and V4 (the repeats).

The only module of the package that opens label sets, through hmrec.ranking.answers (the F and V
door, hmrec.eval.fv_week_labels), which refuses every D and T week before anything is read and
records each read FIRST in the job's own state (results/label_access_{part}.csv). Nothing is
selected from them but what decision 4 of the user's task of 2026-12-22 names.

This module imports neither torch nor lightgbm.
"""

from hmrec.eval.label_access import R12_REPEATS_LABELS_PURPOSE, SCORE_HISTORY_LABELS_PURPOSE
from hmrec.preranking.answers import WeekAnswers
from hmrec.ranking.answers import week_answers
from hmrec.ranking.context import RankingRun

HISTORY_PART = "history"


def history_answers(own: RankingRun, week: str) -> WeekAnswers:
    """A kept F or V week's label sets, for the strength of the four score sources."""
    return week_answers(own, week, (HISTORY_PART, SCORE_HISTORY_LABELS_PURPOSE))


def repeats_answers(own: RankingRun, week: str, part: str) -> WeekAnswers:
    """V4's label sets, for the control check or the evaluation of the repeats."""
    return week_answers(own, week, (part, R12_REPEATS_LABELS_PURPOSE))
