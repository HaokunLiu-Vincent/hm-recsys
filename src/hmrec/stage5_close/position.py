"""Where a Private score would stand on the final private leaderboard (v2-s5-m4).

Found the way v1's position was (docs/v1/decisions.md, 2026-11-19): the position is the number of
the leaderboard's recorded Private scores strictly above the score, plus one. Kaggle does not rank
a late submission, so the position is labelled "late submission, not an official rank".

The recorded scores are the leaderboard's first ones, highest first, so every score the record
leaves out is at most the last recorded one. A score at or above the last recorded one is placed:
every score strictly above it is among the recorded ones. A score below the last recorded one could
have unrecorded scores above it, and is refused.

The two Private scores of v2 are read from the verdict's table (results/v2_s5_m4/kaggle_verdict.csv,
written by scripts/v2_kaggle_verdict.py): the blend is the first of the pair blend_over_lightgbm,
the LightGBM arm its second.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence

from hmrec.stage5_close.settings import Leaderboard

POSITION_COLUMNS = (
    "submission",
    "private_score",
    "recorded_scores_above",
    "position",
    "leaderboard_teams",
    "label",
    "source",
)
VERDICT_PAIR = "blend_over_lightgbm"


def position_of(score: float, leaderboard: Leaderboard) -> tuple[int, tuple[float, ...]]:
    """The position of a Private score and the recorded scores above it.

    Raises:
        ValueError: If it is below the last recorded score (it cannot be placed from the record).
    """
    above = tuple(recorded for recorded in leaderboard.top_private if recorded > score)
    if len(above) == len(leaderboard.top_private):
        raise ValueError(
            f"{score} is below the last recorded leaderboard score "
            f"{leaderboard.top_private[-1]}: more of the leaderboard is needed to place it"
        )
    return len(above) + 1, above


def private_scores(verdict_rows: Sequence[Mapping[str, str]]) -> dict[str, float]:
    """The Private scores of the blend and of the LightGBM arm, from the verdict's table.

    Raises:
        ValueError: If the table has no row of the pair blend_over_lightgbm.
    """
    for row in verdict_rows:
        if row["pair"] == VERDICT_PAIR:
            return {
                row["first"]: float(row["first_private"]),
                row["second"]: float(row["second_private"]),
            }
    raise ValueError(f"the verdict's table has no row of the pair {VERDICT_PAIR}")


def position_rows(scores: Mapping[str, float], leaderboard: Leaderboard) -> list[dict[str, str]]:
    """One row per submission: v2's two, then v1's (placed by the same count, as a check)."""
    named = [*scores.items(), ("v1_recorded", leaderboard.v1_private)]
    rows = []
    for submission, score in named:
        position, above = position_of(score, leaderboard)
        rows.append(
            {
                "submission": submission,
                "private_score": repr(score),
                "recorded_scores_above": " ".join(repr(value) for value in above),
                "position": str(position),
                "leaderboard_teams": str(leaderboard.teams),
                "label": leaderboard.label,
                "source": leaderboard.source,
            }
        )
    return rows
