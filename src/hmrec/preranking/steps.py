"""The steps of a week of v2-s3-m0, in order (docs/proposal.md §5.7; hmrec.preranking.week).

This module imports neither polars, torch nor lightgbm, so the week job's process can list a
week's steps before any step process imports the torch side.
"""

from hmrec.preranking.settings import PrerankSettings

D_STEPS = ("r5_factors", "r5_compare", "r4_source", "lookups", "samples")
F_STEPS = ("r12_vectors", "r4_source", "lookups", "table", "evaluate")


def week_steps(settings: PrerankSettings, week: str) -> tuple[str, ...]:
    """The steps of the week: D_STEPS for a D week, F_STEPS for an F week."""
    return D_STEPS if settings.is_d_week(week) else F_STEPS
