"""The steps of a week job of v2-s4-m0, in order (docs/proposal.md §5.10; hmrec.ranking.week).

This module imports neither polars, torch nor lightgbm, so the week job's process can list a
week's steps before any step process imports the torch side.
"""

from hmrec.ranking.settings import RankingSettings

# The runs of the pre-ranker in stage 4's state (prerank_search/{run}/{week}/).
MODELS_RUN, PANELS_RUN = "m0-models", "m0-panels"
V_STEPS = ("r12_vectors", "r4_source", "lookups", "table", "samples")
CHECK_STEP = "check"


def week_steps(settings: RankingSettings, week: str) -> tuple[str, ...]:
    """A V week's steps; the check's week (F4) also compares its outputs with stage 3's.

    Raises:
        ValueError: If the week is neither a V week nor the check's week.
    """
    if week in settings.v_weeks:
        return V_STEPS
    if week == settings.v_tables.check_week:
        return (*V_STEPS, CHECK_STEP)
    raise ValueError(f"a week job of v2-s4-m0 runs a V week or {settings.v_tables.check_week}")


def week_of_part(part: str) -> str:
    """The week of a week job's part: "week-V1" -> V1, "check-F4" -> F4.

    Raises:
        ValueError: For another part.
    """
    kind, _, week = part.partition("-")
    if kind not in ("week", "check") or not week:
        raise ValueError(f"a week job's part is week-<V week> or check-<F week>, not {part}")
    return week
