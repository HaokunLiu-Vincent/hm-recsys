"""The reading of the two Kaggle scores, by configs/v2/kaggle.yaml, not by judgement (v2-s5-m2).

The user's decision 2 of 2026-12-14, fixed before any score exists. The Private score counts; the
Public score is recorded only. For each pair (the blend against v1's recorded 0.03600, the blend
against the LightGBM arm alone), with d = first / second - 1:

    d >= +0.01           "above on the Kaggle week"
    -0.01 < d < +0.01    "cannot be told apart on this week"
    d <= -0.01           "below on the Kaggle week"

and, for the advisor's prediction of the pair (a range of d), "inside", "below" or "above".
Nothing is reselected, retuned, relocked or resubmitted after the scores. Run in m3
(scripts/v2_kaggle_verdict.py), when the user has the scores.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from hmrec.kaggle.settings import Verdict

V1_RECORDED = "v1_recorded"
VERDICT_COLUMNS = (
    "pair",
    "first",
    "second",
    "first_private",
    "second_private",
    "d",
    "reading",
    "prediction_low",
    "prediction_high",
    "prediction",
    "first_public",
    "second_public",
    "d_public_recorded_only",
)


@dataclass(frozen=True)
class Scores:
    """The four scores the user reads on Kaggle (Public and Private of each file)."""

    blend_public: float
    blend_private: float
    lightgbm_public: float
    lightgbm_private: float

    def check(self) -> None:
        """Every score is a MAP@12 in [0, 1].

        Raises:
            ValueError: Otherwise.
        """
        for name, value in vars(self).items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} {value} is not a MAP@12 in [0, 1]")


def relative(first: float, second: float) -> float:
    """D = first / second - 1.

    Raises:
        ValueError: If the second is not positive.
    """
    if second <= 0.0:
        raise ValueError(f"the second score {second} must be positive")
    return first / second - 1.0


def reading(d: float, verdict: Verdict) -> str:
    """The reading of d by the config's thresholds."""
    if d >= verdict.above:
        return verdict.texts["above"]
    if d <= verdict.below:
        return verdict.texts["below"]
    return verdict.texts["tied"]


def against_range(d: float, low: float, high: float) -> str:
    """Where d lies against the prediction's range [low, high]: "inside", "below" or "above"."""
    if d < low:
        return "below"
    if d > high:
        return "above"
    return "inside"


def score_of(scores: Scores, verdict: Verdict, name: str) -> tuple[float, float]:
    """(Private, Public) of an arm or of v1's record."""
    if name == V1_RECORDED:
        return verdict.v1_private, verdict.v1_public
    return {
        "blend": (scores.blend_private, scores.blend_public),
        "lightgbm": (scores.lightgbm_private, scores.lightgbm_public),
    }[name]


def verdict_rows(scores: Scores, verdict: Verdict) -> list[Mapping[str, str]]:
    """One row per pair of the config (see the module docstring)."""
    scores.check()
    rows = []
    for pair, (first, second) in verdict.pairs.items():
        first_private, first_public = score_of(scores, verdict, first)
        second_private, second_public = score_of(scores, verdict, second)
        d = relative(first_private, second_private)
        low, high = verdict.predictions[pair]
        rows.append(
            {
                "pair": pair,
                "first": first,
                "second": second,
                "first_private": repr(first_private),
                "second_private": repr(second_private),
                "d": repr(d),
                "reading": reading(d, verdict),
                "prediction_low": repr(low),
                "prediction_high": repr(high),
                "prediction": against_range(d, low, high),
                "first_public": repr(first_public),
                "second_public": repr(second_public),
                "d_public_recorded_only": repr(relative(first_public, second_public)),
            }
        )
    return rows
