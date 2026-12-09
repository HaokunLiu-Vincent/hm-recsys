"""The rules of phase B of DCNv2 (v2-s4-m2; docs/proposal.md §5.12).

configs/v2/ranking_dcnv2_search.yaml. Every value here is a candidate's mean: the mean of its
three seeds' pooled MAP@12 after its last epoch, with the weekly means as its weeks
(hmrec.ranking.dcn_search_records.SearchBook.mean_value).

    the epochs (B1)    a candidate is adopted if its mean is not below the incumbent's; of the
                       adopted ones the higher mean wins, and of those within `within` (1%) of
                       the highest, the one with the fewest epochs
    the rule           configs/selection_rule.yaml unchanged: a beats b if its mean is at least
                       1% above b's and it is strictly higher in at least 3 of the 4 weeks
                       (hmrec.ranking.search_rule.stage_choice with no seed margin: the means
                       already average the seeds); of several that beat the incumbent, v1's
                       rule for several candidates
    rule D4 (C)        for each parameter, the value with the highest mean among those that were
                       strictly above the incumbent they were compared with in at least 3 weeks
                       and were not adopted

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from hmrec.config import SelectionRule
from hmrec.preranking.search_rule import Check, Value, check, weeks_better
from hmrec.ranking.search_rule import stage_choice

__all__ = ["Check", "Value", "beats_by_rule", "check", "d4_choice", "epochs_choice", "weeks_better"]


@dataclass(frozen=True)
class EpochsCandidate:
    """A candidate of B1: its mean and its epochs."""

    value: Value
    epochs: int


def epochs_choice(
    incumbent: Value, candidates: Sequence[EpochsCandidate], within: float
) -> EpochsCandidate | None:
    """B1's rule (see the module docstring); None if the incumbent keeps its epochs.

    Raises:
        ValueError: If `within` is not positive.
    """
    if within <= 0:
        raise ValueError(f"the band of the fewer epochs must be > 0, got {within}")
    adopted = [item for item in candidates if item.value.pooled >= incumbent.pooled]
    if not adopted:
        return None
    best = max(item.value.pooled for item in adopted)
    # (best - mean) / best < within: a mean EXACTLY `within` below the best is not "within".
    close = [item for item in adopted if (best - item.value.pooled) / best < within]
    return min(close, key=lambda item: item.epochs)


def beats_by_rule(
    incumbent: Value, candidates: Sequence[Value], rule: SelectionRule, about_equal: float
) -> tuple[Value, list[Check]]:
    """The rule on the means: the winner (the incumbent if none passes) and every check."""
    return stage_choice(incumbent, candidates, rule, (0.0, about_equal))


@dataclass(frozen=True)
class Tried:
    """One comparison that rule D4 looks back at.

    Attributes:
        parameter: The parameter the candidate changes (epochs, learning_rate, cross_layers,
            item_id, attention).
        candidate: The candidate's name.
        value: The candidate's mean.
        reference: The mean of the incumbent it was compared with.
        adopted: True if it became the incumbent.
    """

    parameter: str
    candidate: str
    value: Value
    reference: Value
    adopted: bool


def d4_choice(tried: Sequence[Tried], min_folds_better: int) -> dict[str, Tried]:
    """Rule D4: parameter -> the value with the highest mean among the eligible ones."""
    chosen: dict[str, Tried] = {}
    for item in tried:
        eligible = (not item.adopted
                    and weeks_better(item.value, item.reference) >= min_folds_better)  # fmt: skip
        if not eligible:
            continue
        current = chosen.get(item.parameter)
        if current is None or item.value.pooled > current.value.pooled:
            chosen[item.parameter] = item
    return chosen
