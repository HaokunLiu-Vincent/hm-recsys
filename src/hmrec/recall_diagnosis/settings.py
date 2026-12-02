"""The settings of the recall diagnosis of v2-s1-m1 (configs/v2/recall_diagnosis.yaml).

docs/proposal.md §5 (milestone v2-s1-m1). The file is read into typed dataclasses
here, next to the code that uses it, as hmrec.v2_runtime reads configs/v2/runtime.yaml.

Cutoffs and profiles are checked when the file is read: every ladder rises and ends
at its channel's maximum cutoff, every deeper profile is at least the one before it
in every channel, and the last profile is every maximum cutoff. The quotas of v1 come
from the lock files, never from this file; union_profiles puts them first and checks
that they fit below the first deeper profile and on every ladder.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.config import (
    check_keys,
    get_int,
    get_mapping,
    get_str,
    get_str_list,
    load_yaml,
    require_positive,
)
from hmrec.locks import ALL_CHANNELS

V1_PROFILE = "v1_quotas"
MAX_PROFILE = "max_cutoffs"
BASE_MODEL = "base"
D_PHASE = "D"
TOP_KEYS = {
    "folds",
    "max_cutoffs",
    "depth_ladders",
    "deeper_profiles",
    "rrf",
    "slices",
    "misses",
    "query_chunk_size",
    "r6_models",
}

type Quotas = dict[str, int]


@dataclass(frozen=True)
class RecallDiagnosisSettings:
    """configs/v2/recall_diagnosis.yaml.

    Attributes:
        folds: The D weeks, in time order (D1 ... D4).
        max_cutoffs: Channel -> candidates written per query (part B).
        depth_ladders: Channel -> rising cutoffs of its depth curve (table 1).
        deeper_profiles: Name -> quotas of every channel, in file order (table 2).
            v1's quotas are not here: union_profiles adds them from the locks.
        rrf_k: k of the RRF order, 1 / (k + rank).
        rrf_top: The Recall@top of the RRF order.
        recent_purchase_days: Customer slice "last purchase within N days".
        new_article_days: Article slice "first sale within N days".
        sale_window_days: Misses: the window of "at least one sale".
        query_chunk_size: Queries per chunk when candidate files are read.
        r6_trial_id: The D-phase chain of v1 whose models predict the D weeks.
        r6_predicts: D week -> the model that predicts it: "base" or the D week
            the chain model was fine-tuned on last.
    """

    folds: tuple[str, ...]
    max_cutoffs: Quotas
    depth_ladders: dict[str, tuple[int, ...]]
    deeper_profiles: dict[str, Quotas]
    rrf_k: int
    rrf_top: int
    recent_purchase_days: int
    new_article_days: int
    sale_window_days: int
    query_chunk_size: int
    r6_trial_id: str
    r6_predicts: dict[str, str]


def _positive_int(raw: Mapping[str, Any], key: str, where: str) -> int:
    """raw[key] as an int > 0."""
    value = get_int(raw, key, where)
    require_positive(value, f"{where}.{key}")
    return value


def _channel_quotas(raw: Mapping[str, Any], where: str) -> Quotas:
    """One positive int per channel R1 ... R6, in that order."""
    check_keys(raw, set(ALL_CHANNELS), where)
    return {channel: _positive_int(raw, channel, where) for channel in ALL_CHANNELS}


def _ladder(raw: Mapping[str, Any], channel: str, maximum: int) -> tuple[int, ...]:
    """A strictly rising list of cutoffs that ends at the channel's maximum."""
    values = raw[channel]
    where = f"depth_ladders.{channel}"
    if not isinstance(values, list) or not values:
        raise ValueError(f"{where}: a non-empty list of cutoffs, got {values!r}")
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        raise ValueError(f"{where}: cutoffs are whole numbers, got {values!r}")
    ladder = tuple(values)
    rising = all(low < high for low, high in zip(ladder, ladder[1:], strict=False))
    if ladder[0] <= 0 or not rising or ladder[-1] != maximum:
        raise ValueError(f"{where}: strictly rising from > 0 to the maximum {maximum}: {values!r}")
    return ladder


def check_nested(lower: Quotas, upper: Quotas, where: str) -> None:
    """Fail unless `upper` is at least `lower` in every channel.

    Raises:
        ValueError: Naming the first channel where it is not.
    """
    for channel in ALL_CHANNELS:
        if upper[channel] < lower[channel]:
            raise ValueError(
                f"{where}: {channel} {upper[channel]} is below {lower[channel]}; "
                "profiles must be nested"
            )


def _deeper_profiles(raw: Mapping[str, Any], maxima: Quotas) -> dict[str, Quotas]:
    """The deeper profiles, nested, the last one equal to every maximum cutoff."""
    if not raw:
        raise ValueError("deeper_profiles: at least one profile is needed")
    profiles: dict[str, Quotas] = {}
    previous: Quotas | None = None
    for name in raw:
        where = f"deeper_profiles.{name}"
        if str(name) == V1_PROFILE:
            raise ValueError(f"{where}: {V1_PROFILE} is written from the lock files")
        quotas = _channel_quotas(get_mapping(raw, name, "deeper_profiles"), where)
        check_nested(quotas, maxima, f"{where} against max_cutoffs")
        if previous is not None:
            check_nested(previous, quotas, where)
        profiles[str(name)] = quotas
        previous = quotas
    last_name = list(profiles)[-1]
    if last_name != MAX_PROFILE or profiles[last_name] != maxima:
        raise ValueError(f"deeper_profiles: the last profile is {MAX_PROFILE}, every maximum")
    return profiles


def _r6_models(raw: Mapping[str, Any], folds: tuple[str, ...]) -> tuple[str, dict[str, str]]:
    """The R6 chain trial and the model that predicts each D week."""
    check_keys(raw, {"trial_id", "predicts"}, "r6_models")
    trial_id = get_str(raw, "trial_id", "r6_models")
    predicts_raw = get_mapping(raw, "predicts", "r6_models")
    check_keys(predicts_raw, set(folds), "r6_models.predicts")
    predicts = {fold: get_str(predicts_raw, fold, "r6_models.predicts") for fold in folds}
    for fold, model in predicts.items():
        earlier = folds[: folds.index(fold)]
        if model != BASE_MODEL and model not in earlier:
            raise ValueError(
                f"r6_models.predicts.{fold}: {model!r} is neither {BASE_MODEL!r} nor an "
                "earlier D week (a model may only predict a week after its training data)"
            )
    return trial_id, predicts


def parse_recall_diagnosis_settings(raw: Mapping[str, Any]) -> RecallDiagnosisSettings:
    """Build the settings from the parsed YAML.

    Raises:
        ValueError: If a key is missing or unknown, a fold is not a D week name,
            or a cutoff, ladder or profile breaks the rules of the module docstring.
    """
    check_keys(raw, TOP_KEYS, "recall diagnosis")
    folds = get_str_list(raw, "folds", "recall diagnosis")
    if not folds or len(set(folds)) != len(folds) or any(not f.startswith(D_PHASE) for f in folds):
        raise ValueError(f"recall diagnosis.folds: distinct D weeks, got {folds!r}")
    maxima = _channel_quotas(get_mapping(raw, "max_cutoffs", "recall diagnosis"), "max_cutoffs")
    ladders_raw = get_mapping(raw, "depth_ladders", "recall diagnosis")
    check_keys(ladders_raw, set(ALL_CHANNELS), "depth_ladders")
    ladders = {channel: _ladder(ladders_raw, channel, maxima[channel]) for channel in ALL_CHANNELS}
    profiles = _deeper_profiles(get_mapping(raw, "deeper_profiles", "recall diagnosis"), maxima)
    rrf = get_mapping(raw, "rrf", "recall diagnosis")
    check_keys(rrf, {"k", "top"}, "rrf")
    slices = get_mapping(raw, "slices", "recall diagnosis")
    check_keys(slices, {"recent_purchase_days", "new_article_days"}, "slices")
    misses = get_mapping(raw, "misses", "recall diagnosis")
    check_keys(misses, {"sale_window_days"}, "misses")
    trial_id, predicts = _r6_models(get_mapping(raw, "r6_models", "recall diagnosis"), folds)
    return RecallDiagnosisSettings(
        folds=folds,
        max_cutoffs=maxima,
        depth_ladders=ladders,
        deeper_profiles=profiles,
        rrf_k=_positive_int(rrf, "k", "rrf"),
        rrf_top=_positive_int(rrf, "top", "rrf"),
        recent_purchase_days=_positive_int(slices, "recent_purchase_days", "slices"),
        new_article_days=_positive_int(slices, "new_article_days", "slices"),
        sale_window_days=_positive_int(misses, "sale_window_days", "misses"),
        query_chunk_size=_positive_int(raw, "query_chunk_size", "recall diagnosis"),
        r6_trial_id=trial_id,
        r6_predicts=predicts,
    )


def load_recall_diagnosis_settings(path: Path) -> RecallDiagnosisSettings:
    """Read configs/v2/recall_diagnosis.yaml (hmrec.paths: recall_diagnosis_config_file)."""
    return parse_recall_diagnosis_settings(load_yaml(path))


def union_profiles(
    settings: RecallDiagnosisSettings, v1_quotas: Quotas
) -> list[tuple[str, Quotas]]:
    """The union profiles of table 2: v1's locked quotas first, then the deeper profiles.

    Args:
        settings: The settings.
        v1_quotas: Channel -> the quota of its lock file (hmrec.recall.locked).

    Returns:
        (name, quotas) in order; every profile is at least the one before it.

    Raises:
        ValueError: If v1's quotas are not below the first deeper profile, or a
            ladder does not hold v1's quota of its channel (the prefix at v1's
            quota is what the sanity check compares with v1's record).
    """
    first_name = next(iter(settings.deeper_profiles))
    check_nested(v1_quotas, settings.deeper_profiles[first_name], f"{V1_PROFILE} -> {first_name}")
    for channel in ALL_CHANNELS:
        if v1_quotas[channel] not in settings.depth_ladders[channel]:
            raise ValueError(
                f"depth_ladders.{channel} must hold v1's quota {v1_quotas[channel]}: "
                "the prefix at that quota is compared with v1's record"
            )
    return [(V1_PROFILE, dict(v1_quotas)), *settings.deeper_profiles.items()]
