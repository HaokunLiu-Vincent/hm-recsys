"""The statistic of a configuration and the search rule (v2-s2-m0).

docs/decisions.md 2026-12-03, decision 5.

For a configuration c of a channel with quota ladder K (50, 100, ..., its maximum) and a
query q with labels L(q):

    added(q, k) = |{l in L(q): no base hit, 0 < rank_c(l) <= k}| / |L(q)|
    v(q)        = mean over k in K of added(q, k)
    statistic   = mean of v(q) over the queries of D1-D4 (pooled by query; the primary
                  score of configs/selection_rule.yaml); a week's value is the mean over
                  its queries.

The base is the six v1 channels at the reference quotas (five, without R6, for R6's pools).
Also reported, each a mean over the ladder:
    new_article  added hits on the labels whose article was first sold in [a - 28, a),
                 divided by those labels (pooled over the labels of D1-D4);
    no_history   the mean of v(q) over the queries of customers without history;
    and per query the rows of the file and its rows outside the base union.

The rule: a configuration replaces the default only if (statistic_c - statistic_d) /
statistic_d >= min_relative_improvement (0.01) AND it is higher in at least
min_folds_better (3) of the 4 weeks; the highest such configuration wins; otherwise the
default stays. (A default of exactly 0 is beaten by any positive statistic with the week
rule.) Ablations select nothing. For R7 and R11: if the configuration the rule selects is
not the best on the channel's slice, both are reported and nothing is selected; the user
decides, and apply_user_choices writes the choice into the rows (status USER_CHOSE).

This module imports neither torch nor lightgbm.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from hmrec.config import SelectionRule
from hmrec.recall_search.measure import FileMeasures, WeekLabels, WeekMeasures
from hmrec.recall_search.settings import ABLATION_ROLE, DEFAULT_ROLE, Configuration

KEPT = "default kept"
REPLACED = "replaced"
USER_DECIDES = "the user decides"
USER_CHOSE = "chosen by the user"


@dataclass(frozen=True)
class ConfigurationValues:
    """The measured values of one configuration over the weeks.

    Attributes:
        name, channel, role: The configuration.
        weekly: The statistic of each week, in the order of the weeks.
        pooled: The statistic (pooled by query).
        new_article, no_history: The slice values (see the module docstring).
        rows_per_query, unique_per_query: Pooled means per query at the maximum cutoff.
        alone: Recall of the configuration alone at each quota of the ladder (pooled).
        added: Added union recall at each quota of the ladder (pooled).
    """

    name: str
    channel: str
    role: str
    weekly: tuple[float, ...]
    pooled: float
    new_article: float
    no_history: float
    rows_per_query: float
    unique_per_query: float
    alone: tuple[float, ...]
    added: tuple[float, ...]

    def slice_value(self, slice_name: str) -> float:
        """The value on a slice ("new_article" or "no_history")."""
        return self.new_article if slice_name == "new_article" else self.no_history


@dataclass
class Sums:
    """Running sums over the weeks of one configuration (float64, exact sums by math.fsum)."""

    weekly: list[float]
    v_sum: list[float]
    queries: int
    alone: list[list[float]]
    added: list[list[float]]
    new_hits: list[list[float]]
    new_labels: int
    no_history_sum: list[float]
    no_history_queries: int
    rows: list[float]
    unique: list[float]


def empty_sums(ladder_length: int) -> Sums:
    """Zero sums for a ladder of this length."""
    return Sums(
        [], [], 0,
        [[] for _ in range(ladder_length)], [[] for _ in range(ladder_length)],
        [[] for _ in range(ladder_length)], 0, [], 0, [], [],
    )  # fmt: skip


def add_week(
    sums: Sums, measures: WeekMeasures, name: str, ladder: Sequence[int], base: np.ndarray
) -> None:
    """Add one week of one configuration to its sums."""
    add_file_week(sums, measures.labels, measures.files[name], ladder, base)


def add_file_week(
    sums: Sums, labels: WeekLabels, file: FileMeasures, ladder: Sequence[int], base: np.ndarray
) -> None:
    """Add one week of one file's measures to its sums (base: bool [n_l], the base's hits)."""
    n_q = len(labels.query_ids)
    per_query_labels = labels.labels_per_query.astype(np.float64)
    added = np.zeros((n_q, len(ladder)))
    for column, quota in enumerate(ladder):
        hit = (file.label_rank > 0) & (file.label_rank <= quota)
        new_hit = hit & ~base
        added[:, column] = np.bincount(labels.label_rows, weights=new_hit, minlength=n_q)
        alone = np.bincount(labels.label_rows, weights=hit, minlength=n_q) / per_query_labels
        sums.alone[column].append(math.fsum(alone.tolist()))
        sums.added[column].append(math.fsum((added[:, column] / per_query_labels).tolist()))
        sums.new_hits[column].append(float(np.count_nonzero(new_hit & labels.new_article)))
    value = (added / per_query_labels[:, None]).mean(axis=1)
    sums.weekly.append(math.fsum(value.tolist()) / n_q)
    sums.v_sum.append(math.fsum(value.tolist()))
    sums.queries += n_q
    sums.new_labels += int(np.count_nonzero(labels.new_article))
    sums.no_history_sum.append(math.fsum(value[labels.no_history].tolist()))
    sums.no_history_queries += int(np.count_nonzero(labels.no_history))
    sums.rows.append(float(file.rows_per_query.sum()))
    sums.unique.append(float(file.unique_per_query.sum()))


def ratio(numerator: float, denominator: float) -> float:
    """The quotient, or NaN for a zero denominator (an empty slice)."""
    return numerator / denominator if denominator else math.nan


def merge_sums(parts: Sequence[Sums]) -> Sums:
    """The sums of several runs of weeks as one (the weeks in the order of `parts`).

    Raises:
        ValueError: If the parts have ladders of different lengths or there is none.
    """
    if not parts:
        raise ValueError("no sums to merge")
    length = len(parts[0].alone)
    if any(len(part.alone) != length for part in parts):
        raise ValueError("sums of different ladders cannot be merged")
    merged = empty_sums(length)
    for part in parts:
        merged.weekly.extend(part.weekly)
        merged.v_sum.extend(part.v_sum)
        merged.queries += part.queries
        for column in range(length):
            merged.alone[column].extend(part.alone[column])
            merged.added[column].extend(part.added[column])
            merged.new_hits[column].extend(part.new_hits[column])
        merged.new_labels += part.new_labels
        merged.no_history_sum.extend(part.no_history_sum)
        merged.no_history_queries += part.no_history_queries
        merged.rows.extend(part.rows)
        merged.unique.extend(part.unique)
    return merged


def configuration_values(
    configuration: Configuration,
    weeks: Sequence[WeekMeasures],
    ladder: Sequence[int],
    base_of_r6: bool,
) -> ConfigurationValues:
    """The values of one configuration over the weeks (in the order of `weeks`)."""
    sums = empty_sums(len(ladder))
    for measures in weeks:
        base = measures.base5_hit if base_of_r6 else measures.base_hit
        add_week(sums, measures, configuration.name, ladder, base)
    return values_from_sums(configuration.name, configuration.channel, configuration.role, sums)


def values_from_sums(name: str, channel: str, role: str, sums: Sums) -> ConfigurationValues:
    """The values of one configuration from its sums over the weeks (see the module docstring).

    The statistic and the depth values are pooled by query; new_article is pooled by label
    at each quota and then averaged over the ladder; no_history is pooled over the queries
    of customers without history.
    """
    queries = sums.queries
    new_article = [ratio(math.fsum(hits), sums.new_labels) for hits in sums.new_hits]
    ladder_length = len(sums.alone)
    return ConfigurationValues(
        name=name,
        channel=channel,
        role=role,
        weekly=tuple(sums.weekly),
        pooled=math.fsum(sums.v_sum) / queries,
        new_article=math.fsum(new_article) / ladder_length,
        no_history=ratio(math.fsum(sums.no_history_sum), sums.no_history_queries),
        rows_per_query=math.fsum(sums.rows) / queries,
        unique_per_query=math.fsum(sums.unique) / queries,
        alone=tuple(math.fsum(part) / queries for part in sums.alone),
        added=tuple(math.fsum(part) / queries for part in sums.added),
    )


# ---------------------------------------------------------------- the rule


@dataclass(frozen=True)
class ChannelSelection:
    """The rule's outcome for one channel.

    Attributes:
        channel: The channel.
        default: The default configuration's name.
        selected: The selected configuration's name; "" when the user decides.
        status: KEPT, REPLACED or USER_DECIDES.
        rule_choice: What the rule alone gives (the default or the winner).
        slice_name: The channel's slice ("" if none): the one the rule's choice is compared on.
        best_on_slice: The best grid configuration on that slice ("" if none).
        best_on_new_article, best_on_no_history: The best grid configuration on each slice,
            reported for every channel (the user's instruction of 2026-12-03).
        qualifiers: The configurations that beat the default by the rule.

    A configuration that ties with the best value of a slice counts as the best; the rule's
    choice is named when it is one of them, else the first in the grid's order.
    """

    channel: str
    default: str
    selected: str
    status: str
    rule_choice: str
    slice_name: str
    best_on_slice: str
    best_on_new_article: str
    best_on_no_history: str
    qualifiers: tuple[str, ...]


def beats(
    candidate: ConfigurationValues, default: ConfigurationValues, rule: SelectionRule
) -> bool:
    """Whether the candidate replaces the default by the rule (see the module docstring)."""
    weeks_better = sum(c > d for c, d in zip(candidate.weekly, default.weekly, strict=True))
    if default.pooled == 0:
        higher = candidate.pooled > 0
    else:
        higher = (
            candidate.pooled - default.pooled
        ) / default.pooled >= rule.min_relative_improvement
    return higher and weeks_better >= rule.min_folds_better


def slice_key(value: ConfigurationValues, slice_name: str) -> float:
    """The slice value for comparisons; an empty slice (NaN) is the lowest."""
    number = value.slice_value(slice_name)
    return -math.inf if math.isnan(number) else number


def best_on(
    grid: Sequence[ConfigurationValues], slice_name: str, preferred: ConfigurationValues
) -> ConfigurationValues:
    """The best grid configuration on a slice; a tie with the best counts as the best."""
    top = max(slice_key(value, slice_name) for value in grid)
    if slice_key(preferred, slice_name) >= top:
        return preferred
    return next(value for value in grid if slice_key(value, slice_name) >= top)


def select_channel(
    values: Sequence[ConfigurationValues], rule: SelectionRule, slice_name: str
) -> ChannelSelection:
    """The rule for one channel's configurations (the ablations are ignored).

    Raises:
        ValueError: If there is not exactly one default.
    """
    grid = [value for value in values if value.role != ABLATION_ROLE]
    defaults = [value for value in grid if value.role == DEFAULT_ROLE]
    if len(defaults) != 1:
        raise ValueError(f"{len(defaults)} defaults among {[v.name for v in values]}")
    default = defaults[0]
    qualifiers = [value for value in grid if value is not default and beats(value, default, rule)]
    # The highest qualifier wins; an exact tie keeps the first in the grid's order.
    winner = max(qualifiers, key=lambda value: value.pooled) if qualifiers else default
    status = REPLACED if qualifiers else KEPT
    selected = winner.name
    best_on_slice = ""
    if slice_name:
        best = best_on(grid, slice_name, winner)
        best_on_slice = best.name
        if best is not winner:
            status, selected = USER_DECIDES, ""
    return ChannelSelection(
        channel=default.channel,
        default=default.name,
        selected=selected,
        status=status,
        rule_choice=winner.name,
        slice_name=slice_name,
        best_on_slice=best_on_slice,
        best_on_new_article=best_on(grid, "new_article", winner).name,
        best_on_no_history=best_on(grid, "no_history", winner).name,
        qualifiers=tuple(value.name for value in qualifiers),
    )


def apply_user_choices(
    rows: Sequence[dict[str, str]], choices: Mapping[str, str]
) -> list[dict[str, str]]:
    """Write the user's choices into the rows of search_selection.csv (a copy; the table stays).

    A choice applies only to a channel the rule left to the user (status USER_DECIDES), and
    only to one of the two configurations the rule reported for it: its own choice
    (rule_choice) or the best on the channel's slice (best_on_slice). The chosen row gets
    status USER_CHOSE and the chosen name; every other row is copied unchanged.

    Args:
        rows: One row per searched channel (SELECTION_COLUMNS of the evaluation).
        choices: channel -> the configuration the user chose (docs/decisions.md).

    Raises:
        ValueError: If a choice names a channel without a row, a channel the rule decided,
            or a configuration the rule did not report for that channel.
    """
    by_channel = {row["channel"]: row for row in rows}
    for channel, name in choices.items():
        row = by_channel.get(channel)
        if row is None:
            raise ValueError(f"no selection row for channel {channel!r}")
        if row["status"] != USER_DECIDES:
            raise ValueError(f"{channel}: the rule decided ({row['status']}); no user choice")
        reported = {row["rule_choice"], row["best_on_slice"]}
        if name not in reported:
            raise ValueError(f"{channel}: {name!r} is not one of {sorted(reported)}")
    chosen_rows = []
    for row in rows:
        name = choices.get(row["channel"])
        if name is None:
            chosen_rows.append(dict(row))
        else:
            chosen_rows.append({**row, "selected": name, "status": USER_CHOSE})
    return chosen_rows


def selected_document(
    configurations: Sequence[Configuration], rows: Sequence[dict[str, str]]
) -> dict[str, object]:
    """The content of configs/v2/recall_selected.yaml from the rows of search_selection.csv.

    Per searched channel: its status, the selected configuration's name and every field of
    its config (null while the user decides). R1-R5 keep v1's locked hyperparameters
    (decision 3) and are not listed. Not a lock: the lock is written in v2-s2-m2.

    Raises:
        ValueError: If a selected name is not a configuration of the search.
    """
    by_name = {configuration.name: configuration for configuration in configurations}
    channels: dict[str, object] = {}
    for row in rows:
        name = row["selected"]
        if name and name not in by_name:
            raise ValueError(f"{name!r} is not a configuration of the search")
        config = by_name[name].config if name else None
        fields = (
            {"pool": config}
            if isinstance(config, str)
            else (None if config is None else dict(vars(config)))
        )
        channels[row["channel"]] = {
            "status": row["status"],
            "selected": name or None,
            "default": row["default"],
            "config": fields,
        }
    return {"source": "results/v2_s2_m0/search_selection.csv", "channels": channels}
