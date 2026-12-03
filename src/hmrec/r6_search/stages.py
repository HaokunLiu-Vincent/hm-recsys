"""The stages of the selection of the search of R6 and their tables (v2-s2-m1).

docs/proposal.md §5.4. A small CPU job (scripts/v2_r6_select.py --stage NAME) runs one
stage after the week jobs measured what it needs; it reads the measure rows of the weeks
(no label) and writes its tables once into {state}/results/:

    qualify  part B, round 1: the margin of the baseline's three seeds, and per option its
             best epoch and whether it qualifies for the combination
                                                       -> r6_base_qualify.csv
    base     part B: the base of v2 among the baseline, the options and the combination
             (every epoch); the values of every training -> r6_base_values.csv,
                                                          r6_base_selection.csv
    update   part C: the weekly update on D2-D4 from the base; "no update" reported
                                                       -> r6_update_values.csv,
                                                          r6_update_selection.csv
    chain    part D: v2's R6 (D1 by the base, D2-D4 by the update) against v1's R6 files
                                                       -> r6_chain_values.csv,
                                                          r6_chain_selection.csv

A later job reads what an earlier stage chose from these tables (the combination's
changes, the base, the update), never from a hand-typed argument.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hmrec.r6_search.context import SearchRun
from hmrec.r6_search.records import SOURCE_BASE, SOURCE_REFERENCE, SOURCE_UPDATE
from hmrec.r6_search.select import (
    NO_EPOCH,
    Comparison,
    MeasureKey,
    choose,
    compare,
    margin_of,
    pooled_values,
    qualifies,
    read_measures,
    read_table,
    same_source_values,
)
from hmrec.r6_search.settings import (
    BASELINE,
    ROLE_BASELINE,
    ROLE_COMBINATION,
    ROLE_DEFAULT,
    ROLE_MARGIN,
    ROLE_OPTION,
    ROLE_UPDATE_MARGIN,
    ROLE_UPDATE_OPTION,
    V1_BASE,
    V1_CHAIN,
    ChooseRule,
    R6SearchSettings,
    TrainingOption,
    combination_round,
    first_round,
    update_options,
)
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.recall_search.select import ConfigurationValues

QUALIFY_TABLE = "r6_base_qualify"
BASE_VALUES_TABLE = "r6_base_values"
BASE_SELECTION_TABLE = "r6_base_selection"
UPDATE_VALUES_TABLE = "r6_update_values"
UPDATE_SELECTION_TABLE = "r6_update_selection"
CHAIN_VALUES_TABLE = "r6_chain_values"
CHAIN_SELECTION_TABLE = "r6_chain_selection"
NO_UPDATE = "no_update"
V2_CHAIN = "v2_chain"
YES, NO = "yes", "no"

QUALIFY_COLUMNS = (
    "option", "best_epoch", "statistic", "reference", "difference", "relative", "weeks_higher",
    "qualifies", "margin",
)  # fmt: skip
SELECTION_COLUMNS = (
    "stage", "reference", "highest", "statistic", "reference_statistic", "difference",
    "relative", "weeks_higher", "margin", "min_relative", "min_weeks", "passes", "chosen",
)  # fmt: skip


def values_columns(folds: Sequence[str], alone_at: Sequence[int]) -> tuple[str, ...]:
    """The columns of a values table: one statistic per week and R6 alone at each quota."""
    return (
        "name", "source", "option", "role", "epoch", "statistic", *folds,
        *(f"alone_{quota}" for quota in alone_at), "new_article", "no_history",
        "rows_per_query", "unique_per_query", "difference", "relative", "weeks_higher",
    )  # fmt: skip


@dataclass(frozen=True)
class Named:
    """Values with what they are: their source, option, role and epoch."""

    source: str
    option: str
    role: str
    epoch: int
    values: ConfigurationValues


def compared(
    values: ConfigurationValues, reference: ConfigurationValues, margin: float, rule: ChooseRule
) -> Comparison:
    """The values against the stage's reference, by the stage's rule."""
    return compare(values, reference, margin, rule.min_relative, rule.min_weeks)


def values_row(
    settings: R6SearchSettings,
    folds: Sequence[str],
    item: Named,
    comparison: Comparison,
) -> dict[str, str]:
    """One row of a values table, compared with the stage's reference."""
    values = item.values
    alone = [values.alone[position] for position in settings.alone_positions()]
    return {
        "name": values.name,
        "source": item.source,
        "option": item.option,
        "role": item.role,
        "epoch": str(item.epoch),
        "statistic": repr(values.pooled),
        **dict(zip(folds, [repr(weekly) for weekly in values.weekly], strict=True)),
        **{f"alone_{q}": repr(a) for q, a in zip(settings.alone_at, alone, strict=True)},
        "new_article": repr(values.new_article),
        "no_history": repr(values.no_history),
        "rows_per_query": repr(values.rows_per_query),
        "unique_per_query": repr(values.unique_per_query),
        "difference": repr(comparison.difference),
        "relative": repr(comparison.relative),
        "weeks_higher": str(comparison.weeks_higher),
    }


def selection_row(
    stage: str,
    keys: tuple[str, str, str],
    comparison: Comparison,
    margin: float,
    rule: tuple[float, int],
) -> dict[str, str]:
    """One row of a selection table: (reference, highest, chosen) and the comparison."""
    reference, top, chosen = keys
    return {
        "stage": stage,
        "reference": reference,
        "highest": top,
        "statistic": repr(comparison.statistic),
        "reference_statistic": repr(comparison.reference),
        "difference": repr(comparison.difference),
        "relative": repr(comparison.relative),
        "weeks_higher": str(comparison.weeks_higher),
        "margin": repr(margin),
        "min_relative": repr(rule[0]),
        "min_weeks": str(rule[1]),
        "passes": YES if comparison.passes else NO,
        "chosen": chosen,
    }


def key_text(option: str, epoch: int) -> str:
    """(setting, epoch) as text, e.g. "history_50@3"."""
    return f"{option}@{epoch}"


def text_key(text: str) -> tuple[str, int]:
    """The inverse of key_text."""
    option, epoch = text.rsplit("@", 1)
    return option, int(epoch)


# ---------------------------------------------------------------- part B


def require(values: ConfigurationValues | None, what: str) -> ConfigurationValues:
    """The values, or an error naming what was not measured in every week."""
    if values is None:
        raise ValueError(f"{what} is not measured in every week yet")
    return values


def epoch_values(
    settings: R6SearchSettings,
    measures: Mapping[MeasureKey, Mapping[str, str]],
    option: str,
    epochs: int,
) -> dict[int, ConfigurationValues]:
    """A training's values at every epoch over the base weeks.

    Raises:
        ValueError: If an epoch is not measured in every week.
    """
    length = len(settings.ladder)
    return {
        epoch: require(
            same_source_values(measures, SOURCE_BASE, option, epoch, settings.folds, length),
            key_text(option, epoch),
        )
        for epoch in range(1, epochs + 1)
    }


def base_margin(
    settings: R6SearchSettings, measures: Mapping[MeasureKey, Mapping[str, str]], epochs: int
) -> float:
    """The margin of part B: the baseline's seeds at the reference epoch."""
    names = [
        option.name
        for option in first_round(settings)
        if option.role in (ROLE_BASELINE, ROLE_MARGIN)
    ]
    statistics = [
        epoch_values(settings, measures, name, epochs)[settings.reference_epoch].pooled
        for name in names
    ]
    return margin_of(statistics)


def qualify_rows(
    settings: R6SearchSettings, measures: Mapping[MeasureKey, Mapping[str, str]], epochs: int
) -> list[dict[str, str]]:
    """Round 1 of part B: per option its best epoch and whether it qualifies."""
    margin = base_margin(settings, measures, epochs)
    reference = epoch_values(settings, measures, BASELINE, epochs)[settings.reference_epoch]
    rows = []
    for option in first_round(settings):
        if option.role != ROLE_OPTION:
            continue
        by_epoch = epoch_values(settings, measures, option.name, epochs)
        epoch, comparison = qualifies(by_epoch, reference, margin, settings.qualify_min_weeks)
        rows.append({
            "option": option.name, "best_epoch": str(epoch),
            "statistic": repr(comparison.statistic), "reference": repr(comparison.reference),
            "difference": repr(comparison.difference), "relative": repr(comparison.relative),
            "weeks_higher": str(comparison.weeks_higher),
            "qualifies": YES if comparison.passes else NO, "margin": repr(margin),
        })  # fmt: skip
    return rows


def qualifiers_of(rows: Sequence[Mapping[str, str]]) -> list[tuple[str, float]]:
    """(option, statistic at its best epoch) of the qualifying options, from r6_base_qualify.csv."""
    return [(row["option"], float(row["statistic"])) for row in rows if row["qualifies"] == YES]


def all_trainings(run: SearchRun) -> list[TrainingOption]:
    """The trainings of part B: round 1, and the combination if round 1 called for one."""
    trainings = first_round(run.settings)
    qualify_file = run.paths.diagnosis_table_file(QUALIFY_TABLE)
    if qualify_file.exists():
        rows = read_table(qualify_file, QUALIFY_COLUMNS)
        trainings.extend(combination_round(run.settings, qualifiers_of(rows)))
    return trainings


def run_qualify(run: SearchRun, epochs: int) -> None:
    """Stage qualify (see the module docstring)."""
    measures = read_measures(run.paths, run.settings.folds)
    rows = qualify_rows(run.settings, measures, epochs)
    write_new_table(run.paths.diagnosis_table_file(QUALIFY_TABLE), QUALIFY_COLUMNS, rows)


def run_base(run: SearchRun, epochs: int) -> tuple[str, int]:
    """Stage base: the base of v2, and the values of every training of part B.

    Returns:
        The base's (setting, epoch).
    """
    settings = run.settings
    measures = read_measures(run.paths, settings.folds)
    rows = read_table(run.paths.diagnosis_table_file(QUALIFY_TABLE), QUALIFY_COLUMNS)
    margin = float(rows[0]["margin"]) if rows else base_margin(settings, measures, epochs)
    trainings = all_trainings(run)
    named: list[Named] = []
    candidates: dict[tuple[str, int], ConfigurationValues] = {}
    for option in trainings:
        for epoch, values in epoch_values(settings, measures, option.name, epochs).items():
            named.append(Named(SOURCE_BASE, option.name, option.role, epoch, values))
            if option.role in (ROLE_BASELINE, ROLE_OPTION, ROLE_COMBINATION):
                candidates[(option.name, epoch)] = values
    length = len(settings.ladder)
    v1_base = require(
        same_source_values(
            measures, SOURCE_REFERENCE, V1_BASE, settings.reference_epoch, settings.folds, length
        ),
        V1_BASE,
    )
    named.append(Named(SOURCE_REFERENCE, V1_BASE, "reference", settings.reference_epoch, v1_base))
    reference_key = (BASELINE, settings.reference_epoch)
    chosen, top, comparison = choose(candidates, reference_key, margin, settings.base_rule)
    reference = candidates[reference_key]
    columns = values_columns(settings.folds, settings.alone_at)
    value_rows = [
        values_row(
            settings,
            settings.folds,
            item,
            compared(item.values, reference, margin, settings.base_rule),
        )
        for item in named
    ]
    write_new_table(run.paths.diagnosis_table_file(BASE_VALUES_TABLE), columns, value_rows)
    rule = (settings.base_rule.min_relative, settings.base_rule.min_weeks)
    selection = selection_row(
        "base",
        (key_text(*reference_key), key_text(*top), key_text(*chosen)),
        comparison,
        margin,
        rule,
    )
    write_new_table(
        run.paths.diagnosis_table_file(BASE_SELECTION_TABLE), SELECTION_COLUMNS, [selection]
    )
    return chosen


def chosen_base(run: SearchRun) -> tuple[TrainingOption, int]:
    """The base of v2 from r6_base_selection.csv: its training and epoch."""
    rows = read_table(run.paths.diagnosis_table_file(BASE_SELECTION_TABLE), SELECTION_COLUMNS)
    name, epoch = text_key(rows[0]["chosen"])
    for option in all_trainings(run):
        if option.name == name:
            return option, epoch
    raise ValueError(f"the chosen base {name!r} is not a training of the search")


# ---------------------------------------------------------------- part C


def update_parts(settings: R6SearchSettings, name: str) -> list[MeasureKey]:
    """The measure keys of an update chain over the update weeks."""
    return [(fold, SOURCE_UPDATE, name, NO_EPOCH) for fold in settings.update_folds]


def run_update(run: SearchRun) -> str:
    """Stage update: the weekly update of the base on D2-D4.

    Returns:
        The chosen update option's name.
    """
    settings = run.settings
    measures = read_measures(run.paths, settings.folds)
    base, base_epoch = chosen_base(run)
    length = len(settings.ladder)
    named: list[Named] = []
    candidates: dict[tuple[str, int], ConfigurationValues] = {}
    margin_statistics = []
    default_name = ""
    for option in update_options(settings):
        values = require(
            pooled_values(measures, update_parts(settings, option.name), length, option.name),
            option.name,
        )
        named.append(Named(SOURCE_UPDATE, option.name, option.role, NO_EPOCH, values))
        if option.role in (ROLE_DEFAULT, ROLE_UPDATE_OPTION):
            candidates[(option.name, NO_EPOCH)] = values
        if option.role in (ROLE_DEFAULT, ROLE_UPDATE_MARGIN):
            margin_statistics.append(values.pooled)
        if option.role == ROLE_DEFAULT:
            default_name = option.name
    no_update = require(
        same_source_values(
            measures, SOURCE_BASE, base.name, base_epoch, settings.update_folds, length
        ),
        NO_UPDATE,
    )
    named.append(Named(SOURCE_BASE, NO_UPDATE, "reported", base_epoch, no_update))
    margin = margin_of(margin_statistics)
    reference_key = (default_name, NO_EPOCH)
    chosen, top, comparison = choose(candidates, reference_key, margin, settings.update_rule)
    reference = candidates[reference_key]
    folds = settings.update_folds
    value_rows = [
        values_row(
            settings, folds, item, compared(item.values, reference, margin, settings.update_rule)
        )
        for item in named
    ]
    columns = values_columns(folds, settings.alone_at)
    write_new_table(run.paths.diagnosis_table_file(UPDATE_VALUES_TABLE), columns, value_rows)
    rule = (settings.update_rule.min_relative, settings.update_rule.min_weeks)
    selection = selection_row("update", (default_name, top[0], chosen[0]), comparison, margin, rule)
    write_new_table(
        run.paths.diagnosis_table_file(UPDATE_SELECTION_TABLE), SELECTION_COLUMNS, [selection]
    )
    return chosen[0]


def chosen_update(run: SearchRun) -> str:
    """The chosen update option's name, from r6_update_selection.csv."""
    rows = read_table(run.paths.diagnosis_table_file(UPDATE_SELECTION_TABLE), SELECTION_COLUMNS)
    return rows[0]["chosen"]


# ---------------------------------------------------------------- part D


def chain_parts(run: SearchRun) -> list[MeasureKey]:
    """v2's R6 over the base weeks: the first by the base, the others by the chosen update."""
    base, base_epoch = chosen_base(run)
    update = chosen_update(run)
    first, *others = run.settings.folds
    if tuple(others) != run.settings.update_folds:
        raise ValueError(f"the update weeks {run.settings.update_folds} must follow {first}")
    parts: list[MeasureKey] = [(first, SOURCE_BASE, base.name, base_epoch)]
    parts.extend(update_parts(run.settings, update))
    return parts


def run_chain(run: SearchRun) -> bool:
    """Stage chain: v2's R6 against v1's R6 files over D1-D4.

    Returns:
        True if v2's R6 replaces v1's.
    """
    settings = run.settings
    measures = read_measures(run.paths, settings.folds)
    length = len(settings.ladder)
    v2 = require(pooled_values(measures, chain_parts(run), length, V2_CHAIN), V2_CHAIN)
    v1_parts = [(fold, SOURCE_REFERENCE, V1_CHAIN, NO_EPOCH) for fold in settings.folds]
    v1 = require(pooled_values(measures, v1_parts, length, V1_CHAIN), V1_CHAIN)
    base_rows = read_table(run.paths.diagnosis_table_file(BASE_SELECTION_TABLE), SELECTION_COLUMNS)
    update_rows = read_table(
        run.paths.diagnosis_table_file(UPDATE_SELECTION_TABLE), SELECTION_COLUMNS
    )
    # "More than the margin": the larger margin of parts B and C (configs/v2/r6_search.yaml).
    margin = max(float(base_rows[0]["margin"]), float(update_rows[0]["margin"]))
    comparison = compared(v2, v1, margin, settings.chain_rule)
    named = [
        Named(SOURCE_REFERENCE, V1_CHAIN, "reference", NO_EPOCH, v1),
        Named("chain", V2_CHAIN, "candidate", NO_EPOCH, v2),
    ]
    rows = [
        values_row(
            settings, settings.folds, item, compared(item.values, v1, margin, settings.chain_rule)
        )
        for item in named
    ]
    write_new_table(
        run.paths.diagnosis_table_file(CHAIN_VALUES_TABLE),
        values_columns(settings.folds, settings.alone_at),
        rows,
    )
    chosen = V2_CHAIN if comparison.passes else V1_CHAIN
    rule = (settings.chain_rule.min_relative, settings.chain_rule.min_weeks)
    selection = selection_row("chain", (V1_CHAIN, V2_CHAIN, chosen), comparison, margin, rule)
    write_new_table(
        run.paths.diagnosis_table_file(CHAIN_SELECTION_TABLE), SELECTION_COLUMNS, [selection]
    )
    return comparison.passes


# ---------------------------------------------------------------- the selected configurations


def r6_model_entry(
    base_rows: Sequence[Mapping[str, str]],
    update_rows: Sequence[Mapping[str, str]],
    chain_rows: Sequence[Mapping[str, str]],
) -> dict[str, str] | None:
    """What configs/v2/recall_selected.yaml says of R6's model, from the selection tables.

    Returns:
        The entry if v2's R6 replaces v1's; None if v1's R6 stays (nothing is written then).
    """
    if chain_rows[0]["chosen"] != V2_CHAIN:
        return None
    return {
        "status": "v2's R6 replaces v1's (v2-s2-m1)",
        "base": base_rows[0]["chosen"],
        "update": update_rows[0]["chosen"],
        "files": "search/{fold}/r6_twotower.v2.parquet of the stage-2 state",
        # Part D copies the model of each week and its vectors into the stage-2 state, and
        # generates R7's selected configuration again with these vectors
        # (hmrec.r6_search.part_d): the stage-2 state then holds everything v2's R6 needs.
        "model_files": (
            "search/{fold}/r6v2_model/ and search/{fold}/r6v2_vectors/ of the stage-2 state"
        ),
        "r7_files": "search/{fold}/<R7's selected configuration>.r6v2.parquet of the stage-2 state",
        "source": "results/v2_s2_m1/r6_chain_selection.csv",
    }
