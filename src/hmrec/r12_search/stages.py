"""The stages of the selection of the search of R12 and their tables (v2-s2-m2).

docs/proposal.md §5.5. A small CPU job (scripts/v2_r12_select.py --stage NAME) runs one
stage after the week jobs measured what it needs; it reads the measure rows of the weeks
(no label) and writes its tables once into {state}/results/:

    base     part B: the margin of the default's three seeds at the reference epoch, and
             the base of R12 among the six options at every epoch; the values of every
             training and of v2's R6     -> r12_base_values.csv, r12_base_selection.csv
    update   part C: the weekly update on D2-D4 from the base; "no update" reported
                                         -> r12_update_values.csv, r12_update_selection.csv
    chain    the selected chain (D1 by the base, D2-D4 by the update) next to the base
             alone on D1-D4; it selects nothing          -> r12_chain_values.csv

A later job reads what an earlier stage chose from these tables, never from a hand-typed
argument. The rules and the selection rows are those of the search of R6, by import.

This module imports neither polars, torch nor lightgbm.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hmrec.r6_search.records import SOURCE_BASE, SOURCE_REFERENCE, SOURCE_UPDATE
from hmrec.r6_search.select import NO_EPOCH, Comparison, choose, compare, margin_of, read_table
from hmrec.r6_search.settings import (
    ROLE_DEFAULT,
    ROLE_MARGIN,
    ROLE_OPTION,
    ROLE_UPDATE_MARGIN,
    ROLE_UPDATE_OPTION,
    ChooseRule,
)
from hmrec.r6_search.stages import SELECTION_COLUMNS, key_text, selection_row, text_key
from hmrec.r12_search.context import R12Run
from hmrec.r12_search.select import (
    MeasureKey,
    R12Values,
    pooled_values,
    read_measures,
    same_source_values,
)
from hmrec.r12_search.settings import (
    R6_V2,
    BaseTraining,
    R12SearchSettings,
    base_trainings,
    default_name,
    find_training,
    find_update,
    update_options,
)
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.recall_search.select import ConfigurationValues

BASE_VALUES_TABLE = "r12_base_values"
BASE_SELECTION_TABLE = "r12_base_selection"
UPDATE_VALUES_TABLE = "r12_update_values"
UPDATE_SELECTION_TABLE = "r12_update_selection"
CHAIN_VALUES_TABLE = "r12_chain_values"
NO_UPDATE = "no_update"
R12_CHAIN = "r12_chain"
BASE_ALONE = "r12_base_alone"


def values_columns(folds: Sequence[str], alone_at: Sequence[int]) -> tuple[str, ...]:
    """The columns of a values table: one statistic per week, R12 alone at each quota."""
    return (
        "name", "source", "option", "role", "epoch", "statistic", *folds,
        *(f"alone_{quota}" for quota in alone_at), "r6_share", "new_article", "no_history",
        "rows_per_query", "unique_per_query", "difference", "relative", "weeks_higher",
    )  # fmt: skip


@dataclass(frozen=True)
class Named:
    """Values with what they are: their source, option, role and epoch."""

    source: str
    option: str
    role: str
    epoch: int
    values: R12Values


def values_row(
    settings: R12SearchSettings, folds: Sequence[str], item: Named, comparison: Comparison
) -> dict[str, str]:
    """One row of a values table, compared with the stage's reference."""
    values = item.values.values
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
        "r6_share": repr(item.values.r6_share),
        "new_article": repr(values.new_article),
        "no_history": repr(values.no_history),
        "rows_per_query": repr(values.rows_per_query),
        "unique_per_query": repr(values.unique_per_query),
        "difference": repr(comparison.difference),
        "relative": repr(comparison.relative),
        "weeks_higher": str(comparison.weeks_higher),
    }


def compared(
    values: ConfigurationValues, reference: ConfigurationValues, margin: float, rule: ChooseRule
) -> Comparison:
    """The values against the stage's reference, by the stage's rule."""
    return compare(values, reference, margin, rule.min_relative, rule.min_weeks)


def require(values: R12Values | None, what: str) -> R12Values:
    """The values, or an error naming what was not measured in every week."""
    if values is None:
        raise ValueError(f"{what} is not measured in every week yet")
    return values


def write_values(
    run: R12Run, table: str, folds: Sequence[str], rows: list[tuple[Named, Comparison]]
) -> None:
    """A values table, written once."""
    settings = run.settings
    columns = values_columns(folds, settings.alone_at)
    lines = [values_row(settings, folds, item, comparison) for item, comparison in rows]
    write_new_table(run.paths.diagnosis_table_file(table), columns, lines)


def write_selection(run: R12Run, table: str, row: dict[str, str]) -> None:
    """A selection table of one row, written once."""
    write_new_table(run.paths.diagnosis_table_file(table), SELECTION_COLUMNS, [row])


# ---------------------------------------------------------------- part B


def training_values(
    run: R12Run, measures: Mapping[MeasureKey, Mapping[str, str]], training: BaseTraining
) -> dict[int, R12Values]:
    """A training's values at every epoch over the base weeks.

    Raises:
        ValueError: If an epoch is not measured in every week.
    """
    settings = run.settings
    length = len(settings.ladder)
    return {
        epoch: require(
            same_source_values(
                measures, (SOURCE_BASE, training.name, epoch), settings.folds, length
            ),
            key_text(training.name, epoch),
        )
        for epoch in range(1, settings.epochs + 1)
    }


def run_base(run: R12Run) -> tuple[str, int]:
    """Stage base (see the module docstring); returns the base's (option, epoch)."""
    settings = run.settings
    measures = read_measures(run.paths, settings.folds)
    named: list[Named] = []
    candidates: dict[tuple[str, int], ConfigurationValues] = {}
    margin_statistics = []
    for training in base_trainings(settings):
        for epoch, values in training_values(run, measures, training).items():
            named.append(Named(SOURCE_BASE, training.name, training.role, epoch, values))
            if training.role in (ROLE_DEFAULT, ROLE_OPTION):
                candidates[(training.name, epoch)] = values.values
            if training.role in (ROLE_DEFAULT, ROLE_MARGIN) and epoch == settings.reference_epoch:
                margin_statistics.append(values.values.pooled)
    r6 = require(
        same_source_values(
            measures, (SOURCE_REFERENCE, R6_V2, NO_EPOCH), settings.folds, len(settings.ladder)
        ),
        R6_V2,
    )
    named.append(Named(SOURCE_REFERENCE, R6_V2, "reference", NO_EPOCH, r6))
    margin = margin_of(margin_statistics)
    reference_key = (default_name(settings), settings.reference_epoch)
    chosen, top, comparison = choose(candidates, reference_key, margin, settings.base_rule)
    reference = candidates[reference_key]
    rows = [
        (item, compared(item.values.values, reference, margin, settings.base_rule))
        for item in named
    ]
    write_values(run, BASE_VALUES_TABLE, settings.folds, rows)
    rule = (settings.base_rule.min_relative, settings.base_rule.min_weeks)
    keys = (key_text(*reference_key), key_text(*top), key_text(*chosen))
    write_selection(
        run, BASE_SELECTION_TABLE, selection_row("base", keys, comparison, margin, rule)
    )
    return chosen


def chosen_base(run: R12Run) -> tuple[BaseTraining, int]:
    """The base of R12 from r12_base_selection.csv: its training and epoch."""
    rows = read_table(run.paths.diagnosis_table_file(BASE_SELECTION_TABLE), SELECTION_COLUMNS)
    name, epoch = text_key(rows[0]["chosen"])
    return find_training(run.settings, name), epoch


# ---------------------------------------------------------------- part C


def update_parts(settings: R12SearchSettings, name: str) -> list[MeasureKey]:
    """The measure keys of an update chain over the update weeks."""
    return [(fold, SOURCE_UPDATE, name, NO_EPOCH) for fold in settings.update_folds]


def run_update(run: R12Run) -> str:
    """Stage update (see the module docstring); returns the chosen update option's name."""
    settings = run.settings
    measures = read_measures(run.paths, settings.folds)
    base, base_epoch = chosen_base(run)
    length = len(settings.ladder)
    named: list[Named] = []
    candidates: dict[tuple[str, int], ConfigurationValues] = {}
    margin_statistics = []
    default = update_options(settings)[0].name
    for option in update_options(settings):
        values = require(
            pooled_values(measures, update_parts(settings, option.name), length, option.name),
            option.name,
        )
        named.append(Named(SOURCE_UPDATE, option.name, option.role, NO_EPOCH, values))
        if option.role in (ROLE_DEFAULT, ROLE_UPDATE_OPTION):
            candidates[(option.name, NO_EPOCH)] = values.values
        if option.role in (ROLE_DEFAULT, ROLE_UPDATE_MARGIN):
            margin_statistics.append(values.values.pooled)
    no_update = require(
        same_source_values(
            measures, (SOURCE_BASE, base.name, base_epoch), settings.update_folds, length
        ),
        NO_UPDATE,
    )
    named.append(Named(SOURCE_BASE, NO_UPDATE, "reported", base_epoch, no_update))
    margin = margin_of(margin_statistics)
    reference_key = (default, NO_EPOCH)
    chosen, top, comparison = choose(candidates, reference_key, margin, settings.update_rule)
    reference = candidates[reference_key]
    rows = [
        (item, compared(item.values.values, reference, margin, settings.update_rule))
        for item in named
    ]
    write_values(run, UPDATE_VALUES_TABLE, settings.update_folds, rows)
    rule = (settings.update_rule.min_relative, settings.update_rule.min_weeks)
    row = selection_row("update", (default, top[0], chosen[0]), comparison, margin, rule)
    write_selection(run, UPDATE_SELECTION_TABLE, row)
    return chosen[0]


def chosen_update(run: R12Run) -> str:
    """The chosen update option's name, from r12_update_selection.csv."""
    rows = read_table(run.paths.diagnosis_table_file(UPDATE_SELECTION_TABLE), SELECTION_COLUMNS)
    return rows[0]["chosen"]


# ---------------------------------------------------------------- the selected chain


def chain_parts(run: R12Run) -> list[MeasureKey]:
    """R12 over the base weeks: the first by the base, the others by the chosen update."""
    base, base_epoch = chosen_base(run)
    first = run.settings.folds[0]
    return [
        (first, SOURCE_BASE, base.name, base_epoch),
        *update_parts(run.settings, chosen_update(run)),
    ]


def run_chain(run: R12Run) -> None:
    """Stage chain: the selected chain next to the base alone over D1-D4 (selects nothing)."""
    settings = run.settings
    measures = read_measures(run.paths, settings.folds)
    length = len(settings.ladder)
    base, base_epoch = chosen_base(run)
    chain = require(pooled_values(measures, chain_parts(run), length, R12_CHAIN), R12_CHAIN)
    alone = require(
        same_source_values(measures, (SOURCE_BASE, base.name, base_epoch), settings.folds, length),
        BASE_ALONE,
    )
    named = [
        Named("chain", R12_CHAIN, "selected", NO_EPOCH, chain),
        Named(SOURCE_BASE, BASE_ALONE, "reported", base_epoch, alone),
    ]
    # Reported only: the differences are to the base alone, with no rule.
    rows = [(item, compare(item.values.values, alone.values, 0.0, -math.inf, 0)) for item in named]
    write_values(run, CHAIN_VALUES_TABLE, settings.folds, rows)


# ---------------------------------------------------------------- the selected configurations


def r12_entry(
    settings: R12SearchSettings,
    base_rows: Sequence[Mapping[str, str]],
    update_rows: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    """What configs/v2/recall_selected.yaml says of R12, from the two selection tables."""
    base_name, base_epoch = text_key(base_rows[0]["chosen"])
    base = find_training(settings, base_name)
    update = find_update(settings, update_rows[0]["chosen"])
    return {
        "status": "searched in v2-s2-m2; whether it enters the union is decided in v2-s2-m3",
        "base": base_rows[0]["chosen"],
        "update": update.name,
        "config": {
            "architecture": base.architecture,
            "history_length": base.history_length,
            "base_epoch": base_epoch,
            "base_seed": base.seed,
            "update_learning_rate": update.learning_rate,
            "update_epochs": update.epochs,
            "update_replay": settings.update_replay,
            "update_seed": update.seed,
            "max_cutoff": settings.ladder_max,
        },
        "files": "search/{fold}/r12_sequential.parquet of the stage-2 state",
        "model_files": (
            "search/{fold}/r12_model/ and search/{fold}/r12_vectors/ of the stage-2 state"
        ),
        "source": "results/v2_s2_m2/r12_base_selection.csv, r12_update_selection.csv",
    }
