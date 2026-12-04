"""The lock's content from part A's tables and the user's choice (v2-s2-m3, part B).

docs/proposal.md §5.6. scripts/v2_recall_lock.py calls lock_from_tables on the laptop, after the
user chose the budget and the form of the union (the twelve-channel curve, or the proposed union
without the channels that failed their rule). Everything it reads is committed:

    results/v2_s2_m3/union_budgets.csv or union_proposed.csv   the chosen row
    configs/v2/union_search.yaml          the channels' order and the files part A measured
    configs/v2/recall_selected.yaml       R7-R11's configurations; R6's and R12's base and update
    configs/v2/r6_search.yaml, r12_search.yaml   the updates' learning rate, epochs and seed
    results/v2_s2_m1/ and v2_s2_m2/state_records/   the records of the chains' kept models
    configs/locks/channels.lock.yaml      v1's lock of R1-R5 (its sha256)

This module imports neither polars, torch nor lightgbm.
"""

import json
from collections.abc import Mapping
from typing import Any

import yaml

from hmrec.csv_records import read_rows
from hmrec.frozen_candidates.lock import (
    CHAINS,
    NEW_CHANNELS,
    V1_CHANNELS,
    chain_entry,
    lock_document,
    new_entry,
    union_from_row,
    update_fields,
    v1_entry,
    vector_entry,
)
from hmrec.frozen_candidates.settings import load_frozen_settings
from hmrec.locks import file_sha256
from hmrec.paths import ProjectPaths
from hmrec.r6_search.settings import UpdateOption, load_r6_search_settings
from hmrec.r6_search.settings import find_update as find_r6_update
from hmrec.r12_search.settings import find_update as find_r12_update
from hmrec.r12_search.settings import load_r12_search_settings
from hmrec.union_search.settings import UnionSettings, load_union_settings

RECORDS = "v2_s2_m3"
TABLES = {"curve": "union_budgets", "proposed": "union_proposed"}
R6_SELECTED, R12_SELECTED = "r6_twotower", "r12_sequential"


def chosen_row(paths: ProjectPaths, budget: int, form: str) -> Mapping[str, str]:
    """The row of the chosen budget in part A's table of the form.

    Raises:
        ValueError: If the table has not exactly one row of that budget.
    """
    table = paths.v2_table_file(RECORDS, TABLES[form])
    with table.open(newline="", encoding="utf-8") as handle:
        header = handle.readline().strip().split(",")
    rows = [row for row in read_rows(table, header) if int(row["budget"]) == budget]
    if len(rows) != 1:
        raise ValueError(f"{table} has {len(rows)} rows of budget {budget}, expected 1")
    return rows[0]


def update_of(option: UpdateOption) -> dict[str, Any]:
    """The lock's fields of an update option."""
    return update_fields(option.name, option.learning_rate, option.epochs, option.seed)


def chain_model(
    paths: ProjectPaths, chain: str, base: str, update: Mapping[str, Any], state: str
) -> dict[str, Any]:
    """A chain's model entry from the copies of its kept models' records."""
    records = load_frozen_settings(paths.frozen_candidates_config_file).chain_records[chain]
    models = {}
    for key, folder in (("base", records.base), ("start", records.start)):
        copy = paths.v2_state_record_copy(records.milestone, state, folder)
        models[key] = (folder, json.loads(copy.read_text(encoding="utf-8")))
    return chain_entry(base, update, models)


def chain_models(paths: ProjectPaths, selected: Mapping[str, Any], state: str) -> dict[str, Any]:
    """R6's and R12's model entries (their base and update as recall_selected.yaml names them)."""
    r6 = selected[R6_SELECTED]["model"]
    r6_update = find_r6_update(load_r6_search_settings(paths.r6_search_config_file), r6["update"])
    r12 = selected[R12_SELECTED]
    r12_update = find_r12_update(
        load_r12_search_settings(paths.r12_search_config_file), r12["update"]
    )
    return {
        "r6": chain_model(paths, "r6", r6["base"], update_of(r6_update), state),
        "r12": chain_model(paths, "r12", r12["base"], update_of(r12_update), state),
    }


def channel_entries(
    paths: ProjectPaths, quotas: Mapping[str, int], union: UnionSettings
) -> dict[str, Any]:
    """Every channel of the union with its quota and its configuration or model."""
    selected = yaml.safe_load(paths.recall_selected_file.read_text(encoding="utf-8"))["channels"]
    state = union.stage2_state.split("/")[-1]
    models = chain_models(paths, selected, state)
    files = {channel.channel: channel.name for channel in union.channels}
    lock_file = paths.channels_lock_file
    entries: dict[str, Any] = {}
    for channel, quota in quotas.items():
        if channel in V1_CHANNELS:
            relative = str(lock_file.relative_to(paths.project_root))
            entries[channel] = v1_entry(quota, relative, file_sha256(lock_file))
        elif channel in NEW_CHANNELS:
            entries[channel] = new_entry(quota, selected[channel], files[channel])
        else:
            chain = next(name for name, full in CHAINS.items() if full == channel)
            entries[channel] = vector_entry(quota, files[channel], models[chain])
    return entries


def lock_from_tables(
    paths: ProjectPaths, choice: tuple[int, str, str], commit: str
) -> dict[str, Any]:
    """The lock's content (choice: the budget, the form, the date of the user's choice)."""
    budget, form, chosen_on = choice
    union_settings = load_union_settings(paths.union_search_config_file)
    row = chosen_row(paths, budget, form)
    quotas, union = union_from_row(row, union_settings.channel_names, form)
    table = paths.v2_table_file(RECORDS, TABLES[form])
    source = {
        "table": str(table.relative_to(paths.project_root)), "table_sha256": file_sha256(table),
        "commit": commit, "chosen_on": chosen_on, "stage2_state": union_settings.stage2_state,
    }  # fmt: skip
    return lock_document(union, channel_entries(paths, quotas, union_settings), source)
