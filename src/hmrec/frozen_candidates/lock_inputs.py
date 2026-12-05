"""The lock's content from part A's tables and the user's choice (v2-s2-m3, part B).

docs/proposal.md §5.6. scripts/v2_recall_lock.py calls lock_from_tables on the laptop, after the
user chose the budget and the form of the union (the twelve-channel curve, or the proposed union
without the channels that failed their rule) from the tables of part A's second run (a uniform
ceiling of 1,500 rows per query, the user's redesign of 2026-12-05). Everything it reads is
committed:

    results/v2_s2_m3/ceiling_budgets.csv or ceiling_proposed.csv   the chosen row, and the rows
                                          of every budget up to it (the nested depths)
    configs/v2/union_ceiling.yaml         the channels' order, the second run's state (where the
                                          D weeks' files are) and the stage-2 state
    configs/v2/recall_selected.yaml       R7-R12's configurations; R6's and R12's base and update
    configs/v2/r6_search.yaml, r12_search.yaml   the updates' learning rate, epochs and seed
    results/v2_s2_m1/ and v2_s2_m2/state_records/   the records of the chains' kept models
    configs/locks/channels.lock.yaml      v1's lock of R1-R5 (its sha256)

This module imports neither polars, torch nor lightgbm.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml

from hmrec.csv_records import read_rows
from hmrec.frozen_candidates.lock import (
    CHAINS,
    NEW_CHANNELS,
    R12,
    V1_CHANNELS,
    chain_entry,
    depth_entries,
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
from hmrec.union_search.ceiling_settings import CeilingSettings, load_ceiling_settings

RECORDS = "v2_s2_m3"
TABLES = {"curve": "ceiling_budgets", "proposed": "ceiling_proposed"}
R6_SELECTED, R12_SELECTED = "r6_twotower", "r12_sequential"


@dataclass(frozen=True)
class Choice:
    """The user's choice.

    Attributes:
        budget: The chosen budget, e.g. 1500.
        form: "curve" or "proposed".
        chosen_on: The date of the choice, e.g. "2026-12-06".
        decision: Where the decision is written, e.g. "docs/decisions.md, 2026-12-06, ...".
    """

    budget: int
    form: str
    chosen_on: str
    decision: str


def table_rows(paths: ProjectPaths, form: str) -> list[dict[str, str]]:
    """Every row of part A's table of the form."""
    table = paths.v2_table_file(RECORDS, TABLES[form])
    with table.open(newline="", encoding="utf-8") as handle:
        header = handle.readline().strip().split(",")
    return read_rows(table, header)


def chosen_rows(
    paths: ProjectPaths, choice: Choice
) -> tuple[Mapping[str, str], list[Mapping[str, str]]]:
    """(the chosen budget's row, the rows of every budget up to it) of the form's table.

    Raises:
        ValueError: If the table has not exactly one row of the chosen budget.
    """
    rows = table_rows(paths, choice.form)
    chosen = [row for row in rows if int(row["budget"]) == choice.budget]
    if len(chosen) != 1:
        raise ValueError(f"{len(chosen)} rows of budget {choice.budget}, expected 1")
    return chosen[0], [row for row in rows if int(row["budget"]) <= choice.budget]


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


def d_week_files(ceiling: CeilingSettings, channel: str) -> str:
    """Where part A's second run wrote the channel's D weeks at the ceiling."""
    return f"{ceiling.state}: ceiling/{{fold}}/{channel}/ ({ceiling.ceiling} rows per query)"


def v1_lock_fields(paths: ProjectPaths) -> tuple[str, str]:
    """(v1's channel lock as a repository path, its sha256)."""
    lock_file = paths.channels_lock_file
    return str(lock_file.relative_to(paths.project_root)), file_sha256(lock_file)


def chain_of(channel: str) -> str:
    """The chain of R6 or R12 ("r6", "r12")."""
    return next(name for name, full in CHAINS.items() if full == channel)


def channel_entries(
    paths: ProjectPaths,
    quotas: Mapping[str, int],
    sources: tuple[CeilingSettings, Mapping[str, Any], Mapping[str, Any]],
) -> dict[str, Any]:
    """Every channel of the union with its quota and its configuration or model.

    Args:
        paths: The repository.
        quotas: Channel -> its locked quota.
        sources: (the second run's settings, recall_selected.yaml's channels, the chains'
            model entries).
    """
    ceiling, selected, models = sources
    lock_file, lock_sha256 = v1_lock_fields(paths)
    entries: dict[str, Any] = {}
    for channel, quota in quotas.items():
        files = d_week_files(ceiling, channel)
        if channel in V1_CHANNELS:
            entries[channel] = {**v1_entry(quota, lock_file, lock_sha256), "d_week_files": files}
        elif channel in NEW_CHANNELS:
            entries[channel] = new_entry(quota, selected[channel], files)
        else:
            entries[channel] = vector_entry(quota, files, models[chain_of(channel)])
    return entries


def outside_entries(
    paths: ProjectPaths,
    outside: Sequence[str],
    sources: tuple[CeilingSettings, Mapping[str, Any], Mapping[str, Any]],
) -> dict[str, Any]:
    """The channels outside the union: their configurations (R12 with its chain), no quota.

    They are not candidate sources; the lock keeps them for stage 3's decision on feature
    sources (the user's choice of 2026-12-06). Their D weeks are in the second run's state at
    the ceiling.
    """
    ceiling, selected, models = sources
    lock_file, lock_sha256 = v1_lock_fields(paths)
    entries: dict[str, Any] = {}
    for channel in outside:
        files = d_week_files(ceiling, channel)
        if channel in V1_CHANNELS:
            entries[channel] = {"configuration": "v1's lock", "lock_file": lock_file,
                                "lock_sha256": lock_sha256, "d_week_files": files}  # fmt: skip
        elif channel in NEW_CHANNELS:
            config = {key: value for key, value in selected[channel]["config"].items()
                      if key != "quota"}  # fmt: skip
            entries[channel] = {"configuration": selected[channel]["selected"],
                                "config": config, "d_week_files": files}  # fmt: skip
        elif channel == R12:
            entries[channel] = {
                "configuration": f"{selected[R12]['base']} with the update "
                f"{selected[R12]['update']}: the chain's vectors of the week on A(a)",
                "config": dict(selected[R12]["config"]), "model": models["r12"],
                "d_week_files": files,
            }  # fmt: skip
        else:
            raise ValueError(f"{channel} cannot be outside the union")
    return entries


def lock_from_tables(paths: ProjectPaths, choice: Choice, commit: str) -> dict[str, Any]:
    """The lock's content (see the module docstring)."""
    ceiling = load_ceiling_settings(paths.union_ceiling_config_file)
    row, depth_rows = chosen_rows(paths, choice)
    quotas, union = union_from_row(row, ceiling.channel_names, choice.form)
    depths = depth_entries(depth_rows, ceiling.channel_names)
    selected = yaml.safe_load(paths.recall_selected_file.read_text(encoding="utf-8"))["channels"]
    models = chain_models(paths, selected, ceiling.stage2_state.split("/")[-1])
    sources = (ceiling, selected, models)
    outside = [name for name in ceiling.channel_names if name not in quotas]
    table = paths.v2_table_file(RECORDS, TABLES[choice.form])
    source = {
        "table": str(table.relative_to(paths.project_root)), "table_sha256": file_sha256(table),
        "commit": commit, "chosen_on": choice.chosen_on, "decision": choice.decision,
        "stage2_state": ceiling.stage2_state, "ceiling_state": ceiling.state,
    }  # fmt: skip
    return lock_document(
        union, channel_entries(paths, quotas, sources), source, depths,
        outside_entries(paths, outside, sources),
    )  # fmt: skip
