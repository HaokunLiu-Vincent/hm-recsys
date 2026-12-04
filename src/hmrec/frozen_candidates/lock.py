"""The lock of v2's recall (v2-s2-m3, part B; docs/proposal.md §5.6).

configs/v2/recall.lock.yaml is written once on the laptop (scripts/v2_recall_lock.py) from part
A's tables and the user's choice of the budget, and never replaced (the user's decision 4: the
lock is a file). It names:

    the union      the chosen budget's row (the twelve-channel curve, or the proposed union
                   without the failed channels): its step, candidates per query, union recall
                   and RRF Recall@300
    each channel   its quota, and where its configuration comes from:
                     R1-R5    v1's lock (configs/locks/channels.lock.yaml, its sha256), only
                              the quota changed
                     R7-R11   the selected configuration (configs/v2/recall_selected.yaml)
                     R6, R12  the base model, the model that predicts D4 (where the chain of
                              part C starts) with their sha256, and the update setting
    the source     the tables, the commit of the job that wrote them, the date of the choice

After the lock nothing of recall is selected again; part C reads only the lock.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hmrec.locks import file_sha256

V1_CHANNELS = ("r1_popularity", "r2_repurchase", "r3_sibling", "r4_itemcf", "r5_wals")
NEW_CHANNELS = (
    "r7_coldstart", "r8_category_pop", "r9_content_active", "r10_transition", "r11_trending",
)  # fmt: skip
R6, R12 = "r6_twotower", "r12_sequential"
CHAINS = {"r6": R6, "r12": R12}
HEADER = (
    "# The lock of v2's recall (v2-s2-m3, part B; docs/proposal.md §5.6).\n"
    "# Written once by scripts/v2_recall_lock.py from part A's tables and the user's choice of\n"
    "# the budget; never edited or replaced. Nothing of recall is selected again after it.\n"
)


@dataclass(frozen=True)
class ChainModel:
    """A chain's start in the stage-2 state and its weekly update.

    Attributes:
        chain: "r6" or "r12".
        base: The base, e.g. "history_50@2".
        base_file: The base's checkpoint, its path in the state (it holds the model's identity:
            the codes of the tables it was trained with).
        base_sha256: Its sha256.
        start_file: The model that predicts D4 (trained through D3), its path in the state.
        start_sha256: Its sha256.
        update: The update setting (name, learning_rate, epochs, seed).
    """

    chain: str
    base: str
    base_file: str
    base_sha256: str
    start_file: str
    start_sha256: str
    update: Mapping[str, Any]


@dataclass(frozen=True)
class RecallLock:
    """configs/v2/recall.lock.yaml as read.

    Attributes:
        budget: The chosen budget.
        quotas: Channel -> its quota, for the channels of the union only.
        configs: Channel -> its configuration (R7-R11: the selected one; R1-R5: empty, v1's
            lock gives it).
        chains: "r6" / "r12" -> its ChainModel.
        stage2_state: Where the chains start.
        entries: Channel -> its whole entry as written (e.g. v1's lock file and sha256).
    """

    budget: int
    quotas: Mapping[str, int]
    configs: Mapping[str, Mapping[str, Any]]
    chains: Mapping[str, ChainModel]
    stage2_state: str
    entries: Mapping[str, Mapping[str, Any]]


def v1_entry(quota: int, lock_file: str, lock_sha256: str) -> dict[str, Any]:
    """A v1 channel's entry: v1's locked configuration with only the quota changed."""
    return {"quota": quota, "configuration": "v1's lock, only the quota changed",
            "lock_file": lock_file, "lock_sha256": lock_sha256}  # fmt: skip


def new_entry(quota: int, selected: Mapping[str, Any], union_file: str) -> dict[str, Any]:
    """An entry of R7-R11: the selected configuration with the locked quota.

    Args:
        quota: The locked quota.
        selected: recall_selected.yaml's entry of the channel ("selected", "config").
        union_file: The file part A measured (configs/v2/union_search.yaml), e.g. R7 with v2's
            R6 vectors.
    """
    config = {**selected["config"], "quota": quota}
    return {"quota": quota, "configuration": selected["selected"], "union_file": union_file,
            "config": config}  # fmt: skip


def vector_entry(quota: int, union_file: str, model: Mapping[str, Any]) -> dict[str, Any]:
    """An entry of R6 or R12: scored from the chain's vectors on A(a) at the locked quota."""
    return {
        "quota": quota, "configuration": "the chain's vectors of the week on A(a)",
        "union_file": union_file, "config": {"pool": "active"}, "model": dict(model),
    }  # fmt: skip


MEASURE_FIELDS = {
    "candidates_per_query": "candidates", "union_recall": "recall", "zero_hit_share": "zero_hit",
    "rrf_recall_at_300": "rrf_recall", "new_article_recall": "new_article",
    "no_history_recall": "no_history",
}  # fmt: skip


def union_from_row(
    row: Mapping[str, str], channels: Sequence[str], form: str
) -> tuple[dict[str, int], dict[str, Any]]:
    """(the quotas above 0 in the channels' order, the union fields) of a row of part A.

    Args:
        row: A row of union_budgets.csv (form "curve") or union_proposed.csv ("proposed").
        channels: The channels in the order of configs/v2/union_search.yaml.
        form: "curve" (the twelve-channel curve at the budget) or "proposed" (without the
            channels that failed their rule).

    Raises:
        ValueError: For another form, or a row without any quota.
    """
    if form not in ("curve", "proposed"):
        raise ValueError(f"the union is the curve or the proposed union, got {form!r}")
    quotas = {name: int(row[f"q_{name}"]) for name in channels if int(row[f"q_{name}"]) > 0}
    if not quotas:
        raise ValueError("the row holds no channel")
    dropped = row["dropped"].split() if form == "proposed" else []
    union: dict[str, Any] = {"budget": int(row["budget"]), "form": form, "dropped": dropped,
                             "step": int(row["step"])}  # fmt: skip
    for field, column in MEASURE_FIELDS.items():
        union[field] = float(row[column])
    return quotas, union


def update_fields(name: str, learning_rate: float, epochs: int, seed: int) -> dict[str, Any]:
    """A chain's update as the lock names it (the chain job checks it against its search)."""
    return {"name": name, "learning_rate": learning_rate, "epochs": epochs, "seed": seed}


def chain_entry(
    base: str, update: Mapping[str, Any], models: Mapping[str, tuple[str, Mapping[str, Any]]]
) -> dict[str, Any]:
    """A chain's lock entry from its base, its update and its kept model folders.

    Args:
        base: The base, e.g. "history_50@2".
        update: update_fields of the selected update.
        models: "base" and "start" -> (the folder's path in the stage-2 state, e.g.
            "search/D4/r6v2_model", the folder's record with its "files").

    Raises:
        ValueError: If a record does not hold exactly one model file.
    """
    files = {}
    for key, (folder, record) in models.items():
        if len(record["files"]) != 1:
            raise ValueError(f"the {key} record must hold one model file: {record['files']}")
        name, sha256 = next(iter(record["files"].items()))
        files[key] = (f"{folder}/{name}", sha256)
    return {
        "base": base, "base_file": files["base"][0], "base_sha256": files["base"][1],
        "start_file": files["start"][0], "start_sha256": files["start"][1],
        "start_predicts": "D4", "update": dict(update),
    }  # fmt: skip


def lock_document(
    union: Mapping[str, Any],
    channels: Mapping[str, Mapping[str, Any]],
    source: Mapping[str, Any],
) -> dict[str, Any]:
    """The lock's content (see the module docstring).

    Args:
        union: budget, step, candidates_per_query, union_recall, rrf_recall, dropped.
        channels: Channel -> its entry (quota and configuration or model).
        source: tables, commit, chosen_on, stage2_state.
    """
    return {"milestone": "v2-s2-m3", "union": dict(union), "channels": dict(channels),
            "source": dict(source)}  # fmt: skip


def write_lock(path: Path, document: Mapping[str, Any]) -> str:
    """Write the lock once; returns its sha256.

    Raises:
        FileExistsError: If the lock exists (it is never replaced).
    """
    if path.exists():
        raise FileExistsError(f"{path} exists; the lock is written once")
    path.write_text(HEADER + yaml.safe_dump(dict(document), sort_keys=False), encoding="utf-8")
    return file_sha256(path)


def load_recall_lock(path: Path) -> RecallLock:
    """Read configs/v2/recall.lock.yaml.

    Raises:
        ValueError: If a channel has no positive quota or is not a channel of the union.
        KeyError: If R6 or R12 is in the union without its model.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    channels = raw["channels"]
    unknown = set(channels) - {*V1_CHANNELS, *NEW_CHANNELS, R6, R12}
    if unknown:
        raise ValueError(f"not channels of the union: {sorted(unknown)}")
    quotas = {name: int(entry["quota"]) for name, entry in channels.items()}
    if any(quota <= 0 for quota in quotas.values()):
        raise ValueError("every channel of the locked union has a positive quota")
    chains = {}
    for chain, channel in CHAINS.items():
        if channel in channels:
            model = channels[channel]["model"]
            chains[chain] = ChainModel(
                chain=chain, base=model["base"], base_file=model["base_file"],
                base_sha256=model["base_sha256"], start_file=model["start_file"],
                start_sha256=model["start_sha256"], update=model["update"],
            )  # fmt: skip
    configs = {name: dict(entry.get("config", {})) for name, entry in channels.items()}
    return RecallLock(
        budget=int(raw["union"]["budget"]),
        quotas=quotas,
        configs=configs,
        chains=chains,
        stage2_state=str(raw["source"]["stage2_state"]),
        entries={name: dict(entry) for name, entry in channels.items()},
    )
