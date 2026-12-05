"""The lock of v2's recall (v2-s2-m3, part B; docs/proposal.md §5.6).

configs/v2/recall.lock.yaml is written once on the laptop (scripts/v2_recall_lock.py) from part
A's tables and the user's choice of the budget, and never replaced (the user's decision 4: the
lock is a file). It names:

    the union      the chosen budget's row (the twelve-channel curve, or the proposed union
                   without the failed channels): its step, candidates per query, union recall,
                   zero-hit share, RRF Recall@300 and the two slices
    the depths     the rows of the same table at every budget up to the chosen one, each with
                   its quotas and values. Each depth's quotas are at most the next depth's, so
                   a shallower union is the deeper one's rows with rank <= its quotas (a quota
                   is a rank prefix); stage 3 decides the depth on the F weeks.
    each channel   its quota (the deepest depth's), and where its configuration comes from:
                     R1-R5    v1's lock (configs/locks/channels.lock.yaml, its sha256), only
                              the quota changed
                     R7-R11   the selected configuration (configs/v2/recall_selected.yaml)
                     R6, R12  the base model, the model that predicts D4 (where the chain of
                              part C starts) with their sha256, and the update setting
    not candidates the channels the union does not hold, with their configurations (and R12's
                   chain): not candidate sources, kept for stage 3's decision on feature
                   sources (the user's choice of 2026-12-06)
    the source     the table and its sha256, the commit, the date of the choice, the stage-2
                   state and the state of the D weeks' files at the ceiling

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
ALL_CHANNELS = (*V1_CHANNELS, R6, *NEW_CHANNELS, R12)
CHAINS = {"r6": R6, "r12": R12}
NOT_CANDIDATES_STATUS = "not candidates; kept for stage 3's decision on feature sources"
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
class LockDepth:
    """One nested depth of the locked union.

    Attributes:
        budget: The budget of part A's row, e.g. 800.
        quotas: Channel -> its quota at this depth (channels with a quota above 0 only).
    """

    budget: int
    quotas: Mapping[str, int]


@dataclass(frozen=True)
class RecallLock:
    """configs/v2/recall.lock.yaml as read.

    Attributes:
        budget: The chosen budget.
        quotas: Channel -> its quota, for the channels of the union only (the deepest depth).
        configs: Channel -> its configuration (R7-R11: the selected one; R1-R5: empty, v1's
            lock gives it).
        chains: "r6" / "r12" -> its ChainModel, for the chains of the union only.
        stage2_state: Where the chains start.
        entries: Channel -> its whole entry as written (e.g. v1's lock file and sha256).
        depths: The nested depths, shallowest first; the last one's quotas are `quotas`.
        ceiling_state: The state of the D weeks' files at the ceiling (the second run).
        source: The lock's source as written (the table, its sha256, the commit, ...).
        not_candidates: The channels outside the union, as written (configurations only).
    """

    budget: int
    quotas: Mapping[str, int]
    configs: Mapping[str, Mapping[str, Any]]
    chains: Mapping[str, ChainModel]
    stage2_state: str
    entries: Mapping[str, Mapping[str, Any]]
    depths: tuple[LockDepth, ...] = ()
    ceiling_state: str = ""
    source: Mapping[str, Any] | None = None
    not_candidates: Mapping[str, Mapping[str, Any]] | None = None


def v1_entry(quota: int, lock_file: str, lock_sha256: str) -> dict[str, Any]:
    """A v1 channel's entry: v1's locked configuration with only the quota changed."""
    return {"quota": quota, "configuration": "v1's lock, only the quota changed",
            "lock_file": lock_file, "lock_sha256": lock_sha256}  # fmt: skip


def new_entry(quota: int, selected: Mapping[str, Any], d_week_files: str) -> dict[str, Any]:
    """An entry of R7-R11: the selected configuration with the locked quota.

    Args:
        quota: The locked quota.
        selected: recall_selected.yaml's entry of the channel ("selected", "config").
        d_week_files: The files part A measured (e.g. the second run's ceiling folder of the
            channel, R7 with v2's R6 vectors).
    """
    config = {**selected["config"], "quota": quota}
    return {"quota": quota, "configuration": selected["selected"], "d_week_files": d_week_files,
            "config": config}  # fmt: skip


def vector_entry(quota: int, d_week_files: str, model: Mapping[str, Any]) -> dict[str, Any]:
    """An entry of R6 or R12: scored from the chain's vectors on A(a) at the locked quota."""
    return {
        "quota": quota, "configuration": "the chain's vectors of the week on A(a)",
        "d_week_files": d_week_files, "config": {"pool": "active"}, "model": dict(model),
    }  # fmt: skip


MEASURE_FIELDS = {
    "candidates_per_query": "candidates", "union_recall": "recall", "zero_hit_share": "zero_hit",
    "rrf_recall_at_300": "rrf_recall", "new_article_recall": "new_article",
    "no_history_recall": "no_history",
}  # fmt: skip


def row_quotas(row: Mapping[str, str], channels: Sequence[str]) -> dict[str, int]:
    """The quotas above 0 of a row of part A, in the channels' order."""
    return {name: int(row[f"q_{name}"]) for name in channels if int(row[f"q_{name}"]) > 0}


def row_values(row: Mapping[str, str]) -> dict[str, float]:
    """The pooled values of a row of part A under the lock's names (MEASURE_FIELDS)."""
    return {field: float(row[column]) for field, column in MEASURE_FIELDS.items()}


def union_from_row(
    row: Mapping[str, str], channels: Sequence[str], form: str
) -> tuple[dict[str, int], dict[str, Any]]:
    """(the quotas above 0 in the channels' order, the union fields) of a row of part A.

    Args:
        row: A row of the budgets table (form "curve") or the proposed table ("proposed").
        channels: The channels in the order of part A's settings.
        form: "curve" (the twelve-channel curve at the budget) or "proposed" (without the
            channels that failed their rule).

    Raises:
        ValueError: For another form, or a row without any quota.
    """
    if form not in ("curve", "proposed"):
        raise ValueError(f"the union is the curve or the proposed union, got {form!r}")
    quotas = row_quotas(row, channels)
    if not quotas:
        raise ValueError("the row holds no channel")
    dropped = row["dropped"].split() if form == "proposed" else []
    union: dict[str, Any] = {"budget": int(row["budget"]), "form": form, "dropped": dropped,
                             "step": int(row["step"])}  # fmt: skip
    union.update(row_values(row))
    return quotas, union


def depth_entries(
    rows: Sequence[Mapping[str, str]], channels: Sequence[str]
) -> list[dict[str, Any]]:
    """The lock's depths from part A's rows, shallowest first, checked to be nested.

    Args:
        rows: The rows of one table (one form) at every budget up to the chosen one.
        channels: The channels in the order of part A's settings.

    Raises:
        ValueError: If the depths are not nested (see check_nested).
    """
    ordered = sorted(rows, key=lambda item: int(item["budget"]))
    entries = [
        {"budget": int(row["budget"]), "step": int(row["step"]),
         "quotas": row_quotas(row, channels), **row_values(row)}
        for row in ordered
    ]  # fmt: skip
    check_nested([LockDepth(entry["budget"], entry["quotas"]) for entry in entries])
    return entries


def check_nested(depths: Sequence[LockDepth]) -> None:
    """Each depth's union must lie inside the next one's.

    A quota is a rank prefix of the channel's list, so a union lies inside another when every
    channel's quota is at most the other's.

    Raises:
        ValueError: If the budgets do not rise, or a quota falls from one depth to the next.
    """
    for shallow, deep in zip(depths, depths[1:], strict=False):
        if deep.budget <= shallow.budget:
            raise ValueError(f"the depths' budgets must rise: {shallow.budget}, {deep.budget}")
        for channel, quota in shallow.quotas.items():
            if quota > deep.quotas.get(channel, 0):
                raise ValueError(
                    f"{channel}: {quota} at {shallow.budget} is above its quota at {deep.budget}"
                )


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
    depths: Sequence[Mapping[str, Any]] = (),
    not_candidates: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The lock's content (see the module docstring).

    Args:
        union: budget, form, dropped, step and the pooled values of the chosen row.
        channels: Channel -> its entry (quota and configuration or model).
        source: table, table_sha256, commit, chosen_on, decision, stage2_state, ceiling_state.
        depths: The nested depths (depth_entries); empty for a lock without depths.
        not_candidates: Channel -> its entry, for the channels outside the union.
    """
    document: dict[str, Any] = {"milestone": "v2-s2-m3", "union": dict(union)}
    if depths:
        document["depths"] = [dict(depth) for depth in depths]
    document["channels"] = dict(channels)
    if not_candidates:
        document["not_candidates"] = {
            "status": NOT_CANDIDATES_STATUS, "channels": dict(not_candidates),
        }  # fmt: skip
    document["source"] = dict(source)
    return document


def write_lock(path: Path, document: Mapping[str, Any]) -> str:
    """Write the lock once; returns its sha256.

    Raises:
        FileExistsError: If the lock exists (it is never replaced).
    """
    if path.exists():
        raise FileExistsError(f"{path} exists; the lock is written once")
    path.write_text(HEADER + yaml.safe_dump(dict(document), sort_keys=False), encoding="utf-8")
    return file_sha256(path)


def read_chains(channels: Mapping[str, Any]) -> dict[str, ChainModel]:
    """The ChainModel of every chain whose channel is in `channels`."""
    chains = {}
    for chain, channel in CHAINS.items():
        if channel in channels:
            model = channels[channel]["model"]
            chains[chain] = ChainModel(
                chain=chain, base=model["base"], base_file=model["base_file"],
                base_sha256=model["base_sha256"], start_file=model["start_file"],
                start_sha256=model["start_sha256"], update=model["update"],
            )  # fmt: skip
    return chains


def read_depths(
    raw: Sequence[Mapping[str, Any]], quotas: Mapping[str, int]
) -> tuple[LockDepth, ...]:
    """The lock's depths, checked: nested, inside the union, the deepest equal to the union.

    Raises:
        ValueError: If a depth names a channel outside the union, the depths are not nested,
            or the deepest depth's quotas are not the channels' quotas.
    """
    depths = tuple(
        LockDepth(int(item["budget"]), {name: int(q) for name, q in item["quotas"].items()})
        for item in raw
    )
    for depth in depths:
        outside = set(depth.quotas) - set(quotas)
        if outside:
            raise ValueError(f"depth {depth.budget} names channels outside the union: {outside}")
    check_nested(depths)
    if depths and dict(depths[-1].quotas) != dict(quotas):
        raise ValueError("the deepest depth's quotas must be the channels' quotas")
    return depths


def load_recall_lock(path: Path) -> RecallLock:
    """Read configs/v2/recall.lock.yaml.

    Raises:
        ValueError: If a channel has no positive quota or is not a channel of the union, the
            depths are not nested inside the union, or a channel is both a candidate source
            and outside the union.
        KeyError: If R6 or R12 is in the union without its model.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    channels = raw["channels"]
    unknown = set(channels) - set(ALL_CHANNELS)
    if unknown:
        raise ValueError(f"not channels of the union: {sorted(unknown)}")
    quotas = {name: int(entry["quota"]) for name, entry in channels.items()}
    if any(quota <= 0 for quota in quotas.values()):
        raise ValueError("every channel of the locked union has a positive quota")
    outside = dict(raw.get("not_candidates", {}).get("channels", {}))
    if set(outside) & set(channels):
        raise ValueError(f"channels both in and outside the union: {set(outside) & set(channels)}")
    source = dict(raw["source"])
    return RecallLock(
        budget=int(raw["union"]["budget"]),
        quotas=quotas,
        configs={name: dict(entry.get("config", {})) for name, entry in channels.items()},
        chains=read_chains(channels),
        stage2_state=str(source["stage2_state"]),
        entries={name: dict(entry) for name, entry in channels.items()},
        depths=read_depths(raw.get("depths", []), quotas),
        ceiling_state=str(source.get("ceiling_state", "")),
        source=source,
        not_candidates=outside,
    )
