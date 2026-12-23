"""The committed folders of two ticks of one week, side by side (v2-s6-m5; docs/mlops_v2.md §14.4).

A folder of a tick's work state is committed with a record next to it, <folder>.json, that names the
sha256 of every file in it. So two ticks of one week are compared from their downloaded records,
file by file, and no job is needed. A folder's KIND is its key without the names of the tick:
{week} (the week it predicts), {closed} (the week before it) and {shard}. KINDS says which task
writes each kind, and what computed it:

    cpu    rows, features, models, scores and lists that only a CPU made
    gpu    what a GPU trained or scored, and every list that is made with it

o6-dcn runs on the GPU machine, but three of its five orders hold scores that a CPU made. c3-samples
moves the closed week's rows out of its shards, so what it holds of DCNv2's orders is gpu here.

A folder whose kind is not in KINDS is not left out: its row says so. This module imports only the
standard library.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

CPU, GPU, NOT_NAMED = "cpu", "gpu", "NOT NAMED"
NOT_REPEATED = "not repeated"
FOLDER_COLUMNS = (
    "week",
    "kind",
    "task",
    "computed_by",
    "folders",
    "equal_folders",
    "files",
    "equal_files",
    "different",
    "repeat_equal_folders",
)
SHA256 = re.compile(r"[0-9a-f]{64}")
SHARD = re.compile(r"S[0-9]{2}")
Folders = Mapping[str, Mapping[str, str]]

MODELS = ("prerank_search/m0-models/{week}", "final_test/lgb_model/{week}")
LIGHTGBM_LISTS = "final_test/top12-lightgbm/{shard}"
CHANNELS = (
    "r1_popularity",
    "r2_repurchase",
    "r3_sibling",
    "r5_wals",
    "r6_twotower",
    "r7_coldstart",
)
KINDS: Mapping[str, tuple[str, str]] = {
    "chains/r12/{closed}": ("c4-chain-r12", GPU),
    "chains/r6/{closed}": ("c4-chain-r6", GPU),
    **dict.fromkeys(("search/{week}/r5_factors", "search/{shard}/r5_factors"), ("o1-base", CPU)),
    MODELS[0]: ("o2-prerank", CPU),
    MODELS[1]: ("o3-lgb", CPU),
    "final_test/dcn_model/{week}": ("o4-dcn", GPU),
    **dict.fromkeys(
        (
            *(f"search/{{shard}}/{name}" for name in (*CHANNELS, "r6v2_vectors")),
            *(f"prerank/{{shard}}/{name}" for name in ("lookups", "r12_vectors", "r4_source")),
            "prerank/{shard}/table",
            "prerank_search/m0-panels/{shard}",
            "ranking/{shard}/wide",
            "final_test/lgb_scores/{shard}",
            "final_test/top12-lightgbm-alone/{shard}",
        ),
        ("o5-shard", CPU),
    ),
    LIGHTGBM_LISTS: ("o6-dcn", CPU),
    "final_test/top12-prerank/{shard}": ("o6-dcn", CPU),
    "final_test/top12-rrf/{shard}": ("o6-dcn", CPU),
    "final_test/dcn_scores/{shard}": ("o6-dcn", GPU),
    "final_test/top12-dcnv2/{shard}": ("o6-dcn", GPU),
    "final_test/top12-blend/{shard}": ("o6-dcn", GPU),
    **dict.fromkeys(
        (
            *(f"search/{{closed}}/{name}" for name in CHANNELS),
            *(f"prerank/{{closed}}/{name}" for name in ("table", "samples")),
            "prerank_search/m0-panels/{closed}",
            *(f"ranking/{{closed}}/{name}" for name in ("wide", "samples")),
            *(
                f"final_test/top12-{order}/{{closed}}"
                for order in ("lightgbm", "lightgbm-alone", "prerank", "rrf")
            ),
        ),
        ("c3-samples", CPU),
    ),
    "final_test/top12-dcnv2/{closed}": ("c3-samples", GPU),
    "final_test/top12-blend/{closed}": ("c3-samples", GPU),
}


@dataclass(frozen=True)
class SideBySide:
    """The folders of one tick and of the tick of the same week that it is compared with.

    Attributes:
        week: The week both ticks predict.
        closed: The week before it, which both closed.
        mine: The tick's folders (committed_folders).
        theirs: The other tick's.
        repeat: Those of a third tick, a repeat of `theirs`; None if there was none.
    """

    week: str
    closed: str
    mine: Folders
    theirs: Folders
    repeat: Folders | None = None


def committed_folders(root: Path) -> dict[str, dict[str, str]]:
    """Every committed folder of a work state: its key -> file name -> sha256.

    Args:
        root: The state's downloaded or committed records.

    Raises:
        FileNotFoundError: If there are no records: a state that was not downloaded is no empty one.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"no downloaded records of {root.name}")
    folders = {}
    for path in sorted(root.rglob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        files = record.get("files") if isinstance(record, dict) else None
        if not isinstance(files, dict) or not files:
            continue
        if all(SHA256.fullmatch(str(sha256)) for sha256 in files.values()):
            folders[path.relative_to(root).as_posix().removesuffix(".json")] = dict(files)
    return folders


def kind_of(key: str, week: str, closed: str) -> str:
    """The folder's key with {week}, {closed} and {shard} for the names of its tick."""
    names = {week: "{week}", closed: "{closed}"}
    parts = [names.get(part, "{shard}" if SHARD.fullmatch(part) else part)
             for part in key.split("/")]  # fmt: skip
    return "/".join(parts)


def equal_keys(keys: Sequence[str], mine: Folders, theirs: Folders) -> list[str]:
    """The folders that both ticks have with the same files."""
    return [key for key in keys if key in mine and mine[key] == theirs.get(key)]


def folder_rows(ticks: SideBySide) -> list[dict[str, str]]:
    """One row for each kind of folder of one week, in the order of KINDS.

    Returns:
        Rows of FOLDER_COLUMNS: how many folders either tick has, how many are equal file by file,
        the keys of the others, and how many folders of m3's repeat equal the control's.
    """
    members: dict[str, list[str]] = {}
    for key in sorted({*ticks.mine, *ticks.theirs}):
        members.setdefault(kind_of(key, ticks.week, ticks.closed), []).append(key)
    order = {kind: position for position, kind in enumerate(KINDS)}
    rows = []
    for kind in sorted(members, key=lambda one: (order.get(one, len(order)), one)):
        keys = members[kind]
        same = equal_keys(keys, ticks.mine, ticks.theirs)
        files = [(key, name) for key in keys for name in ticks.mine.get(key, {})]
        equal = sum(ticks.mine[key][name] == ticks.theirs.get(key, {}).get(name)
                    for key, name in files)  # fmt: skip
        task, computed_by = KINDS.get(kind, (NOT_NAMED, NOT_NAMED))
        repeated = NOT_REPEATED
        if ticks.repeat is not None:
            repeated = str(len(equal_keys(keys, ticks.repeat, ticks.theirs)))
        values = (ticks.week, kind, task, computed_by, str(len(keys)), str(len(same)),
                  str(len(files)), str(equal), " ".join(key for key in keys if key not in same),
                  repeated)  # fmt: skip
        rows.append(dict(zip(FOLDER_COLUMNS, values, strict=True)))
    return rows
