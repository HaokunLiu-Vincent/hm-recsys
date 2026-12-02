"""The sanity check of part B: the prefixes at v1's quotas against v1's D-week record (v2-s1-m1).

In v2 a channel's candidates at quota k ARE the first k rows of its file at the maximum
cutoff (docs/proposal.md §4). Cut to v1's locked quota (rank <= quota), the files of
part B are compared with v1's D-week record of its locked recall,
results/m4_union_check_r3_active_pool.csv (the recall of each channel at its quota and
the union recall, D1-D4 and pooled), by the sanity check of docs/proposal.md §7.4: a
relative difference of at most max_relative_difference of configs/v2/runtime.yaml
(0.01). The zero-hit share and the candidates per query are reported next to it, not
judged. "exact" says where the value equals the record bit for bit. R1-R4 are expected
to be exact; R5 and R6 select by a float32 matrix product at the cutoff, so a near-tie
can differ from a run at v1's quota. A difference is reported, never fixed.

Read from the tables of part C (recall_depth.csv and recall_profiles.csv of the state);
no label is read here. This module imports neither polars, torch nor lightgbm.
"""

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

from hmrec.locks import ALL_CHANNELS
from hmrec.recall_diagnosis.settings import V1_PROFILE, Quotas
from hmrec.recall_diagnosis.tables import POOLED

RECORD_WEEKS = ("D1", "D2", "D3", "D4", POOLED)
ACCEPTANCE = "acceptance"
REPORTED = "reported"
PREFIX_COLUMNS = (
    "quantity",
    "kind",
    "week",
    "value",
    "record",
    "relative_difference",
    "exact",
    "inside",
)
UNION_RECORD = "union_recall_all"
REPORTED_PAIRS = (
    ("zero_hit_query_share", "zero_hit_share"),
    ("candidates_per_query_mean", "candidates_per_query"),
)


def read_v1_record(path: Path) -> dict[str, dict[str, float]]:
    """v1's D-week record: measure -> week (D1 ... D4, pooled) -> value."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {row["measure"]: {week: float(row[week]) for week in RECORD_WEEKS} for row in rows}


def channel_record_name(channel: str, quota: int) -> str:
    """The record's name of a channel's recall at its quota, e.g. "r4_itemcf_recall@100"."""
    return f"{channel}_recall@{quota}"


def check_row(
    quantity: str, kind: str, week: str, value: float, record: float, threshold: float
) -> dict[str, str]:
    """One comparison: the relative difference |value - record| / |record|."""
    difference = abs(value - record) / abs(record)
    return {
        "quantity": quantity,
        "kind": kind,
        "week": week,
        "value": repr(value),
        "record": repr(record),
        "relative_difference": repr(difference),
        "exact": str(value == record),
        "inside": str(difference <= threshold) if kind == ACCEPTANCE else "",
    }


def prefix_check_rows(
    depth_rows: Sequence[Mapping[str, str]],
    profile_rows: Sequence[Mapping[str, str]],
    record: Mapping[str, Mapping[str, float]],
    v1_quotas: Quotas,
    threshold: float,
) -> list[dict[str, str]]:
    """Compare the prefixes at v1's quotas with v1's record.

    Args:
        depth_rows: Rows of recall_depth.csv.
        profile_rows: Rows of recall_profiles.csv.
        record: read_v1_record of results/m4_union_check_r3_active_pool.csv.
        v1_quotas: Channel -> its locked quota.
        threshold: The largest accepted relative difference.

    Raises:
        KeyError: If a value of the comparison is missing on either side.
    """
    depth = {(r["channel"], r["cutoff"], r["week"]): r for r in depth_rows}
    union = {r["week"]: r for r in profile_rows if r["profile"] == V1_PROFILE}
    rows: list[dict[str, str]] = []
    for week in RECORD_WEEKS:
        for channel in ALL_CHANNELS:
            name = channel_record_name(channel, v1_quotas[channel])
            ours = float(depth[(channel, str(v1_quotas[channel]), week)]["recall"])
            rows.append(check_row(name, ACCEPTANCE, week, ours, record[name][week], threshold))
        ours = float(union[week]["union_recall"])
        rows.append(
            check_row(UNION_RECORD, ACCEPTANCE, week, ours, record[UNION_RECORD][week], threshold)
        )
        for record_name, column in REPORTED_PAIRS:
            value = float(union[week][column])
            rows.append(
                check_row(record_name, REPORTED, week, value, record[record_name][week], threshold)
            )
    return rows


def failed_rows(rows: Sequence[Mapping[str, str]]) -> list[Mapping[str, str]]:
    """The acceptance rows outside the threshold."""
    return [row for row in rows if row["kind"] == ACCEPTANCE and row["inside"] != "True"]
