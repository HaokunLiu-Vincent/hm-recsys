"""The tables of v2-s3-m0 from the week jobs' sums (on the laptop; docs/proposal.md §5.7).

The week jobs write per-week sums into the state's results/ (baseline_sums_{week}.csv,
misses_{week}.csv, r5_refit_{week}.csv); infra/operate.sh v2-download-records copies them to the
laptop. This module pools them, reading no label:

    rrf_check     the RRF Recall@300 of D1-D4 pooled by query at the lock's four depths
                  against the lock's values (configs/v2/recall.lock.yaml, rrf_recall_at_300 of
                  each depth); every depth must be within the relative tolerance of the settings
    baselines     F1-F4, per order (rrf, r6), depth and K: Recall@K, the union recall, the
                  retention (Recall@K / union recall), the same on the new-article labels
                  (label-pooled) and on the queries without history (query-pooled), per week
                  and pooled over the four weeks; at the cut, the slice gates (a slice's
                  retention >= gate_ratio x the overall retention)
    v1_union      v1's union recall on F1-F4 from v1's own record (results/m6_candidates.csv,
                  scope "union"): v1 is not computed again
    misses        the labels of D1-D4 the locked union does not return, by class: per week and
                  pooled, the labels, the misses, the share of all misses and the miss rate
    r5_refit      the D weeks' new R5 fit against their frozen R5 candidates

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from hmrec.csv_records import read_rows
from hmrec.frozen_candidates.lock import RecallLock, load_recall_lock
from hmrec.paths import ProjectPaths
from hmrec.preranking.measure import MISS_COLUMNS, R5_REFIT_COLUMNS, SUM_COLUMNS
from hmrec.preranking.settings import PrerankSettings
from hmrec.recall_diagnosis.records import write_new_table

POOLED = "pooled"
RRF_CHECK_COLUMNS = ("depth", "week", "queries", "table_value", "lock_value",
                     "relative_difference", "status")  # fmt: skip
BASELINE_COLUMNS = (
    "order", "depth", "k", "week", "queries", "recall", "union_recall", "retention",
    "new_labels", "new_recall", "new_union_recall", "new_retention", "nohist_queries",
    "nohist_recall", "nohist_union_recall", "nohist_retention", "new_gate", "nohist_gate",
)  # fmt: skip
V1_COLUMNS = ("week", "queries", "candidates_per_query", "union_recall", "source")
POOLED_MISS_COLUMNS = ("dimension", "category", "week", "n_labels", "n_missed",
                       "share_of_misses", "miss_rate")  # fmt: skip
V1_RECORD = "results/m6_candidates.csv"


def read_table(folder: Path, name: str, columns: Sequence[str]) -> list[dict[str, str]]:
    """A table of the state's results copied to the laptop (its header must be `columns`)."""
    return read_rows(folder / f"{name}.csv", columns)


def week_rows(
    folder: Path, table: str, weeks: Sequence[str], columns: Sequence[str]
) -> list[dict[str, str]]:
    """The rows of {table}_{week}.csv of every week, in week order."""
    return [row for week in weeks for row in read_table(folder, f"{table}_{week}", columns)]


def ratio(numerator: float, denominator: float) -> float:
    """The quotient, NaN for a zero denominator."""
    return numerator / denominator if denominator else float("nan")


@dataclass(frozen=True)
class Pooled:
    """The sums of one (order, depth, K) over a set of weeks."""

    queries: float
    labels: float
    new_labels: float
    nohist_queries: float
    recall_sum: float
    union_recall_sum: float
    new_hits: float
    new_union_hits: float
    nohist_recall_sum: float
    nohist_union_sum: float


def pool(rows: Sequence[Mapping[str, str]]) -> Pooled:
    """Add the sums of the rows (weeks of one order, depth and K)."""
    fields = Pooled.__dataclass_fields__
    return Pooled(**{name: sum(float(row[name]) for row in rows) for name in fields})


def baseline_row(
    key: tuple[str, str, str, str], sums: Pooled, settings: PrerankSettings
) -> dict[str, str]:
    """One row of baselines.csv (key: order, depth, k, week)."""
    order, depth, k, week = key
    recall, union = ratio(sums.recall_sum, sums.queries), ratio(sums.union_recall_sum, sums.queries)
    new, new_union = (
        ratio(sums.new_hits, sums.new_labels),
        ratio(sums.new_union_hits, sums.new_labels),
    )
    nohist = ratio(sums.nohist_recall_sum, sums.nohist_queries)
    nohist_union = ratio(sums.nohist_union_sum, sums.nohist_queries)
    retention = ratio(recall, union)
    new_retention, nohist_retention = ratio(new, new_union), ratio(nohist, nohist_union)
    at_cut = int(k) == settings.measures.cut
    gate = settings.measures.gate_ratio * retention
    return {
        "order": order, "depth": depth, "k": k, "week": week, "queries": str(int(sums.queries)),
        "recall": repr(recall), "union_recall": repr(union), "retention": repr(retention),
        "new_labels": str(int(sums.new_labels)), "new_recall": repr(new),
        "new_union_recall": repr(new_union), "new_retention": repr(new_retention),
        "nohist_queries": str(int(sums.nohist_queries)), "nohist_recall": repr(nohist),
        "nohist_union_recall": repr(nohist_union), "nohist_retention": repr(nohist_retention),
        "new_gate": ("pass" if new_retention >= gate else "fail") if at_cut else "",
        "nohist_gate": ("pass" if nohist_retention >= gate else "fail") if at_cut else "",
    }  # fmt: skip


def baseline_rows(
    sums: Sequence[Mapping[str, str]], settings: PrerankSettings
) -> list[dict[str, str]]:
    """baselines.csv: every (order, depth, K) per F week and pooled over them."""
    groups: dict[tuple[str, str, str], list[Mapping[str, str]]] = {}
    for row in sums:
        groups.setdefault((row["order"], row["depth"], row["k"]), []).append(row)
    out = []
    for (order, depth, k), rows in sorted(
        groups.items(), key=lambda item: (item[0][0], int(item[0][1]), int(item[0][2]))
    ):
        for row in rows:
            out.append(baseline_row((order, depth, k, row["week"]), pool([row]), settings))
        out.append(baseline_row((order, depth, k, POOLED), pool(rows), settings))
    return out


def lock_rrf_values(lock_file: Path) -> dict[int, float]:
    """Each depth's RRF Recall@300 as the lock file records it (its depths section)."""
    raw = yaml.safe_load(lock_file.read_text(encoding="utf-8"))
    return {int(item["budget"]): float(item["rrf_recall_at_300"]) for item in raw["depths"]}


def rrf_check_rows(
    sums: Sequence[Mapping[str, str]], lock: RecallLock, lock_file: Path, settings: PrerankSettings
) -> list[dict[str, str]]:
    """rrf_check.csv: the D weeks' pooled RRF Recall@cut at each depth against the lock's."""
    expected_values = lock_rrf_values(lock_file)
    cut = str(settings.measures.cut)
    out = []
    for depth in lock.depths:
        budget = str(depth.budget)
        rows = [r for r in sums if (r["order"], r["depth"], r["k"]) == ("rrf", budget, cut)]
        pooled = pool(rows)
        value = ratio(pooled.recall_sum, pooled.queries)
        expected = expected_values[depth.budget]
        difference = abs(value - expected) / expected
        status = "ok" if difference <= settings.lock_relative_tolerance else "differs"
        out.append({"depth": budget, "week": POOLED, "queries": str(int(pooled.queries)),
                    "table_value": repr(value), "lock_value": repr(expected),
                    "relative_difference": repr(difference), "status": status})  # fmt: skip
    return out


def v1_union_rows(project_root: Path, weeks: Sequence[str]) -> list[dict[str, str]]:
    """v1's union recall of the F weeks from its own record (scope "union")."""
    rows = []
    with (project_root / V1_RECORD).open(encoding="utf-8") as handle:
        header = handle.readline().strip().split(",")
    for row in read_rows(project_root / V1_RECORD, header):
        if row["scope"] == "union" and row["fold"] in weeks:
            rows.append({"week": row["fold"], "queries": row["n_queries"],
                         "candidates_per_query": row["candidates_per_query_mean"],
                         "union_recall": row["recall"],
                         "source": f"{V1_RECORD} (scope union, quota {row['quota']})"})  # fmt: skip
    return sorted(rows, key=lambda row: weeks.index(row["week"]))


def miss_table(rows: Sequence[Mapping[str, str]], weeks: Sequence[str]) -> list[dict[str, str]]:
    """misses.csv: per class, per week and pooled: labels, misses, share of misses, miss rate."""
    totals = {
        week: sum(
            int(r["n_missed"])
            for r in rows
            if r["week"] == week and r["dimension"] == "article_slice"
        )
        for week in weeks
    }
    keys = sorted({(r["dimension"], r["category"]) for r in rows})
    out = []
    for dimension, category in keys:
        mine = [r for r in rows if (r["dimension"], r["category"]) == (dimension, category)]
        for week in [*weeks, POOLED]:
            chosen = mine if week == POOLED else [r for r in mine if r["week"] == week]
            labels = sum(int(r["n_labels"]) for r in chosen)
            missed = sum(int(r["n_missed"]) for r in chosen)
            all_missed = sum(totals.values()) if week == POOLED else totals[week]
            out.append({"dimension": dimension, "category": category, "week": week,
                        "n_labels": str(labels), "n_missed": str(missed),
                        "share_of_misses": repr(ratio(missed, all_missed)),
                        "miss_rate": repr(ratio(missed, labels))})  # fmt: skip
    return out


# ---------------------------------------------------------------- the laptop run


RECORDS = "v2_s3_m0"
COPIED_PREFIXES = (
    "baseline_sums_", "misses_", "r5_refit_", "prerank_generation_", "label_access_", "timing_",
    "chain_r12",
)  # fmt: skip


def copy_state_tables(source: Path, target: Path) -> list[str]:
    """Copy the state's tables of the milestone into results/v2_s3_m0/.

    An existing copy must be byte-identical; nothing is replaced.

    Returns:
        The names of the tables copied now.

    Raises:
        ValueError: If a copy exists with other content.
    """
    copied = []
    target.mkdir(parents=True, exist_ok=True)
    for file in sorted(source.glob("*.csv")):
        if not file.name.startswith(COPIED_PREFIXES):
            continue
        copy = target / file.name
        if copy.exists():
            if copy.read_bytes() != file.read_bytes():
                raise ValueError(f"{copy} exists with other content than the state's table")
            continue
        copy.write_bytes(file.read_bytes())
        copied.append(file.name)
    return copied


def written_once(path: Path, columns: Sequence[str], rows: list[dict[str, str]]) -> None:
    """Write a table once; if it exists, it must hold exactly these rows (a second run).

    Raises:
        ValueError: If it exists with other rows.
    """
    if path.exists():
        if read_rows(path, columns) != rows:
            raise ValueError(f"{path} exists with other rows")
        return
    write_new_table(path, columns, rows)


def run_tables(
    paths: ProjectPaths, settings: PrerankSettings, source: Path, everything: bool
) -> list[str]:
    """Copy the state's tables and write the check (and, with `everything`, every table).

    Returns:
        The depths whose RRF check differs (empty: the check holds).
    """
    target = paths.v2_records_dir(RECORDS)
    copy_state_tables(source, target)
    lock = load_recall_lock(paths.recall_lock_file)
    d_sums = week_rows(target, "baseline_sums", settings.d_weeks, SUM_COLUMNS)
    check = rrf_check_rows(d_sums, lock, paths.recall_lock_file, settings)
    written_once(target / "rrf_check.csv", RRF_CHECK_COLUMNS, check)
    failed = [row["depth"] for row in check if row["status"] != "ok"]
    if not everything or failed:
        return failed
    f_sums = week_rows(target, "baseline_sums", settings.f_weeks, SUM_COLUMNS)
    written_once(target / "baselines.csv", BASELINE_COLUMNS, baseline_rows(f_sums, settings))
    v1 = v1_union_rows(paths.project_root, list(settings.f_weeks))
    written_once(target / "v1_union.csv", V1_COLUMNS, v1)
    misses = week_rows(target, "misses", settings.d_weeks, MISS_COLUMNS)
    pooled = miss_table(misses, list(settings.d_weeks))
    written_once(target / "misses.csv", POOLED_MISS_COLUMNS, pooled)
    refits = week_rows(target, "r5_refit", settings.d_weeks, R5_REFIT_COLUMNS)
    written_once(target / "r5_refit.csv", R5_REFIT_COLUMNS, refits)
    return failed
