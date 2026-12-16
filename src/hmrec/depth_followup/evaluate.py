"""The evaluation of v2-s5-m3 and the comparison of its control check (§5.16; plain side).

ADDED AFTER THE T WEEKS WERE OPENED; ONE CONFIGURATION; REPORTED ONLY.

    c-compare   the control check's last step: S2-f1 seed 42 trained by m3's code on the frozen
                inputs at 800 must give V4's AP@12 sum of the record (lock-lightgbm, V4, all, at
                600 trees) within the config's 1e-9; otherwise m3 stops
    eval-V      one evaluation of V1-V4, then eval-T the one added evaluation of T1-T4 (its
                labels through m3's T door, which refuses once eval-T's values table exists)

What an evaluation measures, per week and pooled by query, on the three slices (all, new_article,
no_history; stage 4's definitions):

    stages   at depth 1,500 (m3's table and panel) and at 800 (the table's rows at depth <= 800,
             which equal the frozen table by the week parts' check, and the frozen panel): the
             union recall at the depth, the panel's Recall@300 and the retention, as stage 4's
             panel report reads them. The 800 values must equal their records within 1e-12
             (V: stage 4's panel report; T: m1's result table)
    orders   MAP@12 of S2-f1's Top-12 per seed (score DESC, article_idx ASC; stage 4's ap_sum)
    usage    the share of the 1,500 panel's rows and of each seed's Top-12 rows whose depth is
             above 800; the share of the 1,500 panel's rows that the 800 panel also holds; the
             table's rows per query at each depth
    control  the record's sums (configs/v2/depth_followup.yaml, control), checked against the
             pooled values the config names

The readings and the predictions are applied by hmrec.depth_followup.readings. The memory line is
checked before anything is written, and the values table is written last.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.csv_records import read_rows
from hmrec.depth_followup.answers import answers_of
from hmrec.depth_followup.context import RANKING, DepthRun, DepthView
from hmrec.depth_followup.readings import Comparison, mean, readings_rows
from hmrec.depth_followup.records import (
    CHECKS,
    READING_COLUMNS,
    READINGS,
    VALUE_COLUMNS,
    VALUES,
    lgb_scores_kind,
)
from hmrec.depth_followup.settings import EVAL_V, DepthSettings
from hmrec.final_test.context import week_view
from hmrec.final_test.job import require_memory
from hmrec.final_test.records import CHECK_COLUMNS, check_row, write_rows
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.preranking.answers import WeekAnswers
from hmrec.preranking.columns import DEPTH
from hmrec.preranking.samples import label_flags
from hmrec.r6_search.records import verified_folder
from hmrec.ranking.baselines import ap_sum, slice_labels
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.search_measure import order_by_score
from hmrec.ranking.steps import PANELS_RUN
from hmrec.recall_search.measure import WeekLabels
from hmrec.union_search.pairs import LABEL_KEY_BITS
from hmrec.union_search.parts import part_files

LOGGER = get_logger("depth_followup.evaluate")
K = 12
SLICES = ("all", "new_article", "no_history")
KEYS = [QUERY_ID, ARTICLE_IDX]
EVALUATION, SCORE, TABLE = "evaluation", "score", "table"
STAGE_RECORD_TOLERANCE = 1.0e-12
# Stage 4's panel report: (stage, slice) -> its column (results/panel_report_m0-panels.csv).
V_STAGE_COLUMNS = {
    ("panel_recall_300", "all"): "recall", ("union_recall", "all"): "union",
    ("retention", "all"): "retention", ("panel_recall_300", "new_article"): "new",
    ("union_recall", "new_article"): "new_union", ("retention", "new_article"): "new_retention",
    ("panel_recall_300", "no_history"): "no_history",
    ("union_recall", "no_history"): "no_history_union",
    ("retention", "no_history"): "no_history_retention",
}  # fmt: skip
V_REPORT = "panel_report_m0-panels.csv"
V_REPORT_COLUMNS = (
    "weeks", "source", "recall", "union", "retention", "new", "new_union", "new_retention",
    "new_ratio", "no_history", "no_history_union", "no_history_retention", "no_history_ratio",
    "gate_ratio", "gates",
)  # fmt: skip
V_REPORT_SOURCE = "m0-panels"
# m1's result table names the union at 800 so.
T_STAGE_NAMES = {"union_recall_800": "union_recall", "panel_recall_300": "panel_recall_300",
                 "retention": "retention"}  # fmt: skip


# ---------------------------------------------------------------- reading


def read_parts(folder: Path, columns: Sequence[str]) -> pl.DataFrame:
    """Every part of a committed folder (checked against its record), concatenated."""
    return pl.concat([pl.read_parquet(path, columns=list(columns))
                      for path in part_files(verified_folder(folder))])  # fmt: skip


def top12(folder: Path) -> pl.DataFrame:
    """The Top-12 of kept scores (query_id, article_idx, rank), part by part (whole queries)."""
    tops = []
    for path in part_files(verified_folder(folder)):
        frame = pl.read_parquet(path)
        tops.append(order_by_score(frame.select(KEYS), frame[SCORE].to_numpy(), K))
    return pl.concat(tops)


# ---------------------------------------------------------------- the stages


def stage_sums(keys: pl.DataFrame, labels: WeekLabels) -> dict[str, float]:
    """The sums of a pair set (a union at a depth, or a panel), as stage 4's report has them.

    recall_sum (by query), new_hits and new_labels (by label), nohist_recall_sum and
    nohist_queries, queries.
    """
    query_ids = keys[QUERY_ID].to_numpy()
    hit = label_flags(query_ids, keys[ARTICLE_IDX].to_numpy(), labels)
    rows = np.searchsorted(labels.query_ids, query_ids[hit])
    weights = 1.0 / labels.labels_per_query.astype(np.float64)[rows]
    articles = keys[ARTICLE_IDX].to_numpy()[hit].astype(np.int64)
    pair_keys = (query_ids[hit].astype(np.int64) << LABEL_KEY_BITS) | articles
    found = np.searchsorted(labels.label_keys, pair_keys)
    no_history = labels.no_history[rows]
    return {
        "queries": float(labels.query_ids.size), "recall_sum": float(weights.sum()),
        "new_hits": float(labels.new_article[found].sum()),
        "new_labels": float(labels.new_article.sum()),
        "nohist_recall_sum": float(weights[no_history].sum()),
        "nohist_queries": float(labels.no_history.sum()),
    }  # fmt: skip


def ratio(numerator: float, denominator: float) -> float:
    """The ratio numerator / denominator, NaN when the denominator is 0."""
    return numerator / denominator if denominator else float("nan")


def stage_values(
    union: Mapping[str, float], panel: Mapping[str, float]
) -> dict[str, dict[str, float]]:
    """Each stage's value by slice: recall and no-history pooled by query, new-article by label."""

    def by_slice(sums: Mapping[str, float]) -> dict[str, float]:
        return {"all": ratio(sums["recall_sum"], sums["queries"]),
                "new_article": ratio(sums["new_hits"], sums["new_labels"]),
                "no_history": ratio(sums["nohist_recall_sum"], sums["nohist_queries"])}  # fmt: skip

    union_values, panel_values = by_slice(union), by_slice(panel)
    retention = {name: ratio(panel_values[name], union_values[name]) for name in SLICES}
    return {"union_recall": union_values, "panel_recall_300": panel_values,
            "retention": retention}  # fmt: skip


# ---------------------------------------------------------------- the rows


def value_row(week: str, depth: int, key: tuple[str, str, str, str], numbers: tuple[float, float,
              float]) -> dict[str, str]:  # fmt: skip
    """One row of depth_values. key: (kind, name, seed, slice); numbers: (count, total, value).

    For an order, count is the queries and total the sum of AP@12; for a stage sum, total is the
    sum; for usage and rows, count is the rows counted and total the rows they are counted among.
    """
    kind, name, seed, slice_name = key
    count, total, value = numbers
    return {"week": week, "depth": str(depth), "kind": kind, "name": name, "seed": seed,
            "slice": slice_name, "count": repr(count), "total": repr(total),
            "value": repr(value)}  # fmt: skip


def stage_rows(week: str, depth: int, sums: tuple[Mapping[str, float], Mapping[str, float]]) -> (
    list[dict[str, str]]
):  # fmt: skip
    """The stage sums (union, panel) and the stage values of one week at one depth."""
    rows = []
    for name, by_key in zip(("union", "panel"), sums, strict=True):
        rows += [value_row(week, depth, ("stage_sum", name, "", key), (0, total, total))
                 for key, total in by_key.items()]  # fmt: skip
    for stage, by_slice in stage_values(*sums).items():
        rows += [value_row(week, depth, ("stage", stage, "", name), (0, value, value))
                 for name, value in by_slice.items()]  # fmt: skip
    return rows


def order_rows(week: str, depth: int, tops: Mapping[int, pl.DataFrame], answers: WeekAnswers) -> (
    list[dict[str, str]]
):  # fmt: skip
    """MAP@12 of each seed's Top-12 on the three slices."""
    rows = []
    for seed, top in tops.items():
        for name in SLICES:
            total, queries = ap_sum(top, slice_labels(answers, week, name), K)
            value = ratio(total, queries)
            rows.append(value_row(week, depth, ("order", "lightgbm", str(seed), name),
                                  (queries, total, value)))  # fmt: skip
    return rows


def share_row(week: str, depth: int, key: tuple[str, str], counted: int, among: int) -> dict[
    str, str
]:  # fmt: skip
    """One usage row: counted of among, and the share."""
    name, seed = key
    return value_row(week, depth, ("usage", name, seed, "all"), (counted, among,
                                                               ratio(counted, among)))  # fmt: skip


# ---------------------------------------------------------------- the depth of a pair


def pair_keys(frame: pl.DataFrame) -> np.ndarray:
    """int64 [P]: query_id << 32 | article_idx of each row (the form of the label keys)."""
    queries = frame[QUERY_ID].to_numpy().astype(np.int64)
    articles = frame[ARTICLE_IDX].to_numpy().astype(np.int64)
    return (queries << LABEL_KEY_BITS) | articles


def found_in(sorted_keys: np.ndarray, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where each key is in an ascending key array: (position int64 [P], found bool [P])."""
    position = np.searchsorted(sorted_keys, keys)
    inside = position < sorted_keys.size
    found = np.zeros(keys.size, dtype=bool)
    found[inside] = sorted_keys[position[inside]] == keys[inside]
    return position, found


@dataclass(frozen=True)
class DepthLookup:
    """A table's pairs as ascending keys, with the depth of each: a pair's depth by search.

    usage_rows looks the depth of the panel's and of each Top-12's pairs up here. It joined the
    table with them before: each join built a hash table of the whole table (about 120 million
    rows a week at 1,500), and eval-V of 2026-12-16 passed its machine's memory line (a true
    peak of 25.56 GB against 25.0). The counts are the same integers either way.

    Attributes:
        keys: int64 [N]: the pairs' keys (pair_keys), ascending, each once.
        depths: [N]: the depth of each key, in the table's dtype.
    """

    keys: np.ndarray
    depths: np.ndarray


def depth_lookup(table: pl.DataFrame, week: str) -> DepthLookup:
    """The lookup of a table (query_id, article_idx, depth; one row per pair).

    Raises:
        ValueError: If a pair is twice in the table (a join would count its rows twice).
    """
    keys = pair_keys(table)
    order = np.argsort(keys)
    sorted_keys = keys[order]
    del keys
    if sorted_keys.size > 1 and bool((sorted_keys[1:] == sorted_keys[:-1]).any()):
        raise ValueError(f"{week}: a pair is twice in the table")
    return DepthLookup(keys=sorted_keys, depths=table[DEPTH].to_numpy()[order])


def depths_of(lookup: DepthLookup, pairs: pl.DataFrame, week: str) -> np.ndarray:
    """The depth of each pair (query_id, article_idx) of a frame, in its row order.

    Raises:
        ValueError: If a pair is not in the table.
    """
    position, found = found_in(lookup.keys, pair_keys(pairs))
    if not found.all():
        raise ValueError(f"{week}: a pair of the panel or of a Top-12 is not in the table")
    return lookup.depths[position]


# ---------------------------------------------------------------- the usage


def usage_rows(week: str, depths: tuple[int, int], frames: Mapping[str, pl.DataFrame],
               tops: Mapping[int, pl.DataFrame]) -> list[dict[str, str]]:  # fmt: skip
    """How much the deeper candidates are used (see the module docstring).

    frames: "table" (query_id, article_idx, depth at the deep depth), "panel" (the deep panel's
    pairs), "frozen_panel" (the 800 panel's pairs). A depth is found by DepthLookup, not by a join
    of the whole table.
    """
    deep, shallow = depths
    table, panel, frozen = frames["table"], frames["panel"], frames["frozen_panel"]
    lookup = depth_lookup(table, week)
    beyond = int((depths_of(lookup, panel, week) > shallow).sum())
    rows = [share_row(week, deep, ("panel_rows_beyond_800", ""), beyond, panel.height)]
    for seed, top in tops.items():
        top_depths = depths_of(lookup, top, week)
        rows.append(share_row(week, deep, ("top12_rows_beyond_800", str(seed)),
                              int((top_depths > shallow).sum()), top.height))  # fmt: skip
    del lookup
    # The panel's rows that the 800 panel also holds (each pair is once in a panel).
    common = int(found_in(np.sort(pair_keys(frozen)), pair_keys(panel))[1].sum())
    rows.append(share_row(week, deep, ("panel_rows_in_800_panel", ""), common, panel.height))
    queries = table[QUERY_ID].n_unique()
    rows.append(value_row(week, deep, ("rows", "table_rows", "", "all"),
                          (table.height, queries, ratio(table.height, queries))))  # fmt: skip
    kept = int((table[DEPTH] <= shallow).sum())
    rows.append(value_row(week, shallow, ("rows", "table_rows", "", "all"),
                          (kept, queries, ratio(kept, queries))))  # fmt: skip
    return rows


def week_rows(view: DepthView, settings: DepthSettings, week: str, answers: WeekAnswers) -> (
    list[dict[str, str]]
):  # fmt: skip
    """Every value of one week at both depths (see the module docstring)."""
    deep, shallow = view.depth, settings.control_depth
    table = read_parts(view.paths.prerank_output_dir(week, TABLE), [*KEYS, DEPTH])
    panel = read_parts(view.paths.prerank_search_dir(PANELS_RUN, week), KEYS)
    frozen = read_parts(view.frozen_paths(week).prerank_search_dir(PANELS_RUN, week), KEYS)
    labels = answers.labels
    shallow_keys = table.filter(pl.col(DEPTH) <= shallow).select(KEYS)
    rows = stage_rows(week, deep, (stage_sums(table, labels), stage_sums(panel, labels)))
    rows += stage_rows(week, shallow, (stage_sums(shallow_keys, labels),
                                       stage_sums(frozen, labels)))  # fmt: skip
    tops = {seed: top12(view.paths.final_test_dir(lgb_scores_kind(seed), week))
            for seed in settings.seeds_of(week)}  # fmt: skip
    rows += order_rows(week, deep, tops, answers)
    frames = {"table": table, "panel": panel, "frozen_panel": frozen}
    rows += usage_rows(week, (deep, shallow), frames, tops)
    return rows


# ---------------------------------------------------------------- pooling


def rows_of(rows: Sequence[Mapping[str, str]], kind: str) -> list[Mapping[str, str]]:
    """The rows of one kind."""
    return [row for row in rows if row["kind"] == kind]


def pooled_order_rows(rows: Sequence[Mapping[str, str]], weeks: Sequence[str]) -> list[
    dict[str, str]
]:  # fmt: skip
    """Each (seed, slice) pooled by query over the weeks (the sum of AP@12 over the queries)."""
    label = "+".join(weeks)
    out = []
    orders = [row for row in rows_of(rows, "order") if row["week"] in weeks]
    for seed, name in sorted({(row["seed"], row["slice"]) for row in orders}):
        mine = [row for row in orders if (row["seed"], row["slice"]) == (seed, name)]
        total = sum(float(row["total"]) for row in mine)
        count = sum(float(row["count"]) for row in mine)
        out.append(value_row(label, int(mine[0]["depth"]), ("order", "lightgbm", seed, name),
                             (count, total, ratio(total, count))))  # fmt: skip
    return out


def pooled_sum_rows(rows: Sequence[Mapping[str, str]], weeks: Sequence[str]) -> list[
    dict[str, str]
]:  # fmt: skip
    """The stage sums, the usage and the rows summed over the weeks; the stages from the sums."""
    label = "+".join(weeks)
    out: list[dict[str, str]] = []
    for depth in sorted({int(row["depth"]) for row in rows_of(rows, "stage_sum")}):
        sums = {}
        for name in ("union", "panel"):
            mine = [row for row in rows_of(rows, "stage_sum") if row["week"] in weeks
                    and row["name"] == name and int(row["depth"]) == depth]  # fmt: skip
            keys = dict.fromkeys(row["slice"] for row in mine)
            sums[name] = {key: sum(float(r["total"]) for r in mine if r["slice"] == key)
                          for key in keys}  # fmt: skip
        out += stage_rows(label, depth, (sums["union"], sums["panel"]))
    for kind in ("usage", "rows"):
        mine = [row for row in rows_of(rows, kind) if row["week"] in weeks]
        for key in sorted({(row["name"], row["seed"], row["depth"]) for row in mine}):
            same = [row for row in mine if (row["name"], row["seed"], row["depth"]) == key]
            counted = sum(float(row["count"]) for row in same)
            among = sum(float(row["total"]) for row in same)
            out.append(value_row(label, int(key[2]), (kind, key[0], key[1], "all"),
                                 (counted, among, ratio(counted, among))))  # fmt: skip
    return out


# ---------------------------------------------------------------- the control (the record)


def seed_of_run(run: str) -> int:
    """The seed of a record run: lock-lightgbm is seed 42, S2-f1-seed{n} is seed n.

    Raises:
        ValueError: For another run.
    """
    if run == "lock-lightgbm":
        return 42
    if run.startswith("S2-f1-seed"):
        return int(run.removeprefix("S2-f1-seed"))
    raise ValueError(f"the control's tables hold an unknown run {run!r}")


def control_sums(settings: DepthSettings, project_root: Path, phase: str) -> dict[
    tuple[int, str, str], tuple[float, float]
]:  # fmt: skip
    """(seed, week, slice) -> (the sum of AP@12, the queries) of the control's record."""
    out: dict[tuple[int, str, str], tuple[float, float]] = {}
    if phase == "V":
        columns = ("run", "target", "point", "slice", "queries", "ap_sum")
        for table in settings.control.v_tables:
            for row in read_rows(project_root / table.path, columns):
                if int(row["point"]) == settings.read_trees:
                    key = (seed_of_run(row["run"]), row["target"], row["slice"])
                    out[key] = (float(row["ap_sum"]), float(row["queries"]))
        return out
    columns = ("week", "kind", "name", "slice", "count", "total", "value")
    for row in read_rows(project_root / settings.control.t_table.path, columns):
        if (row["kind"], row["name"]) == ("order", "lightgbm") and row["week"] in (
            settings.targets["T"]
        ):  # fmt: skip
            out[(42, row["week"], row["slice"])] = (float(row["total"]), float(row["count"]))
    return out


def control_pooled(sums: Mapping[tuple[int, str, str], tuple[float, float]], seed: int,
                   weeks: Sequence[str], slice_name: str) -> float:  # fmt: skip
    """The control's value of a seed and slice pooled by query over the weeks."""
    total = sum(sums[(seed, week, slice_name)][0] for week in weeks)
    count = sum(sums[(seed, week, slice_name)][1] for week in weeks)
    return ratio(total, count)


def control_rows(sums: Mapping[tuple[int, str, str], tuple[float, float]], weeks: Sequence[str],
                 depth: int) -> list[dict[str, str]]:  # fmt: skip
    """The control's record as rows of depth_values (kind "control"), weekly and pooled."""
    rows = []
    for (seed, week, name), (total, count) in sorted(sums.items()):
        if week in weeks:
            rows.append(value_row(week, depth, ("control", "lightgbm", str(seed), name),
                                  (count, total, ratio(total, count))))  # fmt: skip
    for seed, name in sorted({(seed, name) for seed, _, name in sums}):
        total = sum(sums[(seed, week, name)][0] for week in weeks)
        count = sum(sums[(seed, week, name)][1] for week in weeks)
        rows.append(value_row("+".join(weeks), depth, ("control", "lightgbm", str(seed), name),
                              (count, total, ratio(total, count))))  # fmt: skip
    return rows


def control_checks(settings: DepthSettings, sums: Mapping[tuple[int, str, str], tuple[float,
                   float]], phase: str, part: str) -> list[dict[str, str]]:  # fmt: skip
    """The record's pooled values, rounded to 6 decimals, are the ones the config names.

    Raises:
        ValueError: Otherwise.
    """
    named = settings.control.v_pooled if phase == "V" else settings.control.t_pooled
    weeks = settings.targets[phase]
    checks = []
    for seed, value in named.items():
        found = control_pooled(sums, seed, weeks, "all")
        if round(found, 6) != value:
            raise ValueError(f"the control's seed {seed} pools to {found!r}, the config names "
                             f"{value}")  # fmt: skip
        checks.append(check_row(part, "+".join(weeks), f"control seed {seed}",
                                f"pooled {found!r} = the config's {value}"))  # fmt: skip
    return checks


# ---------------------------------------------------------- the stages at 800 and their records


def stage_records(view: DepthView, settings: DepthSettings, phase: str) -> dict[
    tuple[str, str, str], float
]:  # fmt: skip
    """(week, stage, slice) -> the record's value at 800: stage 4's report (V), m1's table (T)."""
    out: dict[tuple[str, str, str], float] = {}
    if phase == "V":
        report = view.state(RANKING).state_root / "results" / V_REPORT
        for row in read_rows(report, V_REPORT_COLUMNS):
            if row["source"] != V_REPORT_SOURCE:
                continue
            for (stage, name), column in V_STAGE_COLUMNS.items():
                out[(row["weeks"], stage, name)] = float(row[column])
    else:
        columns = ("week", "kind", "name", "slice", "count", "total", "value")
        path = view.paths.project_root / settings.control.t_table.path
        for row in read_rows(path, columns):
            if row["kind"] == "stage" and row["name"] in T_STAGE_NAMES:
                out[(row["week"], T_STAGE_NAMES[row["name"]], row["slice"])] = float(row["value"])
    if not out:
        raise ValueError(f"no record of the stages at 800 was found for {phase}1-{phase}4")
    return out


def stage_record_checks(records: Mapping[tuple[str, str, str], float],
                        rows: Sequence[Mapping[str, str]], depth: int, part: str) -> list[
    dict[str, str]
]:  # fmt: skip
    """The stage values at 800 computed again equal every record value within 1e-12.

    Raises:
        ValueError: If a record has no computed value or differs.
    """
    computed = {(row["week"], row["name"], row["slice"]): float(row["value"])
                for row in rows_of(rows, "stage") if int(row["depth"]) == depth}  # fmt: skip
    largest = 0.0
    for key, value in records.items():
        if key not in computed:
            raise ValueError(f"the stage {key} of the record was not computed again")
        difference = abs(computed[key] - value)
        if difference > STAGE_RECORD_TOLERANCE:
            raise ValueError(f"the stage {key} at {depth}: {computed[key]!r} against the record's "
                             f"{value!r}")  # fmt: skip
        largest = max(largest, difference)
    return [check_row(part, "all", f"stages at {depth}",
                      f"{len(records)} values equal their records; largest |difference| "
                      f"{largest:.3g} <= {STAGE_RECORD_TOLERANCE}")]  # fmt: skip


# ---------------------------------------------------------------- the readings


def order_value(rows: Sequence[Mapping[str, str]], key: tuple[str, str, str]) -> float:
    """The MAP@12 of (week, seed, slice) among the order rows.

    Raises:
        ValueError: If there is not exactly one such row.
    """
    week, seed, slice_name = key
    found = [float(row["value"]) for row in rows_of(rows, "order")
             if (row["week"], row["seed"], row["slice"]) == (week, seed, slice_name)]  # fmt: skip
    if len(found) != 1:
        raise ValueError(f"{len(found)} order rows of {key}")
    return found[0]


def comparisons_of(rows: Sequence[Mapping[str, str]], sums: Mapping[tuple[int, str, str],
                   tuple[float, float]], weeks: Sequence[str], seeds: Sequence[int]) -> dict[
    str, Comparison
]:  # fmt: skip
    """The comparison of each read slice (all, new_article): the mean over the seeds."""
    label = "+".join(weeks)
    out = {}
    for name in ("all", "new_article"):
        measured = mean([order_value(rows, (label, str(seed), name)) for seed in seeds])
        control = mean([control_pooled(sums, seed, weeks, name) for seed in seeds])
        measured_weeks = {week: mean([order_value(rows, (week, str(seed), name))
                                      for seed in seeds]) for week in weeks}  # fmt: skip
        control_weeks = {week: mean([ratio(*sums[(seed, week, name)]) for seed in seeds])
                         for week in weeks}  # fmt: skip
        out[name] = Comparison(measured, control, measured_weeks, control_weeks)
    return out


# ---------------------------------------------------------------- the parts


def run_eval_part(run: DepthRun, part: str) -> None:
    """eval-V or eval-T: one evaluation of the target set (see the module docstring)."""
    view, settings = run.main, run.settings
    phase = "V" if part == EVAL_V else "T"
    weeks = settings.part(part).weeks
    rows: list[dict[str, str]] = []
    for week in weeks:
        ranking, _ = week_view(view, week)
        answers = answers_of(view, ranking, week, (part, EVALUATION))
        rows += week_rows(view, settings, week, answers)
        peak = read_process_peak_memory().process_max_rss_gb
        LOGGER.info("%s %s: the values of the week; process peak %.2f GB", part, week, peak)
    rows += pooled_order_rows(rows, weeks) + pooled_sum_rows(rows, weeks)
    sums = control_sums(settings, view.paths.project_root, phase)
    rows += control_rows(sums, weeks, settings.control_depth)
    checks = control_checks(settings, sums, phase, part)
    checks += stage_record_checks(stage_records(view, settings, phase), rows,
                                  settings.control_depth, part)  # fmt: skip
    seeds = settings.seeds_of(weeks[0])
    comparisons = comparisons_of(rows, sums, weeks, seeds)
    readings = readings_rows(settings.readings, settings.predictions, phase, comparisons)
    # The memory line before anything is written: eval-T's values table closes m3's T door, so
    # a run that passed the line must write nothing (eval-V of 2026-12-16 wrote its tables first).
    require_memory(view, part)
    write_rows(run.results, READINGS, part, READING_COLUMNS, readings)
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, checks)
    # Last: eval-T's values table closes m3's T door (hmrec.eval.depth_t_labels).
    write_rows(run.results, VALUES, part, VALUE_COLUMNS, rows)


def run_control_compare(run: DepthRun, part: str) -> None:
    """c-compare: V4's AP@12 sum of the control's S2-f1 seed 42 against the record.

    Raises:
        ValueError: If the queries or the sum differ from the record's (m3 stops).
    """
    view, settings = run.control, run.settings
    week = settings.control_target
    ranking, _ = week_view(view, week)
    answers = answers_of(view, ranking, week, (part, EVALUATION))
    top = top12(view.paths.final_test_dir(lgb_scores_kind(42), week))
    total, queries = ap_sum(top, slice_labels(answers, week, "all"), K)
    record_total, record_queries = control_sums(settings, view.paths.project_root, "V")[
        (42, week, "all")
    ]
    difference = abs(total - record_total)
    if queries != record_queries or difference > settings.control_tolerance:
        raise ValueError(f"the control check of {week}: AP@12 sum {total!r} on {queries} "
                         f"queries, the record's {record_total!r} on {record_queries}: m3 "
                         "stops")  # fmt: skip
    detail = (
        f"AP@12 sum {total!r} on {queries} queries; the record's {record_total!r}; "
        f"|difference| {difference:.3g} <= {settings.control_tolerance}"
    )
    write_rows(run.results, CHECKS, part, CHECK_COLUMNS, [check_row(part, week, "map", detail)])
