"""The evaluation of stage 5 (configs/v2/final_eval.yaml; docs/proposal.md §5.14).

Written and rehearsed on V4 in v2-s5-m0 (part r-eval); run ONCE on T1-T4 in v2-s5-m1 at m0's
commit, through the gate (hmrec.final_test.gate). It measures, per week, pooled by query over the
run's weeks and as the weekly mean, with the two slices (stage 4's: hmrec.ranking.baselines):

    orders   MAP@12 of each frozen Top-12 (the blend, LightGBM alone, DCNv2 alone, the
             pre-ranker's order, RRF), of v1's prediction set of the week (its tick's
             top.parquet, mapped to the week's queries), and the upper bound given the panel;
             every query of the week in the denominator (stage 4's ap_sum and upper_bound_sum)
    stages   the union recall at depth 800 (the pre-ranking table's pairs), the panel's
             Recall@300 and the retention, pooled by query, with the no-history slice (pooled
             by query) and the new-article slice (pooled by label), as stage 4's panel report

Labels: V4's through stage 4's door with the rehearsal's purpose; a T week's only through
hmrec.eval.t_final_labels with the gate's permit. This module is the only importer of that door
(tests/unit/test_final_test_code_rules.py). Nothing that comes out of it selects, tunes or changes
anything: the predictions and descriptions of the config are applied to its numbers by rule.

The rehearsal compares every V4 value with its record (relative tolerance: exact_within, or
gpu_within for the DCNv2 arm and the blend) and writes one row of the rehearsal table: "passed"
with the fingerprint of the code and the configs, or "failed" (and then it stops).

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from hmrec.code_tree import code_tree_sha256
from hmrec.config import load_queries_config
from hmrec.csv_records import append_row, read_rows
from hmrec.data.catalog import build_catalog
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.slices import USER_SLICE, article_freshness_slices, user_history_slices
from hmrec.eval.t_final_labels import FinalTestPermit, load_t_eval_answers
from hmrec.final_test.context import FinalTestRun, week_view
from hmrec.final_test.eval_settings import Description, EvalSettings, Prediction
from hmrec.final_test.plan import PASSED, REHEARSAL_COLUMNS
from hmrec.final_test.records import now_utc
from hmrec.paths import RecallDiagnosisPaths, StateLayout
from hmrec.preranking.answers import PAIR, WeekAnswers
from hmrec.preranking.samples import label_flags
from hmrec.r6_search.records import verified_folder
from hmrec.ranking.answers import week_answers
from hmrec.ranking.baselines import ORDERS as BASELINE_ORDERS
from hmrec.ranking.baselines import ap_sum, slice_labels, upper_bound_sum
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.records import write_once
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_search.measure import WeekLabels, week_labels
from hmrec.union_search.pairs import LABEL_KEY_BITS
from hmrec.union_search.parts import part_files

FAILED = "failed"
TOP12 = "top12"
FROZEN_ORDERS = ("blend", "lightgbm", "dcnv2", "prerank", "rrf")
VALUE_COLUMNS = ("week", "kind", "name", "slice", "count", "total", "value")
CHECK_COLUMNS = ("name", "slice", "measured", "record", "relative_difference", "tolerance",
                 "passed")  # fmt: skip
VERDICT_COLUMNS = ("kind", "name", "first", "second", "difference", "weeks_higher", "range",
                   "verdict")  # fmt: skip
STAGE_SLICES = ("all", "no_history", "new_article")


# ---------------------------------------------------------------- the answers


def t_answers(run: FinalTestRun, week: str, permit: FinalTestPermit) -> WeekAnswers:
    """A T week's answers through the evaluation's door (the gate's permit).

    With stage 3's slices, as stage 4's week_answers builds them.
    """
    ranking, _ = week_view(run, week)
    paths, preprocess = ranking.paths, ranking.preprocess
    slices = ranking.stage3.settings.slices
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    fold = run.manifest.get(week)
    answers = load_t_eval_answers(
        transactions, catalog, fold, run.manifest, preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset, permit,
    )  # fmt: skip
    articles = article_freshness_slices(answers.labels, transactions, fold.anchor,
                                        preprocess.day_zero, slices.new_article_days)  # fmt: skip
    users = user_history_slices(answers.queries, transactions, fold.anchor, preprocess.day_zero,
                                slices.recent_purchase_days)  # fmt: skip
    labels = week_labels(answers.queries, answers.labels, articles, users)
    queries = answers.queries.select(QUERY_ID, "customer_idx").sort(QUERY_ID)
    return WeekAnswers(labels, answers.labels.select(PAIR).unique().sort(PAIR), queries,
                       users.select(QUERY_ID, USER_SLICE), articles)  # fmt: skip


def rehearsal_answers(run: FinalTestRun, week: str, part: str) -> WeekAnswers:
    """V4's answers through stage 4's door (the rehearsal's purpose, recorded first)."""
    ranking, _ = week_view(run, week)
    return week_answers(ranking, week, (part, run.purpose("v4")))


# ---------------------------------------------------------------- what is measured


def read_parts(folder: Path, columns: Sequence[str] | None = None) -> pl.DataFrame:
    """Every part of a committed folder, concatenated."""
    parts = part_files(verified_folder(folder))
    names = None if columns is None else list(columns)
    return pl.concat([pl.read_parquet(path, columns=names) for path in parts])


def v1_top(run: FinalTestRun, week: str) -> pl.DataFrame:
    """v1's prediction set of the week (its tick's top.parquet) as query_id, article_idx, rank."""
    v1_root = run.paths.other_state_root(run.evaluation.v1_state)
    anchor: date = run.manifest.get(week).anchor
    top = pl.read_parquet(StateLayout(v1_root).prediction_file(anchor))
    queries = read_week_queries(run.candidates_paths(week), week).select(QUERY_ID, "customer_idx")
    joined = top.join(queries, on="customer_idx", how="inner")
    return joined.select(pl.col(QUERY_ID).cast(pl.Int32), pl.col(ARTICLE_IDX).cast(pl.Int32),
                         pl.col("rank"))  # fmt: skip


def order_values(
    top: pl.DataFrame, answers: WeekAnswers, week: str, k: int
) -> dict[str, tuple[float, int]]:
    """Slice -> (the sum of AP@k, the queries) of one Top-12 (stage 4's ap_sum)."""
    return {name: ap_sum(top, slice_labels(answers, week, name), k) for name in STAGE_SLICES}


def bound_values(
    panel: pl.DataFrame, answers: WeekAnswers, week: str, k: int
) -> dict[str, tuple[float, int]]:
    """Slice -> (the sum of the upper bound, the queries) given the panel (stage 4's)."""
    return {name: upper_bound_sum(panel, slice_labels(answers, week, name), k)
            for name in STAGE_SLICES}  # fmt: skip


def stage_sums(keys: pl.DataFrame, labels: WeekLabels) -> dict[str, float]:
    """The sums of a pair set (the union at 800, or the panel).

    As stage 4's panel report reads them: recall_sum (by query), new_hits and new_labels (by
    label), nohist_recall_sum and nohist_queries, queries.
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
    """The ratio numerator / denominator, NaN when the denominator is 0 (no label)."""
    return numerator / denominator if denominator else float("nan")


def stage_values(
    union: Mapping[str, float], panel: Mapping[str, float]
) -> dict[str, dict[str, float]]:
    """Each stage's value by slice, from the sums of the union at 800 and of the panel.

    As stage 4's panel report (hmrec.preranking.panel_plan.Slices): recall and the no-history
    slice pooled by query, the new-article slice pooled by label; retention = panel / union.
    """
    union_values = {
        "all": ratio(union["recall_sum"], union["queries"]),
        "no_history": ratio(union["nohist_recall_sum"], union["nohist_queries"]),
        "new_article": ratio(union["new_hits"], union["new_labels"]),
    }
    panel_values = {
        "all": ratio(panel["recall_sum"], panel["queries"]),
        "no_history": ratio(panel["nohist_recall_sum"], panel["nohist_queries"]),
        "new_article": ratio(panel["new_hits"], panel["new_labels"]),
    }
    retention = {name: ratio(panel_values[name], union_values[name]) for name in panel_values}
    return {"union_recall_800": union_values, "panel_recall_300": panel_values,
            "retention": retention}  # fmt: skip


def measure_week(
    run: FinalTestRun, week: str, answers: WeekAnswers, with_v1: bool
) -> list[dict[str, str]]:
    """Every value of one week (see the module docstring), as rows of the values table."""
    k = run.evaluation.k
    state = run.paths
    rows: list[dict[str, str]] = []
    tops = {order: read_parts(state.final_test_dir(f"{TOP12}-{order}", week))
            for order in FROZEN_ORDERS}  # fmt: skip
    if with_v1:
        tops["v1"] = v1_top(run, week)
    panel = read_parts(state.prerank_search_dir("m0-panels", week), [QUERY_ID, ARTICLE_IDX])
    for order, top in tops.items():
        rows += value_rows(week, "order", order, order_values(top, answers, week, k))
    rows += value_rows(week, "order", "upper_bound", bound_values(panel, answers, week, k))
    union = read_parts(state.prerank_output_dir(week, "table"), [QUERY_ID, ARTICLE_IDX])
    sums = {"union": stage_sums(union, answers.labels), "panel": stage_sums(panel, answers.labels)}
    for name in ("union", "panel"):
        for key, total in sums[name].items():
            rows.append(row(week, "stage_sum", name, key, 0, total, total))
    for stage, by_slice in stage_values(sums["union"], sums["panel"]).items():
        for name, value in by_slice.items():
            rows.append(row(week, "stage", stage, name, 0, value, value))
    return rows


def row(week: str, kind: str, name: str, slice_name: str, count: int, total: float,
        value: float) -> dict[str, str]:  # fmt: skip
    """One row of the values table."""
    return {"week": week, "kind": kind, "name": name, "slice": slice_name, "count": str(count),
            "total": repr(total), "value": repr(value)}  # fmt: skip


def value_rows(
    week: str, kind: str, name: str, values: Mapping[str, tuple[float, int]]
) -> list[dict[str, str]]:
    """The rows of one order's values (its AP sums and queries by slice)."""
    out = []
    for slice_name, (total, count) in values.items():
        value = total / count if count else float("nan")
        out.append(row(week, kind, name, slice_name, count, total, value))
    return out


def pooled_rows(rows: Sequence[Mapping[str, str]], weeks: Sequence[str]) -> list[dict[str, str]]:
    """The orders pooled by query over the weeks and their weekly means."""
    out = []
    keys = sorted({(r["name"], r["slice"]) for r in rows if r["kind"] == "order"})
    for name, slice_name in keys:
        mine = [r for r in rows if r["kind"] == "order" and (r["name"], r["slice"]) ==
                (name, slice_name) and r["week"] in weeks]  # fmt: skip
        total, count = sum(float(r["total"]) for r in mine), sum(int(r["count"]) for r in mine)
        out.append(row("+".join(weeks), "order", name, slice_name, count, total,
                       total / count if count else float("nan")))  # fmt: skip
        mean = sum(float(r["value"]) for r in mine) / len(mine)
        out.append(row("weekly_mean", "order", name, slice_name, 0, mean, mean))
    return out


# ---------------------------------------------------------------- the rehearsal (m0)


def lock_record(run: FinalTestRun, week: str) -> dict[tuple[str, str], float]:
    """(order, slice) -> the record's MAP@12 of the week.

    The records are the lock's check (lock-blend, lock-dcn), stage 4's baselines and v1's tick
    (configs/v2/ranking.yaml's quote).
    """
    final = run.state("final").state_root / "results"
    records: dict[tuple[str, str], float] = {}
    for table, names in (("final_sums_lock-blend.csv", {"lock-blend": "blend",
                                                        "lock-lightgbm-alone": "lightgbm"}),
                         ("final_sums_lock-dcn.csv", {"lock-dcnv2": "dcnv2"})):  # fmt: skip
        for item in read_rows(
            final / table, ("run", "target", "point", "slice", "queries", "ap_sum")
        ):
            if item["target"] == week and item["run"] in names:
                value = float(item["ap_sum"]) / int(item["queries"])
                records[(names[item["run"]], item["slice"])] = value
    baselines = run.state("ranking").state_root / "results" / "baselines_labels.csv"
    for item in read_rows(
        baselines, ("week", "order", "slice", "queries", "ap_sum", "map_at_k", "k")
    ):
        # The table also quotes v1's records (rows "v1_record_*"); only stage 4's three orders
        # are measured again here.
        if item["week"] == week and item["order"] in BASELINE_ORDERS:
            records[(item["order"], item["slice"])] = float(item["map_at_k"])
    ranking_config = yaml.safe_load(run.m0.paths.ranking_config_file.read_text(encoding="utf-8"))
    v1 = ranking_config["baselines"]["v1_record"]["v2_runtime"]["weeks"][week]
    records[("v1", "all")] = float(v1)
    return records


def stage_record(run: FinalTestRun, week: str) -> dict[tuple[str, str], float]:
    """(stage, slice) -> stage 4's panel report of the week."""
    path = run.state("ranking").state_root / "results" / "panel_report_m0-panels.csv"
    columns = ("weeks", "source", "recall", "union", "retention", "new", "new_union",
               "new_retention", "new_ratio", "no_history", "no_history_union",
               "no_history_retention", "no_history_ratio", "gate_ratio", "gates")  # fmt: skip
    found = [item for item in read_rows(path, columns) if item["weeks"] == week]
    if len(found) != 1:
        raise ValueError(f"the panel report has no single row of {week}")
    item = found[0]
    return {
        ("union_recall_800", "all"): float(item["union"]),
        ("union_recall_800", "no_history"): float(item["no_history_union"]),
        ("union_recall_800", "new_article"): float(item["new_union"]),
        ("panel_recall_300", "all"): float(item["recall"]),
        ("panel_recall_300", "no_history"): float(item["no_history"]),
        ("panel_recall_300", "new_article"): float(item["new"]),
        ("retention", "all"): float(item["retention"]),
        ("retention", "no_history"): float(item["no_history_retention"]),
        ("retention", "new_article"): float(item["new_retention"]),
    }  # fmt: skip


def rehearsal_checks(evaluation: EvalSettings, measured: Sequence[Mapping[str, str]],
                     records: Mapping[tuple[str, str], float]) -> list[dict[str, str]]:  # fmt: skip
    """Every record against the measured value of the same (name, slice), with its tolerance."""
    values = {(r["name"], r["slice"]): float(r["value"]) for r in measured
              if r["kind"] in ("order", "stage")}  # fmt: skip
    out = []
    for (name, slice_name), record in sorted(records.items()):
        tolerance = (
            evaluation.gpu_within if name in evaluation.gpu_orders else evaluation.exact_within
        )
        mine = values[(name, slice_name)]
        gap = 0.0 if mine == record else abs(mine - record) / max(abs(record), 1e-300)
        out.append({"name": name, "slice": slice_name, "measured": repr(mine),
                    "record": repr(record), "relative_difference": repr(gap),
                    "tolerance": repr(tolerance), "passed": str(gap <= tolerance)})  # fmt: skip
    return out


def fingerprint(project_root: Path, evaluation: EvalSettings) -> str:
    """The sha256 of the code and the configs (hmrec.code_tree over the gate's entries)."""
    return code_tree_sha256(project_root, evaluation.gate.fingerprint_entries)


def rehearse(run: FinalTestRun, part: str) -> list[dict[str, str]]:
    """r-eval: V4's values against their records; the rehearsal row (passed or failed).

    Raises:
        ValueError: If a value is outside its tolerance (after the failed row is written).
    """
    week = run.settings.rehearsal_week
    answers = rehearsal_answers(run, week, part)
    measured = measure_week(run, week, answers, with_v1=True)
    # Each attempt writes its own tables (named by its run): an attempt that stopped keeps its
    # table, which is never replaced, and a second measurement's sums may differ in the last bits.
    write_once(run.results / f"final_eval_rehearsal_values_{run.run_id}.csv", VALUE_COLUMNS,
               measured)  # fmt: skip
    records = {**lock_record(run, week), **stage_record(run, week)}
    checks = rehearsal_checks(run.evaluation, measured, records)
    write_once(run.results / f"final_eval_rehearsal_checks_{run.run_id}.csv", CHECK_COLUMNS,
               checks)  # fmt: skip
    failed = [check for check in checks if check["passed"] != "True"]
    append_row(run.results / Path(run.evaluation.gate.rehearsal_table).name, REHEARSAL_COLUMNS, {
        "status": FAILED if failed else PASSED, "week": week, "n_checks": str(len(checks)),
        "failed_checks": str(len(failed)),
        "fingerprint": fingerprint(run.paths.project_root, run.evaluation),
        "image_commit": run.stamp.git_commit, "image_digest": run.runtime.image_digest,
        "git_commit": run.stamp.git_commit, "run_id": run.run_id, "checked_at": now_utc(),
    })  # fmt: skip
    if failed:
        raise ValueError(
            f"the evaluation's rehearsal fails on {[(c['name'], c['slice']) for c in failed]}"
        )
    return checks


# ---------------------------------------------------------------- the T evaluation (m1)


def pooled_value(
    rows: Sequence[Mapping[str, str]], name: str, weeks: Sequence[str]
) -> tuple[float, list[float]]:
    """(the pooled MAP@12 of an order over the weeks, its value in each week), slice "all"."""
    mine = {
        r["week"]: r for r in rows if (r["kind"], r["name"], r["slice"]) == ("order", name, "all")
    }
    total = sum(float(mine[week]["total"]) for week in weeks)
    count = sum(int(mine[week]["count"]) for week in weeks)
    return total / count, [float(mine[week]["value"]) for week in weeks]


def verdict_rows(evaluation: EvalSettings, rows: Sequence[Mapping[str, str]],
                 weeks: Sequence[str]) -> list[dict[str, str]]:  # fmt: skip
    """The predictions, the descriptions and the Kaggle choice applied to the numbers."""
    out: list[dict[str, str]] = []
    items: list[Prediction | Description] = [*evaluation.predictions, *evaluation.descriptions]
    for item in items:
        first, first_weeks = pooled_value(rows, item.first, weeks)
        second, second_weeks = pooled_value(rows, item.second, weeks)
        difference = first / second - 1.0
        higher = sum(a > b for a, b in zip(first_weeks, second_weeks, strict=True))
        if isinstance(item, Prediction):
            verdict, band = item.verdict(difference), f"[{item.low:g}, {item.high:g}]"
            kind = "prediction"
        else:
            verdict = str(item.holds(difference, higher)).lower()
            band, kind = f">= {item.margin:g} and >= {item.weeks} weeks", "description"
        out.append({"kind": kind, "name": item.name, "first": item.first, "second": item.second,
                    "difference": repr(difference), "weeks_higher": str(higher), "range": band,
                    "verdict": verdict})  # fmt: skip
    blend, _ = pooled_value(rows, evaluation.kaggle_first_choice, weeks)
    other, _ = pooled_value(rows, evaluation.kaggle_otherwise, weeks)
    choice = evaluation.kaggle_first_choice if blend >= other else evaluation.kaggle_otherwise
    out.append(
        {
            "kind": "kaggle",
            "name": "submission",
            "first": evaluation.kaggle_first_choice,
            "second": evaluation.kaggle_otherwise,
            "difference": repr(blend / other - 1.0),
            "weeks_higher": "",
            "range": "first unless below the second",
            "verdict": choice,
        }
    )
    return out


def evaluate_t(
    run: FinalTestRun, out: RecallDiagnosisPaths, permit: FinalTestPermit
) -> dict[str, Any]:
    """m1: T1-T4 measured once, pooled, the verdicts; the result table written last, once."""
    weeks = run.evaluation.t.weeks
    rows: list[dict[str, str]] = []
    for week in weeks:
        rows += measure_week(run, week, t_answers(run, week, permit), with_v1=True)
    rows += pooled_rows(rows, weeks)
    results = out.state_root / "results"
    verdicts = verdict_rows(run.evaluation, rows, weeks)
    write_once(results / "final_eval_t_verdicts.csv", VERDICT_COLUMNS, verdicts)
    write_once(results / Path(run.evaluation.gate.result_table).name, VALUE_COLUMNS, rows)
    return {"weeks": list(weeks), "rows": len(rows), "verdicts": verdicts}
