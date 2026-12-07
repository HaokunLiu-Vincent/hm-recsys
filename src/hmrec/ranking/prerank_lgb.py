"""The pre-ranker's V models and the V panels (v2-s4-m0, items 3 and 4; LightGBM side).

docs/proposal.md §5.10. The locked pre-ranker (configs/v2/prerank.lock.yaml: LightGBM, run A at
50 trees, depth 800, 40 negatives per positive) is trained with stage 3's code
(hmrec.preranking.lgb_search: the Dataset built file by file, the lock's parameters, the job's
threads) on the samples of the four weeks before each target:

    models   m0-models: F4's model first, trained again on D4, F1, F2 and F3 from stage 3's
             samples; the sha256 of its model file must equal the lock's, or the job stops
             (the user's instruction: nothing is changed to make it pass). Then the models that
             predict V1-V4 (V1 from F1-F4, ..., V4 from F4 and V1-V3), the V weeks' samples
             from stage 4's state. Each model is committed with its record and sha256.
    panels   m0-panels: each V week's table at depth 800 scored by its model at the lock's
             trees; the top 300 of each query (score DESC, article_idx ASC) with score and rank,
             one file per table part (stage 3's PanelScorer), written once. Checks: the panel
             read back has at most 300 rows a query, ranks 1..n, no repeated pair; its
             Recall@300, new-article hits and no-history recall from a join with the labels
             equal the scoring's sums (the hits exactly, the sums within 1e-9). Reported per
             week and pooled, next to F1-F4's of v2-s3-m2: Recall@300, the union recall at 800,
             the retention and the two slices with their gate ratios. The lock does not change.

Each target is committed to prerank_search/{run}/{week}/ of stage 4's state with its record
written last, so a job started again computes only what is missing. Its folders are read from
local copies checked against their records (stage 3's LocalCopies).

LightGBM side: this module never imports torch (AGENTS.md §5).
"""

import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import polars as pl

from hmrec.cloud_costs import load_v2_cloud_config
from hmrec.config import load_selection_rule
from hmrec.csv_records import read_rows
from hmrec.eval.label_access import RANK_PANEL_LABELS_PURPOSE
from hmrec.locks import file_sha256
from hmrec.preranking.lgb_panels import PanelScorer, panel_shape, panel_sums
from hmrec.preranking.lgb_search import MODEL_FILE, build_dataset, lgb_params, train_booster
from hmrec.preranking.measure import start_sums
from hmrec.preranking.panel_plan import Slices, pooled_slices
from hmrec.preranking.search_context import SearchRun, load_settings
from hmrec.preranking.search_inputs import longest_query, query_sizes, read_index
from hmrec.preranking.search_job import (
    LocalCopies,
    TargetClock,
    local_copies,
    read_table_part,
    scored_rows,
    search_sum_rows,
)
from hmrec.preranking.search_measure import add_union
from hmrec.preranking.search_plan import LIGHTGBM, LgbConfig, RunSpec
from hmrec.preranking.search_records import SEARCH_SUM_COLUMNS, SUMS, table_file
from hmrec.preranking.training_rows import MEMORY_COLUMNS, tracked_step
from hmrec.r6_search.records import (
    commit_folder,
    output_is_done,
    output_record,
    part_table_file,
    verified_folder,
)
from hmrec.ranking.answers import week_answers
from hmrec.ranking.context import (
    RankingRun,
    locked_config,
    prerank_view,
    read_lock_document,
)
from hmrec.ranking.records import write_once
from hmrec.ranking.steps import MODELS_RUN, PANELS_RUN
from hmrec.recall_search.measure import WeekLabels
from hmrec.union_search.parts import part_files

SAMPLES, TABLE, RESULTS = "samples", "table", "results"
MODEL_COLUMNS = (
    "run_id", "run", "target", "training_weeks", "train_rows", "train_queries", "truncation",
    "read_seconds", "dataset_seconds", "train_seconds", "model_sha256", "lock_sha256",
    "equals_lock", "num_threads", "machine_type", "git_commit", "finished_at_utc",
)  # fmt: skip
PANEL_CHECK_COLUMNS = (
    "run", "week", "model_sha256", "trees", "depth", "cut", "queries", "queries_with_rows",
    "rows", "max_rows_per_query", "recall_sum", "scoring_recall_sum", "new_hits",
    "scoring_new_hits", "nohist_recall_sum", "scoring_nohist_recall_sum",
    "largest_relative_difference", "passed",
)  # fmt: skip
REPORT_COLUMNS = (
    "weeks", "source", "recall", "union", "retention", "new", "new_union", "new_retention",
    "new_ratio", "no_history", "no_history_union", "no_history_retention", "no_history_ratio",
    "gate_ratio", "gates",
)  # fmt: skip
SUM_TOLERANCE = 1e-9


def search_view(run: RankingRun) -> SearchRun:
    """Stage 3's search context on stage 4's state: its LightGBM settings, the prices."""
    paths = run.paths
    return SearchRun(prerank_view(run), paths, load_settings(paths),
                     load_selection_rule(paths.selection_rule_file),
                     load_v2_cloud_config(paths.v2_cloud_config_file),
                     RANK_PANEL_LABELS_PURPOSE)  # fmt: skip


def checked_config(run: RankingRun, search: SearchRun) -> LgbConfig:
    """The lock's configuration, its columns and fixed parameters checked against the lock.

    Raises:
        ValueError: If the columns or the fixed parameters are not the lock's.
    """
    document = read_lock_document(run)
    config = locked_config(document)
    if run.stage3.columns.of_groups(config.groups) != run.prerank_lock.columns:
        raise ValueError("the locked configuration's columns are not the lock's")
    fixed = dict(document["configuration"]["fixed"])
    if fixed != dict(search.settings.lightgbm.fixed):
        raise ValueError("the search's fixed LightGBM parameters are not the lock's")
    return config


def training_weeks(run: RankingRun, search: SearchRun, target: str) -> tuple[str, ...]:
    """The four weeks before the target: the search's for F4, the settings' for a V week."""
    if target == run.settings.prerank.reproduce:
        return tuple(search.settings.training_weeks(target))
    return run.settings.prerank.targets[target]


def sample_folder(run: RankingRun, week: str) -> Path:
    """A training week's committed samples: stage 3's for a D or F week, stage 4's for a V week."""
    if week in run.settings.v_weeks:
        return run.paths.prerank_output_dir(week, SAMPLES)
    return run.prerank_paths.prerank_output_dir(week, SAMPLES)


def train_target(
    run: RankingRun, search: SearchRun, target: str, copies: LocalCopies
) -> tuple[lgb.Booster, dict[str, Any]]:
    """Train the locked configuration for one target; the model and its record fields."""
    config = checked_config(run, search)
    weeks = training_weeks(run, search, target)
    memory: list[dict[str, str]] = []
    view = prerank_view(run)
    started = time.perf_counter()
    with tracked_step(view, LIGHTGBM, f"{target} read_index", memory) as note:
        folders = {week: copies.folder(sample_folder(run, week)) for week in weeks}
        index = read_index(folders, config.negatives, config.depth)
        note.rows = index.rows
    read = time.perf_counter() - started
    truncation = longest_query(index)
    params = lgb_params(search, config, truncation)
    names = run.stage3.columns.of_groups(config.groups)
    started = time.perf_counter()
    with tracked_step(view, LIGHTGBM, f"{target} dataset", memory) as note:
        dataset = build_dataset(search, index, names, params)
        note.rows = index.rows
    prepared = time.perf_counter() - started
    with tracked_step(view, LIGHTGBM, f"{target} train", memory) as note:
        booster, ends = train_booster(params, dataset, config.num_trees)
        note.rows = index.rows
    fields = {"training_weeks": list(weeks), "train_rows": index.rows,
              "train_queries": int(query_sizes(index).size), "truncation": truncation,
              "read_seconds": read, "dataset_seconds": prepared, "train_seconds": ends[-1],
              "config": asdict(config), "memory": memory}  # fmt: skip
    return booster, fields


def lock_sha256(run: RankingRun, target: str) -> str:
    """The lock's sha256 of the target's model ("" for a V week, which the lock has none of)."""
    return run.prerank_lock.model_sha256.get(target, "")


def model_target(run: RankingRun, search: SearchRun, target: str) -> dict[str, Any]:
    """The target's committed model record (trained and committed if missing).

    Raises:
        ValueError: If the reproduced week's model differs from the lock's (checked on every
            run, also for a model committed before).
    """
    folder = run.paths.prerank_search_dir(MODELS_RUN, target)
    if not output_is_done(folder):
        with local_copies() as copies:
            booster, fields = train_target(run, search, target, copies)
        staged = run.paths.prerank_search_staging_dir(run.run_id) / MODELS_RUN / target
        staged.mkdir(parents=True, exist_ok=False)
        booster.save_model(str(staged / MODEL_FILE))
        commit_folder(staged, folder, {**fields, "run": MODELS_RUN, "target": target,
                                       "run_id": run.run_id,
                                       "finished_at_utc": now_utc()})  # fmt: skip
    record = output_record(verified_folder(folder))
    sha256 = str(record["files"][MODEL_FILE])
    expected = lock_sha256(run, target)
    if target == run.settings.prerank.reproduce and sha256 != expected:
        raise ValueError(
            f"{target}: the model trained again has sha256 {sha256}, the lock's "
            f"{expected}; v2-s4-m0 stops (nothing is changed to make it pass)"
        )
    return {**record, "model_sha256": sha256, "lock_sha256": expected}


def now_utc() -> str:
    """The UTC time to the second, ISO format."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def model_row(run: RankingRun, record: Mapping[str, Any]) -> dict[str, str]:
    """One row of prerank_models_{run}.csv."""
    expected = str(record["lock_sha256"])
    equals = "" if not expected else str(record["model_sha256"] == expected)
    return {
        "run_id": str(record["run_id"]), "run": MODELS_RUN, "target": str(record["target"]),
        "training_weeks": " ".join(record["training_weeks"]),
        "train_rows": str(record["train_rows"]), "train_queries": str(record["train_queries"]),
        "truncation": str(record["truncation"]), "read_seconds": repr(record["read_seconds"]),
        "dataset_seconds": repr(record["dataset_seconds"]),
        "train_seconds": repr(record["train_seconds"]),
        "model_sha256": str(record["model_sha256"]), "lock_sha256": expected,
        "equals_lock": equals, "num_threads": str(run.base.num_threads),
        "machine_type": run.runtime.machine_type, "git_commit": run.stamp.git_commit,
        "finished_at_utc": str(record["finished_at_utc"]),
    }  # fmt: skip


def run_models(run: RankingRun) -> None:
    """F4's model again (its sha256 checked first), then the models of V1-V4, then the tables."""
    search = search_view(run)
    targets = [run.settings.prerank.reproduce, *run.settings.prerank.targets]
    records = [model_target(run, search, target) for target in targets]
    results = run.paths.state_root / RESULTS
    write_once(table_file(results, "prerank_models", MODELS_RUN), MODEL_COLUMNS,
                    [model_row(run, record) for record in records])  # fmt: skip
    memory = [row for record in records for row in record["memory"]]
    write_once(table_file(results, "prerank_memory", MODELS_RUN), MEMORY_COLUMNS, memory)


# ---------------------------------------------------------------- the panels


def panel_target(run: RankingRun, week: str) -> tuple[Path, dict[str, Any]]:
    """The panel of one V week, written to a staging folder and checked."""
    lock = run.prerank_lock
    model = lock.model
    labels = week_answers(run, week, (PANELS_RUN, RANK_PANEL_LABELS_PURPOSE)).labels
    folder = verified_folder(run.paths.prerank_search_dir(MODELS_RUN, week))
    sha256 = file_sha256(folder / MODEL_FILE)
    booster = lgb.Booster(model_file=str(folder / MODEL_FILE))
    staged = run.paths.prerank_search_staging_dir(run.run_id) / PANELS_RUN / week
    staged.mkdir(parents=True, exist_ok=False)
    scorer = PanelScorer(booster, lock, staged, run.base.num_threads)
    names = list(lock.columns)
    sums, clock = start_sums(labels), TargetClock()
    started = time.perf_counter()
    with local_copies() as copies:
        for path in part_files(copies.folder(run.paths.prerank_output_dir(week, TABLE))):
            keys, values = read_table_part(path, names)
            part = scored_rows(keys, labels)
            add_union(sums, part, [model.depth])
            scorer(values, keys, part, sums, clock)
    seconds = time.perf_counter() - started
    spec = RunSpec(PANELS_RUN, "panels", locked_config(read_lock_document(run)))
    sum_rows = search_sum_rows(spec, week, sums, LIGHTGBM)
    check = check_panel(staged, labels, sum_rows, scorer)
    return staged, {"sums": sum_rows, "check": {**check, "model_sha256": sha256},
                    "seconds": seconds, "score_seconds": sum(clock.score.values())}  # fmt: skip


def check_panel(
    staged: Path, labels: WeekLabels, sum_rows: Sequence[Mapping[str, str]], scorer: PanelScorer
) -> dict[str, str]:
    """Read the week's panel back and check it against the scoring's sums (module docstring).

    Raises:
        ValueError: If a check fails.
    """
    lock = scorer.lock
    key = (str(lock.model.trees), str(lock.model.depth), str(lock.cut))
    mine = [row for row in sum_rows if (row["point"], row["depth"], row["k"]) == key]
    if len(mine) != 1:
        raise ValueError(f"the scoring has no single sums row at {key}")
    record = mine[0]
    panel = pl.concat([pl.read_parquet(path) for path in part_files(staged)])
    largest = panel_shape(panel, (scorer.expected_rows, scorer.expected_queries), lock.cut)
    recall_sum, new_hits, nohist_sum = panel_sums(panel, labels)
    theirs = (float(record["recall_sum"]), float(record["nohist_recall_sum"]))
    differences = [
        abs(value - other) / max(abs(other), 1e-300)
        for value, other in zip((recall_sum, nohist_sum), theirs, strict=True)
    ]
    passed = max(differences) <= SUM_TOLERANCE and new_hits == int(record["new_hits"])
    if not passed:
        raise ValueError(f"{record['week']}: the panel gives {recall_sum}, {new_hits}, "
                         f"{nohist_sum}; the scoring {record}")  # fmt: skip
    return {
        "run": PANELS_RUN, "week": record["week"], "trees": key[0], "depth": key[1],
        "cut": key[2], "queries": record["queries"],
        "queries_with_rows": str(scorer.expected_queries), "rows": str(panel.height),
        "max_rows_per_query": str(largest), "recall_sum": repr(recall_sum),
        "scoring_recall_sum": record["recall_sum"], "new_hits": str(new_hits),
        "scoring_new_hits": record["new_hits"], "nohist_recall_sum": repr(nohist_sum),
        "scoring_nohist_recall_sum": record["nohist_recall_sum"],
        "largest_relative_difference": repr(max(differences)), "passed": str(passed),
    }  # fmt: skip


def report_row(weeks: str, source: str, slices: Slices, gate_ratio: float) -> dict[str, str]:
    """One row of panel_report_{run}.csv."""
    new_retention = slices.new / slices.new_union
    nohist_retention = slices.no_history / slices.no_history_union
    gates = slices.failed_gates(gate_ratio)
    return {
        "weeks": weeks, "source": source, "recall": repr(slices.recall),
        "union": repr(slices.union), "retention": repr(slices.retention),
        "new": repr(slices.new), "new_union": repr(slices.new_union),
        "new_retention": repr(new_retention), "new_ratio": repr(slices.new_ratio),
        "no_history": repr(slices.no_history), "no_history_union": repr(slices.no_history_union),
        "no_history_retention": repr(nohist_retention),
        "no_history_ratio": repr(slices.no_history_ratio), "gate_ratio": repr(gate_ratio),
        "gates": "pass" if not gates else "; ".join(gates),
    }  # fmt: skip


def report_rows(
    run: RankingRun, v_rows: Sequence[Mapping[str, str]], f_rows: Sequence[Mapping[str, str]]
) -> list[dict[str, str]]:
    """Per week and pooled, the V panels' values, then F1-F4's of v2-s3-m2 (its record)."""
    model = run.prerank_lock.model
    at = (model.trees, model.depth, run.settings.cut)
    ratio = run.settings.gate_ratio
    rows = []
    for weeks, sums, source in ((run.settings.v_weeks, v_rows, PANELS_RUN),
                                (run.settings.f_weeks, f_rows, model.run)):  # fmt: skip
        for week in weeks:
            # pooled_slices takes exactly the rows of its targets.
            mine = [row for row in sums if row["week"] == week]
            rows.append(report_row(week, source, pooled_slices(mine, [week], at), ratio))
        mine = [row for row in sums if row["week"] in weeks]
        rows.append(report_row("+".join(weeks), source, pooled_slices(mine, list(weeks), at),
                               ratio))  # fmt: skip
    return rows


def run_panels(run: RankingRun) -> None:
    """Every V week's panel (a committed week is not computed again), then the tables."""
    records = []
    for week in run.settings.v_weeks:
        folder = run.paths.prerank_search_dir(PANELS_RUN, week)
        if not output_is_done(folder):
            staged, record = panel_target(run, week)
            commit_folder(staged, folder, {**record, "run": PANELS_RUN, "target": week,
                                           "run_id": run.run_id})  # fmt: skip
        records.append(output_record(verified_folder(folder)))
    results = run.paths.state_root / RESULTS
    sums = [row for record in records for row in record["sums"]]
    write_once(table_file(results, SUMS, PANELS_RUN), SEARCH_SUM_COLUMNS, sums)
    checks = [{column: str(record["check"][column]) for column in PANEL_CHECK_COLUMNS}
              for record in records]  # fmt: skip
    write_once(table_file(results, "panel_checks", PANELS_RUN), PANEL_CHECK_COLUMNS, checks)
    f_sums = read_rows(table_file(run.search_paths.state_root / RESULTS, SUMS,
                                  run.prerank_lock.model.run), SEARCH_SUM_COLUMNS)  # fmt: skip
    write_once(part_table_file(run.paths, "panel_report", PANELS_RUN), REPORT_COLUMNS,
                    report_rows(run, sums, f_sums))  # fmt: skip
