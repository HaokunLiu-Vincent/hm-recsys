"""The lock of v2's pre-ranker (v2-s3-m2; docs/proposal.md §5.9).

configs/v2/prerank.lock.yaml is written once on the laptop (scripts/v2_prerank_lock.py) from
committed files only, and never replaced. It names:

    the choice         the user's choice of 2026-12-07 (v2-s3-m1's run A at 50 trees), and that
                       it was made after the F1-F4 results were seen
    the configuration  the arm (LightGBM), its parameters and the fixed ones of the search
    the features       the groups and their columns (configs/v2/preranking_columns.yaml and its
                       sha256), the categorical columns
    the depth          by the depth rule (hmrec.preranking.panel_plan), with its checks
    the sampling       m0's samples: the first `negatives` x P negatives of each query, rows
                       with depth <= the locked depth
    the window         each F week's model is trained on the four weeks before it
    the cut            300 rows per query
    the model          the run whose models the panels use, each model file with its sha256
                       (from the model's record) and lambdarank's truncation level
    the measured values  the scoring at the four depths (Recall@100-500, the retention, the
                       slices and their gate ratios), the model at the locked depth, the cost
    the panels         where they are written (by the panels' run, after the lock)
    the source         the commit the lock was written at, each run's commit and image, and
                       every table read, with its sha256

This module imports neither polars, torch nor lightgbm.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hmrec.csv_records import read_rows
from hmrec.locks import file_sha256
from hmrec.preranking.panel_plan import LockedModel, PanelStatus, Slices, pooled_slices
from hmrec.preranking.search_plan import LgbConfig, RunResult
from hmrec.preranking.search_records import (
    RUN_COLUMNS,
    RUNS,
    SEARCH_SUM_COLUMNS,
    SUMS,
    TIMING,
    TIMING_COLUMNS,
    cost_of,
    table_file,
)

HEADER = (
    "# The lock of v2's pre-ranker (v2-s3-m2; docs/proposal.md §5.9).\n"
    "# Written once by scripts/v2_prerank_lock.py from committed tables; never edited or\n"
    "# replaced. The panels of F1-F4 and every later use of the pre-ranker read only this file.\n"
)
MODEL_FILE = "model.txt"
PANEL_COLUMNS = ("query_id", "article_idx", "score", "rank")


@dataclass(frozen=True)
class LockTables:
    """The committed folders the lock is written from.

    Attributes:
        m1: results/v2_s3_m1 (the source run's tables).
        m2: results/v2_s3_m2 (m2's runs' tables).
        records: results/v2_s3_m2/target_records/{run}/{week}.json (copies of the records).
        project_root: The repository, for the tables' paths in the lock.
    """

    m1: Path
    m2: Path
    records: Path
    project_root: Path

    def table(self, kind: str, run: str) -> Path:
        """A run's table: m2's folder if it is there, else m1's."""
        mine = table_file(self.m2, kind, run)
        return mine if mine.exists() else table_file(self.m1, kind, run)


def slices_entry(slices: Slices, gate_ratio: float) -> dict[str, Any]:
    """The pooled values and gate ratios of one (point, depth, K)."""
    return {
        "recall": slices.recall, "union_recall": slices.union, "retention": slices.retention,
        "new_article_recall": slices.new, "new_article_union": slices.new_union,
        "new_article_ratio": slices.new_ratio, "no_history_recall": slices.no_history,
        "no_history_union": slices.no_history_union,
        "no_history_ratio": slices.no_history_ratio,
        "gates": "pass" if not slices.failed_gates(gate_ratio) else "fail",
    }  # fmt: skip


def depth_entries(
    rows: Sequence[Mapping[str, str]], targets: Sequence[str], point: int,
    cuts: tuple[Sequence[int], Sequence[int], int, float],
) -> list[dict[str, Any]]:  # fmt: skip
    """The scoring at each depth: Recall@K for each K, and the slices at the cut.

    Args:
        rows: The scoring's sums rows.
        targets: F1-F4.
        point: The trees.
        cuts: (the depths, the Ks, the cut, the gate ratio).
    """
    depths, ks, cut, gate_ratio = cuts
    entries = []
    for depth in depths:
        recall = {f"recall_at_{k}": pooled_slices(rows, targets, (point, depth, k)).recall
                  for k in ks}  # fmt: skip
        at_cut = slices_entry(pooled_slices(rows, targets, (point, depth, cut)), gate_ratio)
        entries.append({"depth": depth, **recall, "at_cut": at_cut})
    return entries


def week_values(result: RunResult, at: tuple[int, int, int], targets: Sequence[str]) -> dict:
    """{week: Recall@K} of a run at (point, depth, K)."""
    value = result.at(*at)
    return dict(zip(targets, value.weeks, strict=True))


def target_record(tables: LockTables, run: str, target: str) -> dict[str, Any]:
    """The committed copy of a target's record (results/v2_s3_m2/target_records)."""
    path = tables.records / run / f"{target}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def model_entries(tables: LockTables, model: LockedModel, targets: Sequence[str]) -> dict:
    """Each F week's model file (relative to the state), its sha256 and truncation level."""
    entries = {}
    for target in targets:
        record = target_record(tables, model.run, target)
        if record["run"] != model.run or record["target"] != target:
            raise ValueError(f"{model.run} {target}: the record is another run's or week's")
        entries[target] = {
            "file": f"prerank_search/{model.run}/{target}/{MODEL_FILE}",
            "sha256": record["files"][MODEL_FILE],
            "lambdarank_truncation_level": record["truncation"],
        }  # fmt: skip
    return entries


def cost_entry(tables: LockTables, model: LockedModel) -> dict[str, Any]:
    """The model run's computed cost per week at its trees (training plus scoring)."""
    rows = [row for row in read_rows(tables.table(TIMING, model.run), TIMING_COLUMNS)
            if int(row["point"]) == model.trees]  # fmt: skip
    per_week = {row["target"]: cost_of(row) for row in rows}
    return {"usd_per_week": sum(per_week.values()) / len(per_week), "weeks": per_week,
            "basis": "computed: the timed seconds / 3600 x the machine's price (not the "
                     "bill); training to the trees plus scoring every candidate"}  # fmt: skip


def run_entries(tables: LockTables, runs: Sequence[str]) -> dict[str, dict[str, str]]:
    """Each run's machine, threads, image and commit (its search_runs row)."""
    entries = {}
    for run in runs:
        (row,) = read_rows(tables.table(RUNS, run), RUN_COLUMNS)
        entries[run] = {key: row[key] for key in ("machine_type", "num_threads", "image_digest",
                                                    "git_commit", "finished_at_utc")}  # fmt: skip
    return entries


def table_entries(tables: LockTables, runs: Sequence[str]) -> dict[str, str]:
    """Every table and record the lock reads, relative to the repository, with its sha256."""
    paths = [tables.table(kind, run) for run in runs for kind in (SUMS, TIMING, RUNS)]
    paths += sorted((tables.records).rglob("*.json"))
    return {str(path.relative_to(tables.project_root)): file_sha256(path) for path in paths}


@dataclass(frozen=True)
class LockContext:
    """Everything the lock is written from, besides the tables' folders.

    Attributes:
        status: m2's plan resolved over the committed tables (its model must be known).
        results: Every finished run's measures (m1's and m2's).
        config: The locked configuration (the choice at the locked depth).
        fixed: LightGBM's fixed parameters of the search (configs/v2/preranking_search.yaml).
        targets: F week -> the four weeks its model is trained on.
        features: (the groups' columns, the categorical columns, the columns file, its sha256).
        sampling: (m0's seed, m0's negatives per positive, the cut, the gate ratio).
        choice: (the source run, the date of the choice, where the decision is written).
        panels: (the panels' run, the state).
        commit: The commit the lock is written at (a clean working tree).
    """

    status: PanelStatus
    results: Mapping[str, RunResult]
    config: LgbConfig
    fixed: Mapping[str, Any]
    targets: Mapping[str, Sequence[str]]
    features: tuple[Sequence[str], Sequence[str], str, str]
    sampling: tuple[int, int, int, float]
    choice: tuple[str, str, str]
    panels: tuple[str, str]
    commit: str


def configuration_entry(context: LockContext) -> dict[str, Any]:
    """The arm's parameters: the locked configuration and the search's fixed ones."""
    config = context.config
    return {
        "objective": config.objective, "learning_rate": config.learning_rate,
        "num_trees": config.num_trees, "num_leaves": config.num_leaves,
        "min_data_in_leaf": config.min_data_in_leaf,
        "lambdarank_truncation_level": "the longest sampled query of the model's training "
                                       "rows (per model, below)",
        "fixed": dict(context.fixed),
        "num_threads": "the v2 runtime's thread count (each run's record names it, below)",
    }  # fmt: skip


def features_entry(context: LockContext) -> dict[str, Any]:
    """The groups, their columns in table order, and the categorical columns."""
    columns, categorical, path, sha256 = context.features
    return {"groups": list(context.config.groups), "columns": list(columns),
            "categorical": [name for name in categorical if name in columns],
            "columns_file": path, "columns_file_sha256": sha256}  # fmt: skip


def sampling_entry(context: LockContext) -> dict[str, Any]:
    """The training samples and the window."""
    seed, stored, _, _ = context.sampling
    return {
        "source": f"m0's samples (configs/v2/preranking.yaml: sampling, seed {seed}, "
                  f"{stored} negatives per positive in drawn order)",
        "negatives_per_positive": context.config.negatives,
        "kept": "the first negatives_per_positive x P negatives of each query, rows with "
                "depth <= the locked depth",
        "training_window": {"weeks_before_target": 4,
                            "targets": {t: list(w) for t, w in context.targets.items()}},
    }  # fmt: skip


def measured_entry(context: LockContext, tables: LockTables) -> dict[str, Any]:
    """The scoring at the four depths, the depth rule, the model at the locked depth, the cost."""
    status, model = context.status, context.status.model
    assert model is not None and status.depth is not None
    targets = list(context.targets)
    _, _, cut, gate_ratio = context.sampling
    final = next(name for name, run in status.named.items() if run.stage == "final")
    final_rows = read_rows(tables.table(SUMS, final), SEARCH_SUM_COLUMNS)
    depths = [depth for depth, _ in status.depth_values]
    ks = sorted({int(row["k"]) for row in final_rows})
    checks = [{"candidate": item.candidate, "reference": item.reference,
               "difference": item.difference, "margin": item.margin,
               "weeks_better": item.weeks_better, "beats": item.beats}
              for item in status.depth_checks]  # fmt: skip
    at = (model.trees, model.depth, cut)
    return {
        "scoring": {"run": final, "trees": model.trees,
                    "depths": depth_entries(final_rows, targets, model.trees,
                                            (depths, ks, cut, gate_ratio))},
        "depth_rule": {"rule": "the shallowest depth that no deeper depth beats "
                               "(configs/selection_rule.yaml)", "checks": checks},
        "at_locked_depth": {"run": model.run, "recall_at_300_weeks":
                            week_values(context.results[model.run], at, targets),
                            **slices_entry(status.slices[model.run], gate_ratio)},
        "cost": cost_entry(tables, model),
        "gate_ratio": gate_ratio,
    }  # fmt: skip


def lock_document(context: LockContext, tables: LockTables) -> dict[str, Any]:
    """The lock's content (see the module docstring).

    Raises:
        ValueError: If the plan has no model yet, or m2 stopped.
    """
    status, model = context.status, context.status.model
    if model is None or status.stopped:
        raise ValueError(f"no lock: the model is not known or m2 stopped ({status.stopped})")
    source, chosen_on, decision = context.choice
    panels_run, state = context.panels
    runs = [source, *[name for name in status.named if name != context.panels[0]]]
    return {
        "milestone": "v2-s3-m2", "arm": "lightgbm",
        "choice": {"source": source, "source_milestone": "v2-s3-m1", "trees": model.trees,
                   "chosen_on": chosen_on, "decision": decision,
                   "chosen_after_results": "the configuration was added after the F1-F4 "
                                           "results of the search were seen; its gain may be "
                                           "slightly optimistic"},
        "configuration": configuration_entry(context),
        "features": features_entry(context),
        "depth": model.depth, "cut": context.sampling[2],
        "sampling": sampling_entry(context),
        "model": {"run": model.run, "state": state, "trees": model.trees,
                  "files": model_entries(tables, model, list(context.targets))},
        "measured": measured_entry(context, tables),
        "panels": {"run": panels_run, "state": state, "weeks": list(context.targets),
                   "folder": f"prerank_search/{panels_run}/{{week}}",
                   "columns": list(PANEL_COLUMNS)},
        "source": {"commit": context.commit, "runs": run_entries(tables, runs),
                   "tables": table_entries(tables, runs),
                   "labels_read": "label sets of F1-F4 only (label_access_{run}.csv)"},
    }  # fmt: skip


def write_lock(path: Path, document: Mapping[str, Any]) -> str:
    """Write the lock once; returns its sha256.

    Raises:
        FileExistsError: If the lock exists (it is never replaced).
    """
    if path.exists():
        raise FileExistsError(f"{path} exists; the lock is written once")
    path.write_text(HEADER + yaml.safe_dump(dict(document), sort_keys=False), encoding="utf-8")
    return file_sha256(path)


@dataclass(frozen=True)
class PrerankLock:
    """What a job reads from the lock.

    Attributes:
        model: The model's run, trees and depth.
        state: The state that holds the model and the panels.
        columns: The feature columns, in table order.
        cut: The rows kept per query.
        model_sha256: F week -> the sha256 of its model file.
        panels_run: The panels' run.
    """

    model: LockedModel
    state: str
    columns: tuple[str, ...]
    cut: int
    model_sha256: dict[str, str]
    panels_run: str


def load_prerank_lock(path: Path) -> PrerankLock | None:
    """The lock, or None if it does not exist yet."""
    if not path.exists():
        return None
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    model = raw["model"]
    return PrerankLock(
        LockedModel(str(model["run"]), int(model["trees"]), int(raw["depth"])),
        str(model["state"]), tuple(str(name) for name in raw["features"]["columns"]),
        int(raw["cut"]), {str(week): str(entry["sha256"]) for week, entry in
                          model["files"].items()}, str(raw["panels"]["run"]),
    )  # fmt: skip
