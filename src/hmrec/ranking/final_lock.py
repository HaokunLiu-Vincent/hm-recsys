"""The lock of the ranker of v2: configs/v2/rank.lock.yaml (v2-s4-m3; docs/proposal.md §5.13).

Written once, on the laptop, from committed tables and configs only (scripts/v2_rank_lock.py
write), and never edited or replaced. Every value comes from a file named under `sources`, with
its sha256; reading the lock checks them again.

    serve        the registered rule (the user's decision 2 of 2026-12-09): the blend serves if the
                 mean of the three blends (S2-f1 at 600 trees, seed 42, with each seed's C) is at
                 least 1% above S2-f1 at 600 trees and higher in at least 3 of 4 weeks; otherwise
                 LightGBM alone
    the arms     the LightGBM arm (S2-f1 at 600 trees, seed 42: m1's records) and the DCNv2 arm (C
                 seed 42: phase B's records), each in full, with its models' keys below the bucket
                 and their sha256
    measured     V1-V4: pooled, the four weeks, the two slices, with every seed's value
    the stop     the lock is not written if C-id or C-attention beats C (m3's records)

The keys of the models are their places below the bucket ("states/s4m1-lgb/..."), never a mount's
path (AGENTS.md §13). This module imports neither torch nor lightgbm.
"""

import csv
import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from hmrec.config import SelectionRule
from hmrec.preranking.search_rule import Value, check
from hmrec.ranking.dcn_search_records import blend_run, training_run
from hmrec.ranking.dcn_search_settings import DcnSearchSettings
from hmrec.ranking.final_settings import FinalSettings

RESULTS = "results"
SLICES = ("no_history", "new_article")
HEADER = (
    "# The lock of the ranker of v2 (v2-s4-m3; docs/proposal.md §5.13). Written once by\n"
    "# scripts/v2_rank_lock.py write from committed tables and configs; never edited or replaced.\n"
)


def file_sha256(path: Path) -> str:
    """The sha256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Sources:
    """The committed files the lock is written from, each read once and recorded with its sha256."""

    def __init__(self, project_root: Path) -> None:
        """Start with no file read."""
        self.root = project_root
        self.read: dict[str, str] = {}

    def path(self, relative: str) -> Path:
        """A file below the repository, recorded with its sha256.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        path = self.root / relative
        if not path.is_file():
            raise FileNotFoundError(f"the lock reads {relative}, which does not exist")
        self.read[relative] = file_sha256(path)
        return path

    def rows(self, relative: str) -> list[dict[str, str]]:
        """The rows of a CSV table below the repository."""
        with self.path(relative).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def json(self, relative: str) -> dict[str, Any]:
        """A JSON record below the repository."""
        return json.loads(self.path(relative).read_text(encoding="utf-8"))


def value_of(
    rows: Sequence[Mapping[str, str]], run: str, point: int, targets: Sequence[str],
    slice_name: str = "all",
) -> Value:  # fmt: skip
    """A run's pooled and weekly MAP@12 at a point, from sums rows.

    Raises:
        KeyError: If a target has no row.
    """
    found = {}
    for row in rows:
        if row["run"] == run and int(row["point"]) == point and row["slice"] == slice_name:
            found[row["target"]] = (int(row["queries"]), float(row["ap_sum"]))
    pairs = [found[target] for target in targets]
    weeks = tuple(total / queries for queries, total in pairs)
    pooled = sum(pair[1] for pair in pairs) / sum(pair[0] for pair in pairs)
    return Value(run, pooled, weeks)


def mean_of(values: Sequence[Value], name: str) -> Value:
    """The mean of several runs' pooled and weekly values."""
    weeks = tuple(sum(value.weeks[w] for value in values) / len(values)
                  for w in range(len(values[0].weeks)))  # fmt: skip
    return Value(name, sum(value.pooled for value in values) / len(values), weeks)


def plain(value: Value, slices: Mapping[str, Value]) -> dict[str, Any]:
    """A value as the lock writes it: pooled, the weeks, the slices."""
    return {"pooled": round(value.pooled, 9), "weeks": [round(w, 9) for w in value.weeks],
            **{name: round(item.pooled, 9) for name, item in slices.items()}}  # fmt: skip


def measured(
    rows: Sequence[Mapping[str, str]], runs: Sequence[str], point: int, targets: Sequence[str]
) -> tuple[dict[str, Any], list[Value]]:
    """Each run's value with its slices, and the values (for the mean)."""
    out, values = {}, []
    for run in runs:
        value = value_of(rows, run, point, targets)
        slices = {name: value_of(rows, run, point, targets, name) for name in SLICES}
        out[run] = plain(value, slices)
        values.append(value)
    return out, values


def sums_rows(sources: Sources, files: Sequence[str]) -> list[dict[str, str]]:
    """The rows of several sums tables."""
    return [row for file in files for row in sources.rows(file)]


def models_of(sources: Sources, files: Sequence[str], run: str, file_name: str) -> dict[str, Any]:
    """Target -> {key below the bucket, sha256} of a run's model file, from models tables."""
    models = {}
    for file in files:
        for row in sources.rows(file):
            if row["run"] == run and row["file"] == file_name:
                models[row["target"]] = row
    return models


def base_name(state: str) -> str:
    """The folder name of a state root ("states/s4m1-lgb" -> "s4m1-lgb")."""
    return state.rsplit("/", 1)[-1]


def lightgbm_arm(
    sources: Sources, settings: FinalSettings, targets: Sequence[str]
) -> dict[str, Any]:
    """The LightGBM arm in full: S2-f1's columns and values (m1's records), 600 trees, seed 42.

    Raises:
        ValueError: If the targets' records disagree on the columns or the configuration.
    """
    lock = settings.lock
    folder = f"{RESULTS}/v2_s4_m1/state_records/{base_name(settings.lgb_state)}/ranking_search"
    records = {target: sources.json(f"{folder}/{lock.lightgbm_run}/{target}.json")
               for target in targets}  # fmt: skip
    first = records[targets[0]]
    if any(record["features"] != first["features"] or record["config"] != first["config"]
           for record in records.values()):  # fmt: skip
        raise ValueError(f"{lock.lightgbm_run}'s records disagree on the columns or the config")
    ranker = yaml.safe_load(sources.path("configs/locks/ranker.lock.yaml").read_text("utf-8"))
    config = first["config"]
    return {
        "source": {**vars(settings.sources["lightgbm"])},
        "columns": list(first["features"]), "groups": list(config["groups"]), "reader": "raw",
        "negatives": int(config["negatives"]),
        "hyperparameters": {
            "ranker_lock": "configs/locks/ranker.lock.yaml",
            "ranker_lock_sha256": sources.read["configs/locks/ranker.lock.yaml"],
            "ranker_config_id": ranker["selection"]["config_id"],
            "learning_rate": config["learning_rate"], "num_leaves": config["num_leaves"],
            "min_data_in_leaf": config["min_data_in_leaf"], "data_random_seed": 42,
            "note": "every other parameter is v1's lock's, read through hmrec.ranker.v2_entry",
        },
        "trees": lock.lightgbm_trees, "seed": lock.lightgbm_seed,
        "models": {target: {"key": f"{settings.lgb_state}/ranking_search/{lock.lightgbm_run}/"
                                   f"{target}/model.txt",
                            "sha256": records[target]["files"]["model.txt"]}
                   for target in targets},
    }  # fmt: skip


def phase_b_parts(phase_b: DcnSearchSettings, candidate: str) -> list[str]:
    """Phase B's parts that trained a candidate."""
    return [name for name, part in phase_b.parts.items() if candidate in part.candidates]


def dcnv2_arm(
    sources: Sources, settings: FinalSettings, phase_b: DcnSearchSettings, targets: Sequence[str]
) -> dict[str, Any]:
    """The DCNv2 arm in full: phase A's inputs and model with C's training, seed 42 (phase B).

    Raises:
        ValueError: If a target has no recorded model of C seed 42.
    """
    lock = settings.lock
    run = training_run(lock.dcnv2_run, lock.dcnv2_seed)
    files = [f"{RESULTS}/v2_s4_m2/dcn_search_models_{part}.csv"
             for part in phase_b_parts(phase_b, lock.dcnv2_run)]  # fmt: skip
    rows = models_of(sources, files, run, "model.pt")
    if set(rows) != set(targets):
        raise ValueError(f"{run}: recorded models of {sorted(rows)}, not of {list(targets)}")
    phase_a, base = phase_b.phase_a, settings.dcnv2_base
    return {
        "source": {**vars(settings.sources["dcnv2"]), "phase_a": "configs/v2/ranking_dcnv2.yaml"},
        "inputs": {"groups": list(phase_a.inputs.groups), "negatives": phase_a.inputs.negatives,
                   "categorical": list(phase_a.inputs.categorical),
                   "embedding_dim": phase_a.inputs.embedding_dim, "clip": phase_a.inputs.clip},
        "transform": ("z = clip((v - mean) / std, -clip, clip) with the float64 moments of the "
                      "target's training rows, 0 where v is missing, with a missing flag; each "
                      "code embedded (row 0: padding)"),
        "model": {"cross_layers": base.cross_layers, "cross_rank": phase_a.model.cross_rank,
                  "deep_dims": list(phase_a.model.deep_dims), "dropout": phase_a.model.dropout,
                  "parameters": 116061},
        "loss": {"listwise_weight": phase_a.training.listwise_weight},
        "training": {"epochs": base.epochs, "learning_rate": base.learning_rate,
                     "weight_decay": phase_a.training.weight_decay,
                     "batch_rows": phase_a.training.batch_rows,
                     "schedule": phase_a.training.schedule,
                     "data_order": phase_a.training.data_order, "optimiser": "AdamW"},
        "seed": lock.dcnv2_seed,
        "device": {"machine": "n1-standard-8", "accelerator": "one NVIDIA T4"},
        "models": {target: {"key": f"{settings.dcn_state}/{rows[target]['folder']}/model.pt",
                            "sha256": rows[target]["sha256"]} for target in targets},
    }  # fmt: skip


def mean_cost(sources: Sources, files: Sequence[str], runs: Sequence[str], point: int) -> float:
    """The mean of the recorded cost of one model per week, at a point (trees or epoch)."""
    costs = []
    for file in files:
        for row in sources.rows(file):
            at = row.get("point", row.get("epoch", ""))
            if row["run"] in runs and int(at) == point:
                costs.append(float(row["cost_usd"]))
    if not costs:
        raise ValueError(f"no recorded cost of {list(runs)} at {point}")
    return sum(costs) / len(costs)


def lgb_sums_files(settings: FinalSettings) -> tuple[list[str], list[str]]:
    """(m1's sums table of S2-f1, m3's sums tables of the seeds' parts)."""
    runs = settings.lightgbm_runs
    seeds = [name for name in settings.parts_of("lightgbm")
             if runs[settings.part(name).runs[0]].role == "seed_spread"]  # fmt: skip
    return ([f"{RESULTS}/v2_s4_m1/search_sums_{settings.lock.lightgbm_run}.csv"],
            [f"{RESULTS}/v2_s4_m3/search_sums_{name}.csv" for name in seeds])  # fmt: skip


def measured_section(
    sources: Sources, settings: FinalSettings, phase_b: DcnSearchSettings, targets: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Value]]:
    """The measured values of the three servable forms, and the values the decision reads."""
    lock, seeds = settings.lock, settings.seeds
    m1_files, m3_files = lgb_sums_files(settings)
    lgb_runs = [lock.lightgbm_run, *(f"{lock.lightgbm_run}-seed{seed}" for seed in seeds[1:])]
    lgb, lgb_values = measured(sums_rows(sources, [*m1_files, *m3_files]), lgb_runs,
                               lock.lightgbm_trees, targets)  # fmt: skip
    pooled = [value.pooled for value in lgb_values]
    spread = max(pooled) - min(pooled)
    lgb["spread"] = {"absolute": round(spread, 9), "relative": round(spread / pooled[0], 9)}
    dcn_files = [f"{RESULTS}/v2_s4_m2/dcn_search_sums_{part}.csv"
                 for part in phase_b_parts(phase_b, lock.dcnv2_run)]  # fmt: skip
    dcn_runs = [training_run(lock.dcnv2_run, seed) for seed in seeds]
    dcn, dcn_values = measured(sums_rows(sources, dcn_files), dcn_runs,
                               settings.dcnv2_base.epochs, targets)  # fmt: skip
    dcn["mean"] = plain(mean_of(dcn_values, "C"), {})
    blend_runs = [blend_run(lock.dcnv2_run, seed) for seed in seeds]
    blends, blend_values = measured(sources.rows(f"{RESULTS}/v2_s4_m2/dcn_search_sums_blends.csv"),
                                    blend_runs, 0, targets)  # fmt: skip
    blend_mean = mean_of(blend_values, "blend")
    blends["mean"] = plain(blend_mean, {})
    values = {"lightgbm": lgb_values[0], "dcnv2": mean_of(dcn_values, "C"), "blend": blend_mean}
    return {"lightgbm": lgb, "dcnv2": dcn, "blend": blends}, values


def added_runs_check(
    sources: Sources, settings: FinalSettings, c_value: Value, rule: SelectionRule,
    targets: Sequence[str],
) -> dict[str, Any]:  # fmt: skip
    """C-id and C-attention against C (m3's records); the lock is not written if one beats C.

    Raises:
        ValueError: If an added run beats C (m3 stops before the lock, the user's section G).
    """
    files = [f"{RESULTS}/v2_s4_m3/dcn_search_sums_{name}.csv"
             for name in settings.parts_of("dcnv2")]  # fmt: skip
    rows = sums_rows(sources, files)
    out = {}
    for name in settings.dcnv2_runs:
        runs = [training_run(name, seed) for seed in settings.seeds]
        values = [value_of(rows, run, settings.dcnv2_base.epochs, targets) for run in runs]
        result = check(mean_of(values, name), c_value, rule)
        if result.beats:
            raise ValueError(f"{name} beats C by the rule: m3 stops before the lock")
        out[name] = {"mean": round(mean_of(values, name).pooled, 9),
                     "difference": round(result.difference, 9),
                     "weeks_higher": result.weeks_better, "beats_c": False}  # fmt: skip
    return out


def build_lock(
    project_root: Path, settings: FinalSettings, phase_b: DcnSearchSettings, rule: SelectionRule
) -> dict[str, Any]:
    """The lock (see the module docstring), from committed files only."""
    sources = Sources(project_root)
    targets = tuple(phase_b.phase_a.targets)
    section, values = measured_section(sources, settings, phase_b, targets)
    added = added_runs_check(sources, settings, values["dcnv2"], rule, targets)
    decision = check(values["blend"], values["lightgbm"], rule)
    m1_timing = [f"{RESULTS}/v2_s4_m1/search_timing_{settings.lock.lightgbm_run}.csv"]
    c_timing = [f"{RESULTS}/v2_s4_m2/dcn_search_timing_{part}.csv"
                for part in phase_b_parts(phase_b, settings.lock.dcnv2_run)]  # fmt: skip
    costs = {"lightgbm": mean_cost(sources, m1_timing, [settings.lock.lightgbm_run],
                                   settings.lock.lightgbm_trees),
             "dcnv2": mean_cost(sources, c_timing,
                                [training_run(settings.lock.dcnv2_run, s) for s in settings.seeds],
                                settings.dcnv2_base.epochs)}  # fmt: skip
    serve = "blend" if decision.beats else "lightgbm"
    lock = {
        "milestone": settings.milestone, "written_at": date.today().isoformat(), "serve": serve,
        "decision": {"rule": "the mean of the three blends at least 1% above S2-f1 at 600 trees "
                             "and higher in at least 3 of 4 weeks",
                     "blend_mean": round(values["blend"].pooled, 9),
                     "lightgbm_600": round(values["lightgbm"].pooled, 9),
                     "relative_difference": round(decision.difference
                                                  / values["lightgbm"].pooled, 9),
                     "weeks_higher": decision.weeks_better, "passes": decision.beats},
        "chosen_after_results": [
            "the LightGBM arm read at 600 trees; v1's rule read S2-f1 at 400 (the user's "
            "decision 1 of 2026-12-09)",
            "the DCNv2 arm C (3 epochs, learning rate 0.0005), not the rule's selection (1 epoch) "
            "(the user's decision 1 of 2026-12-09, at m3's start)",
            "the blend, chosen among eight candidates' blends on V1-V4",
        ],
        "not_bit_reproducible": ("the DCNv2 arm is trained on a GPU: two trainings with one seed "
                                 "agree within about 1e-5 in MAP@12, not bit for bit"),
        "training": {"rule": "to predict week w, the four weeks before w",
                     "windows": {target: list(weeks) for target, weeks
                                 in phase_b.phase_a.targets.items()}},
        "lightgbm": lightgbm_arm(sources, settings, targets),
        "dcnv2": dcnv2_arm(sources, settings, phase_b, targets),
        "blend": {"arms": ["lightgbm", "dcnv2"], "weights": [0.5, 0.5],
                  "normalisation": "within_query_zscore", "tie_order": "article_idx_ascending"},
        "measured": section, "added_runs": added,
        "cost_per_week_usd": {"lightgbm": round(costs["lightgbm"], 6),
                              "dcnv2": round(costs["dcnv2"], 6),
                              "blend": round(costs["lightgbm"] + costs["dcnv2"], 6),
                              "note": "computed from run times and list prices, not the bill"},
        "alternative": {"serve": "lightgbm" if serve == "blend" else "blend",
                        "note": "stage 5 reports it too (the user's decision 4 of 2026-12-09)"},
        "check": {"lgb_sums": "exact", "dcn_sum_tolerance": settings.lock.dcn_sum_tolerance},
    }  # fmt: skip
    sources.path("configs/v2/ranking.yaml")
    lock["sources"] = [{"path": path, "sha256": sha} for path, sha in sorted(sources.read.items())]
    return lock


def write_lock(path: Path, lock: Mapping[str, Any]) -> None:
    """Write the lock once.

    Raises:
        FileExistsError: If the lock exists: it is never replaced.
    """
    if path.exists():
        raise FileExistsError(f"{path.name} exists: the lock is written once and never replaced")
    path.write_text(HEADER + yaml.safe_dump(dict(lock), sort_keys=False, width=100), "utf-8")


def read_lock(project_root: Path, path: Path) -> dict[str, Any]:
    """The lock, with every source checked against its recorded sha256.

    Raises:
        ValueError: If a source changed since the lock was written.
    """
    lock = yaml.safe_load(path.read_text(encoding="utf-8"))
    for source in lock["sources"]:
        if file_sha256(project_root / source["path"]) != source["sha256"]:
            raise ValueError(f"{source['path']} changed since the lock was written")
    return lock


def lock_model(lock: Mapping[str, Any], arm: str, target: str) -> tuple[str, str]:
    """(the key below the bucket, the sha256) of an arm's model of a target."""
    entry = lock[arm]["models"][target]
    return str(entry["key"]), str(entry["sha256"])
