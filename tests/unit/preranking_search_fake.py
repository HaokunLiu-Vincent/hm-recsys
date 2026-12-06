"""A small search run for the integration tests of v2-s3-m1 (no torch, no lightgbm here).

m0's state in tmp_path/m0: the samples of D1-D4 (two committed parts each, three queries a
part, m0's layout: positives then negatives in drawn order) and the table of F1 (two committed
parts, six queries, every row of their union), m0's R6 sums of F1 (baseline_sums_F1.csv,
computed with m0's measure), and the category codes in the inputs. m1's state is tmp_path/m1.
The run has one target, F1, trained on D1-D4; its labels are made here (week_labels), so a
test replaces the label read with them.

Features: two values with NaN (feature_a, feature_b; feature_a predicts the label) and the
three codes (product_type_no, section_no, colour_group_code: 1-3, 0 missing).
"""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import polars as pl

from hmrec.cloud_costs import load_v2_cloud_config
from hmrec.config import load_selection_rule
from hmrec.frozen_candidates.lock import LockDepth
from hmrec.paths import (
    PIPELINE_INPUTS_ROOT_VARIABLE,
    PIPELINE_STATE_ROOT_VARIABLE,
    get_paths,
    recall_diagnosis_paths,
)
from hmrec.preranking.context import CATEGORY_CODES_KEY, PrerankRun
from hmrec.preranking.measure import (
    SUM_COLUMNS,
    add_chunk,
    query_table,
    start_sums,
    sum_rows,
    with_flags,
)
from hmrec.preranking.pairs import rank_column
from hmrec.preranking.search_context import SearchRun
from hmrec.preranking.search_settings import load_search_settings
from hmrec.preranking.settings import load_prerank_settings
from hmrec.r6_search.records import commit_folder
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.recall_search.measure import WeekLabels

PROJECT = get_paths()
WEEKS = ("D1", "D2", "D3", "D4")
CODES = ("product_type_no", "section_no", "colour_group_code")
NAMES = ("feature_a", "feature_b", *CODES)
DEPTHS = (800, 1000, 1500)
QUOTAS = {"r1_popularity": 100, "r6_twotower": 1350}  # the lock's channels at 1,500 (two here)


def rows_of(rng: np.random.Generator, query: int, positives: int, negatives: int) -> pl.DataFrame:
    """One query's rows: positives then negatives (draw order), features, codes, depth."""
    n = positives + negatives
    label = np.r_[np.ones(positives), np.zeros(negatives)].astype(np.int8)
    feature_a = (label + rng.normal(scale=0.7, size=n)).astype(np.float32)
    feature_b = rng.normal(size=n).astype(np.float32)
    feature_b[rng.random(n) < 0.2] = np.nan
    frame = pl.DataFrame({
        "query_id": np.full(n, query, np.int32),
        "article_idx": rng.choice(10_000, n, replace=False).astype(np.int32),
        "depth": rng.choice(np.array(DEPTHS, np.int16), n),
        "tt_dot": rng.normal(size=n).astype(np.float32),
        **{rank_column(channel): np.where(rng.random(n) < 0.5, rng.integers(1, 200, n), np.nan)
           .astype(np.float32) for channel in QUOTAS},
        "feature_a": feature_a, "feature_b": feature_b,
        **{code: rng.integers(0, 4, n).astype(np.int16) for code in CODES},
        "label": label,
        "draw": np.r_[np.full(positives, -1), np.arange(negatives)].astype(np.int32),
        "query_positives": np.full(n, positives, np.int16),
    })  # fmt: skip
    return frame


def commit_parts(folder: Path, parts: list[pl.DataFrame]) -> None:
    """Write the parts and commit the folder with its record (m0's way)."""
    staged = folder.parent / f".staging-{folder.name}"
    staged.mkdir(parents=True)
    for number, part in enumerate(parts):
        part.write_parquet(staged / f"part-{number:05d}.parquet")
    commit_folder(staged, folder, {"fold": folder.parent.name})


def write_samples(m0: Path, rng: np.random.Generator) -> None:
    """D1-D4's samples: two parts of three queries each."""
    for position, week in enumerate(WEEKS):
        parts = []
        for part in range(2):
            first = 1000 * (position + 1) + 10 * part
            parts.append(pl.concat([rows_of(rng, query, int(rng.integers(1, 3)),
                                            int(rng.integers(20, 60)))
                                    for query in range(first, first + 3)]))  # fmt: skip
        commit_parts(m0 / "prerank" / week / "samples", parts)


def f1_table(rng: np.random.Generator) -> tuple[list[pl.DataFrame], WeekLabels]:
    """F1's table (two parts, six queries) and its labels.

    Each query has 1-3 labels, one of which (article 99,999) the union does not hold.
    """
    parts, keys, new = [], [], []
    for part in range(2):
        frames = []
        for query in range(9000 + 3 * part, 9003 + 3 * part):
            frame = rows_of(rng, query, int(rng.integers(1, 3)), int(rng.integers(30, 80)))
            frame = frame.sort("article_idx")
            frames.append(frame)
            positive = frame.filter(pl.col("label") == 1)["article_idx"].to_list()
            keys += [(query << 32) | a for a in positive] + [(query << 32) | 99_999]
            new += [bool(rng.random() < 0.5) for _ in positive] + [False]
        parts.append(pl.concat(frames).drop("label", "draw", "query_positives"))
    order = np.argsort(np.array(keys, np.int64))
    label_keys = np.array(keys, np.int64)[order]
    queries = np.unique(label_keys >> 32).astype(np.int32)
    labels = WeekLabels(
        query_ids=queries, label_query=(label_keys >> 32).astype(np.int32),
        label_keys=label_keys,
        label_rows=np.searchsorted(queries, label_keys >> 32).astype(np.int64),
        new_article=np.array(new)[order], no_history=np.array([True, False] * 3),
    )  # fmt: skip
    return parts, labels


def write_r6_sums(m0: Path, parts: list[pl.DataFrame], labels: WeekLabels) -> None:
    """m0's R6 sums of F1, from m0's own measure (the run's R6 check compares with them)."""
    sums = start_sums(labels)
    depths = [LockDepth(depth, {}) for depth in DEPTHS]
    for part in parts:
        flagged = with_flags(part, labels, query_table(labels))
        add_chunk(sums, flagged, depths, (100, 200, 300, 500), 60)
    rows = [row for row in sum_rows("F1", sums) if row["order"] == "r6"]
    write_new_table(m0 / "results" / "baseline_sums_F1.csv", SUM_COLUMNS, rows)


def fake_search_run(tmp_path: Path, device: str = "cpu") -> tuple[SearchRun, WeekLabels]:
    """The search run on the small state (see the module docstring) and F1's labels."""
    environment = {PIPELINE_INPUTS_ROOT_VARIABLE: str(tmp_path / "inputs"),
                   PIPELINE_STATE_ROOT_VARIABLE: str(tmp_path / "m1")}  # fmt: skip
    paths = recall_diagnosis_paths(PROJECT, environment)
    m0 = tmp_path / "m0"
    rng = np.random.default_rng(7)
    write_samples(m0, rng)
    parts, labels = f1_table(rng)
    commit_parts(m0 / "prerank" / "F1" / "table", parts)
    write_r6_sums(m0, parts, labels)
    codes = paths.inputs_file(CATEGORY_CODES_KEY)
    codes.parent.mkdir(parents=True)
    codes.write_text(json.dumps({"format_version": 1, "codes": {c: [1, 2, 3] for c in CODES}}))
    prerank_settings = load_prerank_settings(PROJECT.preranking_config_file)
    settings = load_search_settings(PROJECT.preranking_search_file, prerank_settings.sample_weeks)
    settings = replace(settings, targets={"F1": WEEKS})
    machine = settings.lightgbm.machine if device == "cpu" else settings.cold_mlp.machine
    runtime = SimpleNamespace(machine_type=machine, device=device, accelerator="none",
                              accelerator_count=0, columns=lambda: {
                                  "thread_setting": "2", "num_threads": "2",
                                  "image_digest": "sha256:test"})  # fmt: skip
    prerank = SimpleNamespace(
        paths=replace(paths, state_root=m0), settings=prerank_settings,
        columns=SimpleNamespace(of_groups=lambda groups: NAMES),
        base=SimpleNamespace(num_threads=2, memory=SimpleNamespace(limit_gb=12.0)),
        runtime=runtime, stamp=SimpleNamespace(git_commit="abc"), run_id="test-run",
        lock=SimpleNamespace(depths=[LockDepth(1500, QUOTAS)]),
    )  # fmt: skip
    run = SearchRun(cast(PrerankRun, prerank), paths, settings,
                    load_selection_rule(PROJECT.selection_rule_file),
                    load_v2_cloud_config(PROJECT.v2_cloud_config_file))  # fmt: skip
    return run, labels
