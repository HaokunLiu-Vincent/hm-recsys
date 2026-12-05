"""The unit times of the LightGBM arm (v2-s3-m0; docs/proposal.md §5.7, item 5; LightGBM side).

The plan's default, timed only: binary objective, 63 leaves, 300 trees, learning rate 0.1, the
base group (the three category codes as categorical features), 80 negatives per positive,
trained for the target F1 on D1-D4's samples and scored on F1's full table, on the job's
threads. The model is not kept, and nothing is computed from its scores: no recall, no F label.

LightGBM side: this module never imports torch (AGENTS.md §5: two OpenMP runtimes in one
process), and its test file starts with test_ranker_.
"""

import lightgbm as lgb
import numpy as np

from hmrec.logging_utils import get_logger
from hmrec.preranking.context import PrerankRun
from hmrec.preranking.training_rows import (
    Clock,
    query_count,
    read_training_rows,
    record_timing,
    table_parts,
    timing_row,
)

LOGGER = get_logger("preranking.lgb_timing")
ARM = "lightgbm"


def lgb_params(run: PrerankRun) -> dict[str, object]:
    """The LightGBM parameters of the timed arm (everything else is LightGBM's default)."""
    settings = run.settings.timing.lightgbm
    return {
        "objective": settings.objective, "num_leaves": settings.num_leaves,
        "learning_rate": settings.learning_rate, "seed": settings.seed,
        "num_threads": run.base.num_threads, "verbose": -1,
    }  # fmt: skip


def train_model(
    run: PrerankRun, clock: Clock
) -> tuple[lgb.Booster, dict[str, int], tuple[str, ...]]:
    """Read the samples, build the Dataset and train; return the model, counts and features."""
    timing = run.settings.timing
    names = run.columns.of_groups(timing.groups)
    clock.start()
    rows = read_training_rows(run, timing.train_weeks, names, timing.negatives_per_positive)
    clock.read = clock.lap()
    clock.start()
    categorical = [names.index(name) for name in timing.lightgbm.categorical]
    dataset = lgb.Dataset(
        rows.values, label=rows.labels.astype(np.float32), feature_name=list(names),
        categorical_feature=categorical, params=lgb_params(run), free_raw_data=True,
    )  # fmt: skip
    dataset.construct()
    clock.prepare = clock.lap()
    counts = {"features": len(names), "train_rows": int(rows.labels.size),
              "train_queries": query_count(rows.query_ids), "epochs": 1}  # fmt: skip
    del rows
    clock.start()
    booster = lgb.train(lgb_params(run), dataset, num_boost_round=timing.lightgbm.num_trees)
    clock.train = clock.lap()
    LOGGER.info("trained %d trees on %d rows in %.1f s", timing.lightgbm.num_trees,
                counts["train_rows"], clock.train)  # fmt: skip
    return booster, counts, names


def score_target(
    run: PrerankRun, booster: lgb.Booster, names: tuple[str, ...], clock: Clock
) -> int:
    """Score the target's full table part by part; return the rows (the scores are dropped)."""
    rows = 0
    score_seconds = read_seconds = 0.0
    parts = table_parts(run, run.settings.timing.target, names)
    while True:
        clock.start()
        values = next(parts, None)
        read_seconds += clock.lap()
        if values is None:
            break
        clock.start()
        booster.predict(values, num_threads=run.base.num_threads)
        score_seconds += clock.lap()
        rows += values.shape[0]
    clock.score = score_seconds
    clock.read += read_seconds
    return rows


def run_lgb_timing(run: PrerankRun) -> dict[str, str]:
    """Train and score once; append the row of timing_lightgbm.csv and return it."""
    clock = Clock()
    booster, counts, names = train_model(run, clock)
    counts["score_rows"] = score_target(run, booster, names, clock)
    row = timing_row(
        run,
        ARM,
        counts,
        clock,
        {"gpu_peak_memory_gb": "", "library": f"lightgbm {lgb.__version__}"},
    )
    record_timing(run, ARM, row)
    return row
