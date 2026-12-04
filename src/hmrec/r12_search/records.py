"""The tables of the search of R12 (v2-s2-m2; docs/proposal.md §5.5).

The outputs and their records are those of the search of R6 (hmrec.r6_search.records,
used by import): every output is a folder below {state}/r12_search/, complete only when its
record {folder}.json exists (written last, with the sha256 of every file, never replaced),
and read only after every file is checked against it. A table of one part (a training, a
week, an update chain) is written by that part's job alone, so jobs of different parts run
side by side on the state (docs/proposal.md §7.7).

This module imports neither polars, torch nor lightgbm.
"""

from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS

TRAINING_TABLE = "r12_training"  # r12_training_{option}
VECTORS_TABLE = "r12_vectors"  # r12_vectors_{option}
UPDATE_TABLE = "r12_update"  # r12_update_{option}
MEASURE_TABLE = "r12_measures"  # r12_measures_{fold}
LABEL_ACCESS_TABLE = "label_access"  # label_access_{part}

# One row per epoch. samples_seconds and n_samples belong to the training (repeated on
# every row): the time to build the examples before the first epoch, and their number.
TRAINING_COLUMNS = (
    "run_id", "option", "role", "architecture", "history_length", "seed", "epoch", "steps",
    "seconds", "mean_train_loss", "n_samples", "samples_seconds", "process_max_rss_gb",
    "gpu_peak_memory_gb", "checkpoint_sha256", *RUNTIME_COLUMNS, *DEVICE_COLUMNS,
    "git_commit", "finished_at_utc",
)  # fmt: skip
VECTORS_COLUMNS = (
    "run_id", "option", "epoch", "fold", "users", "items", "seconds", "git_commit",
    "finished_at_utc",
)  # fmt: skip
# One row per weekly update: seconds is the fit, samples_seconds the build of its rows.
UPDATE_COLUMNS = (
    "run_id", "option", "role", "base", "trained_week", "predicts", "learning_rate", "epochs",
    "seed", "n_new", "n_replay", "steps", "seconds", "samples_seconds", "mean_train_loss",
    "process_max_rss_gb", "gpu_peak_memory_gb", "model_sha256", *RUNTIME_COLUMNS,
    *DEVICE_COLUMNS, "git_commit", "finished_at_utc",
)  # fmt: skip
# One row per epoch of the speed measurement (hmrec.r12_search.timing): the default trained
# on the job's device for the timing only. ms_per_step = seconds / steps x 1000.
TIMING_TABLE = "r12_timing"  # r12_timing_{key}
TIMING_COLUMNS = (
    "run_id", "key", "option", "epoch", "steps", "seconds", "ms_per_step", "mean_train_loss",
    "n_samples", "samples_seconds", "process_max_rss_gb", *RUNTIME_COLUMNS, *DEVICE_COLUMNS,
    "git_commit", "finished_at_utc",
)  # fmt: skip
# One row per (week, source, option, epoch): the week's sums of the statistic
# (hmrec.r6_search.select.sums_fields), and two counts for the share of R12's hits that
# v2's R6 also returns: hits_at_max, the labels R12 holds within the ladder's maximum;
# hits_at_max_in_r6, those of them v2's R6 holds within settings.r6_quota.
MEASURE_COLUMNS = (
    "run_id", "fold", "source", "option", "epoch", "queries", "labels", "statistic", "v_sum",
    "alone", "added", "new_hits", "new_labels", "no_history_sum", "no_history_queries", "rows",
    "unique", "hits_at_max", "hits_at_max_in_r6", "score_seconds", "measure_seconds",
    "process_max_rss_gb", *RUNTIME_COLUMNS, "git_commit", "finished_at_utc",
)  # fmt: skip
