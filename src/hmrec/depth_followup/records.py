"""The tables of v2-s5-m3 (docs/proposal.md §5.16), in {m3's state}/results/.

    depth_parts_{part}      one row once the part has finished and its checks passed; the walk
                            reads these (the control check's parts' rows too)
    depth_checks_{part}     every check of the part: week, check, passed, detail
    depth_files_{part}      every committed file of the part: its folder (relative to the
                            state), name, sha256 and bytes
    depth_timing_{part}     the seconds and the true peak of each step or target of the part
    depth_values_{part}     eval-V, eval-T: every measured value (written once; eval-T's table
                            is the one that closes the T door, hmrec.eval.depth_t_labels)
    depth_readings_{part}   eval-V, eval-T: the readings and the predictions, applied by the config

The stage-5 runners that m3 calls unchanged (the wide table) write their own tables
(final_test_files_{part}, final_test_checks_{part}) into the view's results/ too.

This module imports neither polars, torch nor lightgbm.
"""

import json
from pathlib import Path

from hmrec.final_test.records import table_file

PARTS = "depth_parts"
CHECKS = "depth_checks"
FILES = "depth_files"
TIMING = "depth_timing"
VALUES = "depth_values"
READINGS = "depth_readings"
PART_COLUMNS = (
    "part", "weeks", "depth", "machine_type", "device", "num_threads", "image_digest",
    "git_commit", "run_id", "finished_at_utc",
)  # fmt: skip
VALUE_COLUMNS = ("week", "depth", "kind", "name", "seed", "slice", "count", "total", "value")
READING_COLUMNS = (
    "kind", "name", "statistic", "measured", "control", "difference", "weeks_higher", "range",
    "noise_yardstick", "verdict",
)  # fmt: skip


def finished_parts(results: Path) -> set[str]:
    """The parts whose parts row exists."""
    prefix = f"{PARTS}_"
    return {path.stem[len(prefix) :] for path in results.glob(f"{prefix}*.csv")}


def values_table(results: Path, part: str) -> Path:
    """{results}/depth_values_{part}.csv."""
    return table_file(results, VALUES, part)


def weeks_text(weeks: tuple[str, ...]) -> str:
    """A part's weeks as JSON text (one column of the parts row)."""
    return json.dumps(list(weeks))


def lgb_model_kind(seed: int) -> str:
    """The folder kind of S2-f1's model of one seed (final_test/{kind}/{week}/)."""
    return f"lgb_model-seed{seed}"


def lgb_scores_kind(seed: int) -> str:
    """The folder kind of S2-f1's kept scores of one seed at the read trees."""
    return f"lgb_scores-seed{seed}"
