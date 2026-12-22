"""A made-up history of three kept weeks for the tests of hmrec.kept_weeks (not a test).

The weeks F1, F2, F3 lie in a made-up bucket in the folders configs/v2/score_sources.yaml names; the
committed folders are written by the project's own writer (tick_v2_example.commit). The definitions
are the committed ones but for the weeks and the small numbers a hand can follow: the tables' depth
2, two bins, Recall@1.
"""

import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import polars as pl
from tick_v2_example import MANIFEST, PREPROCESS, PROJECT, commit, state_paths

from hmrec.kept_weeks.history_context import HistoryRun
from hmrec.kept_weeks.history_settings import load_history_settings
from hmrec.ranking.context import RankingRun
from hmrec.ranking.settings import load_ranking_settings
from hmrec.run_records import RunStamp
from hmrec.tick_v2.score_sources import Definitions, read_definitions
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS

COMMITTED = read_definitions(PROJECT)
R6_TEMPLATE = "states/s2m3-candidates/chains/r6/{week}"
TABLE_SCHEMA = {
    "query_id": pl.Int32, "article_idx": pl.Int32, "depth": pl.Int32, "tt_dot": pl.Float32,
    "seq_dot": pl.Float32, "wals_dot": pl.Float32, "icf_pair_score": pl.Float32,
}  # fmt: skip


def small_definitions() -> Definitions:
    """The committed definitions over the weeks F1-F3, with small numbers."""
    raw: dict[str, Any] = copy.deepcopy(dict(COMMITTED.raw))
    raw["history"].update(first_week="F1", weeks=["F2", "F3"], psi_weeks=["F2", "F3"], depth=2)
    raw["history"]["losses"]["r6_checkpoints"] = {R6_TEMPLATE: ["F1", "F2"]}
    raw["psi"]["reference_week"] = "F3"
    raw["strength"]["weeks"] = ["F1", "F2"]
    raw["gain"]["weeks"] = ["F2"]
    for model, folders in raw["history"]["models"].items():
        folders["F"] = f"states/models/{model}/{{week}}"
    return replace(COMMITTED, raw=raw, depth=2, bins=2, strength_k=1)


def fake_runtime() -> SimpleNamespace:
    """A runtime whose fields are stand-ins (the records only copy them)."""
    return SimpleNamespace(
        columns=lambda: {name: "test" for name in RUNTIME_COLUMNS},
        device_columns=lambda: {name: "test" for name in DEVICE_COLUMNS},
        memory_limit_gb=25.0, device="cpu",
    )  # fmt: skip


def history_run(tmp_path: Path) -> HistoryRun:
    """The history's context on the made-up bucket."""
    own = SimpleNamespace(
        paths=state_paths(tmp_path, "states/s6m3-history"), preprocess=PREPROCESS,
        manifest=MANIFEST, runtime=fake_runtime(), run_id="history-run",
        stamp=RunStamp(git_commit="c" * 40, git_dirty=False), script="test",
        settings=load_ranking_settings(PROJECT.ranking_config_file),
    )  # fmt: skip
    definitions = small_definitions()
    return HistoryRun(cast(RankingRun, own), definitions,
                      load_history_settings(definitions, MANIFEST, "T4"))  # fmt: skip


def write_table(run: HistoryRun, week: str, rows: list[list[tuple[int, int, int, float]]]) -> Path:
    """A committed table of a kept week; the four scores of a row are all its last value."""
    parts = {}
    for number, part in enumerate(rows):
        full = [(*row[:3], row[3], row[3], row[3], row[3]) for row in part]
        parts[f"part-{number:05d}.parquet"] = pl.DataFrame(full, schema=TABLE_SCHEMA, orient="row")
    folder = run.folder(run.settings.table_folder(week))
    folder.parent.mkdir(parents=True, exist_ok=True)
    return commit(folder, parts, {})
