"""A made-up V4 of two buyers for the tests of R12's repeats (hmrec.kept_weeks; not a test).

The settings are the committed ones (configs/v2/r12_repeats.yaml, configs/v2/final_test.yaml, the
ranker's lock); the bucket is made up. Buyer 1 has the articles 10, 11, 12 and buyer 2 has 20, 21.
write_path writes one run's folders of the path with the project's own writer, and its five Top-12
with stage 5's writer (hmrec.final_test.predictions.write_week), so the lists follow from the
scores: LightGBM's and DCNv2's as given, the pre-ranker's order 10, 11, 12 and 20, 21, and RRF's
the same.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import polars as pl
from kept_weeks_example import fake_runtime
from tick_v2_example import MANIFEST, PROJECT, commit, state_paths

from hmrec.final_test.predictions import write_week
from hmrec.final_test.settings import load_final_test_settings
from hmrec.kept_weeks.repeats_context import RepeatRun, RepeatView, view_settings
from hmrec.kept_weeks.repeats_settings import load_repeat_settings
from hmrec.ranking.context import RankingRun
from hmrec.ranking.final_lock import read_lock
from hmrec.recall_v2.sequential.infer import save_sequence_vectors
from hmrec.run_records import RunStamp
from hmrec.vectors import UserItemVectors

SETTINGS = load_repeat_settings(PROJECT.r12_repeats_config_file, MANIFEST)
ROOT = PROJECT.project_root
STAGE5 = load_final_test_settings(PROJECT.final_test_config_file, MANIFEST, ROOT)
LOCK = read_lock(ROOT, ROOT / "configs/v2/rank.lock.yaml")
WEEK = "V4"
PAIRS = {"query_id": [1, 1, 1, 2, 2], "article_idx": [10, 11, 12, 20, 21]}
IDS = {"query_id": pl.Int32, "article_idx": pl.Int32}
# Both arms order buyer 1's articles 12, 11, 10 and buyer 2's 21, 20.
SCORES = (1.0, 2.0, 3.0, 1.0, 2.0)
DOTS = (0.1, 0.2, 0.3, 0.4, float("nan"))


def repeat_run(tmp_path: Path) -> RepeatRun:
    """The context of the repeats on the made-up bucket."""
    own = SimpleNamespace(
        paths=state_paths(tmp_path, SETTINGS.state), manifest=MANIFEST, runtime=fake_runtime(),
        base=SimpleNamespace(num_threads=1), run_id="repeats-run", script="test",
        stamp=RunStamp(git_commit="c" * 40, git_dirty=False),
    )  # fmt: skip
    stage4 = cast(RankingRun, own)
    unused = cast(object, None)
    views = {
        name: RepeatView(
            paths=state_paths(tmp_path, SETTINGS.variant_state(name)), m0=stage4,
            settings=view_settings(STAGE5, SETTINGS, MANIFEST, name),
            evaluation=unused, search=unused, phase_b=unused, lock=LOCK,  # type: ignore[arg-type]  # not read by what is tested
            rule=unused, prices=unused, variant=name,  # type: ignore[arg-type]  # same reason
        )
        for name in SETTINGS.variants
    }  # fmt: skip
    return RepeatRun(SETTINGS, stage4, views)


def record_view(run: RepeatRun) -> RepeatView:
    """A view whose state is V4's record's, to write the record with the same writer."""
    control = run.views[SETTINGS.control]
    root = run.record_folder("x").parent
    return replace(control, paths=replace(control.paths, state_root=root))


def pairs(columns: Mapping[str, Sequence[float]]) -> pl.DataFrame:
    """The five panel rows with float32 columns."""
    floats = {name: pl.Series(name, values, dtype=pl.Float32) for name, values in columns.items()}
    return pl.DataFrame(PAIRS, schema=IDS).with_columns(**floats)


def one_part(folder: Path, frame: pl.DataFrame) -> None:
    """A committed folder with one part."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    commit(folder, {"part-00000.parquet": frame}, {})


def write_path(
    view: RepeatView,
    lightgbm: Sequence[float] = SCORES,
    dcnv2: Sequence[float] = SCORES,
    dots: Sequence[float] = DOTS,
) -> None:
    """One run's folders of V4's path and its five Top-12, by the project's writers."""
    paths = view.paths
    vectors = UserItemVectors(
        user_customer_idx=np.array([5, 6], dtype=np.int32),
        user_vectors=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        item_article_idx=np.array([10, 11], dtype=np.int32),
        item_vectors=np.array([[1.0, 1.0], [0.5, 0.5]], dtype=np.float32),
    )
    staged = paths.state_root / "staged-vectors"
    save_sequence_vectors(vectors, staged, WEEK)
    files = {file.name: file.read_bytes() for file in staged.iterdir()}
    target = paths.prerank_output_dir(WEEK, "r12_vectors")
    target.parent.mkdir(parents=True, exist_ok=True)
    commit(target, files, {})
    one_part(paths.prerank_output_dir(WEEK, "table"), pairs({"seq_dot": dots}))
    ranks = [1, 2, 3, 1, 2]
    one_part(paths.prerank_search_dir("m0-panels", WEEK), pairs({"score": [3, 2, 1, 2, 1]}))
    one_part(paths.ranking_output_dir(WEEK, "wide"), pairs({
        "prerank_rank": ranks, "prerank_score": [3, 2, 1, 2, 1],
        "rrf_score": [0.5, 0.4, 0.3, 0.5, 0.4], "best_rank": ranks,
    }))  # fmt: skip
    one_part(paths.final_test_dir("lgb_scores", WEEK), pairs({"score": lightgbm}))
    one_part(paths.final_test_dir("dcn_scores", WEEK), pairs({"score": dcnv2}))
    write_week(view, WEEK)
