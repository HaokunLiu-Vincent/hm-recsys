"""hmrec.preranking.lgb_panels: the top-300 panels of v2-s3-m2 (LightGBM side).

- The panel's rows by hand: two queries, ties broken by article_idx, a row deeper than the
  depth left out, a NaN score last, the cut of 2.
- The panel's sums by hand: query 1 has 2 labels (1 in its panel, a new article), query 2 has
  1 label (in its panel; the query has no history): recall_sum = 1/2 + 1/1 = 1.5, one new-
  article hit, no-history recall sum 1.0.
- On the small state (preranking_search_fake): a run trained at depth 1,000, a lock naming it
  by hand, the panels written and checked against the run's record; the lock's sha256 is
  checked before the model is loaded. F1's queries have 31-82 rows, so every row at the depth
  is in the panel at the cut of 300 (the cut itself is checked by hand above).
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from preranking_search_fake import NAMES, fake_search_run

from hmrec.locks import file_sha256
from hmrec.preranking import lgb_panels, lgb_search
from hmrec.preranking.lgb_panels import (
    CHECK_COLUMNS,
    panel_frame,
    panel_sums,
    ranks_of,
    run_panels,
)
from hmrec.preranking.lgb_search import MODEL_FILE, run_lgb
from hmrec.preranking.panel_plan import LockedModel
from hmrec.preranking.prerank_lock import PrerankLock
from hmrec.preranking.search_measure import PartRows
from hmrec.preranking.search_plan import LgbConfig, RunSpec
from hmrec.recall_search.measure import WeekLabels

CONFIG = LgbConfig("binary", 0.1, 20, 5, 7, 5, 160, ("base",), 1000)


def two_queries() -> tuple[pl.DataFrame, PartRows, np.ndarray]:
    """Query 1: articles 5, 3, 9, 7 (7 deeper than 1,000); query 2: articles 4, 2, 8."""
    keys = pl.DataFrame({"query_id": np.array([1, 1, 1, 1, 2, 2, 2], np.int32),
                         "article_idx": np.array([5, 3, 9, 7, 4, 2, 8], np.int32)})  # fmt: skip
    depth = np.array([800, 800, 1000, 1500, 800, 800, 800], np.int16)
    rows = PartRows(
        articles=keys["article_idx"].to_numpy().astype(np.int64), depth=depth,
        query_row=np.array([0, 0, 0, 0, 1, 1, 1]), position=np.array([0, 1, 2, 3, 0, 1, 2]),
        longest=4, label=np.zeros(7, bool), new=np.zeros(7, bool), weight=np.ones(7),
        no_history=np.zeros(7, bool),
    )  # fmt: skip
    scores = np.array([0.5, 0.5, 0.1, 9.0, np.nan, 0.2, 0.3], np.float32)
    return keys, rows, scores


def test_the_panel_by_hand() -> None:
    keys, rows, scores = two_queries()
    panel = panel_frame(keys, rows, scores, (1000, 2))
    # Query 1: article 7 is deeper than 1,000; 5 and 3 tie at 0.5, 3 first (article ASC).
    # Query 2: 8 (0.3), then 2 (0.2); 4's NaN is last.
    assert panel["article_idx"].to_list() == [3, 5, 8, 2]
    assert panel["rank"].to_list() == [1, 2, 1, 2]
    assert panel["score"].to_list() == pytest.approx([0.5, 0.5, 0.3, 0.2])
    assert panel.schema["query_id"] == pl.Int32 and panel.schema["rank"] == pl.Int16
    assert ranks_of(np.array([0, 0, 0, 3, 3])).tolist() == [1, 2, 3, 1, 2]


def test_the_panels_sums_by_hand() -> None:
    label_keys = np.array([(1 << 32) | 3, (1 << 32) | 9, (2 << 32) | 8], np.int64)
    labels = WeekLabels(
        query_ids=np.array([1, 2], np.int32), label_query=np.array([1, 1, 2], np.int32),
        label_keys=label_keys, label_rows=np.array([0, 0, 1], np.int64),
        new_article=np.array([True, False, False]), no_history=np.array([False, True]),
    )  # fmt: skip
    keys, rows, scores = two_queries()
    panel = panel_frame(keys, rows, scores, (1000, 2))
    assert panel_sums(panel, labels) == (1.5, 1, 1.0)
    stranger = pl.DataFrame({"query_id": [3], "article_idx": [1]}).cast(pl.Int32)
    with pytest.raises(ValueError, match="not one of the week's queries"):
        panel_sums(stranger, labels)


def test_the_panels_of_a_locked_run_on_the_small_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, labels = fake_search_run(tmp_path)
    monkeypatch.setattr(lgb_search, "answers_labels", lambda *_: labels)
    monkeypatch.setattr(lgb_panels, "answers_labels", lambda *_: labels)
    model = RunSpec("m2-depth1000-A", "depth", CONFIG)
    run_lgb(run, model)
    sha256 = file_sha256(run.paths.prerank_search_dir(model.name, "F1") / MODEL_FILE)
    lock = PrerankLock(LockedModel(model.name, 15, 1000), f"{tmp_path.name}/m1", NAMES, 300,
                       {"F1": sha256}, "m2-panels")  # fmt: skip
    wrong = PrerankLock(lock.model, lock.state, NAMES, 300, {"F1": "0" * 64}, "m2-panels")
    spec = RunSpec("m2-panels", "panels", CONFIG)
    with pytest.raises(ValueError, match="the lock's"):
        run_panels(run, spec, wrong)
    run_panels(run, spec, lock)
    folder = run.paths.prerank_search_dir("m2-panels", "F1")
    panel = pl.concat([pl.read_parquet(path) for path in sorted(folder.glob("part-*.parquet"))])
    assert panel.columns == ["query_id", "article_idx", "score", "rank"]
    assert panel.group_by("query_id").len()["len"].to_numpy().max() <= 300
    results = run.paths.state_root / "results"
    checks = pl.read_csv(results / "panel_checks_m2-panels.csv", infer_schema=False)
    assert checks.columns == list(CHECK_COLUMNS) and checks["passed"].to_list() == ["True"]
    model_sums = pl.read_csv(results / "search_sums_m2-depth1000-A.csv", infer_schema=False)
    at_15 = model_sums.filter((pl.col("point") == "15") & (pl.col("k") == "300"))
    assert checks["record_recall_sum"].to_list() == at_15["recall_sum"].to_list()
    assert float(checks["recall_sum"][0]) == pytest.approx(float(at_15["recall_sum"][0]))
    assert (results / "search_runs_m2-panels.csv").exists()
