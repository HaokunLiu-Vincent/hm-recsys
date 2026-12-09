"""Fakes of phase A's label reads and of lgb600's kept scores (v2-s4-m2; not a test).

`patched` puts the fake's answers in place of the label reads of phase A's jobs (dcn_job and
dcn_gate); `fake_lgb600` writes lgb600's kept scores, sums and tables as its job writes them, with
made-up float64 scores. It imports phase A's job, so it is on the torch side: the LightGBM side
imports only ranking_dcn_fake. Nothing reads a real label.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hmrec.preranking.answers import WeekAnswers
from hmrec.r6_search.records import commit_folder
from hmrec.ranking import dcn_gate, dcn_job
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.dcn_context import DcnRun
from hmrec.ranking.dcn_records import PART_COLUMNS, SUM_COLUMNS, lgb_run_name, sum_rows, table_file
from hmrec.ranking.records import write_once
from hmrec.ranking.search_inputs import target_parts
from hmrec.ranking.search_measure import (
    SCORE,
    Sums,
    add_sums,
    order_by_score,
    part_labels,
    point_sums,
    week_labels,
)
from hmrec.union_search.parts import part_name


def patched(monkeypatch: pytest.MonkeyPatch, answers: dict[str, WeekAnswers]) -> None:
    """The fake's answers in place of the label reads."""
    for module in (dcn_job, dcn_gate):
        monkeypatch.setattr(module, "target_answers",
                            lambda job, part, target: answers[target])  # fmt: skip


def fake_lgb600(run: DcnRun, answers: dict[str, WeekAnswers], tmp_path: Path) -> None:
    """lgb600's kept scores, sums and tables, as its job writes them (made-up float64 scores)."""
    rng = np.random.default_rng(5)
    name = lgb_run_name("S2-f1", 600)
    rows = []
    for target in ("V1", "V2", "V3", "V4"):
        staged = tmp_path / "lgb" / target
        staged.mkdir(parents=True)
        labels = week_labels(answers[target], target, run.slices)
        sums: Sums = {}
        for chunk, path in enumerate(target_parts(run.m0, target)):
            keys = pl.read_parquet(path, columns=[QUERY_ID, ARTICLE_IDX])
            scores = rng.normal(size=keys.height)
            keys.with_columns(pl.Series(SCORE, scores)).write_parquet(staged / part_name(chunk))
            add_sums(sums, 600, order_by_score(keys, scores, 12), part_labels(labels, keys), 12)
        commit_folder(staged, run.paths.ranking_dcn_dir(name, target), {"run": name})
        rows += sum_rows(name, target, point_sums(sums))
    write_once(table_file(run.results, "dcn_sums", "lgb600"), SUM_COLUMNS, rows)
    write_once(table_file(run.results, "dcn_parts", "lgb600"), PART_COLUMNS,
               [dict.fromkeys(PART_COLUMNS, "x") | {"part": "lgb600"}])  # fmt: skip
