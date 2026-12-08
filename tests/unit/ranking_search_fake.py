"""A SearchRun of v2-s4-m1 on a tiny fake m0 state (not a test).

m0's state (tmp_path/bucket/states/s4m0-ranking) gets, for each panel week F1-F4 and V1-V4, a
wide table and its samples in two parts of three queries with six rows each, every column of
configs/v2/ranking_columns.yaml, committed with their records as m0 commits them; and m0's
baselines_labels.csv for the pre-ranker's order and v1's record. The labels are made up: every
query has one or two labels, one of them outside its panel for some queries; the first query of
each part has no positive in its panel (it gives no training row). Nothing reads a real label.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import polars as pl
from ranking_fake import PROJECT, fake_ranking_run

from hmrec.cloud_costs import load_v2_cloud_config
from hmrec.config import load_selection_rule
from hmrec.eval.slices import ARTICLE_SLICE, USER_SLICE
from hmrec.preranking.answers import WeekAnswers
from hmrec.preranking.context import other_paths
from hmrec.r6_search.records import commit_folder
from hmrec.ranker.sampling import negative_orders
from hmrec.ranking.baselines import BASELINE_COLUMNS, pooled_rows, week_rows
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID, WideColumns
from hmrec.ranking.labels_job import v1_record_rows
from hmrec.ranking.records import write_once
from hmrec.ranking.samples import LABEL, NEGATIVE_ORDER, POSITIVES, SAMPLE_SCHEMA
from hmrec.ranking.search_context import SearchRun
from hmrec.ranking.search_settings import SearchSettings, load_search_settings
from hmrec.recall_search.measure import WeekLabels
from hmrec.union_search.parts import part_name
from hmrec.v2_runtime import V2Runtime

WEEKS = ("F1", "F2", "F3", "F4", "V1", "V2", "V3", "V4")
PARTS, QUERIES, ROWS = 2, 3, 6


def small_settings(settings: SearchSettings) -> SearchSettings:
    """The committed settings with few trees and a capacity a tiny table can split."""
    reference = replace(settings.lightgbm.reference, max_trees=4, read_every=2,
                        min_data_in_leaf=2, num_leaves=4)  # fmt: skip
    return replace(settings, lightgbm=replace(settings.lightgbm, reference=reference))


def fake_search_run(tmp_path: Path) -> SearchRun:
    """The run on tmp_path/bucket/states/s4m1-lgb, reading the fake m0 state."""
    m0 = fake_ranking_run(tmp_path)
    runtime = cast(V2Runtime, SimpleNamespace(
        machine_type="c4-highcpu-16", device="cpu", num_threads=2, accelerator="",
        accelerator_count=0, image_digest="sha256:" + "ab" * 32,
        columns=lambda: {"num_threads": "2"}, device_columns=lambda: {"device": "cpu"},
    ))  # fmt: skip
    m0 = replace(m0, runtime=runtime, base=replace(m0.base, num_threads=2))
    settings = small_settings(load_search_settings(PROJECT.ranking_search_file))
    paths = other_paths(m0.paths, settings.state)
    return SearchRun(paths, m0, settings, load_selection_rule(PROJECT.selection_rule_file),
                     load_v2_cloud_config(PROJECT.v2_cloud_config_file))  # fmt: skip


def week_frame(
    columns: WideColumns, week_index: int, part: int, rng: np.random.Generator
) -> pl.DataFrame:
    """One wide part: QUERIES queries of ROWS rows, every column (sorted by the keys)."""
    first = 1000 * (week_index + 1) + 10 * part
    query_ids = np.repeat(np.arange(first, first + QUERIES, dtype=np.int32), ROWS)
    articles = np.tile(np.arange(1, ROWS + 1, dtype=np.int32), QUERIES) + 7 * part
    values: dict[str, Any] = {QUERY_ID: query_ids, ARTICLE_IDX: articles}
    for spec in columns.specs[2:]:
        if spec.dtype == "int16":
            values[spec.name] = rng.integers(1, 4, query_ids.size).astype(np.int16)
        else:
            column = rng.normal(size=query_ids.size).astype(np.float32)
            column[rng.random(query_ids.size) < 0.1] = np.nan
            values[spec.name] = column
    frame = pl.DataFrame(values).cast(columns.schema())
    scores = pl.col("prerank_score").fill_nan(0.0)
    rank = scores.rank(method="ordinal", descending=True).over(QUERY_ID).cast(pl.Float32)
    return frame.with_columns(rank.alias("prerank_rank"))


def week_labels_of(frame: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
    """The made-up labels of a part: (query_id, article_idx), none in the first query's panel."""
    pairs = []
    for position, query in enumerate(frame[QUERY_ID].unique().sort()):
        outside = 900 + position  # an article outside every panel
        pairs.append((query, outside))
        if position > 0:
            rows = frame.filter(pl.col(QUERY_ID) == query)[ARTICLE_IDX].to_list()
            for article in rng.choice(rows, size=1 + position % 2, replace=False):
                pairs.append((query, int(article)))
    return pl.DataFrame(pairs, schema={QUERY_ID: pl.Int32, ARTICLE_IDX: pl.Int32}, orient="row")


def sample_frame(frame: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    """The samples of a wide part (m0's columns, v1's draw with seed 42)."""
    keys = frame.select(QUERY_ID, ARTICLE_IDX)
    is_label = keys.join(labels.with_columns(pl.lit(1).alias(LABEL)), on=[QUERY_ID, ARTICLE_IDX],
                         how="left")[LABEL].fill_null(0).to_numpy().astype(np.int8)  # fmt: skip
    order = negative_orders(keys[QUERY_ID].to_numpy(), is_label, 42)
    out = keys.with_columns(pl.Series(LABEL, is_label, dtype=pl.Int8),
                            pl.Series(NEGATIVE_ORDER, order, dtype=pl.Int32))  # fmt: skip
    positives = pl.col(LABEL).cast(pl.Int32).sum().over(QUERY_ID).cast(pl.Int16).alias(POSITIVES)
    return out.with_columns(positives).select(list(SAMPLE_SCHEMA))


def commit(run: SearchRun, week: str, name: str, frames: list[pl.DataFrame], root: Path) -> None:
    """Write the parts into a staging folder and commit them to m0's state, record last."""
    staged = root / f"{week}-{name}"
    staged.mkdir(parents=True)
    for chunk, frame in enumerate(frames):
        frame.write_parquet(staged / part_name(chunk))
    commit_folder(staged, run.m0.paths.ranking_output_dir(week, name), {"week": week})


def fake_answers(week: str, labels: pl.DataFrame, queries: pl.Series) -> WeekAnswers:
    """WeekAnswers of the made-up labels.

    No-history: the second query of each part; new-article: every label of an even article.
    """
    user = pl.DataFrame({QUERY_ID: queries}).with_columns(
        pl.when(pl.col(QUERY_ID) % 10 == 1).then(pl.lit("no_history"))
        .otherwise(pl.lit("other")).alias(USER_SLICE)
    )  # fmt: skip
    article = labels.with_columns(
        pl.when(pl.col(ARTICLE_IDX) % 2 == 0).then(pl.lit("new_article"))
        .otherwise(pl.lit("established_article")).alias(ARTICLE_SLICE)
    )  # fmt: skip
    del week
    return WeekAnswers(cast(WeekLabels, None), labels.sort(QUERY_ID, ARTICLE_IDX),
                       pl.DataFrame({QUERY_ID: queries}), user, article)  # fmt: skip


def build_fake_m0(run: SearchRun, tmp_path: Path) -> dict[str, WeekAnswers]:
    """Every week's wide table and samples, and m0's baselines; return each week's answers."""
    rng = np.random.default_rng(7)
    answers: dict[str, WeekAnswers] = {}
    rows: list[dict[str, str]] = []
    for index, week in enumerate(WEEKS):
        wide = [week_frame(run.m0.columns, index, part, rng) for part in range(PARTS)]
        labels = [week_labels_of(frame, rng) for frame in wide]
        commit(run, week, "wide", wide, tmp_path / "staging")
        samples = [sample_frame(part, part_labels)
                   for part, part_labels in zip(wide, labels, strict=True)]  # fmt: skip
        commit(run, week, "samples", samples, tmp_path / "staging")
        frame = pl.concat(wide)
        answers[week] = fake_answers(week, pl.concat(labels), frame[QUERY_ID].unique().sort())
        if week.startswith("V"):
            rows += week_rows(frame, answers[week], week, run.settings.measure.k)
    v_weeks = [week for week in WEEKS if week.startswith("V")]
    rows += pooled_rows(rows, v_weeks, run.settings.measure.k) + v1_record_rows(run.m0)
    results = run.m0.paths.state_root / "results" / "baselines_labels.csv"
    write_once(results, BASELINE_COLUMNS, rows)
    return answers
