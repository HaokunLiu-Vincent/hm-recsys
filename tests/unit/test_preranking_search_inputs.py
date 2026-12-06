"""hmrec.preranking.search_inputs: the new reader gives m0's training rows (v2-s3-m1).

Fixture: four sample weeks, two committed parts each, three queries a part; a query has 1-2
positives and 0-9 negatives in drawn order (draw 0, 1, ...), a depth per row and two feature
columns with NaN. m0's reader (hmrec.preranking.training_rows.read_training_rows) concatenates
the nested rows; the new one (read_index, value_parts) must give the same rows in the same
order, part by part, and keep only depth <= d when asked.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import polars as pl
import pytest

from hmrec.preranking.context import PrerankRun
from hmrec.preranking.search_inputs import longest_query, query_sizes, read_index, value_parts
from hmrec.preranking.training_rows import read_training_rows
from hmrec.r6_search.records import commit_folder

WEEKS = ("D1", "D2", "D3", "D4")
NAMES = ("feature_a", "feature_b")


def sample_part(rng: np.random.Generator, first_query: int) -> pl.DataFrame:
    """Three queries in m0's sample layout (positives, then negatives in drawn order)."""
    frames = []
    for query in range(first_query, first_query + 3):
        positives, negatives = int(rng.integers(1, 3)), int(rng.integers(0, 10))
        n = positives + negatives
        values = rng.normal(size=(n, 2)).astype(np.float32)
        values[rng.random((n, 2)) < 0.2] = np.nan
        frames.append(pl.DataFrame({
            "query_id": np.full(n, query, np.int32),
            "article_idx": rng.choice(500, n, replace=False).astype(np.int32),
            "depth": rng.choice(np.array([800, 1000, 1500], np.int16), n),
            "feature_a": values[:, 0], "feature_b": values[:, 1],
            "label": np.r_[np.ones(positives), np.zeros(negatives)].astype(np.int8),
            "draw": np.r_[np.full(positives, -1), np.arange(negatives)].astype(np.int32),
            "query_positives": np.full(n, positives, np.int16),
        }))  # fmt: skip
    return pl.concat(frames)


def committed_samples(root: Path, seed: int = 0) -> dict[str, Path]:
    """Week -> a committed sample folder (records written as m0's are)."""
    rng = np.random.default_rng(seed)
    folders = {}
    for position, week in enumerate(WEEKS):
        staged = root / ".staging" / week
        staged.mkdir(parents=True)
        for part in range(2):
            frame = sample_part(rng, 1000 * position + 10 * part)
            frame.write_parquet(staged / f"part-{part:05d}.parquet")
        folders[week] = root / week / "samples"
        folders[week].parent.mkdir(parents=True)
        commit_folder(staged, folders[week], {"fold": week})
    return folders


def m0_run(folders: dict[str, Path]) -> SimpleNamespace:
    """A stand-in for m0's run: its reader reads only the samples' folders of its paths."""
    return SimpleNamespace(paths=SimpleNamespace(prerank_output_dir=lambda week, _: folders[week]))


@pytest.mark.parametrize("negatives", [1, 2, 5, 160])
def test_the_new_reader_gives_m0s_rows(tmp_path: Path, negatives: int) -> None:
    folders = committed_samples(tmp_path)
    m0 = read_training_rows(cast(PrerankRun, m0_run(folders)), WEEKS, NAMES, negatives)
    index = read_index(folders, negatives, 1500)
    values = np.concatenate(list(value_parts(index, NAMES)))
    assert index.week_rows == m0.week_rows
    assert np.array_equal(index.query_ids, m0.query_ids) and np.array_equal(index.labels, m0.labels)
    assert values.tobytes() == m0.values.tobytes()  # NaN included, bit for bit


def test_a_depth_keeps_only_its_rows(tmp_path: Path) -> None:
    folders = committed_samples(tmp_path)
    everything = read_index(folders, 5, 1500)
    shallow = read_index(folders, 5, 1000)
    frames = [pl.read_parquet(path) for path in everything.parts]
    expected = pl.concat(frames).filter(
        ((pl.col("label") == 1) | (pl.col("draw") < pl.col("query_positives").cast(pl.Int64) * 5))
        & (pl.col("depth") <= 1000)
    )
    assert shallow.rows == expected.height
    assert np.array_equal(shallow.labels, expected["label"].to_numpy())


def test_query_sizes_and_the_longest_query(tmp_path: Path) -> None:
    index = read_index(committed_samples(tmp_path), 160, 1500)
    sizes = query_sizes(index)
    assert int(sizes.sum()) == index.rows and longest_query(index) == int(sizes.max())
