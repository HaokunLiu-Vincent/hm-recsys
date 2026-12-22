"""The score sources' signals, by hand (v2-s6-m3, part D; configs/v2/score_sources.yaml).

Two weeks of made-up vectors of the articles 1, 2, 3, 5 in two dimensions. By angle:

    before   1: 0°     2: 10°    3: 90°    5: 100°     (nearest: 1-2, 2-1, 3-5, 5-3)
    after    1: 0°     2: 90°    3: 90°    5: 100°     (nearest: 1-2, 2-3, 3-2, 5-2)

After the update article 2 turned by 80° (cosine 0.17365) and the others did not move. Ties go to
the smaller article: after, 1 is as far from 2 as from 3 (both 90°) and 5 as near to 2 as to 3.
"""

import math
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from tick_v2_example import commit

from hmrec.paths import get_paths
from hmrec.tick_v2.score_sources import (
    Items,
    Probe,
    broken_count,
    decile_edges,
    histogram,
    item_norm,
    list_overlap,
    mean_cosine,
    nearest,
    probe_articles,
    psi,
    read_definitions,
    table_histograms,
    top_rows,
    update_values,
    vector_overlap,
)
from hmrec.vectors import (
    ITEM_INDEX_FILE,
    ITEM_VECTORS_FILE,
    USER_INDEX_FILE,
    USER_VECTORS_FILE,
)

DEFINITIONS = read_definitions(get_paths())
ARTICLES = np.array([1, 2, 3, 5], dtype=np.int32)
BEFORE, AFTER = (0.0, 10.0, 90.0, 100.0), (0.0, 90.0, 90.0, 100.0)
NAN = float("nan")


def vectors(angles: tuple[float, ...], length: float = 1.0) -> np.ndarray:
    """float32 [n, 2]: the unit vector of each angle in degrees, times `length`."""
    radians = np.deg2rad(np.asarray(angles))
    return (length * np.column_stack([np.cos(radians), np.sin(radians)])).astype(np.float32)


def items(angles: tuple[float, ...], length: float = 1.0) -> Items:
    """The four articles at these angles."""
    return Items(ARTICLES, vectors(angles, length), 0)


def test_the_definitions_name_the_four_columns_and_their_parameters() -> None:
    assert dict(DEFINITIONS.columns) == {
        "r6": "tt_dot", "r12": "seq_dot", "r5": "wals_dot", "r4": "icf_pair_score"}  # fmt: skip
    assert DEFINITIONS.probe == Probe(28, 1000, 20)
    assert (DEFINITIONS.deviations, DEFINITIONS.minimum_weeks, DEFINITIONS.psi_at_least) == (
        4.0, 8, 0.1)  # fmt: skip
    assert (DEFINITIONS.strength_k, DEFINITIONS.strength_drop) == (300, 0.10)
    # Loss, broken vectors and PSI are worse above, agreement below, R5's norm on both sides.
    assert dict(DEFINITIONS.worse) == {
        "update_loss": "above", "broken_vectors": "above", "item_norm": "both",
        "item_cosine": "below", "neighbour_overlap": "below", "psi": "above"}  # fmt: skip


def test_a_vector_whose_norm_is_not_one_is_broken() -> None:
    rows = np.array([[1.0, 0.0], [0.0, 1.0005], [1.01, 0.0], [NAN, 0.0], [0.0, 0.0]], np.float32)
    # 1.0005 is within 1e-3 of 1; 1.01, NaN and 0 are not.
    assert broken_count(rows, 1.0e-3) == 3


def test_the_probe_is_the_most_purchased_articles_before_the_anchor() -> None:
    # Day 0 = 2020-01-01, the anchor is day 30: the window of 28 days is days 2..29.
    lines = [(7, 2), (7, 29), (5, 10), (5, 11), (9, 12), (8, 12), (3, 1), (3, 1), (3, 1)]
    poison = [(9, 30), (9, 30), (9, 31), (4, 30), (4, 30), (4, 30)]
    day_zero, anchor = date(2020, 1, 1), date(2020, 1, 31)

    def probed(rows: list[tuple[int, int]]) -> list[int]:
        frame = pl.DataFrame(rows, schema={"article_idx": pl.Int32, "t_dat_day": pl.Int16},
                             orient="row")  # fmt: skip
        return probe_articles(frame.lazy(), anchor, day_zero, Probe(28, 3, 1)).tolist()

    # 5 and 7 were bought twice; 8 and 9 once: the tie goes to 8. 3 was bought before the window.
    assert probed(lines) == [5, 7, 8]
    # Purchases on the anchor day and after it change nothing.
    assert probed(lines + poison) == [5, 7, 8]


def test_the_cosine_before_and_after_an_update() -> None:
    before, after = items(BEFORE), items(AFTER)
    turned = math.cos(math.radians(80.0))
    assert mean_cosine(before, after, ARTICLES) == pytest.approx((3 + turned) / 4, abs=1e-6)
    # Only the probe articles count, and only those both weeks have.
    probe = np.array([1, 2, 4], dtype=np.int32)
    assert mean_cosine(before, after, probe) == pytest.approx((1 + turned) / 2, abs=1e-6)
    # A cosine does not see a vector's length.
    assert mean_cosine(before, items(BEFORE, 3.0), ARTICLES) == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(ValueError, match="in both weeks"):
        mean_cosine(before, after, np.array([4], dtype=np.int32))


def test_the_nearest_neighbours_and_their_overlap() -> None:
    before, after = items(BEFORE), items(AFTER)
    assert nearest(before, ARTICLES, 1).ravel().tolist() == [2, 1, 5, 3]
    assert nearest(after, ARTICLES, 1).ravel().tolist() == [2, 3, 2, 2]
    # Only article 1 keeps its neighbour: 1 of 4.
    assert vector_overlap(before, after, ARTICLES, 1) == 0.25
    assert vector_overlap(before, before, ARTICLES, 2) == 1.0
    # More neighbours than there are others: every other article, so all are kept.
    assert vector_overlap(before, after, ARTICLES, 20) == 1.0


def test_the_overlap_of_r4s_own_lists() -> None:
    schema = {"seed_idx": pl.Int32, "neighbor_idx": pl.Int32, "similarity": pl.Float32}
    before = pl.DataFrame([(1, 2, 0.9), (1, 3, 0.8), (1, 5, 0.1), (2, 1, 0.9), (2, 3, 0.9),
                           (2, 5, 0.9), (9, 1, 1.0)], schema=schema, orient="row")  # fmt: skip
    after = pl.DataFrame([(1, 5, 0.9), (1, 2, 0.8), (1, 3, 0.7), (2, 3, 0.9), (2, 5, 0.8),
                          (3, 1, 1.0)], schema=schema, orient="row")  # fmt: skip
    # The first two of 1: {2, 3} then {5, 2}: half kept. Of 2: {1, 3} (three equal, the smaller
    # articles first) then {3, 5}: half kept. 3 and 5 have a list in one week at most; 9 is no
    # probe article.
    assert list_overlap(before, after, ARTICLES, 2) == 0.5


def test_r5s_norm_is_the_probe_articles_mean() -> None:
    lengths = np.array([[3.0, 4.0], [0.0, 1.0], [2.0, 0.0], [9.0, 9.0]], np.float32)
    factors = Items(ARTICLES, lengths, 0)
    # Norms 5, 1 and 2; article 5 is no probe article, article 4 has no factor.
    probe = np.array([1, 2, 3, 4], dtype=np.int32)
    assert item_norm(factors, probe) == pytest.approx(8 / 3)


def vectors_folder(folder: Path, angles: tuple[float, ...], length: float, users: float) -> Path:
    """A committed vectors folder of the four articles and one customer of norm `users`."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    staged = folder.with_name(f"arrays-{folder.name}")
    staged.mkdir()
    np.save(staged / ITEM_INDEX_FILE, ARTICLES)
    np.save(staged / ITEM_VECTORS_FILE, vectors(angles, length))
    np.save(staged / USER_INDEX_FILE, np.array([7], dtype=np.int32))
    np.save(staged / USER_VECTORS_FILE, np.array([[users, 0.0]], dtype=np.float32))
    return commit(folder, {path.name: path.read_bytes() for path in staged.iterdir()}, {})


def test_the_update_signals_of_two_weeks_of_folders(tmp_path: Path) -> None:
    weeks: dict[str, dict[str, Path]] = {}
    schema = {"seed_idx": pl.Int32, "neighbor_idx": pl.Int32, "similarity": pl.Float32}
    for week, angles, users in (("before", BEFORE, 1.0), ("after", AFTER, 1.5)):
        root = tmp_path / week
        neighbours = pl.DataFrame([(1, 2, 0.9), (2, 1, 0.9)], schema=schema, orient="row")
        weeks[week] = {
            "r6": vectors_folder(root / "r6v2_vectors", BEFORE, 1.0, 1.0),
            "r12": vectors_folder(root / "r12_vectors", angles, 1.0, users),
            "r5": vectors_folder(root / "r5_factors", BEFORE, 2.0, 5.0),
            "r4": commit(root / "r4_source", {"neighbors.parquet": neighbours}, {}),
        }
    values = update_values(weeks["before"], weeks["after"], ARTICLES, DEFINITIONS)
    turned = math.cos(math.radians(80.0))
    # R12's customer vector has norm 1.5: broken. R5's factors have no fixed norm: never counted.
    # With 20 neighbours every other article is a neighbour, so every overlap is 1.
    assert values == {
        "broken_vectors:r6": 0.0,
        "item_cosine:r6": pytest.approx(1.0),
        "neighbour_overlap:r6": 1.0,
        "broken_vectors:r12": 1.0,
        "item_cosine:r12": pytest.approx((3 + turned) / 4, abs=1e-6),
        "neighbour_overlap:r12": 1.0,
        "item_norm:r5": pytest.approx(2.0),
        "neighbour_overlap:r5": 1.0,
        "neighbour_overlap:r4": 1.0,
    }
    changed = weeks["after"]["r12"] / ITEM_VECTORS_FILE
    np.save(changed, vectors(BEFORE))
    with pytest.raises(ValueError, match="differ from their record"):
        update_values(weeks["before"], weeks["after"], ARTICLES, DEFINITIONS)


def test_the_bins_are_the_reference_weeks_equal_shares() -> None:
    values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, NAN], dtype=np.float32)
    # Four equal shares of 1..9: the quantiles 0.25, 0.5 and 0.75 are 3, 5 and 7.
    edges = decile_edges(values, 4)
    assert edges == (3.0, 5.0, 7.0)
    # <= 3, (3, 5], (5, 7], > 7, then the missing value.
    assert histogram(values, edges).tolist() == [3, 2, 2, 2, 1]
    # Equal edges count once: seven of ten values are 0.
    assert decile_edges(np.array([0.0] * 7 + [1.0, 2.0, 3.0]), 4) == (0.0, 0.75)
    with pytest.raises(ValueError, match="no present value"):
        decile_edges(np.array([NAN, NAN]), 4)


def test_psi_by_hand() -> None:
    old, new = np.array([5, 5, 2]), np.array([8, 2, 90])
    # (0.8 - 0.5) ln(0.8 / 0.5) + (0.2 - 0.5) ln(0.2 / 0.5); the missing counts are left out.
    expected = 0.3 * math.log(1.6) - 0.3 * math.log(0.4)
    assert psi(old, new, 1.0e-4) == pytest.approx(expected) == pytest.approx(0.415888, abs=1e-6)
    assert psi(old, old * 3, 1.0e-4) == 0.0
    # An empty bin counts as the floor.
    emptied = 0.5 * math.log(2.0) + (1.0e-4 - 0.5) * math.log(1.0e-4 / 0.5)
    assert psi(old, np.array([10, 0, 0]), 1.0e-4) == pytest.approx(emptied)
    assert math.isnan(psi(old, np.array([0, 0, 9]), 1.0e-4))
    with pytest.raises(ValueError, match="counts"):
        psi(old, np.array([1, 2]), 1.0e-4)


def test_a_tables_histograms_are_summed_over_its_parts(tmp_path: Path) -> None:
    schema = {"seq_dot": pl.Float32, "tt_dot": pl.Float32, "depth": pl.Int32}
    rows = [[(0.1, 0.5, 800), (0.9, None, 800)], [(NAN, 0.2, 800), (0.4, 0.9, 1000)]]
    parts = []
    for number, part in enumerate(rows):
        path = tmp_path / f"part-{number:05d}.parquet"
        pl.DataFrame(part, schema=schema, orient="row").write_parquet(path)
        parts.append(path)
    edges = {"seq_dot": (0.5,), "tt_dot": (0.3, 0.6)}
    counts = table_histograms(parts, edges)
    assert counts["seq_dot"].tolist() == [2, 1, 1]
    assert counts["tt_dot"].tolist() == [1, 1, 1, 1]  # null and NaN are both missing
    # Stage 3's tables hold the union at 1,500: only the rows of depth 800 are counted.
    shallow = table_histograms(parts, edges, depth=800)
    assert shallow["seq_dot"].tolist() == [1, 1, 1] and shallow["tt_dot"].tolist() == [1, 1, 0, 1]


def test_the_order_by_one_score_alone() -> None:
    rows = pl.DataFrame(
        [(1, 10, 0.5), (1, 11, 0.9), (1, 12, 0.9), (1, 13, NAN), (1, 14, None), (2, 10, NAN),
         (2, 9, NAN), (2, 30, -1.0)],
        schema={"query_id": pl.Int32, "article_idx": pl.Int32, "seq_dot": pl.Float32},
        orient="row",
    )  # fmt: skip
    # Query 1: 0.9 twice (the smaller article first), 0.5, then the pairs without a score.
    assert top_rows(rows, "seq_dot", 4).rows() == [
        (1, 11), (1, 12), (1, 10), (1, 13), (2, 30), (2, 9), (2, 10)]  # fmt: skip
    assert top_rows(rows, "seq_dot", 1).rows() == [(1, 11), (2, 30)]
