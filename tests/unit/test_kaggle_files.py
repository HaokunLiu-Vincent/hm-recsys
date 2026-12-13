"""The submission files' writer and its separate reader, on three customers and 20 articles.

The writer is hmrec.kaggle.submission, the reader hmrec.kaggle.file_check:

    - the writer's file passes every check of the reader, and the round trip gives back the
      Top-12 array (row r = customer_idx r), the leading zeros kept;
    - a file with a customer out of order, a double space, an id without its leading zero, an
      unknown id or eleven ids fails the check it breaks;
    - a customer with fewer than 12 distinct predictions stops the writer with the count;
    - the reader builds its own expected array from committed Top-12 folders.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hmrec.kaggle.file_check import check_file, expected_top12
from hmrec.kaggle.submission import top_array, write_csv
from hmrec.r6_search.records import commit_folder

K = 12
CUSTOMERS = np.array(["c" * 63 + "0", "c" * 63 + "1", "c" * 63 + "2"])
ARTICLES = np.array([f"0{100000000 + index:09d}" for index in range(20)])
INDEX = {article: index for index, article in enumerate(ARTICLES)}


def array() -> np.ndarray:
    return np.array(
        [[(row + column) % 20 for column in range(K)] for row in range(3)], dtype=np.int32
    )


def written(tmp_path: Path) -> Path:
    path = tmp_path / "submission.csv"
    write_csv(path, CUSTOMERS, (array(), ARTICLES))
    return path


def test_the_writers_file_passes_every_check_and_round_trips(tmp_path: Path) -> None:
    path = written(tmp_path)
    found = check_file(path, (CUSTOMERS, INDEX), array())
    assert found.passed, found.details
    assert found.rows == 3 and len(found.sha256) == 64 and found.size == path.stat().st_size
    first = path.read_text(encoding="utf-8").splitlines()
    assert first[0] == "customer_id,prediction"
    assert first[1].split(",")[1].split(" ")[0] == "0100000000"


@pytest.mark.parametrize(
    ("change", "broken"),
    [
        (lambda lines: [lines[0], lines[2], lines[1], lines[3]], "rows_in_the_sample_order"),
        (
            lambda lines: [lines[0], lines[1].replace(" ", "  ", 1), *lines[2:]],
            "twelve_distinct_ids_one_space",
        ),
        (
            lambda lines: [lines[0], lines[1].replace(",0", ",", 1), *lines[2:]],
            "ids_of_ten_characters_in_articles",
        ),
        (
            lambda lines: [lines[0], lines[1].replace("0100000000", "0999999999"), *lines[2:]],
            "ids_of_ten_characters_in_articles",
        ),
        (
            lambda lines: [lines[0], lines[1].rsplit(" ", 1)[0], *lines[2:]],
            "twelve_distinct_ids_one_space",
        ),
    ],
)
def test_a_broken_file_fails_the_check_it_breaks(
    tmp_path: Path, change: Callable[[list[str]], list[str]], broken: str
) -> None:
    path = written(tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(change(lines)) + "\n", encoding="utf-8")
    found = check_file(path, (CUSTOMERS, INDEX), array())
    assert not found.checks[broken] and not found.passed


def test_a_customer_with_fewer_than_twelve_stops_the_writer_with_the_count() -> None:
    rows = pl.DataFrame(
        {
            "customer_idx": [0] * 12 + [1] * 11,
            "article_idx": [*range(12), *range(11)],
            "rank": [*range(1, 13), *range(1, 12)],
        }
    )
    with pytest.raises(ValueError, match="2 customers do not have 12"):
        top_array(rows, 3, K)
    full = pl.DataFrame(
        {
            "customer_idx": np.repeat(np.arange(3), K),
            "article_idx": np.tile(np.arange(K), 3),
            "rank": np.tile(np.arange(1, K + 1), 3),
        }
    )
    assert top_array(full, 3, K).shape == (3, K)


def test_the_reader_builds_its_own_expected_array(tmp_path: Path) -> None:
    staged = tmp_path / "staged"
    staged.mkdir()
    frame = pl.DataFrame(
        {
            "query_id": np.repeat(np.array([160, 161, 162], dtype=np.int32), K),
            "article_idx": array().reshape(-1),
            "rank": np.tile(np.arange(1, K + 1, dtype=np.int32), 3),
        }
    )
    frame.write_parquet(staged / "part-00000.parquet")
    folder = tmp_path / "top12-blend" / "K01"
    commit_folder(staged, folder, {"week": "K01"})
    expected = expected_top12({"K01": folder}, {"K01": 160}, 3, K)
    assert np.array_equal(expected, array())
