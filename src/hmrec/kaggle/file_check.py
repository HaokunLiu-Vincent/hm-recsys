"""The checks of a submission file, by a reader written separately from the writer (v2-s5-m2).

docs/proposal.md §5.15; configs/v2/kaggle.yaml (file_checks). The writer is
hmrec.kaggle.submission (polars); this reader parses the file line by line with Python's csv
module and builds its own expected arrays from the shards' Top-12 parquet files, so that a fault
of the writer cannot hide in the check. Every check is pass or fail:

    header          the first line is exactly "customer_id,prediction"
    rows            1,371,980 rows, row r holding customer_idx r of the customer id map (the order
                    of sample_submission.csv, checked in phase 1), so the set of ids is the
                    sample's
    prediction      12 distinct article ids separated by one space, each of 10 characters with
                    its leading zero and in the article id map (the ids of articles.csv)
    round trip      the ids mapped back to customer_idx and article_idx through the two maps
                    equal the shards' Top-12 arrays for every customer (the user's check 3 of
                    2026-12-14)
    sha256, bytes   recorded

This module imports neither torch nor lightgbm.
"""

import csv
import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.r6_search.records import verified_folder
from hmrec.union_search.parts import part_files

EXPECTED_HEADER = ["customer_id", "prediction"]
ID_LENGTH = 10


@dataclass(frozen=True)
class FileCheck:
    """The checks of one file.

    Attributes:
        checks: check name -> passed.
        details: check name -> what was found.
        sha256: The file's sha256.
        size: The file's bytes.
        rows: The data rows read.
    """

    checks: Mapping[str, bool]
    details: Mapping[str, str]
    sha256: str
    size: int
    rows: int

    @property
    def passed(self) -> bool:
        """True when every check passed."""
        return all(self.checks.values())


def expected_top12(
    folders: Mapping[str, Path], bases: Mapping[str, int], customers: int, k: int
) -> np.ndarray:
    """The reader's own Top-12 arrays from the shards' parquet files, int32 [customers, k].

    Args:
        folders: shard -> its committed top12 folder of the order.
        bases: shard -> the query_id of customer_idx 0.
        customers: The number of customers.
        k: 12.

    Returns:
        Row r holds customer r's articles by rank; -1 where a rank is missing.
    """
    array = np.full((customers, k), -1, dtype=np.int64)
    for shard, folder in folders.items():
        for path in part_files(verified_folder(folder)):
            frame = pl.read_parquet(path, columns=["query_id", "article_idx", "rank"])
            customer = frame["query_id"].to_numpy().astype(np.int64) - bases[shard]
            rank = frame["rank"].to_numpy().astype(np.int64) - 1
            array[customer, rank] = frame["article_idx"].to_numpy()
    return array.astype(np.int32)


def data_rows(path: Path) -> Iterator[list[str]]:
    """The file's rows after the header, as lists of fields."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader)
        yield from reader


def first_line(path: Path) -> list[str]:
    """The header's fields."""
    with path.open(newline="", encoding="utf-8") as handle:
        return next(csv.reader(handle))


def sha256_of(path: Path) -> str:
    """The file's sha256, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse(
    path: Path, customer_ids: np.ndarray, article_index: Mapping[str, int], k: int
) -> tuple[np.ndarray, dict[str, int]]:
    """Read every row: the articles by row (-1 where a field is bad) and the faults counted.

    Args:
        path: The file.
        customer_ids: The customer id map's ids, row i the id of customer_idx i.
        article_index: article_id -> article_idx of the article id map.
        k: 12.
    """
    found = np.full((customer_ids.size, k), -1, dtype=np.int64)
    faults = {
        "rows": 0,
        "order": 0,
        "fields": 0,
        "spacing": 0,
        "count": 0,
        "distinct": 0,
        "id_length": 0,
        "unknown_id": 0,
    }
    for row_number, fields in enumerate(data_rows(path)):
        faults["rows"] += 1
        if len(fields) != 2:
            faults["fields"] += 1
            continue
        if row_number >= customer_ids.size or fields[0] != customer_ids[row_number]:
            faults["order"] += 1
            continue
        tokens = fields[1].split(" ")
        faults["spacing"] += int(" ".join(tokens) != fields[1] or "" in tokens)
        faults["count"] += int(len(tokens) != k)
        faults["distinct"] += int(len(set(tokens)) != len(tokens))
        faults["id_length"] += sum(
            len(token) != ID_LENGTH or not token.startswith("0") for token in tokens
        )
        unknown = [token for token in tokens if token not in article_index]
        faults["unknown_id"] += len(unknown)
        if len(tokens) == k and not unknown:
            found[row_number] = [article_index[token] for token in tokens]
    return found, faults


def check_file(
    path: Path, maps: tuple[np.ndarray, Mapping[str, int]], expected: np.ndarray
) -> FileCheck:
    """Every check of one file (see the module docstring).

    Args:
        path: The file.
        maps: (the customer id map's ids by customer_idx, article_id -> article_idx).
        expected: The reader's own Top-12 arrays (expected_top12).
    """
    customer_ids, article_index = maps
    k = expected.shape[1]
    header = first_line(path)
    found, faults = parse(path, customer_ids, article_index, k)
    checks = {
        "header": header == EXPECTED_HEADER,
        "rows_in_the_sample_order": faults["rows"] == customer_ids.size
        and faults["order"] == 0
        and faults["fields"] == 0,
        "twelve_distinct_ids_one_space": faults["count"] == 0
        and faults["distinct"] == 0
        and faults["spacing"] == 0,
        "ids_of_ten_characters_in_articles": faults["id_length"] == 0 and faults["unknown_id"] == 0,
        "every_customer_has_twelve": bool((expected >= 0).all()),
        "round_trip": bool(np.array_equal(found, expected.astype(np.int64))),
    }
    details = {
        name: ", ".join(f"{key} {value}" for key, value in faults.items()) for name in checks
    }
    details["header"] = ",".join(header)
    details["round_trip"] = f"{int((found != expected).any(axis=1).sum())} customers differ"
    return FileCheck(checks, details, sha256_of(path), path.stat().st_size, faults["rows"])
