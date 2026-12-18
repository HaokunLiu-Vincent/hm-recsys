"""The service of v2's answers against its release (v2-s6-m2; §14.2, last row; service_check).

A serving form written by hmrec.serving_set.write_serving_set (top_k = 2, articles 0000000100 ...
0000000105) for five customers with ids of 64 hexadecimal characters:

    row  customer id    Top-2
    0    "0a" * 32      0000000101, 0000000102
    1    "5b" * 32      0000000103, 0000000104
    2    "c0" * 32      0000000105, 0000000100
    3    "d1" * 32      0000000102, 0000000103
    4    "e2" * 32      0000000104, 0000000105

and the fallback list 0000000105, 0000000104. The known sample is numpy's seeded draw without
replacement (default_rng(seed).choice), sorted; the unknown ids are "unknown-0", "unknown-1".
The service is a stand-in `ask` that answers from the form (or wrongly, on purpose). No row of the
check's table may hold a customer id.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from hmrec.serving_set import (
    SOURCE_FALLBACK,
    SOURCE_RANKER,
    Fallback,
    ServingDescription,
    ServingSet,
    load_serving_set,
    write_serving_set,
)
from hmrec.tick_v2.service_check import (
    CHECK_COLUMNS,
    KNOWN,
    UNKNOWN,
    check_answer,
    check_service,
    expected_answers,
)

IDS = ("0a" * 32, "5b" * 32, "c0" * 32, "d1" * 32, "e2" * 32)
ARTICLES = tuple(f"{100 + position:010d}" for position in range(6))
TOP = ((1, 2), (3, 4), (5, 0), (2, 3), (4, 5))
FALLBACK = (ARTICLES[5], ARTICLES[4])
RELEASE = {"id": "2020-09-16-a1", "ranker": "blend"}


def serving_form(tmp_path: Path, ids: tuple[str, ...] = IDS) -> ServingSet:
    """The form of the module docstring, written and loaded with every check."""
    description = ServingDescription(
        anchor="2020-09-16", week="T4", mode="published", prediction_sha256="d" * 64,
        ranker_sha256="e" * 64, fallback=Fallback("AGE_UNKNOWN", FALLBACK, "states/w/r1", "f" * 64),
        built_by="run-1", git_commit="c" * 40,
    )  # fmt: skip
    write_serving_set(
        tmp_path / "serving",
        description,
        np.array(ids, dtype=np.bytes_),
        np.array(TOP, dtype=np.int32),
        np.array(ARTICLES, dtype=np.bytes_),
    )
    return load_serving_set(tmp_path / "serving")


def answer_of(serving: ServingSet, path: str, ranker: str = "blend") -> str:
    """The body a correct service gives for a path /v2/recommendations/<id>."""
    articles, source = serving.recommend(path.rsplit("/", 1)[1])
    return json.dumps({"articles": list(articles), "source": source, "ranker": ranker,
                       "release": {"id": "2020-09-16-a1"}})  # fmt: skip


def test_the_expected_answers_are_a_seeded_sample_then_unknown_ids(tmp_path: Path) -> None:
    serving = serving_form(tmp_path)
    answers = expected_answers(serving, known=3, unknown=2, seed=7)
    rows = sorted(int(row) for row in np.random.default_rng(7).choice(5, size=3, replace=False))
    assert [answer.customer_id for answer in answers[:3]] == [IDS[row] for row in rows]
    for answer, row in zip(answers[:3], rows, strict=True):
        assert answer.kind == KNOWN and answer.source == SOURCE_RANKER
        assert answer.articles == tuple(ARTICLES[position] for position in TOP[row])
    assert [(answer.customer_id, answer.kind) for answer in answers[3:]] == [
        ("unknown-0", UNKNOWN), ("unknown-1", UNKNOWN)]  # fmt: skip
    assert all(answer.articles == FALLBACK and answer.source == SOURCE_FALLBACK
               for answer in answers[3:])  # fmt: skip
    assert expected_answers(serving, 3, 2, seed=7) == answers  # the same seed, the same sample


def test_an_unknown_id_that_is_a_customer_is_refused(tmp_path: Path) -> None:
    serving = serving_form(tmp_path, (*IDS[:4], "unknown-0"))  # sorted: "u" > "e"
    with pytest.raises(ValueError, match="unknown-0 is a customer of the form"):
        expected_answers(serving, known=1, unknown=1, seed=7)


def test_a_correct_service_passes_and_no_row_names_a_customer(tmp_path: Path) -> None:
    serving = serving_form(tmp_path)
    answers = expected_answers(serving, known=5, unknown=2, seed=1)
    asked: list[str] = []

    def ask(path: str) -> str:
        asked.append(path)
        return answer_of(serving, path)

    rows = check_service(answers, ask, RELEASE)
    assert asked == [f"/v2/recommendations/{answer.customer_id}" for answer in answers]
    assert [row["passed"] for row in rows] == ["True"] * 7
    assert [row["position"] for row in rows] == [str(position) for position in range(7)]
    assert [row["kind"] for row in rows] == [KNOWN] * 5 + [UNKNOWN] * 2
    for row in rows:
        assert tuple(row) == CHECK_COLUMNS
        assert not any(customer in value for value in row.values() for customer in IDS)


def test_a_wrong_answer_says_what_differed_without_the_customer(tmp_path: Path) -> None:
    serving = serving_form(tmp_path)
    answers = expected_answers(serving, known=2, unknown=1, seed=3)

    def ask(path: str) -> str:
        if path.endswith(answers[0].customer_id):
            return answer_of(serving, path, ranker="lightgbm")
        if path.endswith(answers[1].customer_id):
            return "<html>not found</html>"
        return json.dumps({"articles": list(FALLBACK[::-1]), "source": "ranker",
                           "ranker": "blend", "release": {"id": "2020-09-23-a1"}})  # fmt: skip

    rows = check_service(answers, ask, RELEASE)
    assert [(row["passed"], row["detail"]) for row in rows] == [
        ("False", "ranker lightgbm"),
        ("False", "not a JSON answer"),
        ("False", "articles; source ranker; release 2020-09-23-a1"),
    ]  # fmt: skip
    right = json.loads(answer_of(serving, f"/v2/recommendations/{answers[0].customer_id}"))
    assert check_answer(right, answers[0], RELEASE) == (True, "as expected")
