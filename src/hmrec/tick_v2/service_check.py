"""The service of v2's answers against its release (docs/mlops_v2.md §14.2, the last row; m2).

Run on the laptop after the service was deployed (scripts/v2_service_check.py): the release's
serving form is downloaded to a folder OUTSIDE the repository (infra/operate.sh
v2-download-serving), and the service is asked, through the operator's call (infra/operate.sh
v2-call), for

    known     a seeded sample of the form's customers: the answer must be the form's 12 article
              ids in order, source "ranker", and the release and ranker the pointer names
    unknown   ids that are not in the form: the answer must be the fallback list of the form's
              record, source "fallback", and the same release and ranker

as v1's probe did. The table it writes (results/v2_s6_m2/service_check.csv) holds NO customer id:
a request is recorded by its position and kind (AGENTS.md §12, the service's rule).
This module imports neither polars, torch nor lightgbm.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from hmrec.serving_set import SOURCE_FALLBACK, SOURCE_RANKER, ServingSet

KNOWN, UNKNOWN = "known", "unknown"
CHECK_COLUMNS = ("position", "kind", "passed", "detail")


@dataclass(frozen=True)
class Expected:
    """What the service must answer for one request.

    Attributes:
        customer_id: The id asked for (never written to a table).
        kind: "known" or "unknown".
        articles: The 12 article ids, in order.
        source: "ranker" or "fallback".
    """

    customer_id: str
    kind: str
    articles: tuple[str, ...]
    source: str


def expected_answers(serving: ServingSet, known: int, unknown: int, seed: int) -> list[Expected]:
    """A seeded sample of the form's customers, then ids that are not in it.

    An unknown id is the text "unknown-<n>": the dataset's ids are 64 hexadecimal characters, so
    it is never one of them (checked).
    """
    generator = np.random.default_rng(seed)
    rows = generator.choice(serving.customer_ids.shape[0], size=known, replace=False)
    articles = serving.article_ids
    answers = []
    for row in sorted(int(value) for value in rows):
        top = tuple(
            bytes(articles[int(index)]).decode("ascii") for index in serving.top_articles[row]
        )
        answers.append(
            Expected(bytes(serving.customer_ids[row]).decode("ascii"), KNOWN, top, SOURCE_RANKER)
        )
    fallback = serving.record.description.fallback.article_ids
    known_ids = set(serving.customer_ids.tolist())
    for number in range(unknown):
        name = f"unknown-{number}"
        if name.encode("ascii") in known_ids:
            raise ValueError(f"{name} is a customer of the form")
        answers.append(Expected(name, UNKNOWN, tuple(fallback), SOURCE_FALLBACK))
    return answers


def check_answer(
    answer: Mapping[str, Any], expected: Expected, release: Mapping[str, str]
) -> tuple[bool, str]:
    """One answer against what it must be; (passed, what differed, without the customer id)."""
    problems = []
    if tuple(answer.get("articles", ())) != expected.articles:
        problems.append("articles")
    if answer.get("source") != expected.source:
        problems.append(f"source {answer.get('source')}")
    if answer.get("ranker") != release["ranker"]:
        problems.append(f"ranker {answer.get('ranker')}")
    if answer.get("release", {}).get("id") != release["id"]:
        problems.append(f"release {answer.get('release', {}).get('id')}")
    return not problems, "; ".join(problems) or "as expected"


def check_service(
    answers: list[Expected], ask: Callable[[str], str], release: Mapping[str, str]
) -> list[dict[str, str]]:
    """Ask the service for every expected answer; one row per request (no customer id).

    Args:
        answers: What the service must answer.
        ask: Calls the service for one path and returns its body's text.
        release: {"id", "ranker"}: what the pointer names.
    """
    rows = []
    for position, expected in enumerate(answers):
        body = ask(f"/v2/recommendations/{expected.customer_id}")
        try:
            passed, detail = check_answer(json.loads(body), expected, release)
        except ValueError:
            passed, detail = False, "not a JSON answer"
        rows.append({"position": str(position), "kind": expected.kind, "passed": str(passed),
                     "detail": detail})  # fmt: skip
    return rows
