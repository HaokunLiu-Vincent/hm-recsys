"""The service of v2's answers against its release (docs/mlops_v2.md §14.2, the last row; m2).

Run on the laptop after the service was deployed (scripts/v2_service_check.py): the release's
serving form is downloaded to a folder OUTSIDE the repository (infra/operate.sh
v2-download-serving), and the service is asked, through the operator's series of questions
(infra/operate.sh v2-ask, started once per check: ServiceSession), for

    known     a seeded sample of the form's customers: the answer must be the form's 12 article
              ids in order, source "ranker", and the release and ranker the pointer names
    unknown   ids that are not in the form: the answer must be the fallback list of the form's
              record, source "fallback", and the same release and ranker

as v1's probe did. The tables it writes (service_check.csv, one row a question, and
service_check_times.csv, one row a check) hold NO customer id: a request is recorded by its
position and kind (AGENTS.md §12, the service's rule).

Until v2-s6-m3 every question started the operator's command anew, which read the service's
address and a new token each time: 105 questions took 22 minutes 23 seconds on 2026-12-22, while
the service itself took 3.2 ms at most. Now both are read once per check, by the command, and stay
in its memory: this process sees neither (the user's decision of 2026-12-22).
This module imports neither polars, torch nor lightgbm.
"""

import json
import statistics
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

import numpy as np

from hmrec.serving_set import SOURCE_FALLBACK, SOURCE_RANKER, ServingSet

KNOWN, UNKNOWN = "known", "unknown"
HTTP_OK = 200
# request_seconds: curl's time of the request, its connection included; waited_seconds: from
# handing in the question to reading its answer (the first also holds the address and the token).
CHECK_COLUMNS = ("position", "kind", "passed", "http_status", "request_seconds",
                 "waited_seconds", "detail")  # fmt: skip
TIMES_COLUMNS = ("release", "questions", "failed", "first_answer_seconds", "other_answers_seconds",
                 "questions_per_second", "median_request_seconds",
                 "max_request_seconds")  # fmt: skip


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


@dataclass(frozen=True)
class Answer:
    """One answer of the service.

    Attributes:
        http_status: The HTTP status; 0 if no answer came.
        request_seconds: curl's time of the request, its connection included.
        waited_seconds: From handing in the question to reading its answer.
        body: The answer's body, on one line.
    """

    http_status: int
    request_seconds: float
    waited_seconds: float
    body: str


def read_answer(line: str, waited_seconds: float) -> Answer:
    """One line of infra/operate.sh v2-ask: the status, curl's seconds and the body, by tabs.

    Raises:
        ValueError: If the line has another form.
    """
    parts = line.rstrip("\n").split("\t", 2)
    if len(parts) != 3:
        raise ValueError("an answer's line holds the status, the seconds and the body, by tabs")
    return Answer(int(parts[0]), float(parts[1]), waited_seconds, parts[2])


class ServiceSession:
    """The operator's series of questions to one service, started once per check.

    The command (infra/operate.sh v2-ask <service>) reads the service's address and the operator's
    token once and keeps them in its own memory: this process sees neither.
    """

    def __init__(self, command: Sequence[str]) -> None:
        """Start the command; its messages on standard error stay visible."""
        self._process = subprocess.Popen(
            list(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )

    def __enter__(self) -> Self:
        """The session itself."""
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 trace: TracebackType | None) -> None:  # fmt: skip
        """End the series: the command stops when its questions end."""
        self._process.communicate()

    def ask(self, path: str) -> Answer:
        """The answer to one path of the service.

        Raises:
            RuntimeError: If the command stopped (it said why on standard error: a 403, a second
                401, a path it does not take).
        """
        questions, answers = self._process.stdin, self._process.stdout
        if questions is None or answers is None:
            raise RuntimeError("the session has no pipes")  # never: both are asked for above
        start = time.perf_counter()
        try:
            questions.write(path + "\n")
            questions.flush()
            line = answers.readline()
        except BrokenPipeError:
            line = ""
        if not line:
            raise RuntimeError(
                f"the series of questions stopped (exit code {self._process.wait()}); its message "
                "is above"
            )
        return read_answer(line, time.perf_counter() - start)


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


def judged(answer: Answer, expected: Expected, release: Mapping[str, str]) -> tuple[bool, str]:
    """One answer of the service judged; (passed, what differed, without the customer id)."""
    if answer.http_status != HTTP_OK:
        return False, f"HTTP status {answer.http_status}" if answer.http_status else "no answer"
    try:
        return check_answer(json.loads(answer.body), expected, release)
    except ValueError:
        return False, "not a JSON answer"


def check_service(
    answers: list[Expected], ask: Callable[[str], Answer], release: Mapping[str, str]
) -> list[dict[str, str]]:
    """Ask the service for every expected answer; one row per request (no customer id).

    Args:
        answers: What the service must answer.
        ask: Asks the service for one path (ServiceSession.ask).
        release: {"id", "ranker"}: what the pointer names.
    """
    rows = []
    for position, expected in enumerate(answers):
        answer = ask(f"/v2/recommendations/{expected.customer_id}")
        passed, detail = judged(answer, expected, release)
        rows.append({
            "position": str(position),
            "kind": expected.kind,
            "passed": str(passed),
            "http_status": str(answer.http_status),
            "request_seconds": f"{answer.request_seconds:.3f}",
            "waited_seconds": f"{answer.waited_seconds:.3f}",
            "detail": detail,
        })  # fmt: skip
    return rows


def times_row(rows: Sequence[Mapping[str, str]], release: str) -> dict[str, str]:
    """How fast a check asked, from its table's rows.

    The first answer holds the reads of the address and the token, so the rate is that of the
    questions after it: (questions - 1) / the seconds they were waited for.
    """
    if len(rows) < 2:
        raise ValueError(f"a rate needs at least two questions, got {len(rows)}")
    waited = [float(row["waited_seconds"]) for row in rows]
    requests = [float(row["request_seconds"]) for row in rows]
    others = sum(waited[1:])
    rate = (len(rows) - 1) / others if others > 0 else float("inf")
    return {
        "release": release,
        "questions": str(len(rows)),
        "failed": str(sum(row["passed"] != "True" for row in rows)),
        "first_answer_seconds": f"{waited[0]:.3f}",
        "other_answers_seconds": f"{others:.3f}",
        "questions_per_second": f"{rate:.2f}",
        "median_request_seconds": f"{statistics.median(requests):.3f}",
        "max_request_seconds": f"{max(requests):.3f}",
    }
