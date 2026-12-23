"""Drill 5's two series of questions to the drill service (docs/mlops_v2.md §15).

A series runs on the laptop, over ONE connection command (infra/operate.sh v2-ask drill: the
service's address and the token are read once and stay in that command's memory), one question
after another.

    opening   the service was created on a state that holds no pointer. Its two routes are asked in
              turn, for an id that no customer has, until both have answered 200: the pointer was
              written and the release it names was loaded. It ends after watch.opening_minutes at
              the latest. Table: opening_<state>.csv
    series    the pointer moves twice. Known customers whose lists differ between the two releases
              are asked, so an answer that mixed the two would be seen. Every answer is judged
              against the serving form of the release it NAMES: during a switch both releases are
              right, one after the other. It ends by itself when the release has changed twice and
              has stayed for watch.after_switch_seconds, or after watch.longest_minutes. Table:
              watch_<state>.csv

Neither table holds a customer id: a question is recorded by its position.

This module imports neither polars, torch nor lightgbm.
"""

import json
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from hmrec.drills.settings import WatchSettings
from hmrec.serving_set import SOURCE_RANKER, ServingSet
from hmrec.tick_v2.service_check import HTTP_OK, KNOWN, Answer, Expected, check_answer

WATCH_COLUMNS = ("position", "asked_at_utc", "waited_seconds", "request_seconds", "http_status",
                 "release", "right", "detail")  # fmt: skip
OPENING_COLUMNS = ("position", "asked_at_utc", "route", "http_status", "request_seconds", "said")
SWITCHES = 2  # the rollback and the roll forward
RECOMMENDATIONS, HEALTH = "/v2/recommendations/", "/v2/health"
NOBODY = "0" * 64  # an id of the dataset's form that no customer has
NO_RELEASE = "no release is loaded"  # the service's own words with its 503 (hmrec.serving_v2.app)
NOT_ASKED = "none"  # the `route` of the one row of an opening that did not take place


@dataclass(frozen=True)
class Form:
    """One release and its serving form.

    Attributes:
        release: Its id.
        ranker: The order it serves.
        serving: Its form, loaded with every check (hmrec.serving_set.load_serving_set).
    """

    release: str
    ranker: str
    serving: ServingSet

    def articles(self, row: int) -> tuple[str, ...]:
        """The Top-12 article ids of one row of the form."""
        indexes = self.serving.top_articles[row]
        return tuple(bytes(self.serving.article_ids[int(index)]).decode("ascii")
                     for index in indexes)  # fmt: skip


def watched_rows(first: Form, second: Form, count: int, seed: int) -> list[int]:
    """Customers whose lists differ between the two releases: rows of both forms, seeded.

    Raises:
        ValueError: If the forms hold other customers, or fewer than `count` lists differ.
    """
    customers = first.serving.customer_ids
    if not np.array_equal(customers, second.serving.customer_ids):
        raise ValueError("the two releases serve other customers")
    chosen: list[int] = []
    for row in np.random.default_rng(seed).permutation(customers.shape[0]):
        if first.articles(int(row)) != second.articles(int(row)):
            chosen.append(int(row))
        if len(chosen) == count:
            return chosen
    raise ValueError(f"only {len(chosen)} customers have two different lists, {count} are asked")


def judged_by_name(answer: Answer, row: int, forms: Mapping[str, Form]) -> tuple[str, bool, str]:
    """(the release the answer names, whether it is right, what is wrong), without a customer id."""
    if answer.http_status != HTTP_OK:
        return "", False, f"HTTP status {answer.http_status}" if answer.http_status else "no answer"
    try:
        body = json.loads(answer.body)
    except ValueError:
        return "", False, "not a JSON answer"
    name = str(body.get("release", {}).get("id", ""))
    if name not in forms:
        return name, False, "a release that is not one of the two"
    form = forms[name]
    expected = Expected("", KNOWN, form.articles(row), SOURCE_RANKER)
    right, detail = check_answer(body, expected, {"id": name, "ranker": form.ranker})
    return name, right, detail


def what_it_said(answer: Answer) -> str:
    """The release an answer names, or the service's own words for having none ("" for neither).

    Cloud Run answers 503 too, when no instance can start: that answer is no JSON of the service.
    """
    try:
        body = json.loads(answer.body)
    except ValueError:
        return ""
    release = body.get("release", {})
    return str(release.get("id", "")) if release else str(body.get("detail", ""))


def opening_series(
    ask: Callable[[str], Answer],
    settings: WatchSettings,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[dict[str, str]]:
    """The questions to a service that started without a pointer; a row of OPENING_COLUMNS for each.

    Args:
        ask: Asks the service for one path (hmrec.tick_v2.service_check.ServiceSession.ask).
        settings: configs/v2/drills.yaml, watch.
        clock: Seconds, for the limit of time.
    """
    paths = (HEALTH, RECOMMENDATIONS + NOBODY)
    began, position, answered = clock(), 0, set[str]()
    while len(answered) < len(paths) and clock() - began < 60 * settings.opening_minutes:
        path = paths[position % len(paths)]
        asked = datetime.now(UTC).isoformat(timespec="milliseconds")
        answer = ask(path)
        yield {
            "position": str(position), "asked_at_utc": asked,
            "route": path.removesuffix(NOBODY), "http_status": str(answer.http_status),
            "request_seconds": f"{answer.request_seconds:.3f}", "said": what_it_said(answer),
        }  # fmt: skip
        if answer.http_status == HTTP_OK:
            answered.add(path)
        position += 1


def series(
    ask: Callable[[str], Answer],
    forms: Mapping[str, Form],
    rows: Sequence[int],
    settings: WatchSettings,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[dict[str, str]]:
    """The questions, one after another; a row of WATCH_COLUMNS for each.

    Args:
        ask: Asks the service for one path (hmrec.tick_v2.service_check.ServiceSession.ask).
        forms: Release id -> its form.
        rows: The customers asked, in turn (watched_rows).
        settings: configs/v2/drills.yaml, watch.
        clock: Seconds, for the two limits of time.
    """
    ids = next(iter(forms.values())).serving.customer_ids
    began, position, named, switches, switched = clock(), 0, "", 0, 0.0
    while clock() - began < 60 * settings.longest_minutes:
        row = rows[position % len(rows)]
        asked = datetime.now(UTC).isoformat(timespec="milliseconds")
        answer = ask(RECOMMENDATIONS + bytes(ids[row]).decode("ascii"))
        release, right, detail = judged_by_name(answer, row, forms)
        yield {
            "position": str(position), "asked_at_utc": asked,
            "waited_seconds": f"{answer.waited_seconds:.3f}",
            "request_seconds": f"{answer.request_seconds:.3f}",
            "http_status": str(answer.http_status), "release": release, "right": str(right),
            "detail": detail,
        }  # fmt: skip
        if release and release != named:
            switches, switched, named = switches + bool(named), clock(), release
        if switches >= SWITCHES and clock() - switched >= settings.after_switch_seconds:
            return
        position += 1
