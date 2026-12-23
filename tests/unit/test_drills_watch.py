"""Drill 5's two series of questions (hmrec.drills.watch): the start, and the pointer's moves.

Two serving forms of four customers, written and loaded by hmrec.serving_set. Customer 0's list is
the same in both releases, so it is never asked: an answer that mixed the two would look right. The
service is a stand-in that serves one form until the clock reaches a move; the clock is made up.
"""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from hmrec.drills.settings import WatchSettings
from hmrec.drills.watch import (
    NO_RELEASE,
    NOBODY,
    OPENING_COLUMNS,
    WATCH_COLUMNS,
    Form,
    judged_by_name,
    opening_series,
    series,
    watched_rows,
)
from hmrec.serving_set import (
    Fallback,
    ServingDescription,
    load_serving_set,
    write_serving_set,
)
from hmrec.serving_v2.app import NOT_LOADED
from hmrec.tick_v2.service_check import Answer

IDS = ("0a" * 32, "5b" * 32, "c0" * 32, "d1" * 32)
ARTICLES = tuple(f"{100 + position:010d}" for position in range(6))
NEWEST = ((1, 2), (3, 4), (5, 0), (2, 3))
OLDER = ((1, 2), (4, 3), (5, 1), (3, 2))
RULES = WatchSettings(customers=3, seed=42, poll_seconds=60, planned_load_seconds=19.6,
                      follow_seconds=120, after_switch_seconds=90, longest_minutes=40,
                      opening_minutes=30)  # fmt: skip


def form(folder: Path, release: str, top: Sequence[tuple[int, int]],
         ids: Sequence[str] = IDS) -> Form:  # fmt: skip
    """One release's serving form, written and loaded with every check."""
    description = ServingDescription(
        anchor=release[:10], week="K", mode="published", prediction_sha256="d" * 64,
        ranker_sha256="e" * 64,
        fallback=Fallback("AGE_UNKNOWN", (ARTICLES[5], ARTICLES[4]), "states/w/r1", "f" * 64),
        built_by="run-1", git_commit="c" * 40,
    )  # fmt: skip
    customers, articles = np.array(ids, dtype=np.bytes_), np.array(ARTICLES, dtype=np.bytes_)
    write_serving_set(folder / release, description, customers, np.array(top, np.int32), articles)
    return Form(release, "blend", load_serving_set(folder / release))


def body(served: Form, path: str) -> str:
    """A correct service's answer."""
    articles, source = served.serving.recommend(path.rsplit("/", 1)[1])
    return json.dumps({"articles": list(articles), "source": source, "ranker": "blend",
                       "release": {"id": served.release}})  # fmt: skip


@pytest.fixture
def forms(tmp_path: Path) -> dict[str, Form]:
    """The two releases of drill 5."""
    pair = (form(tmp_path, "2020-09-23-a1", NEWEST), form(tmp_path, "2020-09-16-a1", OLDER))
    return {one.release: one for one in pair}


class Service:
    """A stand-in: a question takes 1 s; the release is the one of the clock's time."""

    def __init__(self, serves: Callable[[float], Answer | Form]) -> None:
        """Serve what `serves` gives for the clock's time: a release, or an answer as it is."""
        self.seconds, self.serves, self.asked = 0.0, serves, []

    def ask(self, path: str) -> Answer:
        self.seconds += 1.0
        self.asked.append(path)
        now = self.serves(self.seconds)
        return now if isinstance(now, Answer) else Answer(200, 0.8, 1.0, body(now, path))

    def clock(self) -> float:
        return self.seconds


def test_only_customers_with_two_different_lists_are_asked(
    tmp_path: Path, forms: dict[str, Form]
) -> None:
    newest, older = forms.values()
    assert sorted(watched_rows(newest, older, 3, seed=42)) == [1, 2, 3]
    assert watched_rows(newest, older, 2, seed=42) == watched_rows(newest, older, 2, seed=42)
    with pytest.raises(ValueError, match="only 3 customers"):
        watched_rows(newest, older, 4, seed=42)
    others = form(tmp_path, "2020-09-09-a1", OLDER, ids=("1c" * 32, *IDS[1:]))
    with pytest.raises(ValueError, match="other customers"):
        watched_rows(newest, others, 1, seed=42)


def test_the_series_ends_after_the_second_switch_and_holds_no_customer(
    forms: dict[str, Form],
) -> None:
    newest, older = forms.values()
    service = Service(lambda now: older if 100 < now <= 300 else newest)
    rows = list(series(service.ask, forms, [1, 2, 3], RULES, service.clock))
    # Two switches, seen at 101 s and 301 s; the last question is 90 s after the second one.
    assert len(rows) == 391 and {row["right"] for row in rows} == {"True"}
    assert [rows[position]["release"] for position in (99, 100, 299, 300)] == [
        newest.release, older.release, older.release, newest.release
    ]  # fmt: skip
    assert all(tuple(row) == WATCH_COLUMNS for row in rows)
    text = json.dumps(rows)
    assert not any(customer in text for customer in IDS)
    # The customers are asked in turn.
    assert [path.rsplit("/", 1)[1] for path in service.asked[:4]] == [*IDS[1:], IDS[1]]


def test_the_start_is_asked_on_both_routes_until_both_answer(forms: dict[str, Form]) -> None:
    newest = next(iter(forms.values()))
    assert NOBODY not in IDS and len(NOBODY) == len(IDS[0])
    health = json.dumps({"status": "ok", "release": {"id": newest.release}})
    waiting = Answer(503, 0.1, 1.0, json.dumps(NOT_LOADED))
    service = Service(lambda now: waiting if now <= 100 else newest)
    replies = {"/v2/health": Answer(200, 0.1, 1.0, health)}

    def ask(path: str) -> Answer:
        answer = service.ask(path)
        return replies.get(path, answer) if answer.http_status == 200 else answer

    rows = list(opening_series(ask, RULES, service.clock))
    # Question 100 is the first after 100 s; the next one is the other route's first 200.
    assert len(rows) == 102 and all(tuple(row) == OPENING_COLUMNS for row in rows)
    assert {(row["http_status"], row["said"]) for row in rows[:100]} == {("503", NO_RELEASE)}
    assert [(row["route"], row["http_status"], row["said"]) for row in rows[100:]] == [
        ("/v2/health", "200", newest.release), ("/v2/recommendations/", "200", newest.release)
    ]  # fmt: skip
    assert NOBODY not in json.dumps(rows)


def test_the_start_ends_at_its_longest_time_and_cloud_runs_own_503_is_told_apart() -> None:
    service = Service(lambda now: Answer(503, 0.1, 1.0, "<html>Service Unavailable</html>"))
    rows = list(opening_series(service.ask, RULES, service.clock))
    assert len(rows) == 60 * RULES.opening_minutes and {row["said"] for row in rows} == {""}


def test_the_series_ends_at_its_longest_time_when_nothing_moves(forms: dict[str, Form]) -> None:
    newest = next(iter(forms.values()))
    service = Service(lambda now: newest)
    rows = list(series(service.ask, forms, [1], RULES, service.clock))
    assert len(rows) == 60 * RULES.longest_minutes


def test_a_wrong_or_missing_answer_is_seen_and_named(forms: dict[str, Form]) -> None:
    newest, older = forms.values()
    path = f"/v2/recommendations/{IDS[1]}"
    # The list of one release under the name of the other: the mix that a switch might give.
    mixed = body(newest, path).replace(newest.release, older.release)
    assert judged_by_name(Answer(200, 0.8, 1.0, mixed), 1, forms)[:2] == (older.release, False)
    assert judged_by_name(Answer(503, 0.8, 1.0, "{}"), 1, forms) == ("", False, "HTTP status 503")
    assert judged_by_name(Answer(0, 0.0, 1.0, ""), 1, forms) == ("", False, "no answer")
    assert judged_by_name(Answer(200, 0.8, 1.0, "<html>"), 1, forms)[2] == "not a JSON answer"
    other = body(newest, path).replace(newest.release, "2020-09-09-a1")
    assert judged_by_name(Answer(200, 0.8, 1.0, other), 1, forms) == (
        "2020-09-09-a1", False, "a release that is not one of the two"
    )  # fmt: skip
