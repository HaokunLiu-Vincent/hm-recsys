"""What reached the drill service during drill 5's series (v2-s6-m4; docs/mlops_v2.md §15).

The questions are asked from the laptop, so one without an answer can be the service's failure or
the laptop's connection. Two logs tell which, and the laptop writes neither:

    the platform's   Cloud Run writes one entry for each request that arrives, with its HTTP status
    the service's    hmrec.serving_v2 writes one line for each request it answers, with its status

The table (reached_<state>.csv) has one row: the questions of the series, and the requests both logs
hold in the same time. It is reported and judges nothing: the drill's rows are those of
configs/v2/drills.yaml, and they are not changed after the drill ran.

Only the time and the status of an entry are read: the address of a request holds a customer id.
This module imports only the standard library and hmrec.drills.
"""

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

from hmrec.drills.evidence import seconds

REACHED_COLUMNS = ("first_question_utc", "last_answer_utc", "questions", "answered", "no_answer",
                   "asked_again", "platform_requests", "platform_failed", "service_requests",
                   "service_failed")  # fmt: skip
NOT_SENT = "a question was not sent"  # what infra/operate.sh v2-ask says before it asks it again
OK = "200"
# The laptop's clock and the cloud's are compared, and the logs' times are cut to the second. The
# opening series ends, and the next check begins, more than a minute away.
CLOCK_SECONDS = 5


def failed_of(statuses: Sequence[str]) -> int:
    """How many requests did not get HTTP 200."""
    return sum(status != OK for status in statuses)


def statuses_between(
    entries: Iterable[Mapping[str, Any]], part: str, first: datetime, last: datetime
) -> list[str]:
    """The HTTP status of each entry in a span of time.

    Args:
        entries: Log entries (infra/operate.sh v2-log-entries).
        part: Where an entry holds the status: httpRequest (the platform's) or jsonPayload (the
            service's).
        first: The start of the span.
        last: Its end.

    Raises:
        KeyError: If an entry holds no status there: it is another kind of entry.
    """
    return [str(entry[part]["status"]) for entry in entries
            if first <= seconds(entry["timestamp"]) <= last]  # fmt: skip


def reached_row(
    asked: Sequence[Mapping[str, str]],
    platform: Iterable[Mapping[str, Any]],
    service: Iterable[Mapping[str, Any]],
    messages: str,
) -> dict[str, str]:
    """The questions of a series beside the requests of both logs; one row of REACHED_COLUMNS.

    Args:
        asked: The series' rows (hmrec.drills.watch.WATCH_COLUMNS), one or more.
        platform: The entries of the platform's request log for the service.
        service: The service's own request lines.
        messages: What the asking command said on standard error.
    """
    began = datetime.fromisoformat(asked[0]["asked_at_utc"])
    ended = datetime.fromisoformat(asked[-1]["asked_at_utc"])
    ended += timedelta(seconds=float(asked[-1]["waited_seconds"]))
    clocks = timedelta(seconds=CLOCK_SECONDS)
    arrived = statuses_between(platform, "httpRequest", began - clocks, ended + clocks)
    served = statuses_between(service, "jsonPayload", began - clocks, ended + clocks)
    answers = [row["http_status"] for row in asked]
    values = (
        began.isoformat(), ended.isoformat(), len(answers), answers.count(OK), answers.count("0"),
        messages.count(NOT_SENT), len(arrived), failed_of(arrived), len(served), failed_of(served),
    )  # fmt: skip
    return {name: str(value) for name, value in zip(REACHED_COLUMNS, values, strict=True)}
