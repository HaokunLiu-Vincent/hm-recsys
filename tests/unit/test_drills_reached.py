"""What reached the drill service (v2-s6-m4; hmrec.drills.reached), on hand-made logs."""

import re
from pathlib import Path

import pytest

from hmrec.drills.reached import CLOCK_SECONDS, NOT_SENT, REACHED_COLUMNS, reached_row
from hmrec.paths import get_paths

# Three questions in 7 s: 10:00:00.5 (1 s), 10:00:01.5 (5 s, no answer), 10:00:06.5 (1 s).
ASKED = [
    {"asked_at_utc": f"2026-12-24T10:00:0{second}.500+00:00", "waited_seconds": waited,
     "http_status": status}
    for second, waited, status in ((0, "1.0", "200"), (1, "5.0", "0"), (6, "1.0", "200"))
]  # fmt: skip


def entry(second: int, status: int, part: str) -> dict[str, object]:
    """A log entry at 10:00:<second> (before 10:00 if negative), with the times of the API."""
    clock = f"10:00:{second:02d}" if second >= 0 else f"09:59:{60 + second:02d}"
    return {"timestamp": f"2026-12-24T{clock}.123456789Z", part: {"status": status}}


def test_a_question_that_no_log_holds_did_not_reach_the_service() -> None:
    # One request of an earlier check and one of a later one are outside the series' time.
    platform = [entry(second, 200, "httpRequest") for second in (-30, 0, 7, 40)]
    service = [entry(second, 200, "jsonPayload") for second in (-30, 1, 7, 40)]
    row = reached_row(ASKED, platform, service, "")
    assert tuple(row) == REACHED_COLUMNS
    assert (row["first_question_utc"], row["last_answer_utc"]) == (
        "2026-12-24T10:00:00.500000+00:00", "2026-12-24T10:00:07.500000+00:00")  # fmt: skip
    # 3 questions: 2 answered, 1 without an answer, none asked again; both logs hold the 2.
    assert list(row.values())[2:] == ["3", "2", "1", "0", "2", "0", "2", "0"]


def test_a_request_that_failed_at_the_service_is_counted() -> None:
    # The second question arrived: the platform answered it 504, and the service wrote no line.
    platform = [entry(0, 200, "httpRequest"), entry(2, 504, "httpRequest"),
                entry(7, 200, "httpRequest")]  # fmt: skip
    service = [entry(1, 200, "jsonPayload"), entry(7, 503, "jsonPayload")]
    said = f"{NOT_SENT} (curl ended with 35); asked again, 1 of 3\n" * 2 + "another message\n"
    row = reached_row(ASKED, platform, service, said)
    assert list(row.values())[2:] == ["3", "2", "1", "2", "3", "1", "2", "1"]


def test_the_two_clocks_may_differ_a_little_and_another_entry_is_refused() -> None:
    # The last question ends at 10:00:07.5; 10:00:12 is 4.5 s later, 10:00:13 is 5.5 s later.
    assert CLOCK_SECONDS == 5
    inside, outside = entry(12, 200, "httpRequest"), entry(13, 200, "httpRequest")
    assert reached_row(ASKED, [inside, outside], [], "")["platform_requests"] == "1"
    with pytest.raises(KeyError):  # a line of the service that is no request
        reached_row(ASKED, [], [{**inside, "jsonPayload": {"message": "release loaded"}}], "")


def test_the_message_that_is_counted_is_the_commands_own() -> None:
    script = Path(get_paths().project_root) / "infra" / "operate.sh"
    if not script.exists():  # an image holds no infra/
        return
    (said,) = re.findall(r'echo "(a question was not sent[^"]*)"', script.read_text("utf-8"))
    assert said.startswith(NOT_SENT) and "asked again" in said
