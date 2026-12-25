"""The rows of the checks after the deletion, and what they are judged from (v2-s7-m0)."""

from pathlib import Path

import pytest

from hmrec.stage6_close.resources import JOB, POLICY, SERVICE, TABLE
from hmrec.stage7_cleanup import after, versions
from hmrec.stage7_cleanup.lists import Listed
from hmrec.stage7_cleanup.settings import load_stage7_cleanup

RULES = load_stage7_cleanup(Path(__file__).resolve().parents[2] / "configs" / "v2").after
A, B, NEW = (
    Listed("states/a", 1, "", "ca"),
    Listed("states/b", 2, "", "cb"),
    Listed("n", 3, "", "x"),
)
KEY = "scratch/x.json"
OBJECT = Listed(KEY, 3, "", "cc")


def test_the_bucket_holds_the_keep_list_and_what_phase_2_named() -> None:
    assert after.bucket_seen([A, B, NEW], [A, B], [NEW])[0]
    for now, written in (
        ([A], []),  # one is missing
        ([A, Listed("states/b", 2, "", "other")], []),  # one has another hash
        ([A, B, NEW], []),  # one more than anybody named
        ([A, B, Listed("n", 4, "", "x")], [NEW]),  # the named one has another size
        ([A, B], [NEW]),  # a named one is not there
    ):
        passed, seen = after.bucket_seen(now, [A, B], written)
        assert not passed, seen


def test_the_live_service_is_as_before_and_answered_from_a_new_instance() -> None:
    before = {"pointer_sha256": "p", "release": "r", "manifest_sha256": "m", "health": "h"}
    assert after.pointer_seen(before, dict(before))[0]
    passed, seen = after.pointer_seen(before, {**before, "health": "other"})
    assert not passed and "health" in seen
    assert after.answers_seen([{"passed": "True"}] * 2, 2)[0]
    assert not after.answers_seen([{"passed": "True"}] * 2, 3)[0]
    assert not after.answers_seen([{"passed": "True"}, {"passed": "False"}], 2)[0]
    old = {"loaded_at_utc": "2026-12-27T10:00:00Z", "answers": "0"}
    new = {"loaded_at_utc": "2026-12-27T12:00:00.5Z", "answers": "105"}
    assert after.instance_seen([old, new], "2026-12-27T11:00:00+00:00")[0]
    # The instance that answered was there before the last deletion; or none answered.
    assert not after.instance_seen([old, new], "2026-12-27T13:00:00+00:00")[0]
    assert not after.instance_seen([old], "2026-12-27T09:00:00+00:00")[0]


def listing(*generations: int, size: int = 3) -> dict:
    """An answer of Cloud Storage with some versions of the object, and one of another key."""
    rows = [{"name": KEY, "size": str(size), "crc32c": "cc", "generation": str(number),
             "hardDeleteTime": f"day {number}"} for number in generations]  # fmt: skip
    return {"items": [*rows, {"name": f"{KEY}.x", "generation": "1", "size": "1", "crc32c": "z"}]}


def test_the_restore_test_is_read_from_four_looks() -> None:
    # Live; deleted; restored (the first deleted version stays listed); deleted again.
    looks = [versions.object_state(KEY, live, deleted, f"look {number}")
             for number, (live, deleted) in enumerate(
                 [(listing(5), {}), ({}, listing(5)), (listing(8), listing(5)),
                  ({}, listing(5, 8))])]  # fmt: skip
    assert looks[1] == {"looked_at_utc": "look 1", "key": KEY, "live": "no", "bytes": "",
                        "crc32c": "", "soft_deleted_versions": "1",
                        "restorable_until_utc": "day 5"}  # fmt: skip
    passed, seen = after.restore_seen(looks, OBJECT)
    assert passed, seen
    other = versions.object_state(KEY, listing(8, size=4), listing(5), "look 2")
    assert not after.restore_seen([*looks[:2], other, looks[3]], OBJECT)[0]
    assert not after.restore_seen(looks[:3], OBJECT)[0]
    assert not after.restore_seen([looks[0], looks[0], looks[2], looks[3]], OBJECT)[0]


def test_a_restore_takes_the_newest_version_that_is_the_listed_object() -> None:
    assert versions.restore_plan(KEY, OBJECT, False, {}, listing(5, 8))[1:] == ("8", "0")
    assert versions.restore_plan(KEY, OBJECT, False, {}, listing(5))[0] == "scratch%2Fx.json"
    # Another object lies there: only a key of the keep list may replace it, and exactly it.
    other = listing(9, size=4)
    assert versions.restore_plan(KEY, OBJECT, True, other, listing(5))[1:] == ("5", "9")
    with pytest.raises(ValueError, match="not on the keep list"):
        versions.restore_plan(KEY, OBJECT, False, other, listing(5))
    with pytest.raises(ValueError, match="nothing to restore"):
        versions.restore_plan(KEY, OBJECT, True, listing(9), listing(5))
    with pytest.raises(ValueError, match="no soft-deleted version"):
        versions.restore_plan(KEY, OBJECT, True, {}, listing(5, size=4))


def test_the_soft_deleted_versions_are_counted_by_the_day_they_were_deleted() -> None:
    def version(key: str, generation: str, day: int, last: str) -> dict[str, str]:
        deleted_at = f"2026-12-{day}T10:00:00.5Z"
        return {"key": key, "bytes": "10", "crc32c": "c", "generation": generation,
                "deleted_at_utc": deleted_at, "restorable_until_utc": last}  # fmt: skip

    one = version("a", "1", 19, "2026-12-26T10:00:00.5Z")
    rows = versions.soft_rows([one, dict(one), version("a", "2", 19, "2026-12-26T10:00:00.5Z"),
                               version("b", "1", 20, "2026-12-26T22:00:00.5Z")])  # fmt: skip
    # The first was named by two questions; the last goes after six and a half days.
    assert [tuple(row.values()) for row in rows] == [
        ("2026-12-19", "2", "20", "7.000", "7.000", "2026-12-26T10:00:00.5Z"),
        ("2026-12-20", "1", "10", "6.500", "6.500", "2026-12-26T22:00:00.5Z"),
        ("in all", "3", "30", "6.500", "7.000", "2026-12-26T22:00:00.5Z"),
    ]
    assert [row["versions"] for row in versions.soft_rows([])] == ["0"]


def test_an_instance_is_read_from_its_own_lines() -> None:
    def line(time: str, instance: str, kind: str, **more: str) -> dict:
        return {"timestamp": time, "labels": {"instanceId": instance},
                "jsonPayload": {"hmrec_log": kind, **more}}  # fmt: skip

    lines = [line("t4", "i2", "request"), line("t3", "i2", "release_loaded", release="r"),
             line("t2", "i1", "request"), line("t5", "i2", "request")]  # fmt: skip
    rows = versions.instance_rows(lines)
    assert [tuple(row.values()) for row in rows] == [("1", "", "", "1", "t2"),
                                                     ("2", "t3", "r", "2", "t4")]  # fmt: skip
    assert "i1" not in str(rows)


def resource(kind: str, name: str, state: str = "ready", decision: str = "keep") -> dict[str, str]:
    """A row of resources.csv."""
    return {"kind": kind, "name": name, "state": state, "created_at_utc": "t", "detail": "d",
            "decision": decision}  # fmt: skip


DECIDED = [resource(SERVICE, "live"), resource(SERVICE, "drill", decision="delete"),
           resource(JOB, "weekly"), resource(POLICY, "one", "enabled"),
           resource(TABLE, "articles"), resource(TABLE, "old", decision="delete")]  # fmt: skip


def test_what_stays_describes_as_before_and_what_goes_is_gone() -> None:
    left = [row for row in DECIDED if row["decision"] == "keep"]
    assert after.services_seen(DECIDED, left)[0] and after.gone_seen(DECIDED, left)[0]
    assert after.policies_seen(DECIDED, left, 1)[0]
    # The drill service is still there: two rows say so.
    assert not after.services_seen(DECIDED, DECIDED)[0]
    passed, seen = after.gone_seen(DECIDED, DECIDED)
    assert not passed and "drill" in seen and "old" in seen
    other = [{**row, "detail": "another image"} if row["name"] == "live" else row for row in left]
    assert not after.services_seen(DECIDED, other)[0]
    disabled = [{**row, "state": "disabled"} if row["kind"] == POLICY else row for row in left]
    assert not after.policies_seen(DECIDED, disabled, 1)[0]


def test_the_registry_the_tables_and_the_incidents() -> None:
    assert after.registry_seen(["d1", "d2"], ["d2", "d1"])[0]
    assert not after.registry_seen(["d1"], ["d1", "d2"])[0]
    assert not after.registry_seen(["d1", "d2", "d3"], ["d1", "d2"])[0]
    assert after.tables_seen({"articles": 5}, {"articles": 5})[0]
    assert not after.tables_seen({"articles": 5}, {"articles": 4})[0]
    assert not after.tables_seen({"articles": 5}, {})[0]
    opened = [{"policy": "p", "opened_at_utc": "2026-12-27T11:00:00Z"}]
    assert not after.incidents_seen(opened, "2026-12-27T10:00:00Z", "2026-12-27T12:00:00Z")[0]
    assert after.incidents_seen(opened, "2026-12-27T11:30:00Z", "2026-12-27T12:00:00Z")[0]


def test_a_row_is_written_for_each_answer_in_the_configs_order() -> None:
    rows = after.after_rows(RULES.rows, {"no_incident": (True, "s"), "the_bucket": (False, "t")})
    assert [(row["row"], row["passed"]) for row in rows] == [("the_bucket", "False"),
                                                             ("no_incident", "True")]  # fmt: skip
    with pytest.raises(ValueError, match="no rule"):
        after.after_rows(RULES.rows, {"another": (True, "")})
