"""The rows after the deletion, judged from the saved tables: a whole play (v2-s7-m0)."""

from pathlib import Path

import pytest

from hmrec.stage6_close.images import IMAGE_COLUMNS as REGISTRY_COLUMNS
from hmrec.stage6_close.resources import POLICY, SERVICE, TABLE
from hmrec.stage7_cleanup import after, deletion, images, judge, lists, resources
from hmrec.stage7_cleanup.lists import Listed
from hmrec.stage7_cleanup.settings import load_stage7_cleanup

SETTINGS = load_stage7_cleanup(Path(__file__).resolve().parents[2] / "configs" / "v2")
KEPT = [Listed("states/a/x", 1, "m", "cx"), Listed("states/a/y", 2, "m", "cy")]
GONE = Listed(SETTINGS.restore_test, 133, "", "cr")
NEW = Listed("states/a/jobs/k.json", 9, "", "cn")
ASKED = "2026-12-27T13:00:00+00:00"  # when the incidents were asked for


def filled(columns: tuple[str, ...], **values: str) -> dict[str, str]:
    """A row of a table; what is not given is empty."""
    return {column: values.get(column, "") for column in columns}


def write_play(records: Path) -> None:
    """Every table of a clean-up that went as planned.

    Two kept objects and one image; a service, a table and ten policies that stay, and the drill
    service, which goes.
    """

    def write(name: str, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
        lists.write_table(records / name, columns, [filled(columns, **row) for row in rows])

    write(lists.KEEP_FILE, lists.KEEP_COLUMNS, lists.object_rows(KEPT, lists.KEEP_COLUMNS))
    write(lists.DELETE_FILE, lists.DELETE_COLUMNS, lists.object_rows([GONE], lists.DELETE_COLUMNS))
    write(deletion.RUNS_FILE, deletion.RUN_COLUMNS, [
        {"started_at_utc": f"2026-12-27T{start}:00+00:00",
         "ended_at_utc": f"2026-12-27T{end}:00+00:00"}
        for start, end in (("10:00", "10:01"), ("11:00", "11:30"))
    ])  # fmt: skip
    live = {"pointer_sha256": "p", "release": "r", "manifest_sha256": "m", "health": "{}"}
    write(
        judge.LIVE_FILE, judge.LIVE_COLUMNS, [{"when": "before", **live}, {"when": "after", **live}]
    )
    write(judge.ANSWERS_FILE, ("position", "passed"),
          [{"position": str(n), "passed": "True"} for n in range(105)])  # fmt: skip
    write(judge.INSTANCES_FILE, after.INSTANCE_COLUMNS,
          [{"loaded_at_utc": "2026-12-27T12:00:00.1Z", "answers": "106"}])  # fmt: skip
    looks = [("yes", "0"), ("no", "1"), ("yes", "1"), ("no", "2")]
    write(judge.RESTORE_FILE, after.OBJECT_STATE_COLUMNS, [
        {"key": GONE.key, "live": live, "soft_deleted_versions": versions,
         **({"bytes": "133", "crc32c": "cr"} if live == "yes" else {})}
        for live, versions in looks
    ])  # fmt: skip
    write(images.KEEP_FILE, images.IMAGE_COLUMNS, [{"digest": "sha256:1"}])
    write(judge.REGISTRY_FILE, REGISTRY_COLUMNS, [{"digest": "sha256:1"}])
    names = [(SERVICE, "live"), (TABLE, "articles"), *((POLICY, f"p{n}") for n in range(10))]
    stays = [{"kind": kind, "name": name, "state": "enabled"} for kind, name in names]
    drill = {"kind": SERVICE, "name": "drill", "state": "enabled"}
    decided = [*({**row, "decision": "keep"} for row in stays), {**drill, "decision": "delete"}]
    write(resources.RESOURCES_FILE, resources.RESOURCE_COLUMNS, decided)
    write(judge.CLOUD_FILE, judge.CLOUD_COLUMNS, stays)
    answer = 'bytes processed: 0\n{"t": "articles", "n": "105542"}\n'
    counts = [row for when in ("before", "after") for row in judge.count_rows(answer, when, "now")]
    write(judge.COUNTS_FILE, judge.COUNT_COLUMNS, counts)
    write(judge.INCIDENTS_FILE, judge.INCIDENT_COLUMNS, [{"opened_at_utc": "2026-12-24T03:00:00Z"}])


@pytest.fixture(name="records")
def play(tmp_path: Path) -> Path:
    """The folder of a play."""
    write_play(tmp_path)
    return tmp_path


def verdicts(
    records: Path, now: list[Listed], written: list[Listed], look: Path | None = None
) -> dict[str, str]:
    """Row -> passed, of the last look or of an earlier one."""
    rows = judge.judge_rows(records, (now, written), SETTINGS, ASKED, look or records)
    return {row["row"]: row["passed"] for row in rows}


def test_every_row_is_judged_and_a_clean_play_passes(records: Path) -> None:
    found = verdicts(records, [*KEPT, NEW], [NEW])
    assert list(found) == list(SETTINGS.after.rows)
    assert set(found.values()) == {"True"}


DRILL_IS_THERE = f"{SERVICE},drill,enabled,,,\n"
FAULTS = [
    # the table, what it says, what it says instead ("" = one more line), the rows that must fail
    (judge.ANSWERS_FILE, "104,True", "104,False", {"the_answers"}),
    (judge.INSTANCES_FILE, "T12:00:00.1Z", "T11:20:00Z", {"a_new_instance"}),
    (judge.LIVE_FILE, "after,,p", "after,,q", {"the_pointer"}),
    (judge.RESTORE_FILE, ",133,cr,1", ",133,other,1", {"the_restore"}),
    (judge.REGISTRY_FILE, "sha256:1", "sha256:2", {"the_registry"}),
    (judge.COUNTS_FILE, "after,now,articles,105542", "after,now,articles,1", {"the_tables"}),
    (judge.INCIDENTS_FILE, "2026-12-24T03", "2026-12-27T12", {"no_incident"}),
    (judge.CLOUD_FILE, "live,enabled", "live,other", {"services_and_jobs"}),
    (judge.CLOUD_FILE, "p9,enabled", "p9,disabled", {"the_policies"}),
    (judge.CLOUD_FILE, "", DRILL_IS_THERE, {"what_is_gone", "services_and_jobs"}),
]


@pytest.mark.parametrize(("name", "old", "new", "rows"), FAULTS)
def test_each_fault_fails_its_own_rows_only(
    records: Path, name: str, old: str, new: str, rows: set[str]
) -> None:
    text = (records / name).read_text()
    assert not old or text.count(old) == 1
    (records / name).write_text(text.replace(old, new) if old else text + new)
    failed = {row for row, passed in verdicts(records, KEPT, []).items() if passed == "False"}
    assert failed == rows


def test_an_object_nobody_named_or_a_missing_one_fails_the_bucket(records: Path) -> None:
    assert verdicts(records, [*KEPT, NEW], [])["the_bucket"] == "False"
    assert verdicts(records, KEPT[:1], [])["the_bucket"] == "False"


def test_a_row_without_its_table_is_left_out(records: Path) -> None:
    for name in (judge.REGISTRY_FILE, judge.CLOUD_FILE, judge.COUNTS_FILE, judge.INCIDENTS_FILE):
        (records / name).unlink()
    assert list(verdicts(records, KEPT, [])) == [
        "the_bucket", "the_pointer", "the_answers", "a_new_instance", "the_restore",
    ]  # fmt: skip


def test_an_earlier_look_has_tables_of_its_own(records: Path) -> None:
    # What was read before the first deletion lies in the milestone's table; what the earlier look
    # saw, the live service only, in its own.
    look = records / "an_earlier_look"
    look.mkdir()
    for name in (judge.ANSWERS_FILE, judge.INSTANCES_FILE):
        (records / name).rename(look / name)
    header, before, after_it = (records / judge.LIVE_FILE).read_text().splitlines()
    (records / judge.LIVE_FILE).write_text(f"{header}\n{before}\n")
    (look / judge.LIVE_FILE).write_text(f"{header}\n{after_it}\n")
    found = verdicts(records, KEPT, [], look)
    assert list(found) == [
        "the_bucket", "the_pointer", "the_answers", "a_new_instance", "the_restore",
    ]  # fmt: skip
    assert set(found.values()) == {"True"}
    # The last look takes nothing of the earlier one: these rows wait for tables of their own.
    (records / judge.LIVE_FILE).unlink()
    assert not {"the_answers", "a_new_instance", "the_pointer"} & set(verdicts(records, KEPT, []))


def test_the_judge_reads_the_tables_as_stage_6_writes_them() -> None:
    # The commands that wrote v2-s6-m5's two lists make them again for the last look.
    written = Path(__file__).resolve().parents[2] / "results" / "v2_s6_m5"
    assert lists.read_table(written / judge.CLOUD_FILE, judge.CLOUD_COLUMNS)
    assert lists.read_table(written / judge.REGISTRY_FILE, judge.REGISTRY_COLUMNS)


def test_the_live_service_has_one_row_a_time(records: Path) -> None:
    text = (records / judge.LIVE_FILE).read_text()
    (records / judge.LIVE_FILE).write_text(text + text.splitlines()[-1] + "\n")
    with pytest.raises(ValueError, match="not one"):
        verdicts(records, KEPT, [])


def test_what_phase_2_wrote_is_named_from_the_listing() -> None:
    known = {one.key for one in (*KEPT, GONE)}
    (row,) = judge.written_rows([NEW.key], [*KEPT, NEW], known, "retention")
    assert row == {"key": NEW.key, "bytes": "9", "crc32c": "cn", "written_by": "retention"}
    assert judge.written_rows([], KEPT, known, "x") == []
    for wrong in ("states/a/not-there", KEPT[0].key):
        with pytest.raises(ValueError, match="no new object"):
            judge.written_rows([wrong], [*KEPT, NEW], known, "x")
