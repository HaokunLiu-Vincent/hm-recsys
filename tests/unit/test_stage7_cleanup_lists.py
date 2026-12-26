"""The lists of objects, the small records and the differences (v2-s7-m0; docs/proposal.md §5.24).

The made-up bucket has two states and the loose markers, small enough to count by hand. The last
tests read the committed lists of results/v2_s7_m0/ and hold them against the config.
"""

import json
from pathlib import Path

import pytest
import yaml

from hmrec.stage6_close.bucket import FOLDERS_FILE
from hmrec.stage6_close.settings import KeptPart, load_stage6_close
from hmrec.stage7_cleanup import lists
from hmrec.stage7_cleanup.deletion import check_deletable
from hmrec.stage7_cleanup.differences import difference_row
from hmrec.stage7_cleanup.lists import Listed
from hmrec.stage7_cleanup.records import (
    CONTENT_COLUMNS,
    LEFT_OUT_ENDINGS,
    content_rows,
    kind_left_out,
    record_rows,
)
from hmrec.stage7_cleanup.settings import CONFIG, file_sha256, load_stage7_cleanup

REPO = Path(__file__).resolve().parents[2]
RECORDS = REPO / "results" / "v2_s7_m0"
CONFIGS = REPO / "configs" / "v2"
# Folder -> the lines of its listing (name, size, md5, crc32c).
LISTINGS = {
    "states/one": ["states/one/,0,m,c", "states/one/results/a.csv,5,m,c", "states/one/x.pt,7,,c"],
    "states/two": ["states/two/b.json,11,m,c"],
    "pipelines": ["pipelines/one/123456789012/run/a.json,13,m,c"],
}


def write_listings(folder: Path, listings: dict[str, list[str]] = LISTINGS) -> tuple[Path, Path]:
    """The answers of the two listing commands: (the folder, the file of the loose objects)."""
    folder.mkdir(exist_ok=True)
    (folder / FOLDERS_FILE).write_text("\n".join(listings) + "\n", encoding="utf-8")
    for name, lines in listings.items():
        path = folder / f"{name.replace('/', '_')}.csv"
        path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    loose = folder / "loose"
    loose.write_text("scratch/,0,m,c\nstates/,0,m,c\n", encoding="utf-8")
    return folder, loose


def keep(folder: str, *parts: str) -> KeptPart:
    """A part of a keep set."""
    return KeptPart("a purpose", folder, parts, "a reason")


def stage6(*parts: KeptPart):
    """The settings of stage 6 with another keep set."""
    settings = load_stage6_close(CONFIGS)
    return settings.__class__(**{**settings.__dict__, "keep": parts})


def test_every_object_is_on_exactly_one_list(tmp_path: Path) -> None:
    bucket = lists.read_bucket(*write_listings(tmp_path))
    rules = stage6(keep("states/one", "results/*"), keep("pipelines"))
    stays, goes = lists.split(bucket, rules, {})
    assert [one.key for one in stays] == ["pipelines/one/<project number>/run/a.json",
                                          "states/one/results/a.csv"]  # fmt: skip
    # What is left: the first state's marker and model, the second state, the two loose markers.
    assert [one.key for one in goes] == ["scratch/", "states/", "states/one/", "states/one/x.pt",
                                         "states/two/b.json"]  # fmt: skip
    rows = {row["folder"]: row for row in lists.folder_rows(stays, goes)}
    assert rows["states/one"]["goes"] == "partly" and rows["states/one"]["bytes_deleted"] == "7"
    assert rows["states/two"]["goes"] == "whole" and rows["pipelines"]["goes"] == "nothing"
    assert (rows[lists.IN_ALL]["objects_kept"], rows[lists.IN_ALL]["objects_deleted"]) == ("2", "5")
    assert rows[lists.IN_ALL]["bytes_deleted"] == "18"  # 7 + 11, the markers are empty


def test_a_part_keeps_its_folder_and_what_lies_below_it_only(tmp_path: Path) -> None:
    work = "states/work"
    lines = ["", "chains/", "chains/r6/T3/T3.pt", "search/", "search/T4/", "search/T4/r5/v.npy",
             "search/T40/x", "search/S01/a.npy", "chains.json"]  # fmt: skip
    listing = {work: [f"{work}/{line},1,m,c" for line in lines]}
    bucket = lists.read_bucket(*write_listings(tmp_path, listing))
    stays, goes = lists.split(bucket, stage6(keep(work, "chains", "search/T4")), {})
    assert [one.key.removeprefix(f"{work}/") for one in stays] == [
        "chains/", "chains/r6/T3/T3.pt", "search/T4/", "search/T4/r5/v.npy",
    ]  # fmt: skip
    assert len(stays) + len(goes) == len(lines) + 2  # and the two loose markers


def test_an_addition_names_a_folder_or_parts_of_it(tmp_path: Path) -> None:
    whole, parts = load_stage7_cleanup(CONFIGS).objects.also_kept
    assert (whole.folder, whole.parts) == ("pipelines", ())
    assert parts.parts == ("chains", "search/T4")
    raw = yaml.safe_load((CONFIGS / CONFIG).read_text(encoding="utf-8"))
    raw["objects"]["also_kept"][0]["part"] = ["a word that is written wrong"]
    (tmp_path / CONFIG).write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="also_kept"):
        load_stage7_cleanup(tmp_path)


def test_the_second_list_holds_what_phase_2_wrote_into_a_folder_that_goes() -> None:
    folders = [
        {"folder": "states/smoke", "goes": "whole"},
        {"folder": "states/p", "goes": "partly"},
    ]
    new = [Listed("states/smoke/jobs/b.json", 5, "", "b"),
           Listed("states/smoke/jobs/a.json", 7, "", "a")]  # fmt: skip
    now = [*new, Listed("states/smoke/old", 1, "m", "o")]
    assert [one.key for one in lists.second_list(new, now, folders)] == [
        "states/smoke/jobs/a.json", "states/smoke/jobs/b.json",
    ]  # fmt: skip
    kept = Listed("states/p/jobs/a.json", 5, "", "p")
    changed = Listed(new[0].key, 5, "", "another hash")
    for written, bucket in (
        ([], now),  # nothing was written
        ([kept], [*now, kept]),  # its folder stays in part
        (new, [new[1]]),  # one is not in the bucket
        (new, [changed, new[1]]),  # one changed since it was named
    ):
        with pytest.raises(ValueError, match="cannot go"):
            lists.second_list(written, bucket, folders)


def test_what_the_bucket_holds_is_counted_by_folder(tmp_path: Path) -> None:
    """At a price of one dollar a byte a month the cost of a folder is its bytes: 0 + 5 + 7 = 12."""
    listed = lists.read_bucket(*write_listings(tmp_path / "listings"))
    now = [one for objects in listed.values() for one in objects]
    written = [one for one in now if one.key == "states/one/results/a.csv"]
    rows = lists.holds_rows(now, written, 2.0**30, "2026-12-26T00:00:00+00:00")
    assert [
        (row["folder"], row["objects"], row["bytes"], row["usd_per_month"]) for row in rows
    ] == [
        (lists.NO_FOLDER, "2", "0", "0.0"),
        ("pipelines", "1", "13", "13.0"),
        ("states/one", "3", "12", "12.0"),
        ("states/two", "1", "11", "11.0"),
        (lists.IN_ALL, "7", "36", "36.0"),
    ]
    assert [row["written_by_phase_2"] for row in rows] == ["0", "0", "1", "0", "1"]
    assert set(rows[0]) == set(lists.HOLDS_COLUMNS)


def test_a_key_outside_the_states_may_not_go(tmp_path: Path) -> None:
    bucket = lists.read_bucket(*write_listings(tmp_path))
    with pytest.raises(ValueError, match="may not be on the delete list"):
        lists.split(bucket, stage6(keep("states/one")), {})  # pipelines/ would go
    strange = {**LISTINGS, "states/two": ["states/two/b*.json,11,m,c"]}
    bucket = lists.read_bucket(*write_listings(tmp_path / "strange", strange))
    with pytest.raises(ValueError, match="may not be on the delete list"):
        lists.split(bucket, stage6(keep("pipelines")), {})


@pytest.mark.parametrize(
    ("lines", "message"),
    [(["states/one/b.json,1,m,c"], "holds"), (["states/two/b.json,1,m,"], "without its crc32c"),
     (["states/two/b.json,1,m,c"] * 2, "listed twice")],
)  # fmt: skip
def test_a_listing_that_cannot_be_trusted_is_refused(
    tmp_path: Path, lines: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        lists.read_bucket(*write_listings(tmp_path, {**LISTINGS, "states/two": lines}))


def test_a_folder_without_a_listing_is_refused(tmp_path: Path) -> None:
    folder, loose = write_listings(tmp_path)
    (folder / "states_two.csv").unlink()
    with pytest.raises(ValueError, match="states/two was not listed"):
        lists.read_bucket(folder, loose)


def test_a_table_is_written_once(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    lists.write_table(path, ("a", "b"), [{"a": "1", "b": "x, y"}])
    assert path.read_bytes() == b'a,b\n1,"x, y"\n'
    lists.write_table(path, ("a", "b"), [{"a": "1", "b": "x, y"}])
    with pytest.raises(ValueError, match="never replaced"):
        lists.write_table(path, ("a", "b"), [{"a": "2", "b": "x, y"}])


def test_a_small_record_is_due_and_the_rest_is_counted_by_its_kind(tmp_path: Path) -> None:
    objects = [
        Listed("states/one/results/a.csv", 3, "", "c"),
        Listed("states/one/b.json", 4, "", "c"),
        Listed("states/one/x.pt", 7, "", "c"),
        Listed("states/one/.failed/try/c.json", 9, "", "c"),
        Listed("states/one/submission/top12.csv", 99, "", "c"),
        Listed("states/one/", 0, "", "c"),
        Listed("states/s6m4-drill-3/.failed/try/c.json", 9, "", "c"),
    ]
    (tmp_path / "states/one/results").mkdir(parents=True)
    (tmp_path / "states/one/results/a.csv").write_bytes(b"123")
    (tmp_path / "states/one/b.json").write_bytes(b"12345")  # another size: it counts as missing
    rows = {row["folder"]: row for row in record_rows(objects, tmp_path)}
    one = rows["states/one"]
    assert (one["records_due"], one["here_with_this_size"], one["missing"]) == ("2", "1", "1")
    assert one["left_out_kinds"] == ".failed 1, .pt 1, submission 1"
    # A drill's failed tries are downloaded, so there the file is due.
    assert rows["states/s6m4-drill-3"]["records_due"] == "1"
    assert rows[lists.IN_ALL]["records_due"] == "3"


def test_a_file_with_the_right_size_and_another_content_is_found(tmp_path: Path) -> None:
    # Published values: the CRC-32C of "123456789" is e3069283, the md5 of "123" 202cb962ac59...
    crc, md5 = "4waSgw==", "ICy5YqxZB1uWSwcVLSNLcA=="
    folder = tmp_path / "states/one"
    (folder / ".failed/try").mkdir(parents=True)
    for name, content in (("a.csv", b"123456789"), ("b.csv", b"987654321"), ("c.log", b"123")):
        (folder / name).write_bytes(content)
    objects = [
        Listed("states/one/a.csv", 9, "", crc),
        Listed("states/one/b.csv", 9, "", crc),  # the right size, another content
        Listed("states/one/d.csv", 9, "", crc),  # not here
        Listed("states/one/c.log", 3, md5, ""),
        Listed("states/one/.failed/try/e.json", 5, "", crc),  # not here
        # Not fetched, so not counted: a big file, a marker, a loose marker.
        Listed("states/one/x.pt", 7, "", crc),
        Listed("states/one/", 0, "", crc),
        Listed("states/", 0, "", crc),
    ]
    rows = content_rows(objects, tmp_path)
    numbers = [[int(row[name]) for name in CONTENT_COLUMNS[1:]] for row in rows]
    # files, bytes, same content, other content, missing: records, logs, failed tries
    assert numbers == [[3, 27, 1, 1, 1], [1, 3, 1, 0, 0], [1, 5, 0, 0, 1]]


def test_the_rule_of_the_records_is_the_one_of_the_download_command() -> None:
    script = REPO / "infra" / "operate.sh"
    if not script.exists():
        # Inside an image: infra/ is not part of it (.dockerignore).
        assert not (REPO / "infra").exists()
        return
    text = script.read_text(encoding="utf-8")
    block = text[text.index("\n  v2-download-records)\n") :]
    block = block[: block.index("\n    ;;\n")]
    line = next(line for line in block.splitlines() if "--exclude" in line)
    endings = [part for part in line.split("'")[1].split("|") if part.endswith("$")]
    assert sorted(endings) == sorted(rf".*\{ending}$" for ending in LEFT_OUT_ENDINGS)
    for folder in (r".*/\.staging/.*", r"^\.volume-check/.*", "^submission/.*"):
        assert folder in line
    assert r".*/\.failed/.*" in block
    assert kind_left_out("states/one/submission/a.csv") == "submission"
    assert kind_left_out("states/one/results/submission_files.csv") == ""


def test_a_difference_is_named_row_by_row() -> None:
    then = [{"id": "a", "n": "1", "measured_at_utc": "x"}, {"id": "b", "n": "2",
            "measured_at_utc": "x"}]  # fmt: skip
    now = [{"id": "a", "n": "5", "measured_at_utc": "y"}, {"id": "c", "n": "2",
           "measured_at_utc": "y"}]  # fmt: skip
    row = difference_row("t.csv", then, now, ("id",))
    assert (row["gone"], row["new"], row["changed"]) == ("1", "1", "1")
    assert row["what_differs"] == "gone: b; new: c; a: n 1 -> 5"
    # Only the time of the listing is another: no difference.
    same = [{**one, "measured_at_utc": "y"} for one in then]
    assert difference_row("t.csv", then, same, ("id",))["what_differs"] == ""


def test_the_committed_lists_are_what_the_config_says() -> None:
    rules = load_stage7_cleanup(CONFIGS)
    stays = lists.read_list(RECORDS / lists.KEEP_FILE)
    goes = lists.read_list(RECORDS / lists.DELETE_FILE)
    lists.check_counts(stays, goes, rules.objects)
    check_deletable(goes, stays)
    named = {row["file"]: row for row in lists.read_table(RECORDS / "lists.csv",
                                                          lists.LISTS_COLUMNS)}  # fmt: skip
    for name in (lists.KEEP_FILE, lists.DELETE_FILE):
        assert named[name]["sha256"] == file_sha256(RECORDS / name)
    # Nothing outside the states goes, and the live state goes with none of its files.
    assert {one.key.split("/")[0] for one in goes} == {"states", "scratch"}
    live = f"{rules.mirror.state}/"
    assert not [one.key for one in goes if one.key.startswith(live)]
    # Both releases keep every model that their manifests name, the checkpoints and R5's fit too.
    kept = {one.key for one in stays}
    releases = REPO / "results" / "v2_s6_m2" / "state_records" / "s6m2-pipeline" / "releases"
    for release, week in (("2020-09-16-a1", "T4"), ("2020-09-23-a1", "K")):
        manifest = json.loads((releases / release / "manifest.json").read_text(encoding="utf-8"))
        for chain in ("r6", "r12"):
            assert manifest["chains"][chain]["checkpoint"] in kept
        work = manifest["chains"]["r6"]["checkpoint"].split("/chains/")[0]
        assert manifest["r5"]["week"] == week and len(manifest["r5"]["files"]) == 5
        for file in manifest["r5"]["files"]:
            assert f"{work}/search/{week}/r5_factors/{file}" in kept
        assert set(manifest["models"]) == {"prerank", "lightgbm", "dcnv2"}
        assert len([key for key in kept if key.startswith(f"{work}/") and "/model." in key]) == 3
    # What phase 2 names one by one is on the delete list.
    keys = {one.key for one in goes}
    assert rules.restore_test in keys
    assert {one.key for one in goes if lists.folder_of(one.key) == rules.first_folder}
