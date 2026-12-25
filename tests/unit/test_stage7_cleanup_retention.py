"""Point 9: what the pipeline's own retention command would delete (v2-s7-m0)."""

from pathlib import Path

from hmrec.stage7_cleanup import retention
from hmrec.stage7_cleanup.lists import Listed

WORK = "states/p-20200916-a1"
# Every kind of folder of a shard, and the record of two of them.
GOES = ["search/S01/r1/part-0.parquet", "search/S01/r1.json", "prerank/S02/table/a/b.parquet",
        "prerank_search/m0-panels/S01/p.parquet", "prerank_search/m0-panels/S01.json",
        "ranking/S01/wide/p.parquet", "ranking/S01/wide.json", "final_test/lgb_scores/S01/p",
        "final_test/dcn_scores/S01/p"]  # fmt: skip
# The query lists, another week, the samples, the Top-12s, a record without its folder, a marker.
STAYS = ["search/S01/queries.parquet", "search/S01/queries.json", "search/T4/r1/part-0.parquet",
         "ranking/S01/samples/p", "final_test/top12-blend/S01/p", "ranking/S02/wide.json",
         "search/S01/r1/"]  # fmt: skip
OBJECTS = [Listed(f"{WORK}/{name}", 2, "", "c") for name in (*GOES, *STAYS)]


def test_the_rule_names_the_shards_folders_and_their_records_only() -> None:
    other = Listed(f"{WORK}-other/search/S01/r1/part-0.parquet", 2, "", "c")
    found = retention.files_of_the_rule([*OBJECTS, other], WORK)
    assert [one.key for one in found] == [f"{WORK}/{name}" for name in GOES]


def test_a_row_counts_the_files_against_the_two_lists() -> None:
    files = {one.key: one.size for one in OBJECTS[:9]}
    # The keep list holds two other objects; the delete list the first eight files of the nine.
    row = retention.retention_row("states/p", "x", files, (OBJECTS[-2:], OBJECTS[:8]), "y")
    assert (row["files"], row["bytes"], row["on_the_delete_list"]) == ("9", "18", "8")
    assert (row["on_the_keep_list"], row["in_the_bucket_with_this_size"]) == ("0", "8")


def test_a_copy_has_every_name_and_size_and_the_content_of_the_records(tmp_path: Path) -> None:
    record = tmp_path / "laptop" / WORK / "search" / "S01" / "r1.json"
    record.parent.mkdir(parents=True)
    record.write_text("{}")
    # A record of another size on the laptop is not the object: its copy is a file without content.
    (record.parent / "queries.json").write_text("{} other")
    copy = tmp_path / "copy"
    assert retention.build_copy(OBJECTS, tmp_path / "laptop", copy) == 1
    assert (copy / WORK / "search/S01/r1.json").read_text() == "{}"
    assert (copy / WORK / "search/S01/queries.json").read_bytes() == b"\0\0"
    found = retention.sizes_and_times(copy)
    assert {key: size for key, (size, _) in found.items()} == {
        one.key: one.size for one in OBJECTS if not one.key.endswith("/")
    }


def test_the_command_must_delete_exactly_what_the_rule_names() -> None:
    before = {"states/p/a": (1, 5), "states/p-w/x": (2, 5), "states/p-w/y": (3, 5)}
    own = {f"states/p/jobs/{retention.COPY_KEY}.{name}": (1, 9) for name in ("s", "e", "t")}
    named, said = {"states/p-w/x": 2}, (0, "deleted")
    after = {"states/p/a": (1, 5), "states/p-w/y": (3, 5), **own}
    row = retention.copy_row("states/p", named, before, after, said)
    assert (row["gone"], row["bytes_gone"], row["passed"]) == ("1", "2", "True")
    for other, answer in (
        ({**after, "states/p-w/x": (2, 5)}, said),  # nothing was deleted
        ({key: after[key] for key in after if key != "states/p-w/y"}, said),  # one too many
        ({**after, "states/p/a": (1, 6)}, said),  # another file was written again
        ({**after, "states/p/new": (1, 9)}, said),  # a file nobody expected
        (after, (1, "an error")),
    ):
        assert retention.copy_row("states/p", named, before, other, answer)["passed"] == "False"


def test_a_rate_is_the_time_between_the_files_of_a_folder() -> None:
    rows = [{"object": f"search/S01/r1/{second}", "written_at_utc": f"2026-12-19T00:00:0{second}Z"}
            for second in (0, 0, 1, 2, 4)]  # fmt: skip
    rows += [{"object": "search/S02/r1/0", "written_at_utc": "2026-12-19T00:00:00Z"}]
    # Five files, four steps, four seconds; the folder with one file says nothing.
    assert retention.rate_rows(rows) == [{"kind": "search", "folders": "1", "files": "5",
                                          "median_seconds_a_file": "1.0",
                                          "largest_seconds_a_file": "1.0"}]  # fmt: skip
