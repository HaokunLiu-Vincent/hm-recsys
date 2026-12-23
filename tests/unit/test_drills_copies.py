"""The copies of m4's drills: what a rule takes, its check and its record (hmrec.drills.copies).

The rules of configs/v2/drills.yaml are applied to a made-up listing with the smoke's own keys. The
expected answers are written out by hand.
"""

import json
from pathlib import Path

import pytest

from hmrec.bucket_listing import ListedObject
from hmrec.drills.copies import (
    COPY_PLAN_COLUMNS,
    CopiedState,
    CopyRule,
    check_copy,
    check_dry_run,
    copy_plan_row,
    copy_record_rows,
    folder_sha256,
    glob_pattern,
    md5_base64,
    recorded_sha256,
    sizes,
    split_listing,
    unrecorded,
    without_sha256,
    written_rows,
)
from hmrec.drills.settings import drills_config_file, load_drills
from hmrec.drills.written import sha256_of
from hmrec.paths import get_paths

SETTINGS = load_drills(drills_config_file(get_paths()))


def listed(*keys: str) -> dict[str, ListedObject]:
    """A listing of made-up objects, one byte more each."""
    return {key: ListedObject(number, f"md5-{key}", f"crc-{key}") for number, key in
            enumerate(keys, start=1)}  # fmt: skip


def taken(drill: str, suffix: str, *keys: str) -> set[str]:
    """What a drill's copy takes of these keys."""
    return set(split_listing(listed(*keys), SETTINGS.drill(drill).copy_of(suffix).rule)[0])


def test_a_star_stays_inside_one_name_and_two_stars_do_not() -> None:
    rule = CopyRule((), ("prerank/*/table/*", "jobs/**", "weeks/a1/o*/**"))
    assert not rule.takes("prerank/S01/table/part-00000.parquet")
    assert rule.takes("prerank/S01/table.json")  # the folder's record is no file in it
    assert rule.takes("prerank/S01/deeper/table/x")
    assert not rule.takes("jobs/a/b.json") and rule.takes("results/jobs.csv")
    assert not rule.takes("weeks/a1/o5-shard-s01/task.json")
    assert rule.takes("weeks/a1/c4-chain-r6/task.json")
    # A dot is a dot, not any character.
    assert glob_pattern("a.csv") == r"a\.csv"
    # gcloud reads a list option that begins with "^" as "^<delimiter>^<values>".
    assert not rule.exclude_pattern().startswith("^") and "," not in rule.exclude_pattern()


def test_a_rule_with_keep_takes_only_that() -> None:
    rule = CopyRule(("bootstrap.json", "chains/**"), ())
    assert rule.takes("bootstrap.json") and rule.takes("chains/r6/T3/T3.pt")
    assert not rule.takes("bootstrap.json.bak") and not rule.takes("ranking/T1/wide.json")
    # What a drill writes is left out also where it would be kept.
    assert not rule.with_left_out(["bootstrap.json"]).takes("bootstrap.json")


def test_a_rule_without_globs_takes_everything_and_a_comma_is_refused() -> None:
    assert CopyRule((), ()).exclude_pattern() == "" and CopyRule((), ()).takes("anything")
    with pytest.raises(ValueError, match="comma"):
        CopyRule((), ("a,b",)).exclude_pattern()


def test_a_folder_marker_is_not_compared() -> None:
    source = {**listed("a.json"), "folder/": ListedObject(0, "", "")}
    left, out = split_listing(source, CopyRule((), ()))
    assert list(left) == ["a.json"] and out == {}


def test_the_copy_before_a_publish_has_the_close_half_and_the_open_half_but_no_publish() -> None:
    week = "weeks/2020-09-23/a1"
    keys = (
        "pointer/current.json",
        "results/monitoring.csv",
        "results/ticks.csv",
        "results/tasks/2020-09-16-a1.o8-publish-1.done.csv",
        "results/tasks/2020-09-23-a1.o7-decide-1.done.csv",
        "results/tasks/2020-09-23-a1.o8-publish-2.done.csv",
        "results/acceptance_full-k2.csv",
        "releases/2020-09-16-a1/manifest.json",
        "releases/2020-09-23-a1/manifest.json",
        "jobs/guard-1.started.json",
        f"{week}/attempt.json",
        f"{week}/c2-evaluate/task.json",
        f"{week}/o6-dcn-s03/task.json",
        f"{week}/o8-publish/task.json",
        f"{week}/.started/o6-dcn-s03.2.json",
        f"{week}/.started/o8-publish.3.json",
        "weeks/2020-09-16/a1/o8-publish/task.json",
    )
    assert taken("3", "", *keys) == {
        "results/ticks.csv",
        "results/tasks/2020-09-16-a1.o8-publish-1.done.csv",
        "results/tasks/2020-09-23-a1.o7-decide-1.done.csv",
        "releases/2020-09-16-a1/manifest.json",
        f"{week}/attempt.json",
        f"{week}/c2-evaluate/task.json",
        f"{week}/o6-dcn-s03/task.json",
        f"{week}/.started/o6-dcn-s03.2.json",
        "weeks/2020-09-16/a1/o8-publish/task.json",
    }
    # Drill 6 runs c2-evaluate again, so its record goes too; drills 2 and 9b the open half.
    assert f"{week}/c2-evaluate/task.json" not in taken("6", "", *keys)
    assert taken("2", "", *keys) == taken("3", "", *keys) - {
        "results/tasks/2020-09-23-a1.o7-decide-1.done.csv",
        f"{week}/o6-dcn-s03/task.json",
        f"{week}/.started/o6-dcn-s03.2.json",
    }


def test_a_publish_reads_records_and_the_first_shards_vectors() -> None:
    keys = (
        "prerank/S01/r12_vectors/item_vectors.npy",
        "prerank/S02/r12_vectors/item_vectors.npy",
        "prerank/S02/r12_vectors.json",
        "prerank/S02/table/part-00000.parquet",
        "prerank/S02/table.json",
        "ranking/T4/samples/part-00000.parquet",
        "ranking/T4/samples.json",
        "final_test/top12-blend/S02/part-00000.parquet",
        "final_test/top12-lightgbm/S02/part-00000.parquet",
        "final_test/top12-dcnv2/S02/part-00000.parquet",
        "chains/r12/T4/T4.pt",
        "search/K/r5_factors/user_vectors.npy",
        "results/wide_stats_S02.csv",
    )
    kept = taken("4", "-20200923-a1", *keys)
    assert set(keys) - kept == {
        "prerank/S02/r12_vectors/item_vectors.npy",
        "prerank/S02/table/part-00000.parquet",
        "ranking/T4/samples/part-00000.parquet",
        "final_test/top12-dcnv2/S02/part-00000.parquet",
    }


def test_the_open_half_starts_from_t4s_samples_and_no_output_of_k() -> None:
    keys = (
        "inputs/data/processed/transactions.parquet",
        "chains/r12/T4/T4.pt",
        "prerank/T4/samples/part-00000.parquet",
        "prerank/T4/table/part-00000.parquet",
        "ranking/T4/wide/part-00000.parquet",
        "ranking/T4/samples/part-00000.parquet",
        "final_test/top12-blend/T4/part-00000.parquet",
        "final_test/top12-blend/S01/part-00000.parquet",
        "final_test/top12-blend/S01.json",
        "final_test/lgb_model/K/model.txt",
        "recall/T4/queries.parquet",
        "recall/S01/queries.parquet",
        "prerank/S01/table.json",
        "results/label_access_c3-samples.csv",
        "results/wide_stats_S01.csv",
        "results/shards.csv",
    )
    assert taken("2", "-20200923-a1", *keys) == {
        "inputs/data/processed/transactions.parquet",
        "chains/r12/T4/T4.pt",
        "prerank/T4/samples/part-00000.parquet",
        "ranking/T4/wide/part-00000.parquet",
        "ranking/T4/samples/part-00000.parquet",
        "final_test/top12-blend/T4/part-00000.parquet",
        "recall/T4/queries.parquet",
        "results/label_access_c3-samples.csv",
    }
    # Drill 9b writes R12's update itself, so its copy has neither the record nor the file.
    assert not {"chains/r12/T4/T4.pt", "chains/r12/T4.json"} & taken(
        "9b", "-20200923-a1", *keys, "chains/r12/T4.json"
    )


def test_the_plan_of_a_copy_says_what_it_takes_and_what_the_tooling_writes() -> None:
    source = {"a/x": ListedObject(2**30, "m", "c"), "b/y": ListedObject(2**29, "m", "c"),
              "b/": ListedObject(0, "m", "c")}  # fmt: skip
    names = {"drill": "3", "state": "states/s6m4-drill-3", "source": "states/one", "rule": "r",
             "sizes_from": "states/one"}  # fmt: skip
    row = copy_plan_row(names, source, CopyRule((), ("b/**",)), ["b/y", "c"])
    assert set(row) == set(COPY_PLAN_COLUMNS)
    # The folder marker "b/" is no object of the copy's comparison, so it is not counted.
    assert (row["objects"], row["gib"], row["objects_left_out"], row["gib_left_out"]) == (
        "1", "1.000", "1", "0.500")  # fmt: skip
    assert row["written_by_the_tooling"] == "b/y c"


def test_the_check_names_a_missing_a_changed_and_an_extra_object() -> None:
    source, rule = listed("a", "b", "jobs/x"), CopyRule((), ("jobs/**",))
    assert check_copy(source, {key: source[key] for key in ("a", "b")}, rule) == []
    changed = {"a": source["a"], "b": ListedObject(2, "other", "crc-b"), "jobs/x": source["jobs/x"]}
    problems = check_copy(source, changed, rule)
    assert len(problems) == 2
    assert any("b" in line for line in problems) and any("jobs/x" in line for line in problems)
    assert any("a" in line for line in check_copy(source, {"b": source["b"]}, rule))


def test_the_dry_run_of_gcloud_is_held_against_the_rule() -> None:
    source, rule = listed("a", "b", "jobs/x"), CopyRule((), ("jobs/**",))
    assert check_dry_run(source, ["b", "a"], rule) == []
    assert check_dry_run(source, ["a", "jobs/x"], rule) == [
        "gcloud would not copy b", "gcloud would copy jobs/x, which the rule leaves out"
    ]  # fmt: skip
    assert sizes(source, rule) == {"taken": (2, 3), "left out": (1, 3)}


def test_a_left_out_object_gets_its_sha256_from_the_source_records(tmp_path: Path) -> None:
    record = json.dumps({"files": {"part-0.parquet": "f" * 64, "gone.parquet": "e" * 64}})
    table = "a,b\n1,2\n"
    (tmp_path / "prerank" / "S01").mkdir(parents=True)
    (tmp_path / "prerank" / "S01" / "table.json").write_text(record, encoding="utf-8")
    (tmp_path / "ticks.csv").write_text(table, encoding="utf-8")
    source = {
        "prerank/S01/table.json": ListedObject(len(record), md5_base64(record.encode()), ""),
        "prerank/S01/table/part-0.parquet": ListedObject(9, "m", "c"),
        "prerank/S01/other.npy": ListedObject(9, "m", "c"),
        "ticks.csv": ListedObject(len(table), md5_base64(table.encode()), ""),
    }
    assert recorded_sha256(tmp_path, source) == {
        "prerank/S01/table.json": sha256_of(record.encode()),
        "prerank/S01/table/part-0.parquet": "f" * 64,
        "ticks.csv": sha256_of(table.encode()),
    }
    # A downloaded record that is not the bucket's object gives no sha256: it is an error.
    (tmp_path / "ticks.csv").write_text("a,b\n1,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not the object in the bucket"):
        recorded_sha256(tmp_path, source)


def test_a_left_out_file_without_a_sha256_is_named_before_anything_is_copied() -> None:
    known = {"a": "f" * 64}
    assert without_sha256(["a", "folder/"], known) == []
    assert without_sha256(["c", "a", "b"], known) == [
        "no record of the source gives the sha256 of b",
        "no record of the source gives the sha256 of c",
    ]


def test_the_smokes_own_records_name_the_serving_form_and_the_query_lists() -> None:
    """The other two forms of a record, read from m3's committed copies of the smoke's records."""
    records = get_paths().results_root / "v2_s6_m3" / "state_records"
    release = "releases/2020-09-23-a1"
    manifest = json.loads((records / "s6m3-smoke" / release / "manifest.json").read_text("utf-8"))
    form = f"{release}/serving/serving.json"
    arrays = ("customer_ids.npy", "top_articles.npy", "article_ids.npy")
    keys = {f"{release}/serving/{name}": ListedObject(1, "m", "c") for name in arrays}
    content = (records / "s6m3-smoke" / form).read_bytes()
    assert sha256_of(content) == manifest["serving"]["record_sha256"]  # the form it published
    assert folder_sha256(form, content, keys) == {
        f"{release}/serving/{name}": json.loads(content)["files"][name]["sha256"] for name in arrays
    }
    queries = "recall/K/queries"
    content = (records / "s6m3-smoke-20200923-a1" / f"{queries}.json").read_bytes()
    listed_queries = {f"{queries}.parquet": ListedObject(1, "m", "c")}
    task = json.loads(
        (records / "s6m3-smoke" / "weeks/2020-09-23/a1/o1-base/task.json").read_text("utf-8")
    )
    (named_by_the_task,) = [entry["sha256"] for entry in task["files"]
                            if entry["key"].endswith(f"/{queries}.parquet")]  # fmt: skip
    assert folder_sha256(f"{queries}.json", content, listed_queries) == {
        f"{queries}.parquet": named_by_the_task
    }


def test_an_upload_that_is_run_again_records_each_object_once() -> None:
    left_out = {**written_rows("states/t", "states/s", {"a": b"1"})[0], "what": "left out"}
    first = written_rows("states/t", "this machine", {"a": b"new", "b": b"2"})
    assert unrecorded(first, [left_out]) == first
    assert unrecorded(first, [left_out, first[0]]) == [first[1]]
    assert unrecorded(first, [left_out, *first]) == []
    with pytest.raises(ValueError, match=r"another object under \['a'\]"):
        unrecorded(written_rows("states/t", "this machine", {"a": b"other"}), [left_out, *first])


def test_the_record_of_a_copy_lists_what_was_left_out_and_what_was_written() -> None:
    source = listed("a", "b", "c")
    copied = CopiedState("states/s", "states/t", {"a": source["a"], "c": source["c"]},
                         {"b": source["b"]}, {"b": "d" * 64})  # fmt: skip
    rows = copy_record_rows(copied) + written_rows("states/t", "states/s", {"b": b"new"})
    short = [(row["key"], row["what"], row["size_bytes"], row["sha256"]) for row in rows]
    assert short == [
        ("2 objects", "copied", "4", ""),
        ("b", "left out", "2", "d" * 64),
        ("b", "written", "3", sha256_of(b"new")),
    ]
    assert rows[2]["md5_base64"] == md5_base64(b"new")
