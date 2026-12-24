"""Tests of the lists of stage 6: the bucket and its keep set, the images, the other resources.

The bucket is made by hand: three folders of four small objects. The cloud's answers have the
fields the code reads, in the layout gcloud and the APIs gave on 2026-12-23 (hand-made: Google
writes them, not this project). configs/v2/stage6_close.yaml itself is read too.
"""

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from hmrec.config import load_yaml
from hmrec.stage6_close.bucket import (
    BUCKET_COLUMNS,
    KEEP_COLUMNS,
    ROLLBACK_COLUMNS,
    StoredObject,
    bucket_rows,
    in_part,
    keep_rows,
    read_listings,
    read_named_files,
    rollback_rows,
)
from hmrec.stage6_close.images import (
    IMAGE_COLUMNS,
    image_rows,
    named_digests,
    parse_images,
    role_of,
)
from hmrec.stage6_close.resources import RESOURCE_COLUMNS, resource_rows, running_images
from hmrec.stage6_close.settings import (
    RECORDS,
    Described,
    KeptPart,
    NeededImages,
    Rollback,
    Stage6Close,
    load_stage6_close,
    parse_stage6_close,
)
from hmrec.tick_v2.pointer import changed_files
from hmrec.tick_v2.publish import PipelineState
from hmrec.tick_v2.settings import file_sha256

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs" / "v2"
GIB = 1024**3
NOW = "2026-12-23T00:00:00+00:00"
A, B, C = ("sha256:" + letter * 64 for letter in "abc")


def _settings(**changes: object) -> Stage6Close:
    """The committed settings with a bucket of three folders."""
    described = (
        Described(("inputs",), "", "the inputs", "every job", "everything"),
        Described(("states/one",), "", "a state", "nothing", "nothing"),
        Described((), "states/drill-", "a drill", "nothing", "its files"),
    )
    keep = (
        KeptPart("the inputs", "inputs", (), "read"),
        KeptPart("the lists", "states/one", ("lists/top*", "model"), "served"),
        KeptPart("the lists again", "states/one", ("lists/top12",), "counted once"),
    )
    outside = (KeptPart("a drill", "states/drill-1", (), "the user decides"),)
    rollback = Rollback("states/one", "", ())
    base = replace(load_stage6_close(CONFIGS), folders=described, keep=keep, outside=outside,
                   rollback=rollback)  # fmt: skip
    return replace(base, **changes)


def _listings(folder: Path, extra: str = "") -> Path:
    """Three folders: 1 GiB of inputs, 2 + 1 GiB and 10 bytes in a state, 5 bytes in a drill."""
    (folder / "folders.txt").write_text(f"inputs\nstates/drill-1\nstates/one\n{extra}")
    files = {
        "inputs.csv": f"inputs/x,{GIB},m,c\n",
        "states_drill-1.csv": "states/drill-1/a.json,5,m,c\n",
        "states_one.csv": f"states/one/lists/top12/p,{2 * GIB},m,c\n"
        f"states/one/model/m.pt,{GIB},m,c\nstates/one/modelled/x,10,m,c\n",
    }
    for name, text in files.items():
        (folder / name).write_text(text)
    return folder


def test_the_bucket_is_listed_with_what_each_folder_is(tmp_path: Path) -> None:
    rows = bucket_rows(read_listings(_listings(tmp_path)), _settings(), {}, NOW)
    assert all(tuple(row) == BUCKET_COLUMNS for row in rows)
    assert [(row["folder"], row["gib"], row["kept_gib"]) for row in rows] == [
        ("inputs", "1.0", "1.0"), ("states/drill-1", "0.0", "0.0"), ("states/one", "3.0", "3.0"),
        ("in all", "4.0", "4.0"),
    ]  # fmt: skip
    assert rows[1]["what_it_is"] == "a drill" and rows[2]["what_reads_it"] == "nothing"
    # 4 GiB x 0.020 USD per GiB-month.
    assert rows[-1]["usd_per_month"] == "0.08" and rows[-1]["objects"] == "5"


def test_an_object_two_kept_parts_hold_counts_once_and_what_is_outside_not(tmp_path: Path) -> None:
    rows = keep_rows(read_listings(_listings(tmp_path)), _settings(), {}, NOW)
    assert all(tuple(row) == KEEP_COLUMNS for row in rows)
    assert [(row["in_the_set"], row["purpose"], row["objects"], row["gib"]) for row in rows] == [
        ("yes", "the inputs", "1", "1.0"), ("yes", "the lists", "2", "3.0"),
        ("yes", "the lists again", "1", "2.0"), ("", "in all", "3", "4.0"),
        ("no", "a drill", "1", "0.0"),
    ]  # fmt: skip


# A release R1 of the pipeline state states/one, made in the work state states/one-w.
FILES = {
    "states/one-w/final_test/top12/S01/p": b"seven b",
    "states/one-w/final_test/top12/S01.json": b"{}",
    "states/one-w/model/m0/T4/m.txt": b"model",
}
OWN = {"states/one/releases/R1/manifest.json": b"m" * 10, "states/one/releases/R1/serving/s": b"s"}
BESIDE = {"states/one-w/ranking/x": b"x" * 100, "states/one/pointer/current.json": b"p"}
BY_MANIFEST = KeptPart("a rollback", "states/one-w", (), "its check reads them", "R1")


def _rollback_bucket() -> tuple[dict[str, list[StoredObject]], Stage6Close]:
    """The listing of the two states, and settings that keep what a rollback to R1 reads."""
    everything = {**FILES, **OWN, **BESIDE, "states/one/releases/R1/": b""}
    listings: dict[str, list[StoredObject]] = {"states/one": [], "states/one-w": []}
    for key, content in everything.items():
        listings["/".join(key.split("/")[:2])].append(StoredObject(key, len(content)))
    keep = (KeptPart("the service", "states/one", (), "it reads it"), BY_MANIFEST)
    rollback = Rollback("states/one", "records", ("R1",))
    return listings, _settings(keep=keep, outside=(), rollback=rollback)


def test_the_files_a_rollback_reads_are_kept_and_nothing_else_of_their_state() -> None:
    listings, settings = _rollback_bucket()
    named = {"R1": {key: len(content) for key, content in FILES.items()}}
    rows = keep_rows(listings, settings, named, NOW)
    assert [(row["purpose"], row["objects"], row["bytes"]) for row in rows] == [
        ("the service", "4", "12"), ("a rollback", "3", "14"), ("in all", "7", "26")
    ]  # fmt: skip
    assert rows[1]["parts"] == "the files that the manifest of R1 names"
    checked = rollback_rows(listings, settings, named, NOW)
    assert all(tuple(row) == ROLLBACK_COLUMNS for row in checked)
    columns = ("part", "files", "bytes", "in_the_keep_set")
    assert [tuple(row[column] for column in columns) for row in checked] == [
        ("states/one-w/final_test/top12", "2", "9", "2"), ("states/one-w/model/m0", "1", "5", "1"),
        ("states/one/releases/R1", "2", "11", "2"),
    ]  # fmt: skip


def test_a_set_that_would_break_a_rollback_stops_the_list() -> None:
    listings, settings = _rollback_bucket()
    named = {"R1": {key: len(content) for key, content in FILES.items()}}
    without = replace(settings, keep=settings.keep[:1])
    with pytest.raises(ValueError, match="to R1 reads 2 files that are not listed .* or not kept"):
        rollback_rows(listings, without, named, NOW)
    wrong_size = {"R1": {**named["R1"], "states/one-w/model/m0/T4/m.txt": 6}}
    with pytest.raises(ValueError, match="to R1 reads 1 files .*m.txt"):
        rollback_rows(listings, settings, wrong_size, NOW)
    gone = {**listings, "states/one": [StoredObject("states/one/pointer/current.json", 1)]}
    with pytest.raises(ValueError, match="R1 has no folder"):
        rollback_rows(gone, settings, named, NOW)


def test_the_real_check_of_a_rollback_finds_its_files_in_what_the_set_keeps(tmp_path: Path) -> None:
    _, settings = _rollback_bucket()
    everything = {**FILES, **OWN, **BESIDE}
    entries = []
    for key, content in FILES.items():
        (tmp_path / "one").write_bytes(content)
        sha256 = file_sha256(tmp_path / "one")
        entries.append({"key": key, "bytes": len(content), "sha256": sha256})
    named = {"R1": {key: len(content) for key, content in FILES.items()}}
    for name, keep, finds in (("kept", settings.keep, True), ("without", settings.keep[:1], False)):
        bucket = tmp_path / name
        for key, content in everything.items():
            if any(in_part(key, part, named) for part in keep):
                (bucket / key).parent.mkdir(parents=True, exist_ok=True)
                (bucket / key).write_bytes(content)
        state = PipelineState(bucket / "states" / "one")
        if finds:
            assert changed_files(state, {"files": entries}) == []
        else:
            with pytest.raises(FileNotFoundError):
                changed_files(state, {"files": entries})


def test_a_folder_that_nobody_described_or_listed_stops_the_list(tmp_path: Path) -> None:
    listings = read_listings(_listings(tmp_path))
    with pytest.raises(ValueError, match="states/one has 0 descriptions"):
        bucket_rows(listings, _settings(folders=_settings().folders[::2]), {}, NOW)
    absent = Described(("states/gone",), "", "x", "x", "x")
    with pytest.raises(ValueError, match="not in the bucket: \\['states/gone'\\]"):
        bucket_rows(listings, _settings(folders=(*_settings().folders, absent)), {}, NOW)
    wrong = KeptPart("x", "states/one", ("mode",), "a name written wrong")
    with pytest.raises(ValueError, match="states/one/mode, which holds no object"):
        keep_rows(listings, _settings(keep=(wrong,)), {}, NOW)
    _listings(tmp_path, extra="states/two\n")
    with pytest.raises(ValueError, match="states/two was not listed"):
        read_listings(tmp_path)
    (tmp_path / "states_two.csv").write_text("states/one/x,1,m,c\n")
    with pytest.raises(ValueError, match="an object of another folder"):
        read_listings(tmp_path)


def test_the_committed_config_describes_every_folder_once() -> None:
    raw = load_yaml(CONFIGS / "stage6_close.yaml")
    settings = parse_stage6_close(raw)
    names = [name for entry in settings.folders for name in entry.names]
    # 57 after m4, and the four folders of m5's smoke.
    assert len(names) == len(set(names)) == 61
    # Every kept part lies in a described folder, and the task's five purposes are there.
    assert all(part.folder in names for part in settings.keep)
    purposes = {part.purpose for part in settings.keep}
    assert {"what the live service reads", "what a next tick would start from",
            "the frozen predictions of T", "what the two Kaggle files were made from",
            "the inputs"} <= purposes  # fmt: skip
    with pytest.raises(ValueError, match="describes twice: \\['inputs'\\]"):
        parse_stage6_close({**raw, "folders": [*raw["folders"], raw["folders"][0]]})
    # The tables of m4 are records: the config names the milestone that writes now.
    with pytest.raises(ValueError, match="milestone must be v2-s6-m5"):
        parse_stage6_close({**raw, "milestone": "v2-s6-m4"})
    assert RECORDS == "v2_s6_m5"


def test_the_committed_keep_set_holds_what_a_rollback_to_t4_reads() -> None:
    raw = load_yaml(CONFIGS / "stage6_close.yaml")
    settings = parse_stage6_close(raw)
    named = read_named_files(REPO / "results", settings.rollback)
    assert {release: len(files) for release, files in named.items()} == {
        "2020-09-16-a1": 618, "2020-09-23-a1": 618}  # fmt: skip
    # By name alone (the sizes need a listing): every file of both releases lies in a kept part.
    for files in named.values():
        assert all(any(in_part(key, part, named) for part in settings.keep) for key in files)
    # T4's files are 66,153,725 bytes, 0.062 GiB; its shards' tables stay out of the set.
    assert sum(named["2020-09-16-a1"].values()) == 66_153_725
    table = "states/s6m2-pipeline-20200916-a1/prerank/S01/table/part-00000.parquet"
    assert not any(in_part(table, part, named) for part in settings.keep)
    # K's shards are listed beside the set, not in it.
    shard = "states/s6m2-pipeline-20200923-a1/ranking/S18/wide/part-00000.parquet"
    assert not any(in_part(shard, part, named) for part in settings.keep)
    assert [part.purpose for part in settings.outside if in_part(shard, part, named)] == [
        "K's 18 shards"]  # fmt: skip
    twice = {**raw["keep"][1], "parts": ["results"]}
    with pytest.raises(ValueError, match="names parts and a manifest"):
        parse_stage6_close({**raw, "keep": [twice]})
    unknown = {**raw["keep"][1], "manifest_of": "2020-09-30-a1"}
    with pytest.raises(ValueError, match="releases misses \\['2020-09-30-a1'\\]"):
        parse_stage6_close({**raw, "keep": [unknown]})


def test_an_image_is_kept_when_a_record_names_it_or_something_needs_it() -> None:
    lines = ["Listing items under project <project>", "",
             f"made-up,{A},commit1,2026-12-02T00:00:00Z,10",
             f"made-up-gpu,{B},commit2,2026-12-01T00:00:00Z,20",
             f"made-up-serving,{C},,2026-12-03T00:00:00Z,30"]  # fmt: skip
    named = named_digests({"results/v2/jobs.csv": f"a,{A}\nb,{A}\n", "docs/x.md": f"{A} ran",
                           "results/v2_s6_m2/registry_images.csv": f"{B}\n{C}\n"})  # fmt: skip
    assert named == {A: ["docs/x.md", "results/v2/jobs.csv"]}
    rows = image_rows(parse_images(lines), named, {C: "v1's service"},
                      [NeededImages("commit1", "the current code")], NOW)  # fmt: skip
    assert all(tuple(row) == IMAGE_COLUMNS for row in rows)
    assert [(row["image"], row["records_naming_it"], row["needed_for"], row["proposal"])
            for row in rows] == [
        ("GPU", "0", "", "no record names it"), ("pipeline", "2", "the current code", "keep"),
        ("v1's service", "0", "v1's service runs it", "keep"),
    ]  # fmt: skip
    assert role_of("made-up-serving-v2") == "v2's service"
    with pytest.raises(ValueError, match="no image of the commit commit9"):
        image_rows(parse_images(lines), named, {}, [NeededImages("commit9", "x")], NOW)
    with pytest.raises(ValueError, match="2 images listed, 1 digests"):
        parse_images([lines[2], lines[2]])
    # The machine's local time, which gcloud prints by default, has no mark: it is refused.
    with pytest.raises(ValueError, match="1 upload times are not marked as UTC"):
        parse_images([lines[2], lines[3].replace("T00:00:00Z", "T11:00:00")])


def _answers(folder: Path) -> Path:
    """One thing of each kind, named by made-up names."""
    pod = {"containers": [{"image": f"here/made-up-project/repo/image@{A}"}]}
    service = {
        "metadata": {"name": "recs-v2", "creationTimestamp": "2026-12-21T00:00:00Z"},
        "spec": {"template": {"metadata": {"annotations": {
            "autoscaling.knative.dev/maxScale": "2"}}, "spec": pod}},
        "status": {"conditions": [{"type": "Ready", "status": "True"}]},
    }  # fmt: skip
    job = {"metadata": {"name": "weekly", "creationTimestamp": "2026-11-22T00:00:00Z"},
           "spec": {"template": {"spec": {"template": {"spec": pod}}}}}  # fmt: skip
    answers = {
        "services": [service], "jobs": [job],
        "scheduler": [{"name": "projects/made-up-project/x", "state": "PAUSED",
                       "schedule": "0 6 * * 3", "timeZone": "Etc/UTC"}],
        "policies": {"alertPolicies": [{"displayName": "hmrec: a tick stopped", "enabled": True,
                                        "notificationChannels": ["projects/made-up-project/c"]}]},
        "schedules": {},
        "tables": {"tables": [{"tableReference": {"tableId": "articles"}, "type": "EXTERNAL",
                               "creationTime": "1764547200000"}]},
    }  # fmt: skip
    for name, answer in answers.items():
        (folder / name).write_text(json.dumps(answer))
    return folder


def test_the_other_resources_are_named_by_their_role(tmp_path: Path) -> None:
    rows = resource_rows(_answers(tmp_path), {"recs-v2": "v2's service", "weekly": "v1's job"})
    assert all(tuple(row) == RESOURCE_COLUMNS for row in rows)
    assert [(row["kind"], row["name"], row["state"]) for row in rows] == [
        ("Cloud Run service", "v2's service", "ready"), ("Cloud Run job", "v1's job", ""),
        ("Cloud Scheduler job", "v1's weekly tick", "paused"),
        ("alert policy", "hmrec: a tick stopped", "enabled"), ("BigQuery table", "articles", ""),
    ]  # fmt: skip
    assert rows[0]["detail"] == f"{A}; at least 0 and at most 2 instances"
    # 1764547200 s after 1970 is 2025-12-01T00:00:00 UTC (20,423 days).
    assert rows[-1]["created_at_utc"] == "2025-12-01T00:00:00+00:00"
    # Neither a project's name nor an address leaves the answers.
    assert "made-up-project" not in json.dumps(rows)
    assert running_images(rows) == {A: "v2's service and v1's job"}
    # gcloud answers "nothing" with an empty file; an unknown name is not shown.
    (tmp_path / "jobs").write_text("")
    unknown = resource_rows(tmp_path, {})
    assert unknown[0]["name"] == "not one of the project's known names" and len(unknown) == 4


def test_a_table_of_the_lists_is_plain_csv(tmp_path: Path) -> None:
    rows = keep_rows(read_listings(_listings(tmp_path)), _settings(), {}, NOW)
    path = tmp_path / "keep.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer: csv.DictWriter[str] = csv.DictWriter(handle, fieldnames=list(KEEP_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    with path.open(newline="", encoding="utf-8") as handle:
        assert list(csv.DictReader(handle)) == rows
