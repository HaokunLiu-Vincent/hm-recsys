"""The lists of the images and of the other resources (v2-s7-m0; docs/proposal.md §5.24)."""

from pathlib import Path

import pytest

from hmrec.stage6_close.images import parse_images
from hmrec.stage6_close.resources import POLICY, SERVICE, TABLE
from hmrec.stage7_cleanup import images, lists, resources
from hmrec.stage7_cleanup.settings import Goes, KeptImages, file_sha256, load_stage7_cleanup

REPO = Path(__file__).resolve().parents[2]
RECORDS = REPO / "results" / "v2_s7_m0"
RULES = (KeptImages(("2026-11-22",), "", 1, "the demo"), KeptImages((), "abc", 1, "the current"))
DRILL = Goes(SERVICE, "the drill service", "the drills are done")


def image(digest: str, created: str, tags: str) -> dict[str, str]:
    """A row of registry_images.csv."""
    return {"image": "pipeline", "digest": digest, "tags": tags, "created_utc": created,
            "bytes": "10", "records_naming_it": "1", "first_record": "r.csv"}  # fmt: skip


REGISTRY = [
    image("d1", "2026-11-22T10:00:00Z", "old"),
    image("d2", "2026-12-24T10:00:00Z", "abc"),
    image("d3", "2026-12-20T10:00:00Z", "xyz"),
]


def test_an_image_stays_by_a_rule_and_goes_without_one() -> None:
    stays, goes = images.split_images(REGISTRY, {"d1": "a job"}, RULES, (DRILL,))
    assert [(row["digest"], row["why"]) for row in stays] == [("d1", "the demo"),
                                                              ("d2", "the current")]  # fmt: skip
    assert [row["digest"] for row in goes] == ["d3"] and stays[0]["runs_now"] == "a job"


def test_the_registry_afterwards_is_the_listing_and_nothing_more() -> None:
    # As v2-images-list prints it: gcloud's own lines stand between the images.
    old, new = (f"sha256:{letter * 64}" for letter in "ab")
    lines = ["Listing items under a repository", f"x/pipeline-gpu,{new},t2,2026-12-24T10:00:00Z,7",
             "", f"x/pipeline,{old},t1,2026-11-22T10:00:00Z,5"]  # fmt: skip
    rows = images.after_rows(parse_images(lines), "2026-12-26T00:00:00+00:00")
    assert [(row["image"], row["digest"], row["bytes"]) for row in rows] == [
        ("pipeline", old, "5"),
        ("GPU", new, "7"),
    ]
    assert set(rows[0]) == set(images.AFTER_COLUMNS)


def test_an_image_that_runs_goes_only_with_what_runs_it() -> None:
    # The drill service is deleted first, and the row says so.
    _, goes = images.split_images(REGISTRY, {"d3": DRILL.name}, RULES, (DRILL,))
    assert goes[0]["runs_now"] == DRILL.name and "until it is deleted itself" in goes[0]["why"]
    with pytest.raises(ValueError, match="which no rule keeps"):
        images.split_images(REGISTRY, {"d3": "the live service"}, RULES, (DRILL,))


def test_a_rule_holds_the_number_of_images_it_says() -> None:
    with pytest.raises(ValueError, match="0 images, not 1"):
        images.split_images(REGISTRY[:1], {}, RULES, (DRILL,))
    both = [image("d1", "2026-11-22T10:00:00Z", "abc")]
    with pytest.raises(ValueError, match="2 rules keep"):
        images.split_images(both, {}, RULES, (DRILL,))


def test_a_table_goes_with_one_deleted_file_and_the_rest_by_name() -> None:
    settings = load_stage7_cleanup(REPO / "configs" / "v2")
    found = [
        {"kind": SERVICE, "name": "v2's drill service", "state": "ready"},
        {"kind": POLICY, "name": "a policy", "state": "enabled"},
        {"kind": TABLE, "name": "whole"},
        {"kind": TABLE, "name": "half"},
    ]
    tables = resources.read_table_sources(
        [{"table": "whole", "key": "states/a/part-*.parquet"},
         {"table": "half", "key": "states/b/part-*.parquet"}]
    )  # fmt: skip
    kept = ["states/a/part-0.parquet", "states/b/part-0.parquet"]
    rows = resources.resource_rows(found, tables, kept, ["states/b/part-1.parquet"], settings)
    assert [row["decision"] for row in rows] == ["delete", "keep", "keep", "delete"]
    assert (rows[3]["files_kept"], rows[3]["files_deleted"]) == ("1", "1")
    assert all(row["why"] for row in rows)
    with pytest.raises(ValueError, match="reads no file"):
        resources.resource_rows(found, tables, [], [], settings)
    with pytest.raises(ValueError, match="not there"):
        resources.resource_rows(found[1:], tables, kept, [], settings)


def test_the_committed_lists_of_images_and_resources_are_what_the_config_says() -> None:
    settings = load_stage7_cleanup(REPO / "configs" / "v2")
    stays, goes = (lists.read_table(RECORDS / name, images.IMAGE_COLUMNS)
                   for name in (images.KEEP_FILE, images.DELETE_FILE))  # fmt: skip
    assert (len(stays), len(goes)) == (15, 108)
    digests = {row["digest"] for row in stays}
    assert len(digests) == 15 and not digests & {row["digest"] for row in goes}
    assert sum(rule.count for rule in settings.images) == len(stays)
    table = lists.read_table(RECORDS / "image_lists.csv", lists.LISTS_COLUMNS)
    named = {row["file"]: row["sha256"] for row in table}
    for name in (images.KEEP_FILE, images.DELETE_FILE):
        assert named[name] == file_sha256(RECORDS / name)
    # An image of the delete list that runs now is the drill service's, which goes before it.
    assert {row["runs_now"] for row in goes} == {"", settings.goes[0].name}
    rows = lists.read_table(RECORDS / resources.RESOURCES_FILE, resources.RESOURCE_COLUMNS)
    deleted = [row for row in rows if row["decision"] == resources.DELETE]
    assert {(row["kind"], row["name"]) for row in deleted if row["kind"] != TABLE} == {
        (one.kind, one.name) for one in settings.goes
    }
    kept_tables = {row["name"] for row in rows if (row["kind"], row["decision"]) == (TABLE, "keep")}
    assert {"articles", "customers", "transactions"} <= kept_tables
