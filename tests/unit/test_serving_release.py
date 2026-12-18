"""Tests for hmrec.serving_release, the one loader of a release of v2 (docs/mlops_v2.md §8-§11).

The state is built by serving_v2_example.py with the real writers (write_serving_set, the
manifest's and the pointer's JSON files). Two releases, 2020-09-16-a1 and 2020-09-23-a1, with the
serving sets of serving_example.py (top_k = 2):

    2020-09-16-a1   ALICE (0, 1)   BOB (2, 3)   CAROL (4, 0)
    2020-09-23-a1   ALICE (3, 4)   BOB (2, 3)

The expected answers are read off that table: ALICE's Top-2 of the newer release are the articles
at positions 3 and 4, 0000000103 and 0000000104.
"""

import json
from pathlib import Path

import pytest
from serving_example import ALICE, ARTICLES, CAROL, FALLBACK_IDS
from serving_v2_example import (
    NEW_ANCHOR,
    NEW_RELEASE,
    OLD_RELEASE,
    manifest_content,
    pointer_content,
    two_release_state,
    withdraw,
    write_manifest,
    write_pointer,
    write_pointer_content,
    write_release,
    write_release_serving,
)

from hmrec.serving_release import (
    DEGRADED,
    LIGHTGBM,
    REHEARSAL,
    ReleaseError,
    load_current,
    load_pointed,
    load_release,
    parse_pointer,
    read_pointer,
)
from hmrec.serving_set import TOP_ARTICLES_FILE

LATER = "2020-09-30-a1"


@pytest.fixture
def state(tmp_path: Path) -> Path:
    """Both releases published; the pointer names 2020-09-23-a1."""
    return two_release_state(tmp_path / "s6m2-pipeline")


# ---------------------------------------------------------------- what loads


def test_a_published_release_loads_with_its_info_and_its_serving_form(state: Path) -> None:
    loaded = load_current(state)
    manifest = state / "releases" / NEW_RELEASE / "manifest.json"
    assert loaded.info.release_id == NEW_RELEASE and loaded.info.anchor == NEW_ANCHOR
    assert (loaded.info.state, loaded.info.ranker) == ("published", "blend")
    assert loaded.info.manifest_sha256 == pointer_content(state, NEW_RELEASE)["manifest_sha256"]
    assert len(loaded.info.manifest_sha256) == 64 and manifest.is_file()
    assert loaded.serving.recommend(ALICE) == ((ARTICLES[3], ARTICLES[4]), "ranker")
    assert loaded.serving.recommend(CAROL) == (FALLBACK_IDS, "fallback")
    # The older release loads on its own too (what a rollback checks).
    older = load_release(state, OLD_RELEASE)
    assert older.serving.recommend(CAROL) == ((ARTICLES[4], ARTICLES[0]), "ranker")


def test_a_degraded_release_loads_and_serves_lightgbm(tmp_path: Path) -> None:
    write_release(tmp_path, LATER, state=DEGRADED, ranker=LIGHTGBM)
    write_pointer(tmp_path, LATER, state=DEGRADED)
    loaded = load_current(tmp_path)
    assert (loaded.info.state, loaded.info.ranker) == (DEGRADED, LIGHTGBM)


@pytest.mark.parametrize(("state_name", "ranker"), [(DEGRADED, "blend"), ("published", LIGHTGBM)])
def test_a_served_order_that_does_not_fit_the_state_is_refused(
    tmp_path: Path, state_name: str, ranker: str
) -> None:
    # docs/mlops_v2.md §8.2, §10: a published release has both arms and serves the blend; a
    # degraded one serves the LightGBM arm alone. Never half of each.
    write_release(tmp_path, LATER, state=state_name, ranker=ranker)
    write_pointer(tmp_path, LATER, state=state_name)
    with pytest.raises(ReleaseError, match=f"\\({state_name}\\) serves '{ranker}'"):
        load_current(tmp_path)


def test_a_rehearsal_release_is_refused_unless_the_caller_allows_it(tmp_path: Path) -> None:
    write_release(tmp_path, LATER, state=REHEARSAL, ranker=LIGHTGBM)
    write_pointer(tmp_path, LATER, state=REHEARSAL)
    with pytest.raises(ReleaseError, match="'rehearsal'; only"):
        load_current(tmp_path)
    with pytest.raises(ReleaseError, match="'rehearsal'; only"):
        load_release(tmp_path, LATER)
    # A rehearsal state's own checks and drills allow it; the service never does.
    assert load_current(tmp_path, allow_rehearsal=True).info.state == REHEARSAL
    assert load_release(tmp_path, LATER, allow_rehearsal=True).info.ranker == LIGHTGBM


def test_a_withdrawn_release_is_refused(state: Path) -> None:
    withdraw(state, NEW_RELEASE)
    with pytest.raises(ReleaseError, match="is withdrawn"):
        load_current(state)
    with pytest.raises(ReleaseError, match="is withdrawn"):
        load_release(state, NEW_RELEASE, allow_rehearsal=True)
    assert load_release(state, OLD_RELEASE).info.release_id == OLD_RELEASE


# ---------------------------------------------------------------- the pointer


def test_a_pointer_with_a_wrong_manifest_sha256_is_refused_before_the_form_is_read(
    state: Path,
) -> None:
    pointer = {**pointer_content(state, NEW_RELEASE), "manifest_sha256": "0" * 64}
    write_pointer_content(state, pointer)
    # The serving form is damaged too: the refusal names the manifest, so the form was not read.
    (state / "releases" / NEW_RELEASE / "serving" / TOP_ARTICLES_FILE).write_bytes(b"damaged")
    with pytest.raises(ReleaseError, match="is not the one the pointer names"):
        load_current(state)


def test_a_pointer_whose_state_is_not_the_manifests_is_refused(state: Path) -> None:
    write_pointer_content(state, {**pointer_content(state, NEW_RELEASE), "state": DEGRADED})
    with pytest.raises(ReleaseError, match="the pointer says degraded, the manifest published"):
        load_current(state)


def test_a_missing_pointer_is_refused(tmp_path: Path) -> None:
    write_release(tmp_path, NEW_RELEASE)
    with pytest.raises(ReleaseError, match="current.json cannot be read"):
        load_current(tmp_path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"by": None}, "exactly the keys"),
        ({"extra": "x"}, "exactly the keys"),
        ({"release": "../2020-09-23-a1"}, "not a release id"),
        ({"release": "2020-09-23"}, "not a release id"),
    ],
)
def test_a_pointer_that_is_not_a_pointer_is_refused(
    state: Path, change: dict[str, str | None], message: str
) -> None:
    content = {**pointer_content(state, NEW_RELEASE), **change}
    pointer = {key: value for key, value in content.items() if value is not None}
    write_pointer_content(state, pointer)
    with pytest.raises(ReleaseError, match=message):
        load_current(state)
    with pytest.raises(ReleaseError, match=message):
        parse_pointer(json.dumps(pointer))


def test_the_pointer_is_read_as_the_tick_writes_it(state: Path) -> None:
    pointer = read_pointer(state)
    assert pointer == pointer_content(state, NEW_RELEASE)
    with pytest.raises(ReleaseError, match="not JSON"):
        parse_pointer("not json")
    # load_pointed loads from a pointer that was already read (the service reads the text once).
    assert load_pointed(state, pointer).info.release_id == NEW_RELEASE


# ---------------------------------------------------------------- the manifest and the form


def test_a_serving_record_with_another_sha256_is_refused(tmp_path: Path) -> None:
    folder, _ = write_release_serving(tmp_path, LATER)
    write_manifest(tmp_path, LATER, manifest_content(LATER, "published", "blend", folder, "e" * 64))
    write_pointer(tmp_path, LATER)
    with pytest.raises(ReleaseError, match="the serving record's sha256 is not the manifest's"):
        load_current(tmp_path)


@pytest.mark.parametrize("folder", ["../outside/serving", "/tmp/serving", "", "."])
def test_a_serving_folder_outside_the_state_is_refused(tmp_path: Path, folder: str) -> None:
    _, record_sha256 = write_release_serving(tmp_path, LATER)
    write_manifest(
        tmp_path, LATER, manifest_content(LATER, "published", "blend", folder, record_sha256)
    )
    write_pointer(tmp_path, LATER)
    with pytest.raises(ReleaseError, match="is not a folder inside the state"):
        load_current(tmp_path)


def test_a_damaged_serving_form_is_refused(state: Path) -> None:
    damaged = state / "releases" / NEW_RELEASE / "serving" / TOP_ARTICLES_FILE
    damaged.write_bytes(damaged.read_bytes()[:-4] + b"\x01\x00\x00\x00")
    with pytest.raises(ReleaseError, match="the serving form does not load: .*sha256"):
        load_current(state)


def test_a_serving_form_of_another_week_is_refused(tmp_path: Path) -> None:
    # The release of 2020-09-30 names a form built for 2020-09-23.
    folder, record_sha256 = write_release_serving(tmp_path, LATER, anchor=NEW_ANCHOR)
    write_manifest(
        tmp_path, LATER, manifest_content(LATER, "published", "blend", folder, record_sha256)
    )
    write_pointer(tmp_path, LATER)
    with pytest.raises(ReleaseError, match="the serving form is of 2020-09-23"):
        load_current(tmp_path)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("[]", "does not hold a JSON object"),
        ("not json", "cannot be read as JSON"),
        ({"state": "published", "ranker_served": "blend", "release": "x"}, "names another release"),
        ({"state": "published", "ranker_served": "blend"}, "names another release"),
        (
            {"state": "published", "ranker_served": "blend", "release": {"id": LATER}},
            "names the anchor None",
        ),
        (
            {
                "state": "published",
                "ranker_served": "blend",
                "release": {"id": LATER, "anchor": "2020-09-30"},
            },
            "names no serving form",
        ),
        ({"state": "withdrawn"}, "'withdrawn'; only"),
    ],
)
def test_a_manifest_that_is_not_a_release_manifest_is_refused(
    tmp_path: Path, content: object, message: str
) -> None:
    write_manifest(tmp_path, LATER, content)
    write_pointer(tmp_path, LATER)
    with pytest.raises(ReleaseError, match=message):
        load_current(tmp_path)


def test_a_release_that_does_not_exist_is_refused(state: Path) -> None:
    with pytest.raises(ReleaseError, match="manifest.json cannot be read"):
        load_release(state, LATER)
    with pytest.raises(ReleaseError, match="not a release id"):
        load_release(state, "../" + NEW_RELEASE)
