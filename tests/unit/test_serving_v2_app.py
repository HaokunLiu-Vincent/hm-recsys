"""Tests for the recommendation service of v2 (hmrec.serving_v2): the API, the pointer, the logs.

A small pipeline state (serving_v2_example.py, written with the real writers): two published
releases,

    2020-09-16-a1   ALICE (0, 1)   BOB (2, 3)   CAROL (4, 0)
    2020-09-23-a1   ALICE (3, 4)   BOB (2, 3)                  (CAROL is not in it)

with the fallback list (0000000103, 0000000101) in both; the pointer names 2020-09-23-a1. The
expected articles are read off that table (position p is article 0000000100 + p). The application
is called directly as an ASGI application (serving_example.get); no server is started.
"""

import asyncio
import json
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

import pytest
from fastapi.routing import APIRoute
from serving_example import ALICE, ARTICLES, BOB, CAROL, FALLBACK_IDS, UNKNOWN, get, get_now
from serving_v2_example import (
    NEW_ANCHOR,
    NEW_RELEASE,
    OLD_ANCHOR,
    OLD_RELEASE,
    pointer_content,
    two_release_state,
    withdraw,
    write_pointer,
    write_pointer_content,
    write_release,
)

from hmrec.serving_release import DEGRADED, LIGHTGBM, REHEARSAL
from hmrec.serving_set import TOP_ARTICLES_FILE
from hmrec.serving_v2.app import (
    DEFAULT_POLL_SECONDS,
    IMAGE_COMMIT_VARIABLE,
    POLL_SECONDS_VARIABLE,
    STATE_ROOT_VARIABLE,
    create_app,
    create_app_from_environment,
    settings_from_environment,
)
from hmrec.serving_v2.store import FAILED, LOADED, UNCHANGED, PointerWatcher, ReleaseStore
from hmrec.structured_logs import ALERT_FIELD, PREDICTION_SET_LOAD_FAILED

ROUTE = "/v2/recommendations/"
HEALTH = "/v2/health"
LATER = "2020-09-30-a1"
NEW_FIELDS = {"id": NEW_RELEASE, "anchor": NEW_ANCHOR, "state": "published"}
OLD_FIELDS = {"id": OLD_RELEASE, "anchor": OLD_ANCHOR, "state": "published"}


@pytest.fixture
def state(tmp_path: Path) -> Path:
    """The pipeline state with the two releases; the pointer names the newer one."""
    return two_release_state(tmp_path / "s6m2-pipeline")


def _app(state: Path) -> Any:
    """The application with its start-up load done (the watcher thread is not started)."""
    app = create_app(state, poll_seconds=60.0, commit="a" * 40)
    assert app.state.store.refresh() == LOADED
    return app


def _log_lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def _alerts(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    return [line for line in _log_lines(capsys) if ALERT_FIELD in line]


# ---------------------------------------------------------------- the answers


def test_a_known_customer_gets_the_releases_top_k_in_original_ids(state: Path) -> None:
    app = _app(state)
    status, body = get_now(app, ROUTE + ALICE)
    assert status == 200
    assert body == {
        "articles": [ARTICLES[3], ARTICLES[4]],
        "release": NEW_FIELDS,
        "ranker": "blend",
        "source": "ranker",
    }
    assert get_now(app, ROUTE + BOB)[1]["articles"] == [ARTICLES[2], ARTICLES[3]]


def test_an_unknown_customer_gets_the_fallback_list_and_the_releases_ranker(state: Path) -> None:
    app = _app(state)
    # CAROL is in the older release only: for the current release she is unknown.
    for customer in (UNKNOWN, CAROL, "not-a-customer-id", "é"):
        status, body = get_now(app, ROUTE + customer)
        assert status == 200
        assert body == {
            "articles": list(FALLBACK_IDS),
            "release": NEW_FIELDS,
            "ranker": "blend",
            "source": "fallback",
        }


def test_a_degraded_release_says_lightgbm_in_every_answer(tmp_path: Path) -> None:
    write_release(tmp_path, LATER, state=DEGRADED, ranker=LIGHTGBM)
    write_pointer(tmp_path, LATER, state=DEGRADED)
    app = _app(tmp_path)
    for customer, source in ((ALICE, "ranker"), (UNKNOWN, "fallback")):
        status, body = get_now(app, ROUTE + customer)
        assert status == 200 and body["source"] == source
        assert body["ranker"] == LIGHTGBM
        assert body["release"] == {"id": LATER, "anchor": "2020-09-30", "state": DEGRADED}
    assert get_now(app, HEALTH)[1]["ranker"] == LIGHTGBM


def test_health_says_which_release_is_loaded(state: Path) -> None:
    app = _app(state)
    assert get_now(app, HEALTH) == (
        200,
        {
            "status": "ok",
            "release": NEW_FIELDS,
            "ranker": "blend",
            "n_customers": 2,
            "commit": "a" * 40,
        },
    )


def test_no_route_ends_with_z_and_there_is_no_healthz(state: Path) -> None:
    app = _app(state)
    # Google's front end answers some paths that end with "z" itself (docs/v1/mlops.md §9).
    paths = sorted(route.path for route in app.routes if isinstance(route, APIRoute))
    assert paths == [HEALTH, "/v2/recommendations/{customer_id}"]
    assert not any(route.path.endswith("z") for route in app.routes)  # also no docs pages
    for path in ("/healthz", "/v1/health", "/docs", "/openapi.json", "/v1/recommendations/x"):
        assert get_now(app, path)[0] == 404


# ---------------------------------------------------------------- 503 before any release


def test_without_a_loadable_release_at_start_up_the_service_answers_503(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "s6m2-pipeline"
    app = create_app(root, poll_seconds=60.0, commit="a" * 40)
    assert app.state.store.refresh() == FAILED  # there is no pointer at all
    assert get_now(app, ROUTE + ALICE) == (503, {"detail": "no release is loaded"})
    assert get_now(app, HEALTH) == (503, {"detail": "no release is loaded", "commit": "a" * 40})
    alerts = _alerts(capsys)
    assert len(alerts) == 1 and alerts[0][ALERT_FIELD] == PREDICTION_SET_LOAD_FAILED
    assert alerts[0]["release"] == "" and alerts[0]["still_serving"] == ""
    # Still no pointer: the same failure is not written again.
    assert app.state.store.refresh() == FAILED
    assert _alerts(capsys) == []
    # A release that appears later is loaded by the next poll.
    two_release_state(root)
    assert app.state.store.refresh() == LOADED
    assert get_now(app, ROUTE + ALICE)[0] == 200


# ---------------------------------------------------------------- the pointer


def test_a_moved_pointer_swaps_the_release_without_a_restart(state: Path) -> None:
    app = _app(state)
    store: ReleaseStore = app.state.store
    assert store.refresh() == UNCHANGED
    assert get_now(app, ROUTE + CAROL)[1]["source"] == "fallback"
    write_pointer(state, OLD_RELEASE)  # a rollback
    assert store.refresh() == LOADED
    status, body = get_now(app, ROUTE + CAROL)
    assert body["source"] == "ranker" and body["articles"] == [ARTICLES[4], ARTICLES[0]]
    assert body["release"] == OLD_FIELDS
    assert get_now(app, ROUTE + ALICE)[1]["articles"] == [ARTICLES[0], ARTICLES[1]]
    write_pointer(state, NEW_RELEASE)  # and forward again
    assert store.refresh() == LOADED
    assert get_now(app, ROUTE + ALICE)[1]["articles"] == [ARTICLES[3], ARTICLES[4]]


def test_a_release_that_fails_to_load_leaves_the_old_one_and_writes_one_alert(
    state: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    app = _app(state)
    store: ReleaseStore = app.state.store
    capsys.readouterr()
    # The older release's Top-K file is damaged (a wrong checksum); the pointer moves to it.
    damaged = state / "releases" / OLD_RELEASE / "serving" / TOP_ARTICLES_FILE
    # CAROL's second article is position 0; the last int32 of the file becomes 1.
    damaged.write_bytes(damaged.read_bytes()[:-4] + b"\x01\x00\x00\x00")
    write_pointer(state, OLD_RELEASE)
    assert store.refresh() == FAILED
    status, body = get_now(app, ROUTE + ALICE)
    assert status == 200 and body["release"] == NEW_FIELDS  # still the old release
    assert body["articles"] == [ARTICLES[3], ARTICLES[4]]
    alerts = _alerts(capsys)
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert["severity"] == "ERROR" and alert[ALERT_FIELD] == PREDICTION_SET_LOAD_FAILED
    assert alert["release"] == OLD_RELEASE and "sha256" in alert["reason"]
    assert alert["still_serving"] == NEW_RELEASE
    # The load is tried again at the next poll, but the same failure is not logged twice.
    assert store.refresh() == FAILED
    assert _alerts(capsys) == []
    # Pointing back at the served release works; nothing was lost.
    write_pointer(state, NEW_RELEASE)
    assert store.refresh() == UNCHANGED


@pytest.mark.parametrize("kind", ["withdrawn", "rehearsal", "wrong sha256", "not a pointer"])
def test_a_pointer_to_a_release_the_service_may_not_serve_keeps_the_old_release(
    state: Path, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    app = _app(state)
    capsys.readouterr()
    if kind == "withdrawn":
        withdraw(state, OLD_RELEASE)
        write_pointer(state, OLD_RELEASE)
    elif kind == "rehearsal":
        write_release(state, LATER, state=REHEARSAL, ranker="blend")
        write_pointer(state, LATER, state=REHEARSAL)
    elif kind == "wrong sha256":
        write_pointer_content(
            state, {**pointer_content(state, OLD_RELEASE), "manifest_sha256": "0" * 64}
        )
    else:
        write_pointer_content(state, "not json")
    assert app.state.store.refresh() == FAILED
    alerts = _alerts(capsys)
    assert len(alerts) == 1 and alerts[0]["still_serving"] == NEW_RELEASE
    assert get_now(app, ROUTE + ALICE)[1]["release"] == NEW_FIELDS


# ---------------------------------------------------------------- start-up and the timer


def test_start_up_loads_the_release_and_the_timer_follows_the_pointer(state: Path) -> None:
    app = create_app(state, poll_seconds=0.02, commit="a" * 40)

    async def scenario() -> tuple[str, str]:
        # The message type of ASGI is a mutable mapping (starlette.types.Message).
        to_app: asyncio.Queue[MutableMapping[str, Any]] = asyncio.Queue()
        from_app: asyncio.Queue[MutableMapping[str, Any]] = asyncio.Queue()
        lifespan = asyncio.create_task(
            app({"type": "lifespan", "asgi": {"version": "3.0"}}, to_app.get, from_app.put)
        )
        await to_app.put({"type": "lifespan.startup"})
        assert (await from_app.get())["type"] == "lifespan.startup.complete"
        # Loaded during start-up: the first request is answered from the release.
        _, first = await get(app, ROUTE + ALICE)
        write_pointer(state, OLD_RELEASE)
        release = first["release"]["id"]
        for _ in range(250):  # at most 5 seconds; the timer ticks every 20 ms
            await asyncio.sleep(0.02)
            _, body = await get(app, ROUTE + ALICE)
            release = body["release"]["id"]
            if release == OLD_RELEASE:
                break
        await to_app.put({"type": "lifespan.shutdown"})
        assert (await from_app.get())["type"] == "lifespan.shutdown.complete"
        await lifespan
        return first["release"]["id"], release

    assert asyncio.run(scenario()) == (NEW_RELEASE, OLD_RELEASE)


def test_the_watcher_needs_a_positive_interval(state: Path) -> None:
    with pytest.raises(ValueError, match="poll_seconds must be > 0"):
        PointerWatcher(ReleaseStore(state), 0.0)


# ---------------------------------------------------------------- logs


def test_one_log_line_per_request_and_no_customer_id_in_any_line(
    state: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    app = _app(state)
    capsys.readouterr()
    get_now(app, ROUTE + ALICE)
    get_now(app, ROUTE + UNKNOWN)
    get_now(app, HEALTH)
    get_now(app, "/no/such/" + BOB)
    output = capsys.readouterr().out
    lines = [json.loads(line) for line in output.splitlines()]
    assert [line["hmrec_log"] for line in lines] == ["request"] * 4
    template = "/v2/recommendations/{customer_id}"
    assert [(line["route"], line["status"], line["source"]) for line in lines] == [
        (template, 200, "ranker"),
        (template, 200, "fallback"),
        (HEALTH, 200, ""),
        ("unmatched", 404, ""),
    ]
    assert [line["release"] for line in lines] == [NEW_RELEASE, NEW_RELEASE, NEW_RELEASE, ""]
    assert all(isinstance(line["latency_ms"], float) and line["latency_ms"] >= 0 for line in lines)
    # No customer id, known or unknown, in a route or anywhere else of the output.
    for customer in (ALICE, UNKNOWN, BOB):
        assert customer not in output


def test_the_load_line_and_the_alert_hold_no_customer_id(
    state: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    app = _app(state)
    write_pointer(state, OLD_RELEASE)
    withdraw(state, OLD_RELEASE)
    assert app.state.store.refresh() == FAILED
    output = capsys.readouterr().out
    lines = [json.loads(line) for line in output.splitlines()]
    assert [line.get("hmrec_log", line.get(ALERT_FIELD)) for line in lines] == [
        "release_loaded",
        PREDICTION_SET_LOAD_FAILED,
    ]
    loaded = lines[0]
    assert (loaded["release"], loaded["state"], loaded["ranker"]) == (
        NEW_RELEASE,
        "published",
        "blend",
    )
    assert loaded["n_customers"] == 2 and loaded["previous_release"] == ""
    for customer in (ALICE, BOB, CAROL):
        assert customer not in output


# ---------------------------------------------------------------- settings


def test_settings_come_from_the_environment(state: Path) -> None:
    environment = {STATE_ROOT_VARIABLE: str(state), POLL_SECONDS_VARIABLE: "30"}
    assert settings_from_environment(environment) == (state, 30.0, "not an image")
    commit = {**environment, IMAGE_COMMIT_VARIABLE: "b" * 40}
    assert settings_from_environment(commit)[2] == "b" * 40
    # The poll period is optional: the design's 60 seconds (docs/mlops_v2.md §11).
    assert DEFAULT_POLL_SECONDS == 60.0
    assert settings_from_environment({STATE_ROOT_VARIABLE: str(state)})[1] == 60.0
    for broken, message in [
        ({POLL_SECONDS_VARIABLE: "30"}, STATE_ROOT_VARIABLE),
        ({**environment, STATE_ROOT_VARIABLE: "relative/state"}, "absolute path"),
        ({**environment, POLL_SECONDS_VARIABLE: "soon"}, "number of seconds"),
        ({**environment, POLL_SECONDS_VARIABLE: ""}, "number of seconds"),
        ({**environment, POLL_SECONDS_VARIABLE: "0"}, "finite number > 0"),
        ({**environment, POLL_SECONDS_VARIABLE: "nan"}, "finite number > 0"),
        ({**environment, POLL_SECONDS_VARIABLE: "inf"}, "finite number > 0"),
    ]:
        with pytest.raises(ValueError, match=message):
            settings_from_environment(broken)


def test_the_factory_reads_the_process_environment(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(STATE_ROOT_VARIABLE, str(state))
    monkeypatch.delenv(POLL_SECONDS_VARIABLE, raising=False)
    monkeypatch.delenv(IMAGE_COMMIT_VARIABLE, raising=False)
    app = create_app_from_environment()
    assert app.state.store.refresh() == LOADED
    assert get_now(app, HEALTH)[1]["commit"] == "not an image"
