"""The HTTP API of the recommendation service of v2 (docs/mlops_v2.md §11; v2-s6-m2).

    GET /v2/recommendations/{customer_id}
        200  {"articles": [12 article ids, best first],
              "release": {"id": "2020-09-23-a1", "anchor": "2020-09-23", "state": "published"},
              "ranker": "blend" | "lightgbm",
              "source": "ranker" | "fallback"}
        503  no release is loaded yet
    GET /v2/health
        200  a release is loaded (its id, anchor and state, its ranker, its size, the image's
             commit)
        503  none is loaded

There is no "/healthz": on a Cloud Run `run.app` address Google's front end answers some paths
that end with "z" itself, and the request never reaches the container (found in v1's M14,
docs/v1/mlops.md §9). v2 has one health route, under its own prefix.

`customer_id` and the article ids are the ORIGINAL identifiers of the dataset. "ranker": the
customer is in the release and gets its precomputed Top-12 of the served order. "fallback":
anyone else gets the release's fallback list (the first articles of R1's list for the "age
missing" bucket of the release's week, stored in the serving record). "ranker" in the answer is
the release's served order in both cases: "lightgbm" for a degraded release (docs/mlops_v2.md
§10), "blend" otherwise.

Logs: one JSON line per request with its route (the template, never the path), status, latency,
source and release id. **No customer id is written to a log line**, and uvicorn's own access log,
which prints the path, is switched off where the server is started (Dockerfile.serving-v2).

Settings come from the environment, never from a config file (the image holds none):

    HMREC_V2_SERVICE_STATE_ROOT      the pipeline's state (an absolute path; mounted read-only)
    HMREC_V2_SERVICE_POLL_SECONDS    seconds between two looks at the pointer; optional, the
                                     design's 60 seconds (docs/mlops_v2.md §11) when it is unset
    HMREC_IMAGE_GIT_COMMIT           the commit the image was built from (set by the image)

Start it with uvicorn's factory option:
    uvicorn hmrec.serving_v2.app:create_app_from_environment --factory --no-access-log
"""

import math
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from hmrec.serving_release import ReleaseInfo
from hmrec.serving_v2.store import LOG_KIND_FIELD, PointerWatcher, ReleaseStore
from hmrec.structured_logs import SEVERITY_INFO, json_line, write_line

STATE_ROOT_VARIABLE = "HMREC_V2_SERVICE_STATE_ROOT"
POLL_SECONDS_VARIABLE = "HMREC_V2_SERVICE_POLL_SECONDS"
IMAGE_COMMIT_VARIABLE = "HMREC_IMAGE_GIT_COMMIT"
# The poll period of docs/mlops_v2.md §11 ("then every 60 seconds"), used when the variable is
# not set. The service's image holds no config file, so the design's number is named here.
DEFAULT_POLL_SECONDS = 60.0
NOT_AN_IMAGE = "not an image"
RECOMMENDATIONS_ROUTE = "/v2/recommendations/{customer_id}"
HEALTH_ROUTE = "/v2/health"
UNMATCHED_ROUTE = "unmatched"
LOG_KIND_REQUEST = "request"
HTTP_OK = 200
HTTP_UNAVAILABLE = 503
MILLISECONDS_PER_SECOND = 1000.0
NOT_LOADED = {"detail": "no release is loaded"}


def route_template(request: Request) -> str:
    """The route a request matched, as its template; "unmatched" for an unknown path.

    The template ("/v2/recommendations/{customer_id}") is logged instead of the path, so that no
    customer id reaches a log line.
    """
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return path if isinstance(path, str) else UNMATCHED_ROUTE


def release_fields(info: ReleaseInfo) -> dict[str, str]:
    """The "release" object of an answer: the release's id, anchor and state."""
    return {"id": info.release_id, "anchor": info.anchor, "state": info.state}


def add_request_log(application: FastAPI) -> None:
    """Write one log line per request: route template, status, latency, source, release.

    The line is built from the route's template and from request.state, never from the path or
    from the customer id.
    """

    @application.middleware("http")
    async def log_request(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started = time.perf_counter()
        response = await call_next(request)
        latency_ms = (time.perf_counter() - started) * MILLISECONDS_PER_SECOND
        fields = {
            LOG_KIND_FIELD: LOG_KIND_REQUEST,
            "route": route_template(request),
            "status": response.status_code,
            "latency_ms": round(latency_ms, 3),
            # Set by the routes below; empty for a request that got no release.
            "source": getattr(request.state, "source", ""),
            "release": getattr(request.state, "release", ""),
        }
        write_line(json_line(SEVERITY_INFO, LOG_KIND_REQUEST, fields))
        return response


def add_routes(application: FastAPI, store: ReleaseStore, commit: str) -> None:
    """The two routes of the service (see the module docstring)."""

    @application.get(RECOMMENDATIONS_ROUTE)
    async def recommendations(customer_id: str, request: Request) -> JSONResponse:
        served = store.current
        if served is None:
            return JSONResponse(NOT_LOADED, status_code=HTTP_UNAVAILABLE)
        info = served.release.info
        articles, source = served.release.serving.recommend(customer_id)
        request.state.source = source
        request.state.release = info.release_id
        content = {
            "articles": list(articles),
            "release": release_fields(info),
            "ranker": info.ranker,
            "source": source,
        }
        return JSONResponse(content, status_code=HTTP_OK)

    @application.get(HEALTH_ROUTE)
    async def health(request: Request) -> JSONResponse:
        served = store.current
        if served is None:
            return JSONResponse({**NOT_LOADED, "commit": commit}, status_code=HTTP_UNAVAILABLE)
        info = served.release.info
        request.state.release = info.release_id
        content: dict[str, Any] = {
            "status": "ok",
            "release": release_fields(info),
            "ranker": info.ranker,
            "n_customers": served.release.serving.record.n_customers,
            "commit": commit,
        }
        return JSONResponse(content, status_code=HTTP_OK)


def create_app(state_root: Path, poll_seconds: float, commit: str) -> FastAPI:
    """Build the service.

    Args:
        state_root: The pipeline's state (read only).
        poll_seconds: Seconds between two looks at the pointer.
        commit: The commit of the running code, shown by /v2/health.

    Returns:
        The application. Its start-up loads the release the pointer names and starts the pointer
        watcher; its shutdown stops the watcher.
    """
    store = ReleaseStore(state_root)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        # Loaded BEFORE the server accepts a request: the first request after a cold start is
        # answered from the release, not with 503. A failed load is logged by the store; the
        # watcher tries again.
        store.refresh()
        watcher = PointerWatcher(store, poll_seconds)
        watcher.start()
        yield
        watcher.stop()

    # No interactive documentation pages: the service has two routes and no public use.
    application = FastAPI(
        title="hmrec recommendations (v2)",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    application.state.store = store
    add_request_log(application)
    add_routes(application, store, commit)
    return application


def poll_seconds_from(environment: Mapping[str, str]) -> float:
    """The poll period: HMREC_V2_SERVICE_POLL_SECONDS, or DEFAULT_POLL_SECONDS when it is unset.

    Raises:
        ValueError: If the variable is set and is not a finite number > 0.
    """
    value = environment.get(POLL_SECONDS_VARIABLE)
    if value is None:
        return DEFAULT_POLL_SECONDS
    try:
        poll_seconds = float(value)
    except ValueError as error:
        raise ValueError(
            f"{POLL_SECONDS_VARIABLE} must be a number of seconds, got {value!r}"
        ) from error
    # "nan" and "inf" are floats too; neither is a wait the watcher can make.
    if not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError(f"{POLL_SECONDS_VARIABLE} must be a finite number > 0, got {value!r}")
    return poll_seconds


def settings_from_environment(environment: Mapping[str, str]) -> tuple[Path, float, str]:
    """The state root, the poll period and the commit from the environment.

    Raises:
        ValueError: If the state root is missing or not an absolute path, or the poll period is
            set and is not a finite number > 0.
    """
    state_value = environment.get(STATE_ROOT_VARIABLE, "")
    if state_value == "" or not Path(state_value).is_absolute():
        raise ValueError(f"{STATE_ROOT_VARIABLE} must be an absolute path, got {state_value!r}")
    commit = environment.get(IMAGE_COMMIT_VARIABLE, NOT_AN_IMAGE)
    return Path(state_value), poll_seconds_from(environment), commit


def create_app_from_environment() -> FastAPI:
    """The application with the settings of the process's environment (uvicorn --factory)."""
    state_root, poll_seconds, commit = settings_from_environment(os.environ)
    return create_app(state_root, poll_seconds, commit)
