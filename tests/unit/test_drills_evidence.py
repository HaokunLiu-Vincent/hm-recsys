"""The evidence of a drill (v2-s6-m4): a run's rows, and each alert line with its incident.

The entries, incidents and descriptions have the structure the APIs answered with on 2026-12-18 and
2026-12-22 (m1's failed runs, m3's smoke), with made-up ids and times.
"""

import json
from typing import Any

from hmrec.drills.evidence import (
    ALERT_COLUMNS,
    FAILED_RUN,
    JOINED,
    NO_INCIDENT,
    OPENED,
    RUN_COLUMNS,
    THE_RUN,
    THE_SERVICE,
    alert_rows,
    read_incidents,
    read_lines,
    run_rows,
    sources_of,
)

POLICIES = {"step_failed": "hmrec: a tick stopped", "quality_alert": "hmrec: a quality flag",
            FAILED_RUN: "hmrec: a pipeline run of v2 failed"}  # fmt: skip
STATES = {"11": ("3", "s6m4-drill-3"), "12": ("4", "s6m4-drill-4"), "900": ("1", "s6m4-drill-1")}


def task(name: str, created: str, job: str = "", **metadata: str) -> dict[str, Any]:
    """A task of a run's description; a task that never started has no job and no times."""
    detail: dict[str, Any] = {"taskName": name, "createTime": created, "state": "SUCCEEDED",
                              "execution": {"metadata": metadata}}  # fmt: skip
    if job:
        detail["executorDetail"] = {"customJobDetail": {"job": f"projects/1/customJobs/{job}"}}
        detail["startTime"], detail["endTime"] = created, created
    return detail


def test_a_run_gives_a_row_for_itself_and_one_for_each_task_of_ours() -> None:
    resources = json.dumps({"resources": [{"resourceUri": "https://x/customJobs/77"}]})
    description = {
        "name": "projects/1/locations/r/pipelineJobs/900", "state": "PIPELINE_STATE_FAILED",
        "labels": {"state": "s6m4-drill-2", "vertex-ai-pipelines-run-billing-id": "555",
                   "milestone": "v2-s6-m4"},
        "startTime": "2026-12-23T01:00:00Z", "endTime": "2026-12-23T01:30:00Z",
        "serviceAccount": "never-copied",
        "jobDetail": {"taskDetails": [
            task("900", "2026-12-23T01:00:00Z"),
            task("condition-2", "2026-12-23T01:01:00Z"), task("for-loop-3", "2026-12-23T01:01:00Z"),
            task("o7-decide", "2026-12-23T01:20:00Z", "72", **{"output:decision": "lightgbm"}),
            task("guard", "2026-12-23T01:00:01Z", "71"),
            {**task("o8-publish", "2026-12-23T01:25:00Z", **{"output:gcp_resources": resources}),
             "state": "FAILED"},
            {**task("o6-dcn", "2026-12-23T01:15:00Z"), "state": "NOT_TRIGGERED"},
        ]},
    }  # fmt: skip
    rows = run_rows(description, "2", "run-1")
    assert all(tuple(row) == tuple(sorted(row, key=list(row).index)) for row in rows)
    assert all(set(row) == set(RUN_COLUMNS) for row in rows)
    assert [(row["task"], row["status"], row["decision"], row["job_id"]) for row in rows] == [
        (THE_RUN, "FAILED", "", ""), ("guard", "SUCCEEDED", "", "71"),
        ("o6-dcn", "NOT_TRIGGERED", "", ""), ("o7-decide", "SUCCEEDED", "lightgbm", "72"),
        ("o8-publish", "FAILED", "", "77"),
    ]  # fmt: skip
    # The state's records name the run by its billing id, also where the resource has a name.
    assert {(row["run_id"], row["run"], row["state"]) for row in rows} == {
        ("900", "555", "s6m4-drill-2")
    }
    assert "never-copied" not in str(rows)


def line(kind: str, at: str, job: str, **fields: str) -> dict[str, Any]:
    return {"timestamp": f"2026-12-23T{at}.123456Z", "resource": {"type": "ml_job", "labels": {
            "job_id": job}}, "labels": {"service_account": "never-copied"},
            "jsonPayload": {"hmrec_alert": kind, "note": "a drill", **fields}}  # fmt: skip


def incident(
    policy: str, source: dict[str, str], opened: str, closed: str = "", **labels: str
) -> dict[str, Any]:
    alert: dict[str, Any] = {"openTime": f"2026-12-23T{opened}Z", "resource": {"labels": source},
                             "policy": {"displayName": policy}}  # fmt: skip
    if closed:
        alert["closeTime"] = f"2026-12-23T{closed}Z"
    if labels:
        alert["log"] = {"extractedLabels": labels}
    return alert


def failed_run(at: str, run: str, state: str = "PIPELINE_STATE_FAILED") -> dict[str, Any]:
    resource = {"type": "aiplatform.googleapis.com/PipelineJob", "labels": {"pipeline_job_id": run}}
    return {"timestamp": f"2026-12-23T{at}.5Z", "resource": resource,
            "labels": {"service_account": "never-copied"},
            "jsonPayload": {"state": state, "pipelineJobDisplayName": "s6m4-drill-1-run-1",
                            "error": {"message": " some tasks failed "}}}  # fmt: skip


def test_a_line_opens_an_incident_joins_one_or_has_none() -> None:
    stopped = POLICIES["step_failed"]
    entries = [
        failed_run("03:00:00", "900"),
        failed_run("03:10:00", "900", "PIPELINE_STATE_RUNNING"),
        line("step_failed", "01:00:00", "11", unit="o8-publish", run="drill-3"),
        line("step_failed", "01:00:05", "11"),  # a second line of the same job
        line("step_failed", "01:20:00", "12"),  # while the first incident is still open
        line("step_failed", "02:00:00", "12"),  # nothing is open, and nothing opened
        line("step_failed", "02:30:00", "99"),  # no job of a drill
        line("quality_alert", "01:00:00", "12"),
    ]
    answer = {"alerts": [
        incident(POLICIES[FAILED_RUN], {"pipeline_job_id": "900"}, "03:00:41"),
        incident(stopped, {"job_id": "11"}, "01:00:21", "01:35:00"),
        # An incident of another policy, and an older one of the same job, are nobody's here.
        incident("hmrec: another policy", {"job_id": "12"}, "01:00:30"),
        incident(stopped, {"job_id": "11"}, "00:10:00", "00:40:00"),
    ]}  # fmt: skip
    rows = alert_rows(read_lines(entries), read_incidents(answer), POLICIES, STATES)
    assert all(set(row) == set(ALERT_COLUMNS) for row in rows)
    found = [(row["kind"], row["line_at_utc"][11:19], row["incident"], row["seconds_between"])
             for row in rows]  # fmt: skip
    assert found == [
        ("step_failed", "01:00:00", OPENED, "21"), ("quality_alert", "01:00:00", NO_INCIDENT, ""),
        ("step_failed", "01:00:05", JOINED, ""), ("step_failed", "01:20:00", JOINED, ""),
        ("step_failed", "02:00:00", NO_INCIDENT, ""), (FAILED_RUN, "03:00:00", OPENED, "41"),
    ]  # fmt: skip
    first, last = rows[0], rows[-1]
    assert (first["drill"], first["state"], first["note"]) == ("3", "s6m4-drill-3", "a drill")
    assert first["incident_closed_at_utc"] == "2026-12-23T01:35:00Z"
    assert (last["run"], last["message"], last["note"]) == (
        "s6m4-drill-1-run-1", "some tasks failed", "")  # fmt: skip
    assert "never-copied" not in str(rows)


def test_an_incident_names_the_job_of_its_latest_line_and_still_belongs_to_its_first() -> None:
    # As the API answered for v2-s6-m5's drill 10 (2026-12-24): the run's task failed in job 11 at
    # 03:50:50 and opened an incident at 03:51:22. Another job, 12, failed at 03:55:57 and joined
    # it. Read at 03:54 the incident named job 11, read at 03:57 it named job 12.
    stopped = POLICIES["step_failed"]
    lines = read_lines(
        [line("step_failed", "03:50:50", "11"), line("step_failed", "03:55:57", "12")]
    )

    def found(source: str, **labels: str) -> list[tuple[str, str, str]]:
        answer = {"alerts": [incident(stopped, {"job_id": source}, "03:51:22", **labels)]}
        rows = alert_rows(lines, read_incidents(answer), POLICIES, STATES)
        return [(row["job_id"], row["incident"], row["seconds_between"]) for row in rows]

    first_then_joined = [("11", OPENED, "32"), ("12", JOINED, "")]
    assert found("11", note="a drill") == first_then_joined  # the earlier answer
    assert found("12", note="a drill") == first_then_joined  # the later one, the same rows
    # An incident of another note is not this line's, and without labels nothing is guessed.
    assert found("12", note="another drill") == [("11", NO_INCIDENT, ""), ("12", NO_INCIDENT, "")]
    assert found("12") == [("11", NO_INCIDENT, ""), ("12", NO_INCIDENT, "")]


def test_an_incident_of_a_later_line_is_not_given_to_an_earlier_one() -> None:
    # Job 11's line opened nothing. An hour later job 12's opened an incident, which job 13's line
    # joined: it names 13 by now, and the last line before its opening is 12's.
    stopped = POLICIES["step_failed"]
    entries = [
        line("step_failed", "01:00:00", "11"),
        line("step_failed", "02:00:00", "12"),
        line("step_failed", "02:04:00", "13"),
    ]
    answer = {"alerts": [incident(stopped, {"job_id": "13"}, "02:00:20", note="a drill")]}
    states = {job: ("3", "s6m4-drill-3") for job in ("11", "12", "13")}
    rows = alert_rows(read_lines(entries), read_incidents(answer), POLICIES, states)
    assert [(row["job_id"], row["incident"]) for row in rows] == [
        ("11", NO_INCIDENT), ("12", OPENED), ("13", JOINED)]  # fmt: skip


def test_a_line_of_the_drill_service_stands_without_the_services_name() -> None:
    resource = {"type": "cloud_run_revision", "labels": {"service_name": "a-private-name"}}
    entry = {
        "timestamp": "2026-12-24T01:00:00.5Z", "resource": resource,
        "jsonPayload": {"hmrec_alert": "prediction_set_load_failed", "note": "a drill",
                        "reason": "the pointer cannot be read", "message": "it could not load"},
    }  # fmt: skip
    policies = {"prediction_set_load_failed": "hmrec: the service could not load"}
    answer = {"alerts": [{"policy": {"displayName": "hmrec: the service could not load"},
                          "resource": resource, "openTime": "2026-12-24T01:00:13Z"}]}  # fmt: skip
    states = sources_of("5", "s6m4-drill-5", [], [], ("a-private-name",))
    (row,) = alert_rows(read_lines([entry]), read_incidents(answer), policies, states,
                        ("a-private-name",))  # fmt: skip
    assert (row["job_id"], row["note"], row["incident"]) == (THE_SERVICE, "a drill", OPENED)
    assert row["seconds_between"] == "13" and "private" not in str(row)
