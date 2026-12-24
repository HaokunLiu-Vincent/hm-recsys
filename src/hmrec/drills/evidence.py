"""What a drill left outside its state: its runs, and its alert lines with their incidents.

v2-s6-m4; docs/mlops_v2.md §15.

Two tables, both made from what the cloud's own APIs answer (infra/operate.sh):

    run rows     a pipeline run's description (v2-pipeline-describe <run> json): one row for the run
                 and one for each of its tasks, with the custom job that ran it and, for guard,
                 o4-ready and o7-decide, the answer it gave the pipeline
    alert rows   log entries (v2-log-entries) and incidents (v2-incidents json): one row for each
                 alert line, with the incident of its policy and the seconds between the two

An alert is proved by its line and its incident, not by a console and not by an email (the task of
2026-12-23). The policies' rate limit is five minutes, and an incident stays open for about 35
minutes after its last line: further lines of the same kind, run and note join it. So a line either
OPENED an incident, JOINED one, or has none.

An incident does not say which line opened it. The job it names is that of the LATEST line that
joined it: in v2-s6-m5's drill 10 the incident of the run's task named another job five minutes
later. What stays are the labels its policy took from the line (the note, the run).

A pipeline run's log entries carry the name of the account it ran as: no function here copies a
field that is not named below. This module imports only the standard library.
"""

import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

THE_RUN = "(the run)"  # the `task` of the row of the run itself
THE_SERVICE = "(the drill service)"  # the `job_id` of a line of the drill service, never its name
RUN_COLUMNS = ("drill", "state", "run_name", "run_id", "run", "task", "status", "decision",
               "started_at_utc", "ended_at_utc", "job_id")  # fmt: skip
ALERT_COLUMNS = ("drill", "state", "kind", "line_at_utc", "note", "job_id", "run", "unit", "anchor",
                 "attempt", "signal", "value", "message", "policy", "incident",
                 "incident_opened_at_utc", "seconds_between", "incident_closed_at_utc")  # fmt: skip
ALERT_FIELD = "hmrec_alert"
FAILED_RUN = "failed_run"
OPENED, JOINED, NO_INCIDENT = "opened", "joined an open one", "none"
RUN_RESOURCE = "aiplatform.googleapis.com/PipelineJob"
BILLING_LABEL = "vertex-ai-pipelines-run-billing-id"
DAG_TASKS = ("condition-", "for-loop-")  # kfp's own nodes: no job of ours


# ---------------------------------------------------------------- a pipeline run


def last_part(name: str) -> str:
    """The id at the end of a resource name."""
    return name.rsplit("/", 1)[-1]


def job_of_task(task: Mapping[str, Any]) -> str:
    """The id of the custom job that ran a task; "" if none was created."""
    job = task.get("executorDetail", {}).get("customJobDetail", {}).get("job", "")
    if job:
        return last_part(job)
    resources = task.get("execution", {}).get("metadata", {}).get("output:gcp_resources", "")
    if not resources:
        return ""
    (resource,) = json.loads(resources)["resources"]
    return last_part(resource["resourceUri"])


def run_rows(description: Mapping[str, Any], drill: str, run_name: str) -> list[dict[str, str]]:
    """One row for the run, then one for each of our tasks, in the order they were created.

    Args:
        description: The API's answer for the run.
        drill: The drill's key in configs/v2/drills.yaml.
        run_name: The run's name there, e.g. "run-1".

    Returns:
        Rows of RUN_COLUMNS. `run` is the id the state's own records name; a task that never got a
        custom job has an empty job_id.
    """
    run_id, labels = last_part(description["name"]), description["labels"]
    common = {"drill": drill, "state": labels["state"], "run_name": run_name, "run_id": run_id,
              "run": labels[BILLING_LABEL]}  # fmt: skip
    rows = [{
        **common, "task": THE_RUN, "decision": "", "job_id": "",
        "status": description["state"].removeprefix("PIPELINE_STATE_"),
        "started_at_utc": description.get("startTime", ""),
        "ended_at_utc": description.get("endTime", ""),
    }]  # fmt: skip
    tasks = [
        task
        for task in description.get("jobDetail", {}).get("taskDetails", [])
        if task["taskName"] != run_id and not task["taskName"].startswith(DAG_TASKS)
    ]
    for task in sorted(tasks, key=lambda one: (one.get("createTime", ""), one["taskName"])):
        metadata = task.get("execution", {}).get("metadata", {})
        rows.append({
            **common, "task": task["taskName"], "status": task.get("state", ""),
            "decision": str(metadata.get("output:decision", "")),
            "started_at_utc": task.get("startTime", ""), "ended_at_utc": task.get("endTime", ""),
            "job_id": job_of_task(task),
        })  # fmt: skip
    return [{column: row[column] for column in RUN_COLUMNS} for row in rows]


# ---------------------------------------------------------------- the alert lines and incidents


@dataclass(frozen=True)
class Line:
    """One log entry that an alert policy matches."""

    kind: str
    at: str  # the entry's timestamp, as the API gives it
    source: str  # the custom job, the pipeline run or the service that wrote it
    fields: Mapping[str, str]


@dataclass(frozen=True)
class Incident:
    """One incident of an alert policy.

    source: the job, run or service of the latest line that joined it, not always of the first.
    labels: what the policy took from its lines (note, run); the same as long as it is open.
    """

    policy: str
    source: str
    opened: str
    closed: str  # "" while it is open
    labels: Mapping[str, str] = field(default_factory=dict)


def seconds(moment: str) -> datetime:
    """A time of the APIs ("2026-12-18T16:46:42Z", with or without a fraction) to the second."""
    return datetime.fromisoformat(moment[:19] + "+00:00")


def source_of(resource: Mapping[str, Any]) -> str:
    """The job, run or service a log entry or an incident belongs to."""
    labels = resource.get("labels", {})
    for name in ("job_id", "pipeline_job_id", "service_name"):
        if labels.get(name):
            return str(labels[name])
    return ""


def read_lines(entries: Iterable[Mapping[str, Any]]) -> list[Line]:
    """The alert lines and the failed runs' own entries among log entries, oldest first."""
    lines = []
    for entry in entries:
        payload = entry.get("jsonPayload", {})
        source = source_of(entry["resource"])
        if ALERT_FIELD in payload:
            fields = {name: str(payload[name]) for name in ("note", "run", "unit", "anchor",
                      "attempt", "signal", "value", "message") if name in payload}  # fmt: skip
            lines.append(Line(str(payload[ALERT_FIELD]), entry["timestamp"], source, fields))
        elif (entry["resource"].get("type") == RUN_RESOURCE
              and payload.get("state") == "PIPELINE_STATE_FAILED"):  # fmt: skip
            message = str(payload.get("error", {}).get("message", "")).strip()
            fields = {"run": str(payload.get("pipelineJobDisplayName", "")), "message": message}
            lines.append(Line(FAILED_RUN, entry["timestamp"], source, fields))
    return sorted(lines, key=lambda line: line.at)


def read_incidents(answer: Mapping[str, Any]) -> list[Incident]:
    """The incidents of the Monitoring API's answer, in the order they opened."""
    incidents = [
        Incident(
            policy=alert.get("policy", {}).get("displayName", ""),
            source=source_of(alert.get("resource", {})),
            opened=alert["openTime"],
            closed=alert.get("closeTime", ""),
            labels=alert.get("log", {}).get("extractedLabels", {}),
        )
        for alert in answer.get("alerts", [])
    ]
    return sorted(incidents, key=lambda incident: incident.opened)


def opened_by_another(
    incident: Incident, lines: Sequence[Line], policies: Mapping[str, str]
) -> Line | None:
    """The line that opened an incident which now names the job of a later line, if it does.

    That is so when the job it names wrote no line up to its opening. The opener is then the last
    line before the opening that has the incident's labels.

    Args:
        incident: One incident.
        lines: Every line of the time, oldest first.
        policies: Alert kind -> the display name of the policy that watches it.

    Returns:
        The line; None if the incident names its opener's own job, has no labels, or no line fits.
    """
    before = [line for line in lines
              if policies.get(line.kind) == incident.policy
              and seconds(line.at) <= seconds(incident.opened)]  # fmt: skip
    if not incident.labels or any(line.source == incident.source for line in before):
        return None
    fitting = [line for line in before
               if all(line.fields.get(name, "") == value
                      for name, value in incident.labels.items())]  # fmt: skip
    return fitting[-1] if fitting else None


def match(lines: Sequence[Line], incidents: Sequence[Incident], policies: Mapping[str, str]
          ) -> list[tuple[Line, str, Incident | None]]:  # fmt: skip
    """Each line with what became of it: it opened an incident, joined one, or has none.

    An incident belongs to the first line of its policy and its source that is not later than it. If
    it names the job of a later line by now, it belongs to the line of opened_by_another. A line
    joins an incident of its policy that was open when it came, or that an earlier line of the same
    source opened.
    """
    openers = [opened_by_another(one, lines, policies) for one in incidents]
    taken: set[int] = set()
    result: list[tuple[Line, str, Incident | None]] = []
    for line in lines:
        mine = [(number, one) for number, one in enumerate(incidents)
                if one.policy == policies.get(line.kind)]  # fmt: skip
        opened = [
            (number, one)
            for number, one in mine
            if number not in taken
            and (one.source == line.source or openers[number] is line)
            and seconds(one.opened) >= seconds(line.at)
        ]
        if opened:
            number, incident = opened[0]
            taken.add(number)
            result.append((line, OPENED, incident))
            continue
        joined = [
            one
            for number, one in mine
            if number in taken
            and (one.source == line.source or seconds(one.opened) <= seconds(line.at))
            and (not one.closed or seconds(line.at) <= seconds(one.closed))
        ]
        result.append((line, JOINED, joined[-1]) if joined else (line, NO_INCIDENT, None))
    return result


def sources_of(
    drill: str,
    state: str,
    jobs: Sequence[Mapping[str, str]],
    runs: Sequence[Mapping[str, str]],
    services: Sequence[str] = (),
) -> dict[str, tuple[str, str]]:
    """Everything that may have written a line of one drill: its jobs, runs and services.

    Args:
        drill: The drill's key.
        state: Its state's name.
        jobs: The rows of m4's jobs.csv (the job and the state it ran on).
        runs: The rows of runs.csv (RUN_COLUMNS).
        services: The names of the services that serve the state (drill 5's); no table holds one.
    """
    names = [row["job_id"] for row in jobs if row["state_root"].split("/")[-1] == state]
    mine = [row for row in runs if row["state"] == state]
    names += [row["job_id"] for row in mine] + [row["run_id"] for row in mine]
    return {name: (drill, state) for name in (*names, *services) if name}


def alert_rows(
    lines: Sequence[Line],
    incidents: Sequence[Incident],
    policies: Mapping[str, str],
    states: Mapping[str, tuple[str, str]],
    services: Collection[str] = (),
) -> list[dict[str, str]]:
    """One row for each line of a drill's job, run or service, with its incident.

    Args:
        lines: The log entries of the time of the drills (read_lines).
        incidents: The incidents of the same time (read_incidents).
        policies: Alert kind -> the display name of the policy that watches it.
        states: Job id, run id or service name -> (the drill's key, its state).
        services: Which of them are services: their lines stand under THE_SERVICE, not a name.

    Returns:
        Rows of ALERT_COLUMNS, oldest first. A line of something else than a drill is left out.
    """
    rows = []
    for line, outcome, incident in match(lines, incidents, policies):
        if line.source not in states:
            continue
        drill, state = states[line.source]
        opened = incident.opened if incident else ""
        between = seconds(opened) - seconds(line.at) if outcome == OPENED else timedelta(0)
        rows.append({
            **dict.fromkeys(ALERT_COLUMNS, ""), **line.fields, "drill": drill, "state": state,
            "kind": line.kind, "line_at_utc": line.at,
            "job_id": THE_SERVICE if line.source in services else line.source,
            "policy": policies.get(line.kind, ""), "incident": outcome,
            "incident_opened_at_utc": opened,
            "seconds_between": str(int(between.total_seconds())) if outcome == OPENED else "",
            "incident_closed_at_utc": incident.closed if incident else "",
        })  # fmt: skip
    return rows
