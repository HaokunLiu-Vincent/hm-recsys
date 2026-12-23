"""What exists in the cloud beside the bucket and the images (v2-s6-m4).

`infra/operate.sh v2-cloud-resources` writes the answers of six read-only questions into a folder
(services, jobs, scheduler, policies, schedules, tables) and this module makes a row of each thing
in them: a service or a job of Cloud Run by its ROLE (its name is the project's), v1's scheduler
job, an alert policy by its title, a schedule of the pipelines, a BigQuery table.

This module imports neither polars, torch nor lightgbm.
"""

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RESOURCE_COLUMNS = ("kind", "name", "state", "created_at_utc", "detail")
SERVICE, JOB = "Cloud Run service", "Cloud Run job"
SCHEDULER, POLICY = "Cloud Scheduler job", "alert policy"
SCHEDULE, TABLE = "pipeline schedule", "BigQuery table"
SCALING = "autoscaling.knative.dev/"
NO_ROLE = "not one of the project's known names"


def answer(folder: Path, name: str) -> Any:
    """One of the six answers; gcloud answers an empty list with an empty file."""
    text = (folder / name).read_text(encoding="utf-8").strip()
    return json.loads(text, strict=False) if text else []


def digest_of(image: str) -> str:
    """The digest of an image's address, without the address (it holds the project's name)."""
    return image.split("@", 1)[1] if "@" in image else "no digest"


def service_row(service: Mapping[str, Any], roles: Mapping[str, str]) -> dict[str, str]:
    """A service: its role, whether it is ready, its image and its instances."""
    template = service["spec"]["template"]
    notes = template["metadata"].get("annotations", {})
    ready = [one["status"] for one in service.get("status", {}).get("conditions", [])
             if one["type"] == "Ready"]  # fmt: skip
    instances = f"at least {notes.get(SCALING + 'minScale', '0')} and at most "
    return {
        "kind": SERVICE, "name": roles.get(service["metadata"]["name"], NO_ROLE),
        "state": "ready" if ready == ["True"] else "not ready",
        "created_at_utc": service["metadata"]["creationTimestamp"],
        "detail": f"{digest_of(template['spec']['containers'][0]['image'])}; {instances}"
                  f"{notes.get(SCALING + 'maxScale', 'unlimited')} instances",
    }  # fmt: skip


def job_row(job: Mapping[str, Any], roles: Mapping[str, str]) -> dict[str, str]:
    """A job of Cloud Run: its role and its image."""
    container = job["spec"]["template"]["spec"]["template"]["spec"]["containers"][0]
    return {"kind": JOB, "name": roles.get(job["metadata"]["name"], NO_ROLE), "state": "",
            "created_at_utc": job["metadata"]["creationTimestamp"],
            "detail": digest_of(container["image"])}  # fmt: skip


def policy_row(policy: Mapping[str, Any]) -> dict[str, str]:
    """An alert policy: its title, whether it is enabled, and how many channels it writes to."""
    return {"kind": POLICY, "name": policy["displayName"],
            "state": "enabled" if policy.get("enabled") else "disabled",
            "created_at_utc": policy.get("creationRecord", {}).get("mutateTime", ""),
            "detail": f"{len(policy.get('notificationChannels', []))} channel"}  # fmt: skip


def table_row(table: Mapping[str, Any]) -> dict[str, str]:
    """A BigQuery table: its name and its type (an external one stores nothing)."""
    created = datetime.fromtimestamp(int(table["creationTime"]) / 1000, UTC)
    return {"kind": TABLE, "name": table["tableReference"]["tableId"], "state": "",
            "created_at_utc": created.isoformat(timespec="seconds"),
            "detail": table["type"].lower()}  # fmt: skip


def resource_rows(folder: Path, roles: Mapping[str, str]) -> list[dict[str, str]]:
    """One row per thing the six answers name, in the order of the kinds above.

    Args:
        folder: The folder with the answers.
        roles: The name of a service or a job -> its role.
    """
    rows = [service_row(one, roles) for one in answer(folder, "services")]
    rows.extend(job_row(one, roles) for one in answer(folder, "jobs"))
    rows.extend({
        "kind": SCHEDULER, "name": "v1's weekly tick", "state": one["state"].lower(),
        "created_at_utc": "", "detail": f"{one['schedule']} ({one.get('timeZone', '')})",
    } for one in answer(folder, "scheduler"))  # fmt: skip
    rows.extend(policy_row(one) for one in answer(folder, "policies").get("alertPolicies", []))
    rows.extend({
        "kind": SCHEDULE, "name": one.get("displayName", ""),
        "state": one.get("state", "").lower(), "created_at_utc": one.get("createTime", ""),
        "detail": one.get("cron", ""),
    } for one in answer(folder, "schedules").get("schedules", []))  # fmt: skip
    rows.extend(table_row(one) for one in answer(folder, "tables").get("tables", []))
    return rows


def running_images(rows: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Digest -> the service or the job that runs it."""
    running: dict[str, str] = {}
    for row in rows:
        digest = row["detail"].split(";")[0]
        if row["kind"] in (SERVICE, JOB) and digest.startswith("sha256:"):
            running[digest] = " and ".join(filter(None, (running.get(digest), row["name"])))
    return running
