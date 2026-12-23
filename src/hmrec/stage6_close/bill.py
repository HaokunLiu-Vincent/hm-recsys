"""Stage 6's computed cost against the bill (v2-s6-m4, the user's decision 6 of 2026-12-23).

The export is the billing report of stage 6's days, grouped by SKU, as on 2026-12-17; it stays
outside the repository and only aggregated rows leave it. hmrec.stage5_close reads it and compares
it (its functions, unchanged); this module adds what stage 6 needs:

    days    the report counts a day from midnight to midnight of Pacific time (UTC-8 in winter;
            https://docs.cloud.google.com/billing/docs/how-to/reports). The export's rows carry no
            date, so billing_days.csv gives the machine hours of stage 6's jobs up to the end of
            each day: the last day the export holds completely is the last one whose hours the
            billed usage reaches.
    span    a task of a pipeline waits for its machine. Whether that wait is billed is what the
            bill settles (docs/mlops_v2.md §17.6), so the hours are counted twice: from a job's
            start to its end (what every computed cost of v2 uses), and from its creation.
    runs    the fee of a pipeline run is not a machine's: a category of its own.
    storage what the bucket and the registry cost a day now: the billed price of a GiB-month, and
            the GiB held (the bucket's as listed; the registry's average of the period, because
            images share layers and the listed sizes count them more than once).

This module imports neither polars, torch nor lightgbm.
"""

from calendar import monthrange
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone

from hmrec.stage5_close.billing import SkuRow, sku_named

DAYS_COLUMNS = ("day_pacific", "jobs", "c4_hours_from_start", "c4_hours_from_creation",
                "n1_hours_from_start", "n1_hours_from_creation", "runs",
                "computed_usd")  # fmt: skip
INCLUDED_COLUMNS = ("label", "milestone", "kind", "machine_type", "seconds_in_the_period",
                    "of_seconds", "cost_usd")  # fmt: skip
STORAGE_COLUMNS = ("what", "billed_gib_month", "days", "average_gib", "gib_now", "gib_now_is",
                   "cost_per_gib_month", "currency", "cost_a_day", "usd_a_day")  # fmt: skip
BUCKET_SKU, REGISTRY_SKU = "Standard Storage US Regional", "Artifact Registry Storage"
# Winter time in the United States: stage 6 runs in December and January.
PACIFIC = timezone(timedelta(hours=-8))
RUN = "pipeline-run"
SPANS = {"start to end": "started_at_utc", "creation to end": "created_at_utc"}
C4, N1 = "c4-highcpu-16", "n1-standard-8"


def day_start(day: date) -> datetime:
    """The first moment of a day of the billing report."""
    return datetime(day.year, day.month, day.day, tzinfo=PACIFIC)


def seconds_inside(row: Mapping[str, str], first: date, last: date, span: str) -> float:
    """The seconds of a job's span that lie in the days first ... last (both included).

    Raises:
        ValueError: If the job has no end (it never ran, or it still runs).
    """
    begins, ends = row[SPANS[span]] or row["created_at_utc"], row["finished_at_utc"]
    if not ends:
        raise ValueError(f"the job {row['label']} has no end")
    low = max(datetime.fromisoformat(begins), day_start(first))
    high = min(datetime.fromisoformat(ends), day_start(last + timedelta(days=1)))
    return max((high - low).total_seconds(), 0.0)


def jobs_inside(rows: Sequence[Mapping[str, str]], first: date, last: date,
                span: str) -> list[dict[str, str]]:  # fmt: skip
    """The machine jobs with time in the period, their run time and cost cut to it.

    A run's own row is left out: its tasks are the jobs. The cost is the job's rate times the
    seconds inside, whatever the span.
    """
    found = []
    for row in rows:
        if row["kind"] == RUN:
            continue
        seconds = seconds_inside(row, first, last, span)
        if seconds > 0.0:
            cost = seconds / 3600.0 * float(row["usd_per_hour"])
            found.append({**row, "wall_seconds": repr(seconds), "cost_usd": repr(cost)})
    return found


def runs_inside(rows: Sequence[Mapping[str, str]], first: date, last: date) -> list[dict[str, str]]:
    """The pipeline runs that ended in the period (a run's fee is one charge)."""
    return [dict(row) for row in rows if row["kind"] == RUN and row["finished_at_utc"]
            and day_start(first) <= datetime.fromisoformat(row["finished_at_utc"])
            < day_start(last + timedelta(days=1))]  # fmt: skip


def machine_hours(rows: Sequence[Mapping[str, str]], machine: str) -> float:
    """The hours of the jobs of one machine type."""
    seconds = sum(float(row["wall_seconds"]) for row in rows if row["machine_type"] == machine)
    return seconds / 3600.0


def day_rows(rows: Sequence[Mapping[str, str]], first: date,
             last: date) -> list[dict[str, str]]:  # fmt: skip
    """billing_days.csv: the jobs' hours from the first day to the end of each day up to `last`."""
    found, day = [], first
    while day <= last:
        started = jobs_inside(rows, first, day, "start to end")
        created = jobs_inside(rows, first, day, "creation to end")
        runs = runs_inside(rows, first, day)
        cost = sum(float(row["cost_usd"]) for row in [*started, *runs])
        found.append({
            "day_pacific": day.isoformat(), "jobs": str(len(started)),
            "c4_hours_from_start": repr(round(machine_hours(started, C4), 6)),
            "c4_hours_from_creation": repr(round(machine_hours(created, C4), 6)),
            "n1_hours_from_start": repr(round(machine_hours(started, N1), 6)),
            "n1_hours_from_creation": repr(round(machine_hours(created, N1), 6)),
            "runs": str(len(runs)), "computed_usd": repr(round(cost, 4)),
        })  # fmt: skip
        day += timedelta(days=1)
    return found


def included_rows(rows: Sequence[Mapping[str, str]], first: date, last: date,
                  milestone: str) -> list[dict[str, str]]:  # fmt: skip
    """billing_included.csv: a milestone's jobs and runs with time in the period."""
    inside = [*jobs_inside(rows, first, last, "start to end"), *runs_inside(rows, first, last)]
    whole = {(row["label"], row["job_id"]): row["wall_seconds"] for row in rows}
    return [
        {"label": row["label"], "milestone": row["milestone"], "kind": row["kind"],
         "machine_type": row["machine_type"], "seconds_in_the_period": row["wall_seconds"],
         "of_seconds": whole[row["label"], row["job_id"]], "cost_usd": row["cost_usd"]}
        for row in inside if row["milestone"] == milestone
    ]  # fmt: skip


def storage_row(what: str, sku: SkuRow, gib_now: float | None, first: date, last: date,
                rate: float, currency: str) -> dict[str, str]:  # fmt: skip
    """A row of billing_storage.csv.

    A billed GiB-month is a GiB held for the hours of the calendar month (744 in December: the
    boot disks of the first export, results/v2_s5_m4/billing_hours.csv), so the average held is
    the usage times the month's days over the period's days.

    Args:
        what: The bucket's or the registry's name in the table.
        sku: Its storage SKU over the period.
        gib_now: The GiB it holds now, or None where only the period's average is known.
        first: The period's first day.
        last: The period's last day.
        rate: The billing currency per USD.
        currency: The billing currency.
    """
    days, month = (last - first).days + 1, monthrange(last.year, last.month)[1]
    average = sku.usage * month / days
    held = average if gib_now is None else gib_now
    price = sku.cost / sku.usage
    a_day = held * price / month
    return {
        "what": what, "billed_gib_month": repr(round(sku.usage, 6)), "days": str(days),
        "average_gib": repr(round(average, 3)), "gib_now": repr(round(held, 3)),
        "gib_now_is": "the period's average" if gib_now is None else "listed",
        "cost_per_gib_month": repr(round(price, 6)), "currency": currency,
        "cost_a_day": repr(round(a_day, 4)), "usd_a_day": repr(round(a_day / rate, 4)),
    }  # fmt: skip


def storage_rows(skus: Sequence[SkuRow], bucket_gib: float, first: date, last: date,
                 rate: float, currency: str) -> list[dict[str, str]]:  # fmt: skip
    """billing_storage.csv: the v2 bucket, both buckets (the bill adds v1's to it), the registry."""
    bucket, registry = sku_named(skus, BUCKET_SKU), sku_named(skus, REGISTRY_SKU)
    return [
        storage_row("the v2 bucket at the billed price", bucket, bucket_gib, first, last, rate,
                    currency),
        storage_row("both buckets, the period's average", bucket, None, first, last, rate,
                    currency),
        storage_row("the image registry, the period's average", registry, None, first, last, rate,
                    currency),
    ]  # fmt: skip
