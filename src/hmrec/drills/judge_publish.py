"""The judges of the drills that run ONE task on a finished tick's copy (v2-s6-m4).

Drills 3, 4 and 9a run o8-publish on the smoke's K tick with one thing wrong; the release must be
refused by the one check that watches it. The tick_cost check runs o8-publish too, on tries that
were made up; its release must be published all the same. Drill 6 runs c2-evaluate on a made-up
history.
"""

from hmrec.drills.case import (
    K_WORK,
    POINTER,
    SMOKES_OWN_FLAG,
    Case,
    Outcome,
    changed_objects,
    failed_checks,
    incidents_row,
    keys_like,
    lines_row,
    pointer_names,
    raised_rows,
    read_record,
    read_table,
    release_checks,
    untouched_row,
)
from hmrec.drills.preview import guard_answer
from hmrec.tick_v2.alerts import TICK_COST
from hmrec.tick_v2.settings import BUYERS, FULL_CUSTOMER

PUBLISH = "o8-publish"
EVALUATE = "c2-evaluate"
COST_SO_FAR = "tick_usd_so_far"  # hmrec.tick_v2.signals.cost_signals
# The tables a try or a publish adds rows to; the pointer and its moves are not among them.
PUBLISH_TABLES = ("results/monitoring.csv", "results/release_checks.csv")


def refused(case: Case) -> dict[str, Outcome]:
    """Drills 3, 4 and 9a: the refusal, and that nothing else happened."""
    release, expected = case.settings.control.release, str(case.drill.raw["refused_by"])
    before, after = case.listing("before"), case.listing("after")
    checks = release_checks(case, release)
    failed = failed_checks(checks)
    refusal = read_record(case.path(f"{case.attempt_folder}/refused.json"))["failed"]
    published = keys_like(after, f"releases/{release}/*")
    answer = guard_answer(case.tick, case.name, case.path(""), case.settings.images)
    tries = [row for row in case.unit_rows() if (row["anchor"], row["unit"]) == (
        case.anchor, PUBLISH)]  # fmt: skip
    kept = sorted(path.name for path in case.path(f"{case.attempt_folder}/.failed").glob("*.json"))
    task_record = f"{case.attempt_folder}/{PUBLISH}/task.json" in after
    return {
        "refused_by": Outcome(
            f"{len(checks)} checks; failed: {failed} ({checks[expected]['detail'][:300]}); "
            f"refused.json: {refusal}", failed == refusal == [expected]),
        "pointer": Outcome(
            f"md5 {before[POINTER].md5} before, {after[POINTER].md5} after; it names "
            f"{read_record(case.path(POINTER))['release']}",
            before[POINTER] == after[POINTER]
            and read_record(case.path(POINTER))["release"] == case.settings.control.previous),
        "no_release": Outcome(f"objects below releases/{release}/: {published}", not published),
        "closed": Outcome(f"guard: {answer.plan.decision()}",
                          answer.plan.opened and answer.plan.attempt == 2),
        "failed_try": Outcome(
            f"tries: {[row['status'] for row in tries]}; records of failed tries: {len(kept)}; a "
            f"task record: {task_record}",
            [row["status"] for row in tries] == ["failed"] and len(kept) == 1
            and kept[0].startswith(f"{PUBLISH}.") and not task_record),
        "lines": lines_row(case, ("publish_refused", "step_failed"), also=(SMOKES_OWN_FLAG,)),
        "incidents": incidents_row(case, ("publish_refused",)),
        "untouched": untouched_row(case, grown=PUBLISH_TABLES),
    }  # fmt: skip


def cost_so_far(rows: list[dict[str, str]], anchor: str) -> dict[str, str]:
    """The row of an anchor's cost signal in a monitoring table."""
    (row,) = [row for row in rows if (row["anchor"], row["signal"]) == (anchor, COST_SO_FAR)]
    return row


def dear(case: Case) -> dict[str, Outcome]:
    """The tick_cost check: the rule, the line and the policy, on two tries that never ran."""
    control, release = case.settings.control, case.settings.control.release
    mine = cost_so_far(raised_rows(case, FULL_CUSTOMER)[0], case.anchor)
    smoke = cost_so_far(read_table(case.control("results/monitoring.csv", control.pipeline)),
                        case.anchor)  # fmt: skip
    listed = case.tick.state(case.name).customers
    worst = float(case.tick.raw["plan"]["lists"][listed]["usd"]["K"]["worst"])
    made = case.drill.raw["made_up_tries"]
    made_up = [row["unit"] for row in case.unit_rows() if row["run"] == made["run"]]
    tries = [row["status"] for row in case.unit_rows()
             if (row["anchor"], row["unit"]) == (case.anchor, PUBLISH)]  # fmt: skip
    checks = release_checks(case, release)
    state = read_record(case.path(f"releases/{release}/manifest.json"))["state"]
    named = pointer_names(case, release)
    return {
        "cost": Outcome(
            f"{float(mine['value']):.4f} USD with the made-up tries of {sorted(made_up)}, the "
            f"smoke's {float(smoke['value']):.4f}, the worst case {worst:g}; raised: "
            f"{mine['raised']}",
            sorted(made_up) == sorted(made["units"]) and float(mine["value"]) > worst
            and mine["raised"].startswith(f"alert {TICK_COST}")),
        "lines": lines_row(case, (TICK_COST,), also=(SMOKES_OWN_FLAG,)),
        "incidents": incidents_row(case, (TICK_COST,)),
        "published": Outcome(
            f"{release}: {state}; {len(checks)} checks, failed: {failed_checks(checks)}; the "
            f"pointer names it: {named}; tries of o8-publish: {tries}",
            state == "rehearsal" and bool(checks) and not failed_checks(checks) and named
            and tries == ["done"]),
    }  # fmt: skip


def quality(case: Case) -> dict[str, Outcome]:
    """Drill 6: one alert from a made-up history, and a tick step that finished all the same."""
    signal = str(case.drill.raw["doctored_history"]["signal"])
    rows, raised = raised_rows(case, BUYERS)
    mine = [row for row in raised if row["signal"] == signal]
    others = [f"{row['signal']}: {row['raised']}" for row in raised if row["signal"] != signal]
    smoke = {row["signal"]: row["value"] for row in read_table(
        case.control("results/monitoring.csv", case.settings.control.pipeline))
        if (row["anchor"], row["mode"]) == (case.anchor, BUYERS)}  # fmt: skip
    values = {row["signal"]: row["value"] for row in rows}
    different = sorted(name for name in {*smoke, *values} if smoke.get(name) != values.get(name))
    before, after = case.listing("before", K_WORK), case.listing("after", K_WORK)
    pattern = "results/label_access*"
    tables, now = keys_like(before, pattern), keys_like(after, pattern)
    read = [
        *changed_objects({key: before[key] for key in tables}, after),
        *(set(now) - set(tables)),
    ]
    tries = [row["status"] for row in case.unit_rows()
             if (row["anchor"], row["unit"]) == (case.anchor, EVALUATE)]  # fmt: skip
    record = case.path(f"{case.attempt_folder}/{EVALUATE}/task.json").exists()
    return {
        "alert_row": Outcome(
            f"{signal}: {[row['raised'] for row in mine]}",
            len(mine) == 1 and mine[0]["raised"].startswith(
                "alert quality_alert: raised in 3 consecutive weeks")),
        "only_one": Outcome(f"{len(rows)} labelled rows; others raised: {others}", not others),
        "same_values": Outcome(
            f"{len(values)} values, {len(smoke)} of the smoke; different: {different}",
            bool(values) and not different),
        "no_label": Outcome(f"{len(tables)} label-access tables; changed or new: {read}", not read),
        "finished": Outcome(f"tries: {tries}; a task record: {record}",
                            tries == ["done"] and record),
        "lines": lines_row(case, ("quality_alert",)),
        "incidents": incidents_row(case, ("quality_alert",)),
    }  # fmt: skip
