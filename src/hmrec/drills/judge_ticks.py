"""The judges of the drills that run a tick (v2-s6-m4): 1, 2, 2b, 8 and 9b.

What a CPU computed is compared by the committed folders' records (file name -> sha256): two
undisturbed runs of one week give the same files, on the smoke's K week and on T4 (docs/mlops_v2.md
§15), so equal sha256 is the rule and needs no job. What a GPU trained may differ, and is reported.
"""

from collections.abc import Mapping, Sequence

from hmrec.drills.case import (
    K_WORK,
    POINTER,
    SMOKES_OWN_FLAG,
    Case,
    Outcome,
    failed_checks,
    incidents_row,
    keys_like,
    lines_row,
    pointer_names,
    raised_rows,
    read_record,
    read_table,
    release_checks,
    run_failed,
)
from hmrec.drills.evidence import FAILED_RUN, THE_RUN
from hmrec.drills.scan import SCAN_TABLE, TOLERANCE, chosen_row, far_out
from hmrec.tick_v2.settings import FULL_CUSTOMER, file_sha256

T4_ANCHOR = "2020-09-16"
T4_WORK = "-20200916-a1"
INGEST = "c1-ingest"
CLOSE_TASKS = ("c1-ingest", "c2-evaluate", "c3-samples", "c4-chain-r12", "c4-chain-r6")
ARM, ALONE = "final_test/top12-lightgbm", "final_test/top12-lightgbm-alone"
GPU_FOLDERS = ("final_test/dcn_scores", "final_test/top12-dcnv2", "final_test/top12-blend")
R12_SIGNALS = ("item_cosine:r12", "neighbour_overlap:r12", "update_loss:r12", "psi:seq_dot")


def equal_folders(pairs: Mapping[str, tuple[dict[str, str], dict[str, str]]]) -> Outcome:
    """Committed folders, each against its reference, by the sha256 of every file."""
    different = [name for name, (mine, theirs) in pairs.items() if mine != theirs]
    count = sum(len(mine) for mine, _ in pairs.values())
    return Outcome(f"{len(pairs)} folders, {count} files; different: {different}",
                   bool(pairs) and not different)  # fmt: skip


def equal_files(mine: Mapping[str, str], theirs: Mapping[str, str]) -> str:
    """How many files are equal, for a folder that is only reported."""
    same = sum(theirs.get(name) == sha256 for name, sha256 in mine.items())
    return f"{same} of {len(theirs)} files equal"


def decisions(case: Case, anchor: str) -> list[str]:
    """The decisions of guard at an anchor, oldest first (results/ticks.csv)."""
    return [row["decision"] for row in case.table("ticks.csv") if row["anchor"] == anchor]


# ---------------------------------------------------------------- drill 1: a failing step


def failing_step(case: Case) -> dict[str, Outcome]:
    """Drill 1: the input check stops the tick; the same attempt goes on with the real inputs."""
    first, second = case.run("run-1"), case.run("run-2")
    ran = [task for task, row in first.items() if row["job_id"]]
    folder = f"weeks/{T4_ANCHOR}/a1"
    records = sorted(case.path(f"{folder}/.failed").glob(f"{INGEST}.*.json"))
    errors = [read_record(path)["error"] for path in records]
    both = ("input check failed", "of the 4 weeks' mean", "or last (0) day")
    kept = [key for key in case.listing("run-1") if key == f"{folder}/{INGEST}/task.json"]
    kept += [key for key in case.listing("run-1", T4_WORK) if key.startswith("inputs/")]
    tries = [row["status"] for row in case.unit_rows() if row["unit"] == INGEST]
    said = decisions(case, T4_ANCHOR)
    inputs = [read_record(path)["transactions"] for path in (
        case.path("inputs/inputs.json", T4_WORK),
        case.control("inputs/inputs.json", case.settings.control.t4_work))]  # fmt: skip
    ended = "; ".join(f"{task} {row['status']}" for task, row in second.items() if row["job_id"])
    resumed_at = second[THE_RUN]["started_at_utc"]
    late = [row["kind"] for row in case.alerts() if row["line_at_utc"] > resumed_at]
    return {
        "failed": Outcome(f"{first[THE_RUN]['status']}; ran: {ran}; c1-ingest "
                          f"{first[INGEST]['status']}",
                          (first[THE_RUN]["status"], first[INGEST]["status"], ran)
                          == ("FAILED", "FAILED", ["guard", INGEST])),
        "check": Outcome(f"{errors}", len(errors) == 1 and all(part in errors[0] for part in both)),
        "lines": lines_row(case, ("input_check_failed", "step_failed"), until=resumed_at),
        "incidents": incidents_row(case, ("input_check_failed", "step_failed", FAILED_RUN)),
        "nothing_kept": Outcome(f"after the first run: {kept}", not kept),
        "resumed": Outcome(f"guard: {said}; tries of c1-ingest: {tries}",
                           len(said) == 2 and "opened attempt 1" in said[0]
                           and "continues attempt 1" in said[1] and tries == ["failed", "done"]),
        "same_inputs": Outcome(f"{inputs[0]['rows']} rows, sha256 {inputs[0]['sha256'][:12]}; "
                               f"the smoke's {inputs[1]['rows']}, {inputs[1]['sha256'][:12]}",
                               inputs[0] == inputs[1]),
        "cancelled": Outcome(f"the run {second[THE_RUN]['status']}; {ended}; entries after it "
                             f"started: {late}", None),
    }  # fmt: skip


# ---------------------------------------------------------------- drills 2 and 2b: no DCNv2


def degraded(case: Case) -> dict[str, Outcome]:
    """Drill 2, both forms: the release of a K week whose DCNv2 arm failed."""
    release = case.settings.control.release
    task = str(case.drill.raw["fails"])
    status, failed = run_failed(case, "run-1")
    decision = case.run("run-1")["o7-decide"]["decision"]
    common = {
        "decided": Outcome(f"o7-decide: {decision}", decision == "lightgbm"),
        "close_kept": finished_kept(case),
        "lines": lines_row(case, ("step_failed", "release_degraded"), also=(SMOKES_OWN_FLAG,)),
        "incidents": incidents_row(case, ("release_degraded", FAILED_RUN)),
    }
    file = case.path(f"releases/{release}/manifest.json")
    if not file.exists():
        nothing = Outcome("no release was published", False)
        kept = read_record(case.path(POINTER))["release"]
        return {
            **common,
            **dict.fromkeys(("checks", "lists", "service"), nothing),
            "failed_run": Outcome(f"the run {status}; failed tasks: {failed}; no manifest", False),
            "released": Outcome(f"{nothing.measured}; the pointer still names {kept}", False),
        }
    manifest = read_record(file)
    checks, state = release_checks(case, release), (manifest["state"], manifest["ranker_served"])
    named = pointer_names(case, release)
    shards = [str(shard["shard"]) for shard in manifest["shards"]]
    work = case.settings.control.k_work
    pairs = {f"{ALONE}/{shard}": (case.files(f"{ALONE}/{shard}", K_WORK),
                                  case.control_files(f"{ARM}/{shard}", work))
             for shard in shards}  # fmt: skip
    served = [str(shard["shard"]) for shard in manifest["shards"]
              if shard["served_top12_record_sha256"]
              == file_sha256(case.path(f"{ALONE}/{shard['shard']}.json", K_WORK))]  # fmt: skip
    lists = equal_folders(pairs)
    answers = read_table(case.tables / f"service_check_{case.name}.csv")
    wrong = [row["detail"] for row in answers if row["passed"] != "True"]
    return {
        **common,
        "failed_run": Outcome(f"the run {status}; failed tasks: {failed}; the release's manifest "
                              "exists", (status, failed) == ("FAILED", [task])),
        "released": Outcome(f"{release}: state {state[0]}, ranker {state[1]}; the pointer names it "
                            f"and its manifest: {named}",
                            state == ("degraded", "lightgbm") and named),
        "checks": Outcome(f"{len(checks)} checks, failed: {failed_checks(checks)}; ranker: "
                          f"{checks['ranker']['detail']}",
                          not failed_checks(checks)
                          and checks["ranker"]["detail"].startswith("served lightgbm")),
        "lists": Outcome(f"{lists.measured}; the manifest names the served record of {served}",
                         bool(lists.passed) and served == shards),
        "service": Outcome(f"{len(answers)} answers, not as expected: {wrong[:5]}",
                           bool(answers) and not wrong),
    }  # fmt: skip


def finished_kept(case: Case) -> Outcome:
    """No unit that was finished in the copy ran again; the close half's five were skipped."""
    run = case.run("run-1")[THE_RUN]["run"]
    before = case.listing("before")
    finished = [
        key.split("/")[3] for key in keys_like(before, f"{case.attempt_folder}/*/task.json")
    ]
    tries = [row for row in case.unit_rows() if row["run"] == run and row["unit"] in finished]
    again = {row["unit"]: row["status"] for row in tries if row["status"] != "skipped"}
    skipped = {row["unit"] for row in tries if row["status"] == "skipped"}
    measured = (f"{len(finished)} units finished in the copy; skipped here: {sorted(skipped)}; "
                f"run again: {again}")  # fmt: skip
    return Outcome(measured, not again and set(CLOSE_TASKS) <= skipped)


# ---------------------------------------------------------------- drill 8: a killed task


def killed_task(case: Case) -> dict[str, Outcome]:
    """Drill 8: a task the platform ended at its limit, and the resume of its tick."""
    limit = case.drill.raw["limit"]
    unit, seconds = str(limit["task"]), 60 * int(limit["minutes"])
    first, second = case.run("run-1"), case.run("run-2")
    jobs = {row["job_id"]: row for row in read_table(case.tables / "jobs.csv")}
    job = jobs[first[unit]["job_id"]]
    ended = f"{job['outcome']} after {float(job['wall_seconds']):.0f} s, the limit {seconds} s"
    rows = case.unit_rows()
    mine = [row for row in rows if row["unit"] == unit]
    folder = case.path(f"weeks/{T4_ANCHOR}/a1/.failed")
    records = [read_record(path) for path in sorted(folder.glob(f"{unit}.*.json"))]
    own = [record["status"] for record in records if "found_by_run" not in record]
    line = [row["line_at_utc"][:19] for row in case.alerts() if row["unit"] == unit]
    entry = [row["line_at_utc"][:19] for row in case.alerts() if row["kind"] == FAILED_RUN]
    return {
        "killed": Outcome(f"the run {first[THE_RUN]['status']}; {unit}'s job {ended}",
                          first[THE_RUN]["status"] == "FAILED"
                          and job["outcome"] in ("cancelled", "failed")
                          and float(job["wall_seconds"]) >= seconds),
        "traces": Outcome(f"its own alert line: {line or 'none'}; its own failed record: "
                          f"{own or 'none'}; the run's ERROR entry: {entry or 'none'}", None),
        "incident": incidents_row(case, (FAILED_RUN,)),
        "recorded": Outcome(f"records: {[record['status'] for record in records]}; rows: "
                            f"{[row['status'] for row in mine]}",
                            len(records) == 1 and len(mine) == 2
                            and mine[0]["status"] in ("killed", "failed")
                            and mine[1]["status"] == "done"),
        "resumed": resumed(rows, first[THE_RUN]["run"], second[THE_RUN]["run"]),
        **outputs_of_t4(case),
    }  # fmt: skip


def resumed(rows: Sequence[Mapping[str, str]], first: str, second: str) -> Outcome:
    """What the first run finished, the second skipped; every unit was done once."""
    done = [row["unit"] for row in rows if (row["run"], row["status"]) == (first, "done")]
    skipped = [row["unit"] for row in rows if (row["run"], row["status"]) == (second, "skipped")]
    once = {row["unit"]: 0 for row in rows}
    for row in rows:
        once[row["unit"]] += row["status"] == "done"
    twice = sorted(unit for unit, count in once.items() if count != 1)
    return Outcome(f"done in the first run: {sorted(done)}; skipped in the second: "
                   f"{sorted(skipped)}; not done exactly once: {twice}",
                   sorted(done) == sorted(skipped) and not twice)  # fmt: skip


def outputs_of_t4(case: Case) -> dict[str, Outcome]:
    """T4's outputs against stage 5 m0's frozen T4, which m1's rehearsal reproduced."""
    frozen = case.downloaded / str(case.drill.raw["reference"])

    def theirs(folder: str) -> dict[str, str]:
        return dict(read_record(frozen / f"{folder}.json")["files"])

    named = [(folder, folder) for folder in case.acceptance.t4_folders]
    pairs = {ours: (case.files(ours, T4_WORK), theirs(reference))
             for ours, reference in [*named, *case.acceptance.same_as]}  # fmt: skip
    trained = []
    for folder in GPU_FOLDERS:
        same = equal_files(case.files(f"{folder}/T4", T4_WORK), theirs(f"{folder}/T4"))
        trained.append(f"{folder}: {same}")
    release = f"{T4_ANCHOR}-a1"
    checks = release_checks(case, release)
    state = read_record(case.path(f"releases/{release}/manifest.json"))["state"]
    return {
        "same_outputs": equal_folders(pairs),
        "dcnv2": Outcome("; ".join(trained), None),
        "released": Outcome(f"{release}: {state}; {len(checks)} checks, failed: "
                            f"{failed_checks(checks)}; the pointer names it: "
                            f"{pointer_names(case, release)}",
                            state == "rehearsal" and not failed_checks(checks)
                            and pointer_names(case, release)),
    }  # fmt: skip


# ---------------------------------------------------------------- drill 9b: a stale checkpoint


def signal_rows(
    values: Mapping[str, str], chosen: Mapping[str, str], flagged: Sequence[str],
    far: Sequence[str],
) -> dict[str, Outcome]:  # fmt: skip
    """Drill 9b: what the tick's signals of R12 say of the checkpoint the scan chose.

    The cosine is a float computed along two paths, so it is held to the float tolerance. The
    overlap is a mean of counts: one neighbour of the probe's 20,000 moves it by 5.0e-5, fifty
    times that tolerance, so its two values are only reported. What the drill needs is that the
    tick flags what the scan put far beyond a limit.

    Args:
        values: Signal -> the tick's value.
        chosen: The scan's row of the drill's checkpoint.
        flagged: The signals of R12 that the tick flagged.
        far: The signals that the scan put a deviation or more beyond their limits.
    """
    cosine, overlap = R12_SIGNALS[:2]
    gap = {name: abs(float(values[name]) - float(chosen[name])) for name in (cosine, overlap)}
    near = gap[cosine] <= TOLERANCE * max(1.0, abs(float(chosen[cosine])))
    missed = [name for name in far if name not in flagged]
    seen = "; ".join(f"{name} {float(values[name]):.6g}{' flagged' if name in flagged else ''}"
                     for name in R12_SIGNALS)  # fmt: skip
    if not flagged and not far:
        seen += ("; the scan's rule fell back to the oldest checkpoint, and no signal of R12 sees "
                 "it: a finding on the reach of the monitoring")  # fmt: skip
    return {
        # Nothing flagged is a fault only where the scan said that something must be.
        "flagged": Outcome(seen, True if flagged else (False if far else None)),
        "scan_values": Outcome(
            f"{cosine}: |tick - scan| = {gap[cosine]!r}; {overlap}: the tick {values[overlap]}, "
            f"the scan {chosen[overlap]}, difference {gap[overlap]:.6g} (reported); beyond a limit "
            f"by a deviation or more in the scan: {list(far)}, of them not flagged by the tick: "
            f"{missed}", near and not missed),
    }  # fmt: skip


def stale_checkpoint(case: Case) -> dict[str, Outcome]:
    """Drill 9b: every record names a stale R12 checkpoint; what the monitoring says of it."""
    release = case.settings.control.release
    chosen = chosen_row(read_table(case.tables / SCAN_TABLE))
    checks = release_checks(case, release)
    manifest = read_record(case.path(f"releases/{release}/manifest.json"))
    named = manifest["chains"]["r12"]["sha256"]
    rows, raised = raised_rows(case, FULL_CUSTOMER)
    values = {row["signal"]: row["value"] for row in rows}
    flags = [row for row in raised if SMOKES_OWN_FLAG in row["raised"]]
    mine = [row["signal"] for row in flags if row["signal"] in R12_SIGNALS]
    lines = sorted(row["signal"] for row in case.alerts() if row["kind"] == SMOKES_OWN_FLAG)
    models = {folder: (case.files(folder, K_WORK),
                       case.control_files(folder, case.settings.control.k_work))
              for folder in ("prerank_search/m0-models/K", "final_test/lgb_model/K")}  # fmt: skip
    changed = [f"{row['arm']}: {row['changed']} of {row['customers']} ({float(row['share']):.4%})"
               for row in read_table(case.tables / "stale_agreement.csv")]  # fmt: skip
    return {
        "trace_passes": Outcome(f"trace passed: {checks['trace']['passed']}; the release names "
                                f"{named[:12]}, the scan chose {chosen['sha256'][:12]}",
                                checks["trace"]["passed"] == "True" and named == chosen["sha256"]),
        **signal_rows(values, chosen, mine, far_out(chosen, case.settings.scan)),
        "lines": Outcome(f"flagged: {sorted(row['signal'] for row in flags)}; lines: {lines}",
                         lines == sorted(row["signal"] for row in flags)
                         and lines_row(case, (), also=(SMOKES_OWN_FLAG,)).passed is True),
        "incidents": incidents_row(case, (SMOKES_OWN_FLAG,)),
        "published": Outcome(f"{release}: {manifest['state']}; the pointer names it: "
                             f"{pointer_names(case, release)}",
                             manifest["state"] == "rehearsal" and pointer_names(case, release)),
        "same_models": equal_folders(models),
        "lists_changed": Outcome("; ".join(changed), None),
    }  # fmt: skip
