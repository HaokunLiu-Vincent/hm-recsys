"""The judge of v2-s6-m5's smoke (docs/mlops_v2.md §14.4; configs/v2/drills_m5.yaml, smoke).

m5 adds two checks of a chain's checkpoint to the tick and changes nothing that a tick computes. Its
smoke is m3's smoke run again from m5's images, and m3's smoke is the control. What the records can
tell is judged here, from the downloaded records of m5's states and the committed ones of m3's. What
only the files can tell comes from the table of the cloud comparison, the part repeat-smoke
(hmrec.tick_v2.compare_smoke), which this module reads.

m3 trained its K week twice, on its smoke and on a copy of it. Every reported row stands beside what
that repeat saw, so a difference that two ticks of the same code have anyway is not taken for a
difference of the code. m3 repeated no T4 tick.
"""

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from hmrec.drills.case import (
    K_WORK,
    T4_WORK,
    Case,
    Outcome,
    failed_checks,
    pointer_names,
    read_record,
    read_table,
    release_checks,
    run_failed,
)
from hmrec.drills.evidence import seconds
from hmrec.drills.folders import (
    CPU,
    LIGHTGBM_LISTS,
    MODELS,
    NOT_NAMED,
    NOT_REPEATED,
    SideBySide,
    committed_folders,
    folder_rows,
)
from hmrec.tick_v2.chain_weeks import says_week

CHAINS = ("r12", "r6")
BOOT = "-boot"
# The names of the cloud comparison's rows (hmrec.tick_v2.compare_smoke loads torch, so they are
# written here again; a test compares the two).
CLOUD_TABLE = "acceptance_repeat-smoke.csv"
OWN_WEEK, M3S_REPEAT = "own_week", "m3's repeat of K"
TENSORS, SCORES = "C: the tensors", "DCNv2's scores, every shard"
LISTS = "top12-{order}, every customer"
LABEL_TABLE, CHAIN_TABLE = "label_access_", "chain_"
READ_COLUMNS = ("week", "phase", "purpose")  # what a row of a label-access table says was read
VALUE_KEY = ("week", "kind", "name", "slice")


# ---------------------------------------------------------------- the folders of both ticks


def weeks_closed(case: Case) -> dict[str, str]:
    """The week each tick closes, which its checkpoints name: T3 for T4's, T4 for K's."""
    return {"T4": case.tick.window[-1], "K": "T4"}


def smoke_folders(case: Case) -> list[dict[str, str]]:
    """The rows of folders_<state>.csv: every kind of folder of both ticks against m3's."""
    control = case.settings.control
    root = case.results_root / control.records
    repeat = committed_folders(root / str(case.drill.raw["repeat"]))
    rows = []
    for week, suffix, work, third in (
        ("T4", T4_WORK, control.t4_work, None),
        ("K", K_WORK, control.k_work, repeat),
    ):
        mine, theirs = committed_folders(case.path("", suffix)), committed_folders(root / work)
        rows += folder_rows(SideBySide(week, weeks_closed(case)[week], mine, theirs, third))
    return rows


def told(rows: Sequence[Mapping[str, str]]) -> str:
    """How many folders of these rows are equal, week by week, and those that are not."""
    said = []
    for week in dict.fromkeys(row["week"] for row in rows):
        mine = [row for row in rows if row["week"] == week]
        count = sum(int(row["folders"]) for row in mine)
        same = sum(int(row["equal_folders"]) for row in mine)
        files = (sum(int(row[name]) for row in mine) for name in ("equal_files", "files"))
        different = " ".join(row["different"] for row in mine if row["different"])
        said.append(f"{week}: {same} of {count} folders equal ({' of '.join(map(str, files))} "
                    f"files); different: {different or 'none'}")  # fmt: skip
    repeated = [row for row in rows if row["repeat_equal_folders"] != NOT_REPEATED]
    count = sum(int(row["folders"]) for row in repeated)
    same = sum(int(row["repeat_equal_folders"]) for row in repeated)
    return "; ".join([*said, f"{M3S_REPEAT}: {same} of {count} folders equal"])


# ---------------------------------------------------------------- the rules


def runs(case: Case) -> Outcome:
    """Both pipeline runs succeeded, and no task of theirs failed."""
    names = [run["name"] for run in case.drill.raw["runs"] if run["kind"] == "pipeline"]
    ended = {name: run_failed(case, name) for name in names}
    said = "; ".join(f"{name}: {status}, failed tasks: {failed}"
                     for name, (status, failed) in ended.items())  # fmt: skip
    return Outcome(said, all(one == ("SUCCEEDED", []) for one in ended.values()))


def releases(case: Case) -> Outcome:
    """Both releases passed every check m3's passed, and `chains` names each file's own week."""
    control = case.settings.control
    theirs = read_table(case.control("results/release_checks.csv", control.pipeline))
    said, passed = [], True
    for release, week in ((control.previous, "T4"), (control.release, "K")):
        checks = release_checks(case, release)
        wanted = {row["check"] for row in theirs if row["release"] == release}
        expected = weeks_closed(case)[week]
        detail = checks.get("chains", {}).get("detail", "")
        state = read_record(case.path(f"releases/{release}/manifest.json"))["state"]
        named = all(says_week(chain, expected, expected) in detail for chain in CHAINS)
        passed = passed and (state == "rehearsal" and set(checks) == wanted
                             and not failed_checks(checks) and named)  # fmt: skip
        said.append(f"{release}: {state}, {len(checks)} checks of m3's {len(wanted)}, failed: "
                    f"{failed_checks(checks)}, chains: {detail}")  # fmt: skip
    points = pointer_names(case, control.release)
    return Outcome("; ".join([*said, f"the pointer names {control.release}: {points}"]),
                   passed and points)  # fmt: skip


def cloud_rows(case: Case) -> dict[tuple[str, str], dict[str, str]]:
    """The cloud comparison's rows by (row, what they compare)."""
    return {(row["row"], row["compared"]): row for row in case.table(CLOUD_TABLE)}


def every_yes(rows: Sequence[Mapping[str, str]], count: int) -> Outcome:
    """These rule rows of the cloud comparison all passed, and there are `count` of them."""
    said = "; ".join(f"{row['compared']}: {row['measured']}" for row in rows)
    return Outcome(f"{len(rows)} rows, {said}",
                   len(rows) == count and all(row["passed"] == "yes" for row in rows))  # fmt: skip


def access_tables(folder: Path) -> dict[str, list[dict[str, str]]]:
    """The label-access tables below a state's records: file name -> its rows.

    Raises:
        FileNotFoundError: If there are no records: a state that was not downloaded says nothing.
    """
    if not folder.is_dir():
        raise FileNotFoundError(f"no downloaded records of {folder.name}")
    return {path.name: read_table(path) for path in sorted(folder.rglob(f"{LABEL_TABLE}*.csv"))}


def reads_by_try(rows: Sequence[Mapping[str, str]]) -> list[list[tuple[str, ...]]]:
    """What each try of a task read, oldest first (a try has a run_id of its own)."""
    tries: dict[str, list[tuple[str, ...]]] = {}
    for row in rows:
        tries.setdefault(row["run_id"], []).append(tuple(row[name] for name in READ_COLUMNS))
    return list(tries.values())


def moments_of(case: Case, table: str) -> tuple[str, str]:
    """When the finished try behind a label-access table began, and when what it read for ended.

    For a chain that is the end of its update, for the other tasks the end of the task.
    """
    writer = table.removeprefix(LABEL_TABLE).removesuffix(".csv")
    chain = writer.removeprefix(CHAIN_TABLE) if writer.startswith(CHAIN_TABLE) else ""
    unit = f"c4-chain-{chain}" if chain else writer
    record = read_record(case.path(f"{case.attempt_folder}/{unit}/task.json"))
    start = case.path(f"{case.attempt_folder}/.started/{unit}.{record['try']}.json")
    ended = record["finished_at_utc"]
    if chain:
        ended = case.table(f"{CHAIN_TABLE}{chain}.csv", K_WORK)[-1]["finished_at_utc"]
    return read_record(start)["started_at_utc"], ended


def label_reads(case: Case) -> Outcome:
    """The K attempt read exactly what m3's read, each read recorded first; no other state did.

    A try that failed may have left the first of its task's rows; the one that finished has all.
    """
    mine = access_tables(case.path("", K_WORK))
    theirs = access_tables(case.control("", case.settings.control.k_work))
    problems = [f"{name} is only in one of the two" for name in sorted({*mine} ^ {*theirs})]
    for name in sorted({*mine} & {*theirs}):
        (reference,) = reads_by_try(theirs[name])
        tries = reads_by_try(mine[name])
        if tries[-1] != reference or any(one != reference[: len(one)] for one in tries):
            problems.append(f"{name}: other rows than m3's")
        began, ended = moments_of(case, name)
        last = [row for row in mine[name] if row["run_id"] == mine[name][-1]["run_id"]]
        if not all(seconds(began) <= seconds(row["recorded_at"]) < seconds(ended) for row in last):
            problems.append(f"{name}: a row outside {began} to {ended}")
    for suffix in ("", T4_WORK, BOOT):
        found = access_tables(case.path("", suffix))
        problems += [f"{case.name}{suffix} holds {name}" for name in found]
    said = ", ".join(f"{name.removeprefix(LABEL_TABLE).removesuffix('.csv')} {len(rows)}"
                     for name, rows in mine.items())  # fmt: skip
    return Outcome(f"rows of the K attempt: {said}; problems: {problems}",
                   bool(mine) and not problems)  # fmt: skip


# ---------------------------------------------------------------- what is reported


def beside(rows: Mapping[tuple[str, str], Mapping[str, str]], *compared: str) -> Outcome:
    """The cloud comparison's reported rows of both weeks, beside those of m3's repeat."""
    said = [f"{name}, {what}: {rows[name, what]['measured']}"
            for what in compared for name in ("T4", "K", M3S_REPEAT)]  # fmt: skip
    return Outcome("; ".join(said), None)


def trained(case: Case) -> Outcome:
    """How many tensors of the two updated models differ from their parents' (P3's count)."""
    said = []
    for chain in CHAINS:
        counts = read_record(case.path(f"chains/{chain}/T4.json", K_WORK))["changed_tensors"]
        said.append(f"{chain}: {counts['differing']} of {counts['total']} tensors differ from the "
                    "parent's")  # fmt: skip
    return Outcome("; ".join(said), None)


def inputs(case: Case) -> Outcome:
    """Each tick's transactions file against m3's, by its record."""
    control, said = case.settings.control, []
    for suffix, work in ((T4_WORK, control.t4_work), (K_WORK, control.k_work)):
        key = "inputs/inputs.json"
        mine, theirs = (read_record(path)["transactions"]
                        for path in (case.path(key, suffix), case.control(key, work)))  # fmt: skip
        said.append(f"{mine['rows']} rows, sha256 {mine['sha256'][:12]}, equal to m3's: "
                    f"{mine == theirs}")  # fmt: skip
    return Outcome("; ".join(said), None)


def relative_gap(value: float, reference: float) -> float:
    """|value - reference| as a share of |reference|; the difference itself where that is 0."""
    gap = abs(value - reference)
    return gap / abs(reference) if reference else gap


def values(case: Case) -> Outcome:
    """c2-evaluate's values of T4 against m3's: how many are equal, and how far the others are."""
    control = case.control("results/tick_values.csv", case.settings.control.k_work)
    tables = (case.table("tick_values.csv", K_WORK), read_table(control))
    mine, theirs = ({tuple(row[name] for name in VALUE_KEY): row["value"] for row in table}
                    for table in tables)  # fmt: skip
    both = [key for key in mine if key in theirs]
    gaps = {key: relative_gap(float(mine[key]), float(theirs[key]))
            for key in both if mine[key] != theirs[key]}  # fmt: skip
    said = [f"{len(both) - len(gaps)} of {len(both)} values equal",
            f"in one of the two only: {len({*mine} ^ {*theirs})}"]  # fmt: skip
    if gaps:
        far = max(gaps, key=lambda key: gaps[key])
        said.append(f"the others are of {sorted({key[2] for key in gaps})}")
        said.append(f"the largest relative difference {gaps[far]:.3g} ({far[2]}, {far[3]})")
    return Outcome("; ".join(said), None)


def lines(case: Case) -> Outcome:
    """The alert lines of both ticks and what became of them."""
    said = [f"{row['kind']} {row['signal'] or row['unit']} {row['value'][:8]} at {row['anchor']}, "
            f"incident {row['incident']}" for row in case.alerts()]  # fmt: skip
    return Outcome("; ".join(said) or "no line", None)


def same_as_before(case: Case) -> dict[str, Outcome]:
    """m5's smoke: both ticks compute what m3's computed, and every release says so."""
    folders, cloud = smoke_folders(case), cloud_rows(case)
    unknown = [row["kind"] for row in folders if row["computed_by"] == NOT_NAMED]

    def of(kinds: Collection[str]) -> list[dict[str, str]]:
        return [row for row in folders if row["kind"] in kinds]

    own = [row for (name, _), row in cloud.items() if name == OWN_WEEK]
    updates = [row for (name, _), row in cloud.items() if name in CHAINS]
    trees = beside(cloud, LISTS.format(order="lightgbm"))
    # The two models and the LightGBM arm's lists have rows of their own.
    own_rows = (*MODELS, LIGHTGBM_LISTS)
    others = [row for row in folders if row["computed_by"] == CPU and row["kind"] not in own_rows]
    return {
        "runs": runs(case),
        "releases": releases(case),
        "own_weeks": every_yes(own, 4),
        "tensors": every_yes(updates, 4),
        "label_reads": label_reads(case),
        "models": Outcome(told(of(MODELS)), None),
        "lightgbm_lists": Outcome(f"{trees.measured}; the files: {told(of([LIGHTGBM_LISTS]))}",
                                  None),
        "cpu_folders": Outcome(f"{len({row['kind'] for row in others})} kinds of folder; "
                               f"{told(others)}; kinds that no list names: {unknown}", None),
        "dcnv2": beside(cloud, TENSORS, SCORES),
        "blend_lists": beside(cloud, LISTS.format(order="blend")),
        "trained": trained(case),
        "inputs": inputs(case),
        "values": values(case),
        "lines": lines(case),
    }  # fmt: skip
