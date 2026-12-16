"""The cost of depth of v2-s5-m3 (docs/proposal.md §5.16; laptop; plain side).

ADDED AFTER THE T WEEKS WERE OPENED; ONE CONFIGURATION; REPORTED ONLY.

configs/v2/depth_followup.yaml (measure.cost) asks for the rows a query and the seconds and USD a
week of the table, the pre-ranker's training and its scoring, at 800 and at 1,500. They are read
from the records of the states as `infra/operate.sh v2-download-records` copies them to the laptop
(artifacts/v2_cloud/states/<state>/). USD is a step's seconds / 3600 x the list price of the
machine type (configs/v2/cloud.yaml): a computed cost, never the bill.

Only the pre-ranking stage depends on the depth. The panel holds at most 300 rows a query at
either depth, so the wide table and the ranker cost the same. One row per (week, depth, step):

    table             stage 4's table step (prerank_generation_{week}.csv, step "table"): its rows,
                      its queries and its seconds
    prerank_training  LightGBM's training of the pre-ranker that predicts the week (train_seconds
                      of the model's record). The reading of the samples and the Dataset are not in
                      it, at either depth
    prerank_panel     the panel step: score the table and keep 300 a query. At 800 the panel
                      record's seconds of stage 4 (copy, read and score the table); at 1,500 m3's
                      timing row, which also holds the check and the commit of the panel. The two
                      brackets differ, and the detail says so. Stage 5's panels of T1-T4 recorded no
                      time, so the T weeks have no panel row at 800

At 800 the records are stage 4's (V1-V4: the config's read state `ranking`) and stage 5's
(T1-T4: `test`); at 1,500 m3's own. A row of a phase's four weeks (week "V1+V2+V3+V4") sums a step
over the weeks when every week has a value. ratio_to_800 is a row's seconds at 1,500 / the seconds
of the same week and step at 800.

This module imports neither torch nor lightgbm.
"""

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hmrec.depth_followup.settings import DepthSettings
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.r6_search.records import output_record
from hmrec.ranking.steps import MODELS_RUN, PANELS_RUN

COST_COLUMNS = (
    "week", "depth", "step", "rows", "queries", "rows_per_query", "seconds", "usd", "ratio_to_800",
    "priced_as", "source", "detail",
)  # fmt: skip
TABLE_STEP, TRAINING, PANEL = "table", "prerank_training", "prerank_panel"
STEPS = (TABLE_STEP, TRAINING, PANEL)
PANEL_TIMING_STEP = "panel"
PANEL_800_DETAIL = "stage 4's panel record: copy, read and score the table"
PANEL_1500_DETAIL = "m3's timing row: copy, read and score the table, check and commit the panel"


@dataclass(frozen=True)
class StepCost:
    """The time of one step of one week at one depth, and where it was read.

    Attributes:
        rows: The table's rows (table step only; None otherwise).
        queries: The table's queries (table step only; None otherwise).
        seconds: The step's seconds.
        source: The record it was read from, relative to the downloaded records' root.
        detail: What the seconds cover, where the two depths differ.
    """

    rows: int | None
    queries: int | None
    seconds: float
    source: str
    detail: str


def state_paths(project: ProjectPaths, state_root: Path) -> RecallDiagnosisPaths:
    """The layout of a downloaded state (its folders and tables), rooted at state_root."""
    return RecallDiagnosisPaths(
        project_root=project.project_root, data_root=project.data_root,
        artifacts_root=project.artifacts_root, results_root=project.results_root,
        inputs_root=state_root, state_root=state_root,
    )  # fmt: skip


def read_csv(path: Path) -> list[dict[str, str]]:
    """Every row of a CSV table, as text."""
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def table_cost(paths: RecallDiagnosisPaths, week: str, machine: str, root: Path) -> StepCost:
    """The table step of a week (prerank_generation_{week}.csv).

    Raises:
        ValueError: If the table has not exactly one table row, or names another machine type.
    """
    path = paths.diagnosis_table_file(f"prerank_generation_{week}")
    rows = [row for row in read_csv(path) if row["step"] == TABLE_STEP]
    if len(rows) != 1:
        raise ValueError(f"{path}: {len(rows)} rows of the table step, expected 1")
    row = rows[0]
    if row["machine_type"] != machine:
        raise ValueError(f"{path}: the table step ran on {row['machine_type']}, not {machine}")
    return StepCost(int(row["rows"]), int(row["queries"]), float(row["seconds"]),
                    str(path.relative_to(root)), "")  # fmt: skip


def training_cost(paths: RecallDiagnosisPaths, week: str, root: Path) -> StepCost:
    """LightGBM's training of the pre-ranker that predicts the week (its model's record)."""
    folder = paths.prerank_search_dir(MODELS_RUN, week)
    record = output_record(folder)
    source = RecallDiagnosisPaths.r6_record_file(folder).relative_to(root)
    return StepCost(None, None, float(record["train_seconds"]), str(source), "")


def panel_cost_800(paths: RecallDiagnosisPaths, week: str, root: Path) -> StepCost | None:
    """The panel step at 800 (stage 4's panel record), or None if the record holds no time."""
    folder = paths.prerank_search_dir(PANELS_RUN, week)
    record = output_record(folder)
    if "seconds" not in record:
        return None
    source = RecallDiagnosisPaths.r6_record_file(folder).relative_to(root)
    return StepCost(None, None, float(record["seconds"]), str(source), PANEL_800_DETAIL)


def panel_cost_1500(paths: RecallDiagnosisPaths, part: str, week: str, machine: str,
                    root: Path) -> StepCost:  # fmt: skip
    """The panel step at 1,500 (m3's timing row of the part that trained the week's model).

    Raises:
        ValueError: If there is not exactly one panel row of the week, or it names another machine.
    """
    path = paths.diagnosis_table_file(f"depth_timing_{part}")
    rows = [row for row in read_csv(path)
            if (row["week"], row["step"]) == (week, PANEL_TIMING_STEP)]  # fmt: skip
    if len(rows) != 1:
        raise ValueError(f"{path}: {len(rows)} panel rows of {week}, expected 1")
    if rows[0]["machine_type"] != machine:
        raise ValueError(f"{path}: {week}'s panel ran on {rows[0]['machine_type']}, not {machine}")
    return StepCost(None, None, float(rows[0]["seconds"]), str(path.relative_to(root)),
                    PANEL_1500_DETAIL)  # fmt: skip


def prerank_part(settings: DepthSettings, week: str) -> str:
    """The part that trained the week's pre-ranker at the deep depth (prerank-V or prerank-T).

    Raises:
        ValueError: If not exactly one such part holds the week.
    """
    found = [name for name, part in settings.parts.items()
             if name.startswith("prerank-") and part.depth == settings.depth
             and week in part.weeks]  # fmt: skip
    if len(found) != 1:
        raise ValueError(f"{len(found)} pre-ranker parts at {settings.depth} hold {week}")
    return found[0]


def week_costs(settings: DepthSettings, project: ProjectPaths, root: Path, week: str,
               phase: str) -> dict[tuple[int, str], StepCost]:  # fmt: skip
    """(depth, step) -> the cost of one week at both depths; a step without a time is left out.

    root is the folder of the downloaded states (artifacts/v2_cloud/): a state "states/x" is in
    root / "states/x".
    """
    shallow_depth, deep_depth, machine = settings.control_depth, settings.depth, settings.machine
    shallow_state = settings.read_states["ranking" if phase == "V" else "test"]
    shallow = state_paths(project, root / shallow_state)
    deep = state_paths(project, root / settings.state)
    part = prerank_part(settings, week)
    costs = {
        (shallow_depth, TABLE_STEP): table_cost(shallow, week, machine, root),
        (shallow_depth, TRAINING): training_cost(shallow, week, root),
        (deep_depth, TABLE_STEP): table_cost(deep, week, machine, root),
        (deep_depth, TRAINING): training_cost(deep, week, root),
        (deep_depth, PANEL): panel_cost_1500(deep, part, week, machine, root),
    }
    panel = panel_cost_800(shallow, week, root)
    if panel is not None:
        costs[(shallow_depth, PANEL)] = panel
    return costs


def cost_row(week: str, key: tuple[int, str], cost: StepCost, price: tuple[str, float],
             ratio: float | None) -> dict[str, str]:  # fmt: skip
    """One row of depth_costs. key: (depth, step); price: (machine type, USD an hour)."""
    depth, step = key
    machine, usd_per_hour = price
    per_query = "" if cost.rows is None or not cost.queries else repr(cost.rows / cost.queries)
    return {
        "week": week, "depth": str(depth), "step": step,
        "rows": "" if cost.rows is None else str(cost.rows),
        "queries": "" if cost.queries is None else str(cost.queries),
        "rows_per_query": per_query, "seconds": repr(cost.seconds),
        "usd": repr(cost.seconds / 3600 * usd_per_hour),
        "ratio_to_800": "" if ratio is None else repr(ratio), "priced_as": machine,
        "source": cost.source, "detail": cost.detail,
    }  # fmt: skip


def ratio_of(costs: Mapping[tuple[int, str], StepCost], key: tuple[int, str],
             shallow_depth: int) -> float | None:  # fmt: skip
    """A deep row's seconds / the seconds of the same step at the shallow depth, if both exist."""
    depth, step = key
    if depth == shallow_depth or (shallow_depth, step) not in costs:
        return None
    return costs[key].seconds / costs[(shallow_depth, step)].seconds


def summed(weeks: Sequence[str], by_week: Mapping[str, Mapping[tuple[int, str], StepCost]],
           key: tuple[int, str]) -> StepCost | None:  # fmt: skip
    """The step summed over the weeks, or None if a week has no time for it."""
    costs = [by_week[week].get(key) for week in weeks]
    present = [cost for cost in costs if cost is not None]
    if len(present) != len(costs):
        return None
    rows = [cost.rows for cost in present]
    queries = [cost.queries for cost in present]
    return StepCost(
        rows=None if None in rows else sum(row for row in rows if row is not None),
        queries=None if None in queries else sum(query for query in queries if query is not None),
        seconds=sum(cost.seconds for cost in present),
        source=f"the sum of the rows of {', '.join(weeks)}", detail=present[0].detail,
    )  # fmt: skip


def phase_rows(settings: DepthSettings, project: ProjectPaths, root: Path, phase: str,
               price: tuple[str, float]) -> list[dict[str, str]]:  # fmt: skip
    """The rows of a phase's four weeks, then the row of their sum, per depth and step."""
    weeks = settings.targets[phase]
    by_week = {week: week_costs(settings, project, root, week, phase) for week in weeks}
    keys = [(depth, step) for depth in (settings.control_depth, settings.depth) for step in STEPS]
    rows = []
    for week in weeks:
        costs = by_week[week]
        rows += [cost_row(week, key, costs[key], price,
                          ratio_of(costs, key, settings.control_depth))
                 for key in keys if key in costs]  # fmt: skip
    sums = {key: cost for key in keys if (cost := summed(weeks, by_week, key)) is not None}
    rows += [cost_row("+".join(weeks), key, sums[key], price,
                      ratio_of(sums, key, settings.control_depth)) for key in sums]  # fmt: skip
    return rows


def cost_rows(settings: DepthSettings, project: ProjectPaths, root: Path,
              price: tuple[str, float]) -> list[dict[str, str]]:  # fmt: skip
    """Every row of depth_costs: V1-V4, then T1-T4 (see the module docstring)."""
    return [*phase_rows(settings, project, root, "V", price),
            *phase_rows(settings, project, root, "T", price)]  # fmt: skip
