"""The cost of depth of v2-s5-m3 (hmrec.depth_followup.costs; docs/proposal.md §5.16).

The records are written by hand in a temporary folder laid out as the downloaded states
(artifacts/v2_cloud/states/<state>/), with round numbers: every week's table step takes 100 s at
800 and 150 s at 1,500, its training 20 s and 50 s, and its panel 60 s and 90 s. The price is
36 USD an hour, so 100 s cost 1 USD.
"""

import csv
import json
from pathlib import Path

import pytest

from hmrec.data.folds import load_fold_manifest
from hmrec.depth_followup.costs import cost_rows
from hmrec.depth_followup.settings import DepthSettings, load_depth_settings
from hmrec.paths import get_paths

MACHINE = "c4-highcpu-16"
PRICE = (MACHINE, 36.0)


@pytest.fixture(scope="module")
def settings() -> DepthSettings:
    project = get_paths()
    manifest = load_fold_manifest(project.fold_manifest_file)
    return load_depth_settings(project.depth_followup_config_file, manifest, project.project_root)


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, record: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def write_week(state: Path, week: str, table: tuple[int, int, float], seconds: tuple[float,
               float | None], machine: str = MACHINE) -> None:  # fmt: skip
    """A week's table row (rows, queries, seconds), model record and panel record of a state."""
    rows, queries, table_seconds = table
    write_csv(state / "results" / f"prerank_generation_{week}.csv", [
        {"week": week, "step": "sources", "rows": "0", "queries": "0", "seconds": "5.0",
         "machine_type": machine},
        {"week": week, "step": "table", "rows": str(rows), "queries": str(queries),
         "seconds": repr(table_seconds), "machine_type": machine},
    ])  # fmt: skip
    training, panel = seconds
    write_json(state / "prerank_search" / "m0-models" / f"{week}.json", {"train_seconds": training})
    write_json(state / "prerank_search" / "m0-panels" / f"{week}.json",
               {"week": week} if panel is None else {"week": week, "seconds": panel})  # fmt: skip


def write_states(root: Path, settings: DepthSettings, machine: str = MACHINE) -> None:
    """Every week at 800 (stage 4's V, stage 5's T without panel times) and at 1,500 (m3's)."""
    deep = root / settings.state
    for phase, state in (("V", "ranking"), ("T", "test")):
        timing = []
        for week in settings.targets[phase]:
            write_week(root / settings.read_states[state], week, (800, 1, 100.0),
                       (20.0, 60.0 if phase == "V" else None), machine)  # fmt: skip
            write_week(deep, week, (1500, 1, 150.0), (50.0, None))
            timing.append({"part": f"prerank-{phase}", "week": week, "step": "panel",
                           "seconds": "90.0", "machine_type": MACHINE})  # fmt: skip
        write_csv(deep / "results" / f"depth_timing_prerank-{phase}.csv", timing)


def by_key(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], dict[str, str]]:
    return {(row["week"], row["depth"], row["step"]): row for row in rows}


def test_the_rows_of_a_week_and_their_sums(tmp_path: Path, settings: DepthSettings) -> None:
    write_states(tmp_path, settings)
    rows = by_key(cost_rows(settings, get_paths(), tmp_path, PRICE))
    table = rows[("V1", "1500", "table")]
    # 150 s at 36 USD an hour = 1.5 USD; 150 / 100 = 1.5 times the table at 800; 1,500 rows a query.
    assert float(table["usd"]) == pytest.approx(1.5)
    assert float(table["ratio_to_800"]) == pytest.approx(1.5)
    assert table["rows_per_query"] == "1500.0"
    assert table["source"] == f"{settings.state}/results/prerank_generation_V1.csv"
    assert float(rows[("V1", "1500", "prerank_training")]["ratio_to_800"]) == pytest.approx(2.5)
    assert float(rows[("V1", "1500", "prerank_panel")]["ratio_to_800"]) == pytest.approx(1.5)
    # The sum of V1-V4: 4 x 150 s, 4 x 1,500 rows over 4 queries.
    pooled = rows[("V1+V2+V3+V4", "1500", "table")]
    assert float(pooled["seconds"]) == pytest.approx(600.0) and pooled["rows"] == "6000"
    assert pooled["queries"] == "4" and float(pooled["ratio_to_800"]) == pytest.approx(1.5)


def test_a_panel_without_a_time_at_800_has_no_row(tmp_path: Path, settings: DepthSettings) -> None:
    write_states(tmp_path, settings)
    rows = by_key(cost_rows(settings, get_paths(), tmp_path, PRICE))
    assert ("T1", "800", "prerank_panel") not in rows
    assert ("T1+T2+T3+T4", "800", "prerank_panel") not in rows
    assert rows[("T1", "1500", "prerank_panel")]["ratio_to_800"] == ""
    assert ("T1+T2+T3+T4", "1500", "prerank_panel") in rows


def test_a_record_of_another_machine_is_refused(tmp_path: Path, settings: DepthSettings) -> None:
    write_states(tmp_path, settings, machine="n2-standard-8")
    with pytest.raises(ValueError, match="not c4-highcpu-16"):
        cost_rows(settings, get_paths(), tmp_path, PRICE)
