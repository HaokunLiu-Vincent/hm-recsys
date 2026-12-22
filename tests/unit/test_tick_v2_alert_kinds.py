"""Every alert kind of docs/mlops_v2.md §12.6 and the one place that writes it (v2-s6-m3).

The user's addition (b) of 2026-12-22: m4 adds alert policies and drills and changes no code of the
tick, so before the final images each kind has a writer. This test reads the source files, so a
kind that loses its writer, gets a second one, or is added without a row here fails:

    kind                         the module that writes it (its emit call names the constant)
    step_failed                  task (a unit that raised or was stopped), job (guard, o4-ready,
                                 o7-decide, and anything before a unit starts)
    input_check_failed           job_tasks (c1-ingest)
    quality_alert                rules (c2-evaluate)
    release_degraded             publish (o8-publish)
    publish_refused              publish (o8-publish)
    tick_cost                    job_signals (o8-publish)
    score_source_flag            job_signals (o8-publish)
    prediction_set_load_failed   hmrec.serving_v2.store (the service)
"""

import ast
from pathlib import Path

from hmrec.paths import get_paths
from hmrec.structured_logs import ALERT_KINDS
from hmrec.tick_v2.alerts import TICK_ALERT_KINDS

SOURCE = get_paths().project_root / "src" / "hmrec"
EMITTERS = ("emit_alert", "emit_tick_alert")
WRITERS = {
    "STEP_FAILED": {"tick_v2/job.py", "tick_v2/task.py"},
    "INPUT_CHECK_FAILED": {"tick_v2/job_tasks.py"},
    "QUALITY_ALERT": {"tick_v2/rules.py"},
    "RELEASE_DEGRADED": {"tick_v2/publish.py"},
    "PUBLISH_REFUSED": {"tick_v2/publish.py"},
    "TICK_COST": {"tick_v2/job_signals.py"},
    "SCORE_SOURCE_FLAG": {"tick_v2/job_signals.py"},
    "PREDICTION_SET_LOAD_FAILED": {"serving_v2/store.py"},
}


def emitted_kinds(file: Path) -> list[str]:
    """The constants a module's emit calls name as the kind (their first argument)."""
    calls = [
        node
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in EMITTERS
    ]
    kinds = []
    for call in calls:
        kind = call.args[0]
        assert isinstance(kind, ast.Name), f"{file.name}: an emit call names its kind's constant"
        kinds.append(kind.id)
    return kinds


def test_every_alert_kind_has_its_writer() -> None:
    found: dict[str, set[str]] = {}
    for folder in ("tick_v2", "serving_v2"):
        for file in sorted((SOURCE / folder).glob("*.py")):
            for kind in emitted_kinds(file):
                if file.name != "alerts.py":
                    found.setdefault(kind, set()).add(f"{folder}/{file.name}")
    assert found == WRITERS


def test_the_table_holds_every_kind_of_both_modules() -> None:
    # The four kinds v1's policies match (hmrec.structured_logs) and the tick's own four.
    kinds = {kind.lower() for kind in WRITERS}
    assert kinds == {*ALERT_KINDS, *TICK_ALERT_KINDS}
    assert len(kinds) == 8
