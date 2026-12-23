"""The import rules of hmrec.drills (v2-s6-m4, m5; AGENTS.md §5, §13; docs/mlops_v2.md §15).

    - every module is plain: neither torch nor lightgbm, checked by importing them in a fresh
      process;
    - no module opens a label set (the user's decision 4 of 2026-12-23: the door stays shut) or
      computes a metric, trains, publishes, or runs a task of the tick: a drill runs the tick's own
      commands from its milestone's images, never this package's;
    - no other code imports the package, except its three scripts.

A newly written module of the package must be added to the list below.
"""

import subprocess
import sys
from pathlib import Path

from test_final_test_code_rules import LIGHTGBM_ELSEWHERE, TORCH_SIDE_ELSEWHERE
from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "drills"
MODULES = (
    "__init__.py", "case.py", "cloud.py", "copies.py", "evidence.py", "folders.py", "judge.py",
    "judge_check.py", "judge_moves.py", "judge_publish.py", "judge_smoke.py", "judge_ticks.py",
    "preview.py", "reached.py", "scan.py", "settings.py", "spec.py", "watch.py", "written.py",
)  # fmt: skip
SCRIPTS = {
    REPO / "scripts" / name for name in ("v2_drill.py", "v2_drill_results.py", "v2_drill_scan.py")
}
FORBIDDEN = (
    # Every label entry, and the code that reads one.
    "hmrec.eval", "hmrec.tick_v2.answers", "hmrec.tick_v2.close", "hmrec.ranking.answers",
    "hmrec.preranking", "hmrec.final_test", "hmrec.kaggle", "hmrec.depth_followup",
    "hmrec.kept_weeks", "hmrec.weekly", "hmrec.pipeline_trial",
    # The tick's tasks and what moves a pointer or writes a release.
    "hmrec.tick_v2.job", "hmrec.tick_v2.job_tasks", "hmrec.tick_v2.publish",
    "hmrec.tick_v2.pointer", "hmrec.tick_v2.supersede", "hmrec.tick_v2.steps_torch",
    "hmrec.tick_v2.steps_lgb", "hmrec.tick_v2.shards_torch",
)  # fmt: skip


def test_the_list_is_complete_and_every_module_is_plain() -> None:
    assert sorted(MODULES) == sorted(path.name for path in PACKAGE.glob("*.py"))
    for name in MODULES:
        for module in (*TORCH_SIDE_ELSEWHERE, *LIGHTGBM_ELSEWHERE, *FORBIDDEN):
            assert not uses(imported_modules(PACKAGE / name), module), (name, module)
    names = [f"hmrec.drills.{name.removesuffix('.py')}" for name in MODULES]
    program = (
        "import importlib, sys\n"
        f"for name in {names!r}: importlib.import_module(name.removesuffix('.__init__'))\n"
        "print([side for side in ('torch', 'lightgbm') if side in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                            check=True)  # fmt: skip
    assert result.stdout.strip() == "[]"


def test_only_the_three_scripts_import_the_package() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path in SCRIPTS:
            continue
        assert not uses(imported_modules(path), "hmrec.drills"), path
    for script in SCRIPTS:
        if script.exists():
            top = imported_modules(script, top_level_only=True)
            for module in (*TORCH_SIDE_ELSEWHERE, *LIGHTGBM_ELSEWHERE, *FORBIDDEN):
                assert not uses(top, module), (script.name, module)
