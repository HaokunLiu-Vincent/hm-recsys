"""The import rules of hmrec.tick_v2 (v2-s6-m1; AGENTS.md §5, §13; docs/mlops_v2.md §4.2).

    - every module is on one side: plain (neither torch nor lightgbm, checked by importing them in
      a fresh process), the torch side (no lightgbm) or the LightGBM side (no torch);
    - only answers imports stage 6's door (hmrec.eval.s6_close_labels), and no other code of the
      project imports it;
    - no module imports stage 5's doors, its evaluation, its gate, its samples' door, the depth
      follow-up's door, or the packages of stage 5's m2 and m3, the trial or v1's pipeline;
    - only close imports a metric (ranking.baselines' AP@12 sums, the verification of the close);
    - every step that opens a chain's checkpoint asks the file for its week first (v2-s6-m5);
    - no other code imports the package, except its scripts, which import no side at the top,
      hmrec.kept_weeks with its scripts (v2-s6-m3: the same signals and steps on kept weeks), and
      hmrec.drills with its scripts (v2-s6-m4: the preparation and the checks of the drills).

A newly written module of the package must be added to one of the lists below.
"""

import ast
import subprocess
import sys
from pathlib import Path

from test_final_test_code_rules import LIGHTGBM_ELSEWHERE, TORCH_SIDE_ELSEWHERE
from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "tick_v2"
PLAIN = ("__init__.py", "layout.py", "settings.py", "records.py", "guard.py", "bootstrap.py",
         "inputs.py", "view.py", "task.py", "job.py", "job_tasks.py", "alerts.py", "release.py",
         "publish.py", "monitoring.py", "steps_plain.py", "close.py", "answers.py", "probe.py",
         "pipelines.py", "compare.py", "supersede.py", "shards.py", "buyers_view.py",
         "serving_form.py", "publish_full.py", "pointer.py", "retention.py", "compare_full.py",
         "service_check.py", "signals.py", "compare_k.py", "compare_check7.py", "read_once.py",
         "move_timing.py", "tries.py", "rules.py", "recall_sums.py", "score_sources.py",
         "score_limits.py", "score_signals.py", "job_signals.py", "release_trace.py",
         "stop_signal.py", "read_releases.py", "chain_weeks.py")  # fmt: skip
TORCH_SIDE = ("steps_torch.py", "close_samples.py", "compare_chains.py", "shards_torch.py",
              "check7.py", "compare_repeat.py", "compare_remade.py",
              "compare_smoke.py")  # fmt: skip
LIGHTGBM_SIDE = ("steps_lgb.py", "gains.py")
SCRIPT = REPO / "scripts" / "v2_tick.py"
# v2-s6-m2: the release commands (rollback, withdraw) and the service's check on the laptop.
SCRIPTS = (SCRIPT, REPO / "scripts" / "v2_release.py", REPO / "scripts" / "v2_service_check.py")
# v2-s6-m3: the history of the score sources' signals, their limits, and R12's repeats on V4.
KEPT_WEEKS_SCRIPTS = {
    REPO / "scripts" / name
    for name in ("v2_score_history.py", "v2_score_limits.py", "v2_r12_repeats.py")
}
# v2-s6-m4: what prepares and checks the drills (tests/unit/test_drills_code_rules.py).
DRILL_SCRIPTS = {
    REPO / "scripts" / name for name in ("v2_drill.py", "v2_drill_results.py", "v2_drill_scan.py")
}
OWN_TORCH = tuple(f"hmrec.tick_v2.{name.removesuffix('.py')}" for name in TORCH_SIDE)
OWN_LIGHTGBM = tuple(f"hmrec.tick_v2.{name.removesuffix('.py')}" for name in LIGHTGBM_SIDE)
DOOR = "hmrec.eval.s6_close_labels"
FORBIDDEN = (
    "hmrec.final_test.evaluate", "hmrec.final_test.gate", "hmrec.final_test.samples",
    "hmrec.eval.t_final_labels", "hmrec.eval.t_train_labels", "hmrec.eval.k_train_labels",
    "hmrec.eval.depth_t_labels", "hmrec.eval.df_week_labels", "hmrec.eval.d_week_labels",
    "hmrec.kaggle", "hmrec.depth_followup", "hmrec.pipeline_trial", "hmrec.weekly",
)  # fmt: skip
METRICS = ("hmrec.eval.metrics", "hmrec.ranking.baselines")
# What opens a chain's checkpoint, what asks it for its week (hmrec.tick_v2.chain_weeks), and the
# modules of the acceptance, which run in no tick.
OPENERS = {"located", "run_t_chain", "run_candidate_step", "run_week_step"}
ASKERS = {"require_checkpoint", "require_own", "require_parent"}
NOT_IN_A_TICK = ("compare", "check7", "move_timing", "read_releases")


def test_every_module_is_on_one_listed_side() -> None:
    found = {path.name for path in PACKAGE.glob("*.py")}
    listed = [*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE]
    assert sorted(listed) == sorted(found) and len(set(listed)) == len(listed)
    for name in TORCH_SIDE:
        for module in (*LIGHTGBM_ELSEWHERE, *OWN_LIGHTGBM):
            assert not uses(imported_modules(PACKAGE / name), module), (name, module)
    for name in LIGHTGBM_SIDE:
        for module in (*TORCH_SIDE_ELSEWHERE, *OWN_TORCH):
            assert not uses(imported_modules(PACKAGE / name), module), (name, module)
    for name in PLAIN:
        top = imported_modules(PACKAGE / name, top_level_only=True)
        for module in (*TORCH_SIDE_ELSEWHERE, *LIGHTGBM_ELSEWHERE, *OWN_TORCH, *OWN_LIGHTGBM):
            assert not uses(top, module), (name, module)


def test_the_plain_modules_load_neither_side() -> None:
    names = [f"hmrec.tick_v2.{name.removesuffix('.py')}" for name in PLAIN]
    program = ("import sys\n" + "".join(f"import {name}\n" for name in names)
               + "print('torch' in sys.modules, 'lightgbm' in sys.modules)\n")  # fmt: skip
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                            check=True)  # fmt: skip
    assert result.stdout.split() == ["False", "False"]


def test_only_answers_opens_labels_and_nothing_imports_stage_5s_doors() -> None:
    for name in (*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE):
        imports = imported_modules(PACKAGE / name)
        assert uses(imports, DOOR) == (name == "answers.py"), name
        for module in FORBIDDEN:
            assert not uses(imports, module), (name, module)
        for module in METRICS:
            assert not uses(imports, module) or name == "close.py", (name, module)
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if path in (PACKAGE / "answers.py", SRC / "eval" / "s6_close_labels.py"):
            continue
        assert not uses(imported_modules(path), DOOR), path


def called_names(function: ast.FunctionDef) -> set[str]:
    """The plain names a function calls."""
    calls = [node.func for node in ast.walk(function) if isinstance(node, ast.Call)]
    return {called.id for called in calls if isinstance(called, ast.Name)}


def test_every_step_that_opens_a_chains_checkpoint_asks_it_for_its_week() -> None:
    # A new step that opens one must ask too, and must be added here on purpose. Two callers open
    # none: full_candidate_step hands R6's vectors to r6_vectors_step, and its other steps read
    # vectors; fit_week is o1-base's fit of R5.
    asking, not_asking = set(), set()
    for name in (*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE):
        if name.startswith(NOT_IN_A_TICK):
            continue
        tree = ast.parse((PACKAGE / name).read_text(encoding="utf-8"))
        for function in [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]:
            called = called_names(function)
            if called & OPENERS:
                (asking if called & ASKERS else not_asking).add(function.name)
    assert asking == {"copy_bootstrap_checkpoint", "chain_step", "candidates_step", "week_step",
                      "r6_vectors_step", "full_week_step"}  # fmt: skip
    assert not_asking == {"full_candidate_step", "fit_week"}


def test_only_the_scripts_the_kept_weeks_and_the_drills_import_the_package() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path in SCRIPTS:
            continue
        if SRC / "kept_weeks" in path.parents or path in KEPT_WEEKS_SCRIPTS:
            continue
        if SRC / "drills" in path.parents or path in DRILL_SCRIPTS:
            continue
        assert not uses(imported_modules(path), "hmrec.tick_v2"), path
    for script in SCRIPTS:
        top = imported_modules(script, top_level_only=True)
        for module in (*TORCH_SIDE_ELSEWHERE, *LIGHTGBM_ELSEWHERE, *OWN_TORCH, *OWN_LIGHTGBM):
            assert not uses(top, module), (script.name, module)
