"""The import rules of hmrec.tick_v2 (v2-s6-m1; AGENTS.md §5, §13; docs/mlops_v2.md §4.2).

    - every module is on one side: plain (neither torch nor lightgbm, checked by importing them in
      a fresh process), the torch side (no lightgbm) or the LightGBM side (no torch);
    - only answers imports stage 6's door (hmrec.eval.s6_close_labels), and no other code of the
      project imports it;
    - no module imports stage 5's doors, its evaluation, its gate, its samples' door, the depth
      follow-up's door, or the packages of stage 5's m2 and m3, the trial or v1's pipeline;
    - only close imports a metric (ranking.baselines' AP@12 sums, the verification of the close);
    - no other code imports the package, except its script, which imports no side at the top.

A newly written module of the package must be added to one of the lists below.
"""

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
         "service_check.py", "signals.py", "compare_k.py", "compare_check7.py")  # fmt: skip
TORCH_SIDE = ("steps_torch.py", "close_samples.py", "compare_chains.py", "shards_torch.py",
              "check7.py")  # fmt: skip
LIGHTGBM_SIDE = ("steps_lgb.py",)
SCRIPT = REPO / "scripts" / "v2_tick.py"
# v2-s6-m2: the release commands (rollback, withdraw) and the service's check on the laptop.
SCRIPTS = (SCRIPT, REPO / "scripts" / "v2_release.py", REPO / "scripts" / "v2_service_check.py")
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


def test_only_the_script_imports_the_package() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path in SCRIPTS:
            continue
        assert not uses(imported_modules(path), "hmrec.tick_v2"), path
    for script in SCRIPTS:
        top = imported_modules(script, top_level_only=True)
        for module in (*TORCH_SIDE_ELSEWHERE, *LIGHTGBM_ELSEWHERE, *OWN_TORCH, *OWN_LIGHTGBM):
            assert not uses(top, module), (script.name, module)
