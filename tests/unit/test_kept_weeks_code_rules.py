"""The import rules of hmrec.kept_weeks (v2-s6-m3; AGENTS.md §5, §13; docs/mlops_v2.md §12.4-5).

    - every module is on one side: plain (neither torch nor lightgbm, checked by importing them in
      a fresh process), the torch side (no lightgbm) or the LightGBM side (no torch);
    - only answers opens label sets, and only through stage 4's F and V door
      (hmrec.ranking.answers): no label of a T week (the user's decision 6 of 2026-12-22);
    - only repeats_compare and repeats_evaluate import a metric (V4's MAP@12);
    - no module imports a door, an evaluation or a training of the T weeks, or the tick's own tasks;
    - no other code imports the package, except its three scripts, which import no side at the top.

A newly written module of the package must be added to one of the lists below.
"""

import subprocess
import sys
from pathlib import Path

from test_final_test_code_rules import LIGHTGBM_ELSEWHERE, TORCH_SIDE_ELSEWHERE
from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "kept_weeks"
PLAIN = ("__init__.py", "answers.py", "records.py", "history_settings.py", "history_context.py",
         "history.py", "losses.py", "limits.py", "repeats_settings.py", "repeats_context.py",
         "repeats_job.py", "repeats_inputs.py", "repeats_compare.py",
         "repeats_evaluate.py")  # fmt: skip
TORCH_SIDE = ("history_torch.py", "repeats_chain.py", "repeats_torch.py")
LIGHTGBM_SIDE = ("history_lgb.py", "repeats_lgb.py")
SCRIPTS = {REPO / "scripts" / name for name in
           ("v2_score_history.py", "v2_score_limits.py", "v2_r12_repeats.py")}  # fmt: skip
OWN_TORCH = tuple(f"hmrec.kept_weeks.{name.removesuffix('.py')}" for name in TORCH_SIDE)
OWN_LIGHTGBM = tuple(f"hmrec.kept_weeks.{name.removesuffix('.py')}" for name in LIGHTGBM_SIDE)
TICK_TORCH = ("hmrec.tick_v2.steps_torch", "hmrec.tick_v2.compare_chains",
              "hmrec.tick_v2.close_samples", "hmrec.tick_v2.shards_torch",
              "hmrec.tick_v2.check7", "hmrec.tick_v2.compare_repeat",
              "hmrec.tick_v2.compare_remade")  # fmt: skip
TICK_LIGHTGBM = ("hmrec.tick_v2.steps_lgb", "hmrec.tick_v2.gains")
FV_DOORS = ("hmrec.eval.fv_week_labels", "hmrec.ranking.answers")
METRICS = ("hmrec.eval.metrics", "hmrec.ranking.baselines")
WITH_METRICS = ("repeats_compare.py", "repeats_evaluate.py")
FORBIDDEN = (
    # The doors and evaluations of the T weeks, and every other label entry.
    "hmrec.eval.s6_close_labels", "hmrec.eval.t_final_labels", "hmrec.eval.t_train_labels",
    "hmrec.eval.k_train_labels", "hmrec.eval.depth_t_labels", "hmrec.eval.df_week_labels",
    "hmrec.eval.d_week_labels", "hmrec.final_test.evaluate", "hmrec.final_test.gate",
    "hmrec.final_test.samples", "hmrec.kaggle", "hmrec.depth_followup",
    # Training: the repeats score with the record's models.
    "hmrec.final_test.dcn", "hmrec.ranking.dcn_train",
    # The tick's tasks, its label reader and its publishing.
    "hmrec.tick_v2.answers", "hmrec.tick_v2.close", "hmrec.tick_v2.publish",
    "hmrec.tick_v2.job_tasks", "hmrec.tick_v2.job",
)  # fmt: skip


def test_every_module_is_on_one_listed_side() -> None:
    found = {path.name for path in PACKAGE.glob("*.py")}
    listed = [*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE]
    assert sorted(listed) == sorted(found) and len(set(listed)) == len(listed)
    torch_modules = (*TORCH_SIDE_ELSEWHERE, *TICK_TORCH, *OWN_TORCH)
    lightgbm_modules = (*LIGHTGBM_ELSEWHERE, *TICK_LIGHTGBM, *OWN_LIGHTGBM)
    for name in (*PLAIN, *TORCH_SIDE):
        for module in lightgbm_modules:
            assert not uses(imported_modules(PACKAGE / name), module), (name, module)
    for name in (*PLAIN, *LIGHTGBM_SIDE):
        for module in torch_modules:
            assert not uses(imported_modules(PACKAGE / name), module), (name, module)


def test_the_plain_modules_load_neither_side() -> None:
    names = [f"hmrec.kept_weeks.{name.removesuffix('.py')}" for name in PLAIN]
    program = ("import sys\n" + "".join(f"import {name}\n" for name in names)
               + "print('torch' in sys.modules, 'lightgbm' in sys.modules)\n")  # fmt: skip
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                            check=True)  # fmt: skip
    assert result.stdout.split() == ["False", "False"]


def test_only_answers_opens_labels_and_only_of_f_and_v_weeks() -> None:
    for name in (*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE):
        imports = imported_modules(PACKAGE / name)
        assert uses(imports, "hmrec.ranking.answers") == (name == "answers.py"), name
        for module in FV_DOORS:
            assert not uses(imports, module) or name == "answers.py", (name, module)
        for module in FORBIDDEN:
            assert not uses(imports, module), (name, module)
        for module in METRICS:
            assert not uses(imports, module) or name in WITH_METRICS, (name, module)


def test_only_the_scripts_import_the_package() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path in SCRIPTS:
            continue
        assert not uses(imported_modules(path), "hmrec.kept_weeks"), path
    for script in SCRIPTS:
        top = imported_modules(script, top_level_only=True)
        for module in (*TORCH_SIDE_ELSEWHERE, *LIGHTGBM_ELSEWHERE, *OWN_TORCH, *OWN_LIGHTGBM):
            assert not uses(top, module), (script.name, module)
