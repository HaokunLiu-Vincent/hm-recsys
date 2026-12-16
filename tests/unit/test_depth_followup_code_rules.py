"""The import rules of hmrec.depth_followup (v2-s5-m3; AGENTS.md §5, §13; docs/proposal.md §5.16).

    - every module is on one side: plain (neither torch nor lightgbm, checked by importing them in
      a fresh process), the torch side (no lightgbm) or the LightGBM side (no torch);
    - only answers imports m3's T door (hmrec.eval.depth_t_labels) and stage 4's F/V door
      (through hmrec.ranking.answers), and no other code of the project imports m3's T door;
    - no module imports m1's evaluation, its gate or its doors, m0's or m2's training doors, or a
      module of DCNv2 (the experiment is the LightGBM arm only);
    - only evaluate imports a metric;
    - no other code imports the package, except its two scripts, which import no side at the top.

A newly written module of the package must be added to one of the lists below.
"""

import subprocess
import sys
from pathlib import Path

from test_final_test_code_rules import LIGHTGBM_ELSEWHERE, TORCH_SIDE_ELSEWHERE
from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "depth_followup"
PLAIN = ("__init__.py", "settings.py", "context.py", "records.py", "plan.py", "job.py",
         "answers.py", "samples.py", "readings.py", "evaluate.py", "costs.py")  # fmt: skip
TORCH_SIDE = ("week.py", "wide.py")
LIGHTGBM_SIDE = ("prerank.py", "lgb.py")
SCRIPTS = {REPO / "scripts" / name
           for name in ("v2_depth.py", "v2_depth_status.py", "v2_depth_costs.py")}  # fmt: skip
OWN_TORCH = tuple(f"hmrec.depth_followup.{name.removesuffix('.py')}" for name in TORCH_SIDE)
OWN_LIGHTGBM = tuple(f"hmrec.depth_followup.{name.removesuffix('.py')}" for name in LIGHTGBM_SIDE)
DOOR = "hmrec.eval.depth_t_labels"
FV_DOORS = ("hmrec.eval.fv_week_labels", "hmrec.ranking.answers")
FORBIDDEN = (
    "hmrec.final_test.evaluate", "hmrec.final_test.gate", "hmrec.eval.t_final_labels",
    "hmrec.eval.t_train_labels", "hmrec.eval.k_train_labels", "hmrec.final_test.samples",
    "hmrec.eval.df_week_labels", "hmrec.eval.d_week_labels", "hmrec.kaggle",
    "hmrec.final_test.dcn", "hmrec.ranking.dcn_model", "hmrec.ranking.dcn_train",
    "hmrec.ranking.dcn_score", "hmrec.ranking.dcn_search_job", "hmrec.ranking.final_dcn",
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
        for module in (*TORCH_SIDE_ELSEWHERE, *LIGHTGBM_ELSEWHERE, *OWN_TORCH, *OWN_LIGHTGBM):
            assert not uses(imported_modules(PACKAGE / name), module), (name, module)


def test_the_plain_modules_load_neither_side() -> None:
    names = [f"hmrec.depth_followup.{name.removesuffix('.py')}" for name in PLAIN]
    program = ("import sys\n" + "".join(f"import {name}\n" for name in names)
               + "print('torch' in sys.modules, 'lightgbm' in sys.modules)\n")  # fmt: skip
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                            check=True)  # fmt: skip
    assert result.stdout.split() == ["False", "False"]


def test_only_answers_opens_labels_and_nothing_imports_m1s_doors_or_dcnv2() -> None:
    for name in (*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE):
        imports = imported_modules(PACKAGE / name)
        assert uses(imports, DOOR) == (name == "answers.py"), name
        for module in FV_DOORS:
            assert not uses(imports, module) or name == "answers.py", (name, module)
        for module in FORBIDDEN:
            assert not uses(imports, module), (name, module)
        for module in METRICS:
            assert not uses(imports, module) or name == "evaluate.py", (name, module)
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if path in (PACKAGE / "answers.py", SRC / "eval" / "depth_t_labels.py"):
            continue
        assert not uses(imported_modules(path), DOOR), path


def test_only_the_scripts_import_the_package() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path in SCRIPTS:
            continue
        assert not uses(imported_modules(path), "hmrec.depth_followup"), path
    for script in SCRIPTS:
        top = imported_modules(script, top_level_only=True)
        for module in (*TORCH_SIDE_ELSEWHERE, *LIGHTGBM_ELSEWHERE, *OWN_TORCH, *OWN_LIGHTGBM):
            assert not uses(top, module), (script.name, module)
