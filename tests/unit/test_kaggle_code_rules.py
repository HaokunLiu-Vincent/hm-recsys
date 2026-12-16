"""The import rules of hmrec.kaggle (v2-s5-m2; AGENTS.md §5, §13; docs/proposal.md §5.15).

    - every module is on one side: plain (neither torch nor lightgbm, checked by importing them in
      a fresh process), the torch side (no lightgbm) or the LightGBM side (no torch);
    - only samples imports the door of T4's training labels (hmrec.eval.k_train_labels), and no
      other code of the project imports it;
    - no module imports a metric or another label door (K has no labels; T4's labels are training
      labels only);
    - no other code imports the package, except its three scripts, which import no side at the
      top.

A newly written module of the package must be added to one of the lists below.
"""

import subprocess
import sys
from pathlib import Path

from test_final_test_code_rules import LIGHTGBM_ELSEWHERE, TORCH_SIDE_ELSEWHERE
from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "kaggle"
PLAIN = ("__init__.py", "settings.py", "weeks.py", "context.py", "plan.py", "r5_check.py",
         "submission.py", "file_check.py", "table.py", "verdict.py", "finish.py")  # fmt: skip
TORCH_SIDE = ("base.py", "shard_torch.py", "compare.py", "samples.py", "dcn.py")
LIGHTGBM_SIDE = ("shard_lgb.py", "train_lgb.py")
SCRIPTS = {REPO / "scripts" / name for name in
           ("v2_kaggle.py", "v2_kaggle_status.py", "v2_kaggle_verdict.py")}  # fmt: skip
KAGGLE_TORCH = tuple(f"hmrec.kaggle.{name.removesuffix('.py')}" for name in TORCH_SIDE)
KAGGLE_LIGHTGBM = tuple(f"hmrec.kaggle.{name.removesuffix('.py')}" for name in LIGHTGBM_SIDE)
DOOR = "hmrec.eval.k_train_labels"
OTHER_DOORS = ("hmrec.eval.metrics", "hmrec.ranking.baselines", "hmrec.eval.t_final_labels",
               "hmrec.eval.t_train_labels", "hmrec.eval.fv_week_labels",
               "hmrec.eval.df_week_labels", "hmrec.eval.d_week_labels",
               "hmrec.final_test.evaluate", "hmrec.final_test.gate",
               "hmrec.final_test.samples", "hmrec.eval.depth_t_labels")  # fmt: skip


def test_every_module_is_on_one_listed_side() -> None:
    found = {path.name for path in PACKAGE.glob("*.py")}
    listed = [*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE]
    assert sorted(listed) == sorted(found) and len(set(listed)) == len(listed)
    for name in TORCH_SIDE:
        for module in (*LIGHTGBM_ELSEWHERE, *KAGGLE_LIGHTGBM):
            assert not uses(imported_modules(PACKAGE / name), module), (name, module)
    for name in LIGHTGBM_SIDE:
        for module in (*TORCH_SIDE_ELSEWHERE, *KAGGLE_TORCH):
            assert not uses(imported_modules(PACKAGE / name), module), (name, module)
    for name in PLAIN:
        for module in (*TORCH_SIDE_ELSEWHERE, *LIGHTGBM_ELSEWHERE, *KAGGLE_TORCH,
                       *KAGGLE_LIGHTGBM):  # fmt: skip
            assert not uses(imported_modules(PACKAGE / name), module), (name, module)


def test_the_plain_modules_load_neither_side() -> None:
    names = [f"hmrec.kaggle.{name.removesuffix('.py')}" for name in PLAIN]
    program = ("import sys\n" + "".join(f"import {name}\n" for name in names)
               + "print('torch' in sys.modules, 'lightgbm' in sys.modules)\n")  # fmt: skip
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                            check=True)  # fmt: skip
    assert result.stdout.split() == ["False", "False"]


def test_only_samples_opens_t4s_labels_and_nothing_reads_a_metric() -> None:
    for name in (*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE):
        imports = imported_modules(PACKAGE / name)
        assert uses(imports, DOOR) == (name == "samples.py"), name
        for module in OTHER_DOORS:
            assert not uses(imports, module), (name, module)
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if path in (PACKAGE / "samples.py", SRC / "eval" / "k_train_labels.py"):
            continue
        assert not uses(imported_modules(path), DOOR), path


def test_only_the_scripts_import_the_package() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path in SCRIPTS:
            continue
        assert not uses(imported_modules(path), "hmrec.kaggle"), path
    for script in SCRIPTS:
        top = imported_modules(script, top_level_only=True)
        for module in (*TORCH_SIDE_ELSEWHERE, *LIGHTGBM_ELSEWHERE, *KAGGLE_TORCH, *KAGGLE_LIGHTGBM):
            assert not uses(top, module), (script.name, module)
