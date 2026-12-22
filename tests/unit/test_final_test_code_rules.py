"""The import rules of hmrec.final_test (v2-s5-m0; AGENTS.md §5, §13; docs/proposal.md §5.14).

    - every module is on one side: plain (neither torch nor lightgbm, checked by importing it in a
      fresh process), the torch side (no lightgbm) or the LightGBM side (no torch);
    - only samples imports the T training door (hmrec.eval.t_train_labels), and only evaluate and
      gate import the evaluation's door (hmrec.eval.t_final_labels); only gate creates a permit;
    - no module that touches a T week imports a metric, the evaluation or its door;
    - only the context sets FrozenSettings.stage5_t_weeks;
    - no other code imports the package, except its three scripts, m2's package hmrec.kaggle and
      m3's hmrec.depth_followup with their scripts (v2-s5-m2 and v2-s5-m3 reuse m0's path by
      import, docs/proposal.md §5.15, §5.16), and stage 6's hmrec.tick_v2 and hmrec.kept_weeks
      (docs/mlops_v2.md §4, §12);
    - the scripts import no side at the top; the T table's copy of the wide statistics' header is
      stage 4's.

A newly written module of the package must be added to one of the lists below.
"""

import ast
import subprocess
import sys
from pathlib import Path

from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "final_test"
PLAIN = (
    "__init__.py", "settings.py", "eval_settings.py", "context.py", "records.py", "plan.py",
    "samples.py", "rehearsal.py", "predictions.py", "evaluate.py", "gate.py", "table.py",
    "job.py",
)  # fmt: skip
TORCH_SIDE = ("chains.py", "candidates.py", "week.py", "wide.py", "dcn.py")
LIGHTGBM_SIDE = ("prerank.py", "lgb.py")
SCRIPTS = {REPO / "scripts" / name for name in
           ("v2_final_test.py", "v2_final_test_status.py", "v2_final_eval.py")}  # fmt: skip
# The modules that touch a T week (everything but the evaluation, its gate and the rehearsal's
# comparisons, which refuse any week but V4).
T_PATH = tuple(name for name in (*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE)
               if name not in ("evaluate.py", "gate.py", "rehearsal.py",
                               "__init__.py"))  # fmt: skip
METRICS = ("hmrec.eval.metrics", "hmrec.ranking.baselines", "hmrec.eval.t_final_labels",
           "hmrec.final_test.evaluate", "hmrec.final_test.gate")  # fmt: skip
TORCH_SIDE_ELSEWHERE = (
    "torch", "hmrec.final_test.chains", "hmrec.final_test.candidates", "hmrec.final_test.week",
    "hmrec.final_test.wide", "hmrec.final_test.dcn", "hmrec.preranking.week",
    "hmrec.preranking.sources", "hmrec.ranking.week", "hmrec.ranking.wide",
    "hmrec.ranking.chain", "hmrec.frozen_candidates.week", "hmrec.frozen_candidates.chains",
    "hmrec.frozen_candidates.models",
)  # fmt: skip
LIGHTGBM_ELSEWHERE = ("lightgbm", "hmrec.final_test.prerank", "hmrec.final_test.lgb",
                      "hmrec.ranking.lgb_search", "hmrec.ranking.prerank_lgb",
                      "hmrec.preranking.lgb_search")  # fmt: skip


def module_name(file_name: str) -> str:
    return f"hmrec.final_test.{file_name.removesuffix('.py')}"


def test_every_module_is_on_one_listed_side() -> None:
    found = {path.name for path in PACKAGE.glob("*.py")}
    listed = [*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE]
    assert sorted(listed) == sorted(found) and len(set(listed)) == len(listed)
    for name in TORCH_SIDE:
        imports = imported_modules(PACKAGE / name)
        for module in LIGHTGBM_ELSEWHERE:
            assert not uses(imports, module), (name, module)
    for name in LIGHTGBM_SIDE:
        imports = imported_modules(PACKAGE / name)
        for module in TORCH_SIDE_ELSEWHERE:
            assert not uses(imports, module), (name, module)
    for name in PLAIN:
        imports = imported_modules(PACKAGE / name)
        for module in (*TORCH_SIDE_ELSEWHERE, *LIGHTGBM_ELSEWHERE):
            assert not uses(imports, module), (name, module)


def test_the_plain_modules_load_neither_side() -> None:
    names = [module_name(name) for name in PLAIN]
    program = (
        "import sys\n"
        + "".join(f"import {name}\n" for name in names)
        + "print('torch' in sys.modules, 'lightgbm' in sys.modules)\n"
    )
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                            check=True)  # fmt: skip
    assert result.stdout.split() == ["False", "False"]


def test_the_doors_to_labels_and_the_permit() -> None:
    for name in (*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE):
        imports = imported_modules(PACKAGE / name)
        assert uses(imports, "hmrec.eval.t_train_labels") == (name == "samples.py"), name
        door = uses(imports, "hmrec.eval.t_final_labels")
        assert door == (name in ("evaluate.py", "gate.py")), name
        assert not uses(imports, "hmrec.eval.fv_week_labels"), name
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        text = path.read_text(encoding="utf-8")
        if "FinalTestPermit(" in text and path.name != "t_final_labels.py":
            assert path == PACKAGE / "gate.py", path
        if "t_train_labels" in text and path.suffix == ".py" and "import" in text:
            imports = imported_modules(path)
            if uses(imports, "hmrec.eval.t_train_labels"):
                assert path == PACKAGE / "samples.py", path
        if path.name != "t_final_labels.py" and uses(imported_modules(path),
                                                     "hmrec.eval.t_final_labels"):  # fmt: skip
            assert path in (PACKAGE / "evaluate.py", PACKAGE / "gate.py"), path


def test_no_module_that_touches_a_t_week_imports_a_metric() -> None:
    for name in T_PATH:
        imports = imported_modules(PACKAGE / name)
        for module in METRICS:
            assert not uses(imports, module), (name, module)


def test_only_stage_5s_view_lets_a_t_week_through_part_c() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if "stage5_t_weeks=True" in path.read_text(encoding="utf-8"):
            assert path == PACKAGE / "context.py", path


def test_only_the_scripts_import_the_package() -> None:
    # v2-s5-m2 (hmrec.kaggle) and v2-s5-m3 (hmrec.depth_followup) reuse m0's path by import.
    # v2-s6-m1 (hmrec.tick_v2) and v2-s6-m3 (hmrec.kept_weeks) too.
    reusers = (SRC / "kaggle", SRC / "depth_followup", SRC / "tick_v2", SRC / "kept_weeks")
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path in SCRIPTS:
            continue
        if any(reuser in path.parents for reuser in reusers):
            continue
        if path.parent.name == "scripts" and path.name.startswith(("v2_kaggle", "v2_depth")):
            continue
        assert not uses(imported_modules(path), "hmrec.final_test"), path
    for script in SCRIPTS:
        top = imported_modules(script, top_level_only=True)
        for module in (*TORCH_SIDE_ELSEWHERE, *LIGHTGBM_ELSEWHERE):
            assert not uses(top, module), (script.name, module)


def tuple_literal(path: Path, name: str) -> tuple[str, ...]:
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return tuple(ast.literal_eval(node.value))
    raise AssertionError(f"{path.name} has no {name}")


def test_the_t_tables_stats_header_is_stage_4s() -> None:
    mine = tuple_literal(PACKAGE / "table.py", "STATS_COLUMNS")
    assert mine == tuple_literal(SRC / "ranking" / "wide.py", "STATS_COLUMNS")
