"""The import rules of hmrec.r6_search (v2-s2-m1; AGENTS.md §5).

    - The plain modules load neither torch nor a torch-side module; no module loads lightgbm,
      the Ranker, the weekly pipeline, a label entry of M6-M9 or a module that tunes.
    - Only measure and part_d read label sets (hmrec.eval.d_week_labels, D weeks only);
      update records its reads of a D week's purchases (hmrec.eval.label_access) and reads no
      label set.
    - Only part_d uses a channel of hmrec.recall_v2 (R7 again, with v2's R6 vectors).
    - v1's two-tower code is used by import, never copied: no module defines a loss, a tower
      or a training loop of its own.
    - Only the milestone's scripts import the package, and the search of R12 its plain
      modules and measure (v2-s2-m2).
A new module of the package must be added to its lists below.
"""

from pathlib import Path

from test_recall_search_code_rules import FORBIDDEN
from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "r6_search"
PLAIN = ("__init__.py", "context.py", "records.py", "select.py", "settings.py", "stages.py")
TORCH_SIDE = (
    "arrays.py",
    "job.py",
    "measure.py",
    "models.py",
    "part_d.py",
    "train.py",
    "update.py",
)
SCRIPTS = {
    REPO / "scripts" / name
    for name in (
        "v2_r6_arrays.py",
        "v2_r6_train.py",
        "v2_r6_measure.py",
        "v2_r6_select.py",
        "v2_r6_update.py",
        "v2_r6_part_d.py",
        "v2_r6_selected.py",
    )
}
TORCH_MODULES = (
    "torch",
    "hmrec.recall.twotower",
    "hmrec.recall.locked",
    "hmrec.gpu_compute.scoring",
    "hmrec.gpu_compute.device",
    *(f"hmrec.r6_search.{name.removesuffix('.py')}" for name in TORCH_SIDE),
)


def test_the_module_lists_are_complete() -> None:
    assert sorted(path.name for path in PACKAGE.glob("*.py")) == sorted(PLAIN + TORCH_SIDE)


def test_no_module_loads_lightgbm_and_only_the_torch_side_loads_torch() -> None:
    for name in (*PLAIN, *TORCH_SIDE):
        imports = imported_modules(PACKAGE / name)
        for module in FORBIDDEN:
            assert not uses(imports, module), f"{name} imports {module}"
    for name in PLAIN:
        imports = imported_modules(PACKAGE / name)
        for module in TORCH_MODULES:
            assert not uses(imports, module), f"{name} imports {module}"


def test_only_measure_and_part_d_read_label_sets() -> None:
    for name in (*PLAIN, *TORCH_SIDE):
        reads = uses(imported_modules(PACKAGE / name), "hmrec.eval.d_week_labels")
        assert reads == (name in ("measure.py", "part_d.py")), name
        assert uses(imported_modules(PACKAGE / name), "hmrec.recall_v2") == (name == "part_d.py")
    # The weekly update trains on a D week's purchases: it records each read first.
    update = imported_modules(PACKAGE / "update.py")
    assert "hmrec.eval.label_access.record_label_access" in update


def test_v1_code_is_imported_not_copied() -> None:
    train = imported_modules(PACKAGE / "train.py")
    assert "hmrec.recall.twotower.train.run_base_training" in train
    update = imported_modules(PACKAGE / "update.py")
    assert "hmrec.recall.twotower.chain.TwoTowerChainChannel" in update
    for name in (*PLAIN, *TORCH_SIDE):
        text = (PACKAGE / name).read_text(encoding="utf-8")
        for definition in ("class ItemTower", "class UserTower", "def multi_positive_logq_loss"):
            assert definition not in text, (name, definition)


# v2-s2-m2: the search of R12 reuses the records, the rules, the selection rows and the
# measuring of this search (tests/unit/test_r12_search_code_rules.py), never its jobs.
R12_SEARCH = SRC / "r12_search"
R12_MAY_IMPORT = ("context", "measure", "records", "select", "settings", "stages")
# v2-s2-m3: the union search checks the records of v2's R6 vectors (records only).
UNION_SEARCH = SRC / "union_search"
# v2-s2-m3, part C: the chains of v2's R6 are continued and scored with the search's settings,
# its model loading and its folder records.
FROZEN = SRC / "frozen_candidates"
FROZEN_MAY_IMPORT = ("models", "records", "settings")


def test_only_the_milestones_scripts_import_the_package() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path in SCRIPTS:
            continue
        imports = imported_modules(path)
        if UNION_SEARCH in path.parents:
            used = {module for module in imports if module.startswith("hmrec.r6_search.")}
            assert {module.split(".")[2] for module in used} <= {"records"}, path
            continue
        if FROZEN in path.parents:
            used = {module for module in imports if module.startswith("hmrec.r6_search.")}
            modules = {module.split(".")[2] for module in used}
            assert modules <= set(FROZEN_MAY_IMPORT), (path, modules)
            continue
        stages = (SRC / "final_test", SRC / "kaggle", SRC / "depth_followup", SRC / "tick_v2",
                  SRC / "kept_weeks")  # fmt: skip
        if any(stage in path.parents for stage in stages):
            # v2-s5-m0 (and v2-s5-m2's hmrec.kaggle, v2-s5-m3's hmrec.depth_followup): the
            # folder records, and R6's vectors of a
            # week from a chain model (as part C's week reads them:
            # hmrec.r6_search.models.week_vectors).
            used = {module for module in imports if module.startswith("hmrec.r6_search.")}
            assert {module.split(".")[2] for module in used} <= {"records", "models"}, path
            continue
        if SRC / "preranking" in path.parents or SRC / "ranking" in path.parents:
            # v2-s3-m0 and v2-s4-m0: the folder records of their outputs (commit, verify) only.
            used = {module for module in imports if module.startswith("hmrec.r6_search.")}
            assert {module.split(".")[2] for module in used} <= {"records"}, path
            continue
        if R12_SEARCH in path.parents or path.name == "v2_r12_selected.py":
            used = {module for module in imports if module.startswith("hmrec.r6_search.")}
            modules = {module.split(".")[2] for module in used}
            assert modules <= set(R12_MAY_IMPORT), (path, modules)
            continue
        assert not uses(imports, "hmrec.r6_search"), path
