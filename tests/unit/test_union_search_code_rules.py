"""The import rules of hmrec.union_search (v2-s2-m3; AGENTS.md §5).

    - The plain modules load neither torch nor a torch-side module; no module loads lightgbm,
      the Ranker, the weekly pipeline, a label entry of M6-M9 or a module that tunes.
    - Only run and ceiling_measure read label sets (hmrec.eval.d_week_labels, D weeks only);
      r6_deep and the generation read none.
    - The first run generates no channel but R6 at 1,000 (r6_deep, from v2's R6 vectors by the
      torch path); the second run's generation (ceiling_generate) is the only module that
      imports channel code of hmrec.recall_v2. No module imports training code.
    - Part B's check (lock_check, v2-s2-m3) reads label sets only through
      ceiling_measure.ceiling_answers and reads the lock through hmrec.frozen_candidates.lock.
    - Only the milestone's scripts import the package; part C's modules use only its settings,
      the second run's settings and its parts.
A new module of the package must be added to its lists below.
"""

from pathlib import Path

from test_recall_search_code_rules import FORBIDDEN
from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "union_search"
FROZEN = SRC / "frozen_candidates"  # v2-s2-m3, parts B and C
PLAIN = (
    "__init__.py", "allocate.py", "context.py", "inclusion.py", "pairs.py", "settings.py",
    "tables.py",
    # the second run of part A (a uniform ceiling)
    "ceiling_context.py", "ceiling_measure.py", "ceiling_settings.py", "ceiling_tables.py",
    "channel_table.py", "material.py", "parts.py",
)  # fmt: skip
TORCH_SIDE = (
    "job.py", "r6_deep.py", "rrf.py", "run.py", "ceiling_generate.py", "ceiling_run.py",
    "lock_check.py",
)  # fmt: skip
LABEL_READERS = ("run.py", "ceiling_measure.py")
SCRIPTS = {
    REPO / "scripts" / name
    for name in (
        "v2_union_r6_deep.py", "v2_union_curve.py", "v2_ceiling_week.py", "v2_ceiling_tables.py",
        "v2_lock_check.py",
    )
}  # fmt: skip
TORCH_MODULES = (
    "torch",
    "hmrec.recall.twotower",
    "hmrec.gpu_compute.scoring",
    "hmrec.gpu_compute.device",
    *(f"hmrec.union_search.{name.removesuffix('.py')}" for name in TORCH_SIDE),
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


def test_only_run_reads_label_sets_and_nothing_trains() -> None:
    for name in (*PLAIN, *TORCH_SIDE):
        imports = imported_modules(PACKAGE / name)
        assert uses(imports, "hmrec.eval.d_week_labels") == (name in LABEL_READERS), name
        assert not uses(imports, "hmrec.recall_v2") or name == "ceiling_generate.py", name
        for module in (
            "hmrec.recall.twotower.train",
            "hmrec.recall.twotower.chain",
            "hmrec.r6_search.train",
            "hmrec.r12_search",
        ):
            assert not uses(imports, module), (name, module)


def test_the_lock_check_reads_labels_only_through_the_second_runs_entry() -> None:
    imports = imported_modules(PACKAGE / "lock_check.py")
    assert "hmrec.union_search.ceiling_measure.ceiling_answers" in imports
    assert "hmrec.eval.label_access.LOCK_CHECK_LABELS_PURPOSE" in imports
    frozen = {module for module in imports if module.startswith("hmrec.frozen_candidates")}
    assert frozen and all(module.startswith("hmrec.frozen_candidates.lock") for module in frozen)


def test_only_the_milestones_scripts_import_the_package() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path in SCRIPTS:
            continue
        imports = imported_modules(path)
        if FROZEN in path.parents:
            # Part B reads the channels' order of the second run's settings; part C writes and
            # reads its parts as the second run did. Nothing else.
            used = {
                module.split(".")[2]
                for module in imports
                if module.startswith("hmrec.union_search.")
            }
            assert used <= {"settings", "ceiling_settings", "parts"}, (path, used)
            continue
        stages = (SRC / "preranking", SRC / "ranking", SRC / "final_test", SRC / "kaggle",
                  SRC / "depth_followup", SRC / "tick_v2", SRC / "kept_weeks")  # fmt: skip
        if any(stage in path.parents for stage in stages):
            # v2-s3-m0, v2-s4-m0, v2-s5-m0: the label key's layout (pairs) and the parts of files.
            used = {m.split(".")[2] for m in imports if m.startswith("hmrec.union_search.")}
            assert used <= {"pairs", "parts"}, (path, used)
            continue
        assert not uses(imports, "hmrec.union_search"), path
