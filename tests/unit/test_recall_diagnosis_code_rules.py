"""The import rules of the recall diagnosis of v2-s1-m1 (AGENTS.md §5, §13).

    - Only generate.py is on the torch side; no module loads lightgbm or the Ranker.
    - generate.py builds channels and never imports the D-week label entry; only
      evaluate.py imports it (hmrec.eval.d_week_labels).
    - No module imports the label entries of M6-M9, the pipeline, or a module that
      tunes or selects.
    - Only the scripts of the diagnosis import hmrec.recall_diagnosis, and the modules
      of eval/ it uses import nothing above them.
A new module of the diagnosis must be added to one of the two lists below.
"""

from pathlib import Path

from test_weekly_code_rules import LIGHTGBM_MODULES, imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "recall_diagnosis"
PLAIN_MODULES = (
    "__init__.py",
    "context.py",
    "evaluate.py",
    "measure.py",
    "prefix_check.py",
    "r6_models.py",
    "records.py",
    "settings.py",
    "tables.py",
)
TORCH_SIDE_MODULES = ("generate.py",)
SCRIPTS = (
    "v2_recall_generate.py",
    "v2_recall_diagnosis.py",
    "v2_recall_prefix_check.py",
    "v2_r6_chain.py",
)
LABEL_ENTRY = "hmrec.eval.d_week_labels"
FORBIDDEN = (
    *LIGHTGBM_MODULES,
    "hmrec.ranker",
    "hmrec.eval.final_eval",
    "hmrec.eval.diagnostic_labels",
    "hmrec.eval.t_eval_labels",
    "hmrec.eval.pipeline_labels",
    "hmrec.eval.monitor",
    "hmrec.eval.ranker_eval",
    "hmrec.diagnostics",
    "hmrec.t_eval",
    "hmrec.calibration",
    "hmrec.weekly",
    "hmrec.hpo",
    "hmrec.tracking",
)


def python_files() -> list[Path]:
    return [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]


def test_the_module_lists_are_complete() -> None:
    files = sorted(path.name for path in PACKAGE.glob("*.py"))
    assert files == sorted(PLAIN_MODULES + TORCH_SIDE_MODULES)


def test_only_generate_is_on_the_torch_side_and_nothing_loads_lightgbm() -> None:
    for name in (*PLAIN_MODULES, *TORCH_SIDE_MODULES):
        imports = imported_modules(PACKAGE / name)
        for module in FORBIDDEN:
            assert not uses(imports, module), f"{name} imports {module}"
    for name in PLAIN_MODULES:
        imports = imported_modules(PACKAGE / name)
        for module in ("torch", "hmrec.recall", "hmrec.vectors"):
            assert not uses(imports, module), f"{name} imports {module}"
    # The scripts import the torch side only inside the step process.
    script = imported_modules(REPO / "scripts" / "v2_recall_generate.py", top_level_only=True)
    assert not uses(script, "hmrec.recall_diagnosis.generate") and not uses(script, "torch")


def test_only_evaluate_reads_d_labels_and_generate_never_does() -> None:
    # v2-s1-m2: the equivalence table of the GPU benchmarks reads D labels too
    # (hmrec.gpu_compute.compare, tests/unit/test_gpu_compute_code_rules.py); v2-s2-m0: the
    # evaluation of the recall search (tests/unit/test_recall_search_code_rules.py).
    allowed = {
        PACKAGE / "evaluate.py",
        SRC / "gpu_compute" / "compare.py",
        SRC / "recall_search" / "evaluate.py",
        # v2-s2-m1: the week jobs of the search of R6 and its part D
        # (tests/unit/test_r6_search_code_rules.py).
        SRC / "r6_search" / "measure.py",
        SRC / "r6_search" / "part_d.py",
        # v2-s2-m2: the week jobs of the search of R12 (tests/unit/test_r12_search_code_rules.py).
        SRC / "r12_search" / "measure.py",
        # v2-s2-m3: the curve job of the union search (tests/unit/test_union_search_code_rules.py).
        SRC / "union_search" / "run.py",
        # v2-s2-m3: part A's second run, the measure step of each week and the tables job.
        SRC / "union_search" / "ceiling_measure.py",
    }
    for path in python_files():
        if path in allowed:
            continue
        assert not uses(imported_modules(path), LABEL_ENTRY), path
    for path in allowed:
        assert uses(imported_modules(path), LABEL_ENTRY), path
    for module in (LABEL_ENTRY, "hmrec.recall_diagnosis.evaluate", "hmrec.recall_diagnosis.tables"):
        assert not uses(imported_modules(PACKAGE / "generate.py"), module)


def test_only_the_scripts_of_the_diagnosis_import_it() -> None:
    # v2-s1-m2: the GPU benchmarks run on the same batch path (hmrec.gpu_compute and
    # its two scripts, tests/unit/test_gpu_compute_code_rules.py); v2-s2-m0: the recall
    # search too (hmrec.recall_search and its scripts, test_recall_search_code_rules.py).
    others = (
        "v2_gpu_bench.py",
        "v2_gpu_smoke.py",
        "v2_search_generate.py",
        "v2_search_evaluate.py",
        "v2_r6_arrays.py",
        "v2_r6_train.py",
        "v2_r6_measure.py",
        "v2_r6_select.py",
        "v2_r6_update.py",
        "v2_r6_part_d.py",
        "v2_r12_train.py",
        "v2_r12_measure.py",
        "v2_r12_select.py",
        "v2_r12_update.py",
        "v2_r12_part_d.py",
        "v2_r12_timing.py",
        "v2_union_r6_deep.py",
        "v2_union_curve.py",
        "v2_frozen_chain.py",
        "v2_frozen_week.py",
        "v2_frozen_check.py",
        "v2_recall_lock.py",
        "v2_ceiling_week.py",
        "v2_ceiling_tables.py",
        "v2_lock_check.py",
        # v2-s3-m0: the jobs of stage 3 run on the same batch path.
        "v2_prerank_chain.py",
        "v2_prerank_week.py",
        "v2_prerank_lgb_timing.py",
        "v2_prerank_cold_timing.py",
        # v2-s3-m1: the search's jobs too.
        "v2_prerank_search.py",
        # v2-s3-m2: the lock's jobs (the panels), and the lock's script (its committed check).
        "v2_prerank_panels.py",
        "v2_prerank_lock.py",
        # v2-s4-m0: the jobs of stage 4 run on the same batch path.
        "v2_rank_chain.py",
        "v2_rank_week.py",
        "v2_rank_prerank.py",
        "v2_rank_wide.py",
        "v2_rank_labels.py",
        "v2_rank_timing.py",
        # v2-s4-m1: the search of the LightGBM ranker.
        "v2_rank_search.py",
        # v2-s4-m2: phase A of DCNv2.
        "v2_rank_dcn.py",
        # v2-s4-m2: phase B of DCNv2.
        "v2_rank_dcn_search.py",
        # v2-s4-m3: the arms side by side and the lock.
        "v2_rank_final.py",
        # v2-s5-m0: the stage-5 path, its walk, and the one evaluation (run in m1).
        "v2_final_test.py",
        "v2_final_test_status.py",
        "v2_final_eval.py",
        # v2-s5-m2: the Kaggle week's parts.
        "v2_kaggle.py",
        # v2-s5-m3: the depth-1,500 follow-up's parts.
        "v2_depth.py",
        # v2-s6-m3: the score sources' history and limits, and R12's repeats on V4.
        "v2_score_history.py",
        "v2_score_limits.py",
        "v2_r12_repeats.py",
    )
    allowed = {REPO / "scripts" / name for name in (*SCRIPTS, *others)}
    # v2-s2-m1: the search of R6 runs on the same batch path (its state, records, context);
    # v2-s2-m2: the search of R12 too.
    packages = (
        PACKAGE,
        SRC / "gpu_compute",
        SRC / "recall_search",
        SRC / "r6_search",
        SRC / "r12_search",
        SRC / "union_search",
        SRC / "frozen_candidates",
        SRC / "preranking",
        SRC / "ranking",
        SRC / "final_test",
        SRC / "kaggle",
        SRC / "depth_followup",
        SRC / "tick_v2",  # v2-s6-m1: the tick reuses stage 5's path
        SRC / "kept_weeks",  # v2-s6-m3: the kept weeks, read or run again on stage 5's path
        SRC / "drills",  # v2-s6-m4: drill 9b's scan and agreement, two jobs on the batch path
    )
    for path in python_files():
        if path in allowed or any(package in path.parents for package in packages):
            continue
        assert not uses(imported_modules(path), "hmrec.recall_diagnosis"), path
    for name in ("slices.py", "label_access.py", "d_week_labels.py"):
        imports = imported_modules(SRC / "eval" / name)
        for module in ("hmrec.recall", "torch", "hmrec.recall_diagnosis", *FORBIDDEN):
            assert not uses(imports, module), f"eval/{name} imports {module}"
