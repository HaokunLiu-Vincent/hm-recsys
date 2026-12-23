"""The import rules of hmrec.gpu_compute and hmrec.local_inputs (v2-s1-m2; AGENTS.md §5, §13).

    - Only device, scoring, smoke and bench load torch; no module loads lightgbm or the
      Ranker, the weekly pipeline, the label entries of M6-M9 or a module that tunes.
    - Only compare reads labels (hmrec.eval.d_week_labels, D weeks only).
    - plan, the parent of a benchmark job, loads no torch.
    - hmrec.local_inputs is a bottom-layer module: the standard library and
      hmrec.data_manifest only.
    - image_check (the build-time library check of the GPU image) imports only the
      standard library: it runs in the image before anything is loaded.
    - hmrec.job_once is a bottom-layer module: the standard library and
      hmrec.logging_utils only.
    - Only the scripts of the milestone and the batch path of v2-s1-m1 import the package.
A new module of the package must be added to one of the two lists below.
"""

from pathlib import Path

from test_weekly_code_rules import LIGHTGBM_MODULES, imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "gpu_compute"
PLAIN_MODULES = (
    "__init__.py",
    "compare.py",
    "devices.py",
    "equivalence.py",
    "image_check.py",
    "inputs_bench.py",
    "plan.py",
    "records.py",
    "rule.py",
    "settings.py",
)
TORCH_SIDE_MODULES = ("bench.py", "device.py", "scoring.py", "smoke.py")
FORBIDDEN = (
    *LIGHTGBM_MODULES,
    "hmrec.ranker",
    "hmrec.weekly",
    "hmrec.hpo",
    "hmrec.final",
    "hmrec.diagnostics",
    "hmrec.t_eval",
    "hmrec.calibration",
    "hmrec.tracking",
    "hmrec.eval.final_eval",
    "hmrec.eval.diagnostic_labels",
    "hmrec.eval.t_eval_labels",
    "hmrec.eval.pipeline_labels",
    "hmrec.eval.monitor",
    "hmrec.eval.ranker_eval",
)
IMPORTERS = {
    # v2-s5-m0: the evaluation's script copies its inputs to the local folder of the settings.
    REPO / "scripts" / "v2_final_eval.py",
    REPO / "scripts" / "v2_gpu_smoke.py",
    REPO / "scripts" / "v2_gpu_bench.py",
    REPO / "scripts" / "v2_gpu_image_check.py",
    REPO / "scripts" / "v2_gpu_devices.py",
    # v2-s2-m0: the recall search scores vectors by the torch path on the CPU
    # (hmrec.gpu_compute.scoring) and copies its inputs to the local folder of the settings.
    REPO / "scripts" / "v2_search_generate.py",
    REPO / "scripts" / "v2_search_evaluate.py",
    SRC / "recall_search" / "generate.py",
    REPO / "scripts" / "v2_recall_generate.py",
    REPO / "scripts" / "v2_recall_diagnosis.py",
    SRC / "recall_diagnosis" / "context.py",
    # v2-s2-m1: the search of R6 takes its device from the v2 runtime, measures the GPU's
    # peak memory, scores by the torch path on the CPU and copies its inputs to local disk.
    SRC / "r6_search" / "job.py",
    SRC / "r6_search" / "measure.py",
    SRC / "r6_search" / "part_d.py",
    SRC / "r6_search" / "train.py",
    SRC / "r6_search" / "update.py",
    # v2-s2-m2: the search of R12 does the same.
    SRC / "r12_search" / "job.py",
    SRC / "r12_search" / "measure.py",
    SRC / "r12_search" / "part_d.py",
    SRC / "r12_search" / "train.py",
    SRC / "r12_search" / "update.py",
    # v2-s2-m3: the union search scores R6 at 1,000 by the torch path and copies its inputs.
    SRC / "union_search" / "job.py",
    SRC / "union_search" / "r6_deep.py",
    # v2-s2-m3, part C: the chains take their device from the v2 runtime and measure the
    # GPU's peak; the week jobs score R6 and R12 by the torch path; the jobs copy their inputs.
    SRC / "frozen_candidates" / "chains.py",
    SRC / "frozen_candidates" / "job.py",
    SRC / "frozen_candidates" / "week.py",
    # v2-s2-m3, part A's second run: the jobs copy their inputs; the generation scores R5, R6
    # and R12 by the torch path on the CPU.
    SRC / "union_search" / "ceiling_context.py",
    SRC / "union_search" / "ceiling_generate.py",
}


def python_files() -> list[Path]:
    return [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]


def test_the_module_lists_are_complete() -> None:
    files = sorted(path.name for path in PACKAGE.glob("*.py"))
    assert files == sorted(PLAIN_MODULES + TORCH_SIDE_MODULES)


def test_no_module_loads_lightgbm_and_only_the_torch_side_loads_torch() -> None:
    for name in (*PLAIN_MODULES, *TORCH_SIDE_MODULES):
        imports = imported_modules(PACKAGE / name)
        for module in FORBIDDEN:
            assert not uses(imports, module), f"{name} imports {module}"
    for name in PLAIN_MODULES:
        imports = imported_modules(PACKAGE / name)
        for module in ("torch", "hmrec.gpu_compute.bench", "hmrec.gpu_compute.device"):
            assert not uses(imports, module), f"{name} imports {module}"
    # The parent of a benchmark job starts steps; torch is imported only in a step process.
    script = imported_modules(REPO / "scripts" / "v2_gpu_bench.py", top_level_only=True)
    assert not uses(script, "torch") and not uses(script, "hmrec.gpu_compute.bench")


def test_only_compare_reads_labels() -> None:
    for name in (*PLAIN_MODULES, *TORCH_SIDE_MODULES):
        reads = uses(imported_modules(PACKAGE / name), "hmrec.eval.d_week_labels")
        assert reads == (name == "compare.py"), name


def test_local_inputs_is_a_bottom_layer_module() -> None:
    imports = imported_modules(SRC / "local_inputs.py")
    project = {module for module in imports if module.startswith("hmrec")}
    assert project and all(uses({module}, "hmrec.data_manifest") for module in project)
    for module in ("polars", "torch", "lightgbm", "numpy"):
        assert not uses(imports, module)


def test_image_check_imports_only_the_standard_library() -> None:
    imports = imported_modules(PACKAGE / "image_check.py")
    for module in ("hmrec", "polars", "numpy", "torch", "lightgbm", "implicit"):
        assert not uses(imports, module), module


def test_job_once_is_a_bottom_layer_module() -> None:
    imports = imported_modules(SRC / "job_once.py")
    project = {module for module in imports if module.startswith("hmrec")}
    assert project and all(uses({module}, "hmrec.logging_utils") for module in project)
    for module in ("polars", "numpy", "torch", "lightgbm"):
        assert not uses(imports, module)


STAGE3 = SRC / "preranking"  # v2-s3-m0: the device and the local inputs' folder only
STAGE4 = SRC / "ranking"  # v2-s4-m0: the same two
STAGE5 = SRC / "final_test"  # v2-s5-m0: the same two


def test_only_the_milestones_scripts_and_the_batch_path_import_the_package() -> None:
    for path in python_files():
        if path in IMPORTERS or PACKAGE in path.parents:
            continue
        # v2-s5-m2, v2-s5-m3 and stage 6: the same two.
        stages = (STAGE3, STAGE4, STAGE5, SRC / "kaggle", SRC / "depth_followup", SRC / "tick_v2",
                  SRC / "kept_weeks", SRC / "drills")  # fmt: skip
        if any(stage in path.parents for stage in stages):
            imports = imported_modules(path)
            used = {m.split(".")[2] for m in imports if m.startswith("hmrec.gpu_compute.")}
            assert used <= {"device", "settings"}, (path, used)
            continue
        assert not uses(imported_modules(path), "hmrec.gpu_compute"), path
