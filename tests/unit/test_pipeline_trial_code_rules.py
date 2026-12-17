"""The import rules of hmrec.pipeline_trial and of orchestration/ (v2-s6-m0; AGENTS.md §5).

    - the trial's modules load neither polars, torch nor lightgbm, except gpu.py, which is the
      torch side and is imported by run.py inside the GPU task's branch only (checked by
      importing the modules in a fresh process);
    - the package imports only the standard library, its own modules and the bottom-layer
      modules it needs (hmrec.config, hmrec.v2_runtime, hmrec.structured_logs): it computes
      nothing of the system, reads no label and touches no stage's package;
    - no other code imports the package, except its script;
    - orchestration/ imports nothing of hmrec, and nothing of src/ or scripts/ imports kfp or
      the pipeline components: the definitions are compiled on the laptop, in their own
      environment, and never enter an image.

A newly written module of the package must be added to MODULES.
"""

import os
import subprocess
import sys
from pathlib import Path

from test_weekly_code_rules import imported_modules, uses

from hmrec.git_state import IMAGE_COMMIT_VARIABLE

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "pipeline_trial"
MODULES = ("__init__.py", "settings.py", "state.py", "tasks.py", "run.py", "gpu.py")
TORCH_SIDE = ("gpu.py",)
SCRIPT = REPO / "scripts" / "v2_pipeline_trial.py"
ALLOWED = ("hmrec.config", "hmrec.v2_runtime", "hmrec.structured_logs", "hmrec.pipeline_trial")
ORCHESTRATION = REPO / "orchestration"


def in_image() -> bool:
    """True inside a container image, which holds no orchestration/ (.dockerignore)."""
    return IMAGE_COMMIT_VARIABLE in os.environ


def test_every_module_is_listed() -> None:
    assert sorted(path.name for path in PACKAGE.glob("*.py")) == sorted(MODULES)


def test_no_module_but_gpu_loads_polars_torch_or_lightgbm() -> None:
    names = [
        f"hmrec.pipeline_trial.{name.removesuffix('.py')}"
        for name in MODULES[1:]
        if name not in TORCH_SIDE
    ]
    program = (
        "import sys\n"
        + "".join(f"import {name}\n" for name in names)
        + "print('polars' in sys.modules, 'torch' in sys.modules, 'lightgbm' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "False", "False"]


def test_the_gpu_module_is_imported_inside_a_function_only() -> None:
    for name in MODULES:
        if name not in TORCH_SIDE:
            assert not uses(
                imported_modules(PACKAGE / name, top_level_only=True), "hmrec.pipeline_trial.gpu"
            ), name
            assert not uses(imported_modules(PACKAGE / name, top_level_only=True), "torch"), name


def test_the_package_imports_only_the_bottom_layer_it_needs_and_itself() -> None:
    for name in MODULES:
        for module in imported_modules(PACKAGE / name):
            if module.startswith("hmrec"):
                assert any(uses({module}, allowed) for allowed in ALLOWED), (name, module)


def test_only_the_script_imports_the_package() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path == SCRIPT:
            continue
        assert not uses(imported_modules(path), "hmrec.pipeline_trial"), path


def test_orchestration_imports_nothing_of_hmrec_and_no_code_imports_kfp() -> None:
    if in_image():
        # The image holds no orchestration/: the definitions never enter an image.
        assert not ORCHESTRATION.exists()
    else:
        sources = [path for path in ORCHESTRATION.rglob("*.py") if ".venv" not in path.parts]
        assert sources, "orchestration/ holds the pipeline definitions"
        for path in sources:
            assert not uses(imported_modules(path), "hmrec"), path
    # Both branches: nothing of src/ or scripts/ imports kfp or the pipeline components.
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        modules = imported_modules(path)
        assert not uses(modules, "kfp"), path
        assert not uses(modules, "google_cloud_pipeline_components"), path


def test_orchestration_has_its_own_lock_and_never_enters_an_image() -> None:
    project = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert "kfp" not in project
    assert "google-cloud-pipeline-components" not in project
    if in_image():
        # The image holds neither orchestration/ nor the ignore files that keep it out.
        assert not ORCHESTRATION.exists()
        return
    assert (ORCHESTRATION / "pyproject.toml").exists()
    assert (ORCHESTRATION / "uv.lock").exists()
    # .dockerignore is an allow-list (AGENTS.md §12): orchestration/ is not on it.
    for ignore_file in (REPO / ".dockerignore", REPO / "Dockerfile.serving.dockerignore"):
        allowed = [line.strip() for line in ignore_file.read_text(encoding="utf-8").splitlines()]
        assert not any(line.startswith("!") and "orchestration" in line for line in allowed)
