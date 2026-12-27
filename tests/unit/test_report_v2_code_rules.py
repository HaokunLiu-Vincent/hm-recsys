"""The import rules of hmrec.report_v2 (v2-s7-m2; AGENTS.md §5).

    - no module loads polars, torch, lightgbm or matplotlib (checked by importing all of them in a
      fresh process): matplotlib is loaded only while a figure is drawn;
    - the package imports only the standard library, yaml, hmrec.config and its own modules;
    - no module calls a command or a service, and none removes a file;
    - matplotlib is imported nowhere in the repository, because only .venv-tools has it: a static
      import would fail the type check;
    - no other code imports the package, except its script.

A newly written module of the package must be added to MODULES.
"""

import subprocess
import sys
from pathlib import Path

from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "report_v2"
MODULES = (
    "__init__.py",
    "build.py",
    "drawing.py",
    "figure_calendar.py",
    "figure_channels.py",
    "figure_cost.py",
    "figure_dcn.py",
    "figure_dcn_built.py",
    "figure_depth.py",
    "figure_options.py",
    "figure_predictions.py",
    "figure_record.py",
    "figure_steps.py",
    "figure_system.py",
    "figure_tick.py",
    "figure_union.py",
    "figure_week_models.py",
    "figure_weeks.py",
    "figures.py",
    "formats.py",
    "formula.py",
    "links.py",
    "numbers.py",
    "series.py",
    "settings.py",
    "tables.py",
    "text.py",
    "word.py",
    "word_look.py",
    "word_record.py",
)
SCRIPT = REPO / "scripts" / "v2_final_report.py"
ALLOWED = ("hmrec.config", "hmrec.report_v2")
CALLS = ("subprocess", "urllib.request", "http", "socket", "requests", "google", "shutil")
REMOVES = ("unlink", "rmtree", "os.remove", "rmdir")
NOT_LOADED = ("polars", "torch", "lightgbm", "matplotlib")


def test_every_module_is_listed() -> None:
    assert sorted(path.name for path in PACKAGE.glob("*.py")) == sorted(MODULES)


def test_no_module_loads_a_heavy_library() -> None:
    names = [f"hmrec.report_v2.{name.removesuffix('.py')}" for name in MODULES[1:]]
    program = ("import sys\n" + "".join(f"import {name}\n" for name in names)
               + f"print([name for name in {NOT_LOADED!r} if name in sys.modules])\n")  # fmt: skip
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                            check=True)  # fmt: skip
    assert result.stdout.strip() == "[]"


def test_the_package_imports_only_what_is_allowed() -> None:
    for name in MODULES:
        for module in imported_modules(PACKAGE / name):
            if module.startswith("hmrec"):
                assert module.startswith(ALLOWED), f"{name} imports {module}"
            else:
                root = module.partition(".")[0]
                assert root == "yaml" or root in sys.stdlib_module_names, f"{name}: {module}"


def test_no_module_calls_a_command_or_removes_a_file() -> None:
    for name in MODULES:
        path = PACKAGE / name
        assert not [module for module in imported_modules(path) if module.startswith(CALLS)]
        text = path.read_text(encoding="utf-8")
        assert not [word for word in REMOVES if word in text], name


def test_matplotlib_is_never_imported_statically() -> None:
    code = [*SRC.rglob("*.py"), *(REPO / "scripts").rglob("*.py"), *(REPO / "tests").rglob("*.py")]
    found = [path.relative_to(REPO).as_posix() for path in code
             if uses(imported_modules(path), "matplotlib")]  # fmt: skip
    assert found == []


def test_only_the_script_imports_the_package() -> None:
    others = [path for path in [*SRC.rglob("*.py"), *(REPO / "scripts").rglob("*.py")]
              if PACKAGE not in path.parents and path != SCRIPT]  # fmt: skip
    importing = [path.relative_to(REPO).as_posix() for path in others
                 if uses(imported_modules(path), "hmrec.report_v2")]  # fmt: skip
    assert importing == []
    assert uses(imported_modules(SCRIPT), "hmrec.report_v2")
