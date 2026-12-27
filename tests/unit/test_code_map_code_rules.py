"""The import rules of hmrec.code_map (v2-s7-m3; AGENTS.md §5).

    - the package imports only the standard library, hmrec.config and its own modules, and reads
      code as text: writing the map loads neither polars nor torch nor lightgbm;
    - no module calls a command or a service, and none removes a file;
    - no other code imports the package, except its script.

A newly written module of the package must be added to MODULES.
"""

import subprocess
import sys
from pathlib import Path

from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "code_map"
MODULES = ("__init__.py", "files.py", "page.py", "places.py", "settings.py")
SCRIPT = REPO / "scripts" / "code_map.py"
ALLOWED = ("hmrec.config", "hmrec.code_map")
CALLS = ("subprocess", "urllib.request", "http", "socket", "requests", "google", "shutil")
REMOVES = ("unlink", "rmtree", "os.remove", "rmdir")
NOT_LOADED = ("polars", "torch", "lightgbm")


def test_every_module_is_listed() -> None:
    assert sorted(path.name for path in PACKAGE.glob("*.py")) == sorted(MODULES)


def test_the_package_imports_only_what_is_allowed() -> None:
    for name in MODULES:
        for module in imported_modules(PACKAGE / name):
            if module.startswith("hmrec"):
                assert module.startswith(ALLOWED), f"{name} imports {module}"
            else:
                assert module.partition(".")[0] in sys.stdlib_module_names, f"{name}: {module}"


def test_the_map_is_made_without_a_heavy_library() -> None:
    program = ("import sys\nfrom pathlib import Path\nfrom hmrec.code_map.page import map_text\n"
               f"print([name for name in {NOT_LOADED!r} if name in sys.modules])\n")  # fmt: skip
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                            check=True)  # fmt: skip
    assert result.stdout.strip() == "[]"


def test_no_module_calls_a_command_or_removes_a_file() -> None:
    for name in MODULES:
        path = PACKAGE / name
        assert not [module for module in imported_modules(path) if module.startswith(CALLS)]
        text = path.read_text(encoding="utf-8")
        assert not [word for word in REMOVES if word in text], name


def test_only_the_script_imports_the_package() -> None:
    others = [path for path in [*SRC.rglob("*.py"), *(REPO / "scripts").rglob("*.py")]
              if PACKAGE not in path.parents and path != SCRIPT]  # fmt: skip
    importing = [path.relative_to(REPO).as_posix() for path in others
                 if uses(imported_modules(path), "hmrec.code_map")]  # fmt: skip
    assert importing == []
    assert uses(imported_modules(SCRIPT), "hmrec.code_map")
