"""The map of the code, docs/code_map.md, against the files it lists (v2-s7-m3).

The map is written by scripts/code_map.py from configs/code_map.yaml and from the first line of
every file. A new file without a place, a file whose first line has changed, or an edit by hand
makes a test here fail until `make code-map` has run.
"""

import os
import re
import subprocess
from pathlib import Path
from posixpath import normpath

import pytest

from hmrec.code_map.files import (
    CODE_ENDINGS,
    CONFIG_ENDINGS,
    CONFIG_FOLDER,
    files_below,
    first_sentence_of_comment,
    imported_files,
    own_line,
)
from hmrec.code_map.page import MARK, anchor, italic, map_text, shown_line
from hmrec.code_map.places import place_files
from hmrec.code_map.settings import MapSettings, load_map_settings
from hmrec.git_state import IMAGE_COMMIT_VARIABLE
from hmrec.report_v2.text import typed_numbers

REPO = Path(__file__).resolve().parents[2]
# A row of a part: its mark, its link, its line.
ROW = re.compile(r"^\| (●?) ?\| \[`([^`]+)`\]\(([^)]+)\) \| (.+) \|$", flags=re.MULTILINE)


@pytest.fixture(scope="module")
def settings() -> MapSettings:
    """The config of the map."""
    return load_map_settings(REPO)


def _in_image() -> bool:
    """True inside a container image, which holds no .git, no infra/ and no orchestration/."""
    return IMAGE_COMMIT_VARIABLE in os.environ


def _committed_map(settings: MapSettings) -> str:
    """The text of docs/code_map.md."""
    return (REPO / settings.file).read_text(encoding="utf-8")


def _rows(settings: MapSettings) -> dict[str, tuple[str, str]]:
    """File -> (its mark, its line), from the parts of the committed map. No file twice."""
    text = _committed_map(settings)
    parts = text[text.index("\n## The layers\n") : text.index("\n## What builds and checks")]
    rows = [
        (normpath(f"docs/{target}"), (mark, line)) for mark, _, target, line in ROW.findall(parts)
    ]
    assert len(rows) == len(dict(rows)), "a file stands in the map twice"
    return dict(rows)


def _tracked_files() -> list[str]:
    """What git has and what it would take, so that a file that is not committed yet counts."""
    command = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    listing = subprocess.run(command, cwd=REPO, check=True, capture_output=True, text=True)
    return [name for name in listing.stdout.split("\0") if name and (REPO / name).is_file()]


def test_the_committed_map_is_what_the_files_say(settings: MapSettings) -> None:
    if not _in_image():
        assert _committed_map(settings) == map_text(REPO, settings), "run make code-map"
        return
    # An image has no infra/ and no orchestration/, so the whole page cannot be made there. The
    # rows of the files it holds are compared one by one.
    rows = _rows(settings)
    marked = imported_files(REPO, settings.weekly_run)
    for folder, endings in (("src/hmrec", CODE_ENDINGS), ("scripts", CODE_ENDINGS),
                            (CONFIG_FOLDER, CONFIG_ENDINGS)):  # fmt: skip
        for file in files_below(REPO, folder, endings):
            other = settings.lines.get(file)
            line = italic(shown_line(other.line)) if other else shown_line(own_line(REPO, file))
            assert rows[file] == (MARK if file in marked else "", line), file


def test_every_tracked_code_file_and_config_stands_in_the_map_once(settings: MapSettings) -> None:
    rows = _rows(settings)
    if _in_image():
        folders = [folder for folder in settings.folders if (REPO / folder).is_dir()]
        code = [file for folder in folders for file in files_below(REPO, folder, CODE_ENDINGS)]
        assert folders == ["src/hmrec", "scripts"]
        assert set(code) <= set(rows)
        return
    tracked = _tracked_files()
    folders = tuple(f"{folder}/" for folder in settings.folders)
    code = {file for file in tracked if file.startswith(folders) and file.endswith(CODE_ENDINGS)}
    configs = {file for file in tracked
               if file.startswith("configs/") and file.endswith(CONFIG_ENDINGS)}  # fmt: skip
    assert set(rows) == code | configs
    # Nothing that could be code is left out for its ending.
    others = {file for file in tracked if file.startswith(folders)} - code
    assert {Path(file).suffix for file in others} <= {".md", ".toml", ".lock", ".example"}


def test_a_file_with_another_line_still_says_something_else_itself(settings: MapSettings) -> None:
    for file, other in settings.lines.items():
        if (REPO / file).is_file():
            assert other.line != own_line(REPO, file), f"{file} says it itself: drop the entry"


def test_the_words_of_the_map_hold_no_typed_number(settings: MapSettings) -> None:
    texts = [settings.opening, settings.before_reading, settings.layers, settings.tests,
             *settings.around.values(), *settings.guards.values(), *settings.names.values(),
             *(step.why for step in settings.reading)]  # fmt: skip
    for part in settings.parts:
        texts += [part.title, part.text, *(group.title for group in part.groups)]
    assert {text: typed_numbers(text) for text in texts if typed_numbers(text)} == {}


def test_a_full_name_takes_its_file_and_the_longer_pattern_the_rest() -> None:
    files = ["a/__init__.py", "a/b.py", "a/c.py", "a/judge.py", "a/judge_all.py"]
    names = ["a/c.py", "a/*.py", "a/judge*.py"]
    assert place_files(names, files) == {
        "a/c.py": ("a/c.py",),
        "a/*.py": ("a/__init__.py", "a/b.py"),
        "a/judge*.py": ("a/judge.py", "a/judge_all.py"),
    }


@pytest.mark.parametrize(
    ("names", "files", "message"),
    [
        (["a/b.py", "a/b.py"], ["a/b.py"], "stand twice"),
        (["a/b.py"], ["a/b.py", "a/new.py"], r"need a place .*a/new\.py"),
        (["a/b.py", "a/gone.py"], ["a/b.py"], r"fit no file: \['a/gone\.py'\]"),
        (["a/b.py", "c/*.py"], ["a/b.py"], r"fit no file: \['c/\*\.py'\]"),
    ],
)
def test_a_file_without_a_place_and_a_name_without_a_file_are_errors(
    names: list[str], files: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        place_files(names, files)


def test_a_file_speaks_for_itself_in_its_first_line(tmp_path: Path) -> None:
    contents = {
        "a.py": '"""What a does (notes.md §5.1).\n\nMore of it.\n"""\nX = 1\n',
        "b.py": "X = 1\n",
        "c.sh": "#!/usr/bin/env bash\n# c.sh: remove what a made\n# (notes.md §12). Not here.\n#\n",
        "d.yaml": "# One line without an end\n#\n# Another paragraph.\nkey: 1\n",
        "e.yaml": "key: 1\n# A comment further down.\n",
    }
    for name, content in contents.items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    assert {name: own_line(tmp_path, name) for name in contents} == {
        "a.py": "What a does (notes.md §5.1).",
        "b.py": "",
        "c.sh": "c.sh: remove what a made (notes.md §12).",
        "d.yaml": "One line without an end",
        "e.yaml": "",
    }
    assert first_sentence_of_comment("# Its limits, 0.5 and more. Read by x.") == (
        "Its limits, 0.5 and more."
    )


def test_what_a_program_imports_is_followed_into_functions_and_packages(tmp_path: Path) -> None:
    contents = {
        "src/hmrec/__init__.py": "",
        "src/hmrec/base.py": "import json\n",
        "src/hmrec/stage/__init__.py": "",
        "src/hmrec/stage/run.py": "def go():\n    from hmrec.stage import late\n",
        "src/hmrec/stage/late.py": "from hmrec.base import json\n",
        "src/hmrec/stage/unused.py": "import hmrec.base\n",
        "scripts/go.py": "import hmrec.stage.run\n",
        "orchestration/graph.py": "from words import text\n",
        "orchestration/words.py": "text = 1\n",
        "orchestration/alone.py": "",
    }
    for name, content in contents.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(content, encoding="utf-8")
    starts = ["scripts/go.py", "orchestration/graph.py", "orchestration/not_there.py"]
    assert imported_files(tmp_path, starts) == set(contents) - {
        "src/hmrec/stage/unused.py",
        "orchestration/alone.py",
    }


def test_folders_are_walked_without_caches_and_hidden_folders(tmp_path: Path) -> None:
    for name in ("x/a.py", "x/b/c.sh", "x/__pycache__/a.py", "x/.venv/lib/d.py", "x/notes.md"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("", encoding="utf-8")
    assert files_below(tmp_path, "x", CODE_ENDINGS) == ["x/a.py", "x/b/c.sh"]
    assert files_below(tmp_path, "not_there", CODE_ENDINGS) == []


def test_a_line_is_shown_as_it_stands() -> None:
    line = "The tables (results/*.csv) of `a|b*` and x -> y, <new>."
    assert shown_line(line) == "The tables (results/\\*.csv) of `a\\|b*` and x -> y, &lt;new>."
    assert anchor("Evaluation, and the doors to the answers") == (
        "evaluation-and-the-doors-to-the-answers"
    )
    assert anchor("v1: its weekly pipeline") == "v1-its-weekly-pipeline"
