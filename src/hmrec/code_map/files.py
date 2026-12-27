"""The files of the map: which there are, what each says of itself, and what a program imports.

Files are read as text and code is parsed, never imported: the map can be written without PyTorch,
LightGBM or the packages of the orchestration. The folders are walked, not asked from git, because
a container image holds no git; tests/unit/test_code_map.py compares the walk with git's list.
"""

import ast
import re
from collections.abc import Iterable
from pathlib import Path

CODE_ENDINGS = (".py", ".sh")
CONFIG_ENDINGS = (".yaml", ".json")
CONFIG_FOLDER = "configs"
SOURCE_FOLDER = "src"  # where `hmrec` lies
# A sentence ends with a full stop before a capital letter: "notes.md §5.1" holds no end.
SENTENCE = re.compile(r".*?\.(?=\s+[A-Z`]|$)")


def files_below(root: Path, folder: str, endings: tuple[str, ...]) -> list[str]:
    """Every file with one of the endings below a folder, by its path from the root, sorted.

    Hidden folders (an environment, .venv) and Python's caches are left out. A folder that is not
    there holds no file: a container image has no infra/ and no orchestration/.
    """
    found = []
    for path in (root / folder).rglob("*"):
        parts = path.relative_to(root).parts
        if any(part.startswith(".") or part == "__pycache__" for part in parts):
            continue
        if path.is_file() and path.suffix in endings:
            found.append("/".join(parts))
    return sorted(found)


def first_sentence_of_comment(text: str) -> str:
    """The first sentence of the comment that a config or a shell file begins with; "" without one.

    The comment's lines are joined up to its first empty line. A "#!" line is no comment.
    """
    words: list[str] = []
    for line in text.splitlines():
        if line.startswith("#!"):
            continue
        content = line.removeprefix("#").strip()
        if not line.startswith("#") or not content:
            break
        words.append(content)
    paragraph = " ".join(words)
    sentence = SENTENCE.match(paragraph)
    return sentence.group(0) if sentence else paragraph


def own_line(root: Path, file: str) -> str:
    """What a file says of itself in its first line, as it stands.

    Args:
        root: The root of the repository.
        file: The file, by its path from the root.

    Returns:
        The first line of a module's docstring, or the first sentence of the comment a config or a
        shell file begins with. "" if the file has neither.
    """
    text = (root / file).read_text(encoding="utf-8")
    if not file.endswith(".py"):
        return first_sentence_of_comment(text)
    docstring = ast.get_docstring(ast.parse(text)) or ""
    return docstring.partition("\n")[0]


def _module_file(root: Path, folder: str, module: str) -> str | None:
    """The file of a module of this repository, or None for a module from elsewhere.

    `hmrec` lies in src/. The files of orchestration/ import one another by their bare names.
    """
    base = SOURCE_FOLDER if module.partition(".")[0] == "hmrec" else folder
    path = f"{base}/{module.replace('.', '/')}"
    for file in (f"{path}.py", f"{path}/__init__.py"):
        if (root / file).is_file():
            return file
    return None


def _imports(root: Path, file: str) -> set[str]:
    """The files of this repository that a file imports, also inside its functions."""
    folder = file.rpartition("/")[0]
    modules: set[str] = set()
    for node in ast.walk(ast.parse((root / file).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules |= {name.name for name in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            # `from hmrec.a import b`: b is a module of its own or a name inside hmrec.a.
            modules |= {node.module} | {f"{node.module}.{name.name}" for name in node.names}
    return {found for module in modules if (found := _module_file(root, folder, module))}


def imported_files(root: Path, starts: Iterable[str]) -> frozenset[str]:
    """The files that a program loads, or can load, from this repository.

    Args:
        root: The root of the repository.
        starts: The files where the program starts. One that is not there is left out (an image
            holds no orchestration/).

    Returns:
        The starts, what they import, what that imports, and so on, and the __init__.py of every
        package on the way, which Python runs before the package's modules. An import inside a
        function counts: a task imports one side's code only when it runs it.
    """
    seen: set[str] = set()
    waiting = [file for file in starts if (root / file).is_file()]
    while waiting:
        file = waiting.pop()
        if file in seen:
            continue
        seen.add(file)
        waiting.extend(_imports(root, file) - seen)
        packages = [f"{parent}/__init__.py" for parent in Path(file).parents]
        waiting.extend(name for name in packages if (root / name).is_file())
    return frozenset(seen)
