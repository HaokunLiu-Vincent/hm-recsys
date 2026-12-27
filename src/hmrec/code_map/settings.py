"""The parts of the map, their order and their words (configs/code_map.yaml; v2-s7-m3).

The config decides where a file stands and what a part is for. It never says what a file does: that
is the file's own first line (hmrec.code_map.files), except for the few files under `lines`, each
with the reason why its own line does not serve the map.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.config import check_keys, get_mapping, get_str, get_str_list, load_yaml

CONFIG = "configs/code_map.yaml"


@dataclass(frozen=True)
class Step:
    """One file of the list "where to begin reading".

    Attributes:
        file: Its path from the root of the repository.
        why: What a reader finds in it.
    """

    file: str
    why: str


@dataclass(frozen=True)
class Group:
    """Files that belong together, in the order in which they are read.

    Attributes:
        title: What they do together.
        files: Their paths from the root. A * in a name takes every file it fits that no full name
            of the config has taken (hmrec.code_map.places).
    """

    title: str
    files: tuple[str, ...]


@dataclass(frozen=True)
class Part:
    """One part of the system.

    Attributes:
        title: Its name, the heading of its section.
        text: One paragraph: what it is for, and what the groups are.
        groups: Its code files.
        configs: Its configs, named like the files of a group.
    """

    title: str
    text: str
    groups: tuple[Group, ...]
    configs: tuple[str, ...]


@dataclass(frozen=True)
class OtherLine:
    """A line that the map shows in place of the file's own.

    Attributes:
        line: The line.
        because: Why the file's own line does not serve the map.
    """

    line: str
    because: str


@dataclass(frozen=True)
class MapSettings:
    """Everything configs/code_map.yaml holds.

    Attributes:
        file: The map, by its path from the root.
        folders: The folders whose code files stand in the map.
        weekly_run: The files where the weekly run and its service start.
        opening: The first paragraphs, as markdown.
        names: The project's short names that the lines use -> what each means.
        before_reading: What stands above the list "where to begin reading", as markdown.
        reading: Where to begin reading, in this order.
        layers: The section on the layers, as markdown.
        parts: The parts of the system, in the order of the map.
        lines: File -> the line that stands in place of its own.
        around: What builds and checks the code, outside `folders`: file -> what it does.
        tests: The section on the tests, as markdown.
        guards: The tests that hold a rule for the whole repository: file -> the rule.
    """

    file: str
    folders: tuple[str, ...]
    weekly_run: tuple[str, ...]
    opening: str
    names: Mapping[str, str]
    before_reading: str
    reading: tuple[Step, ...]
    layers: str
    parts: tuple[Part, ...]
    lines: Mapping[str, OtherLine]
    around: Mapping[str, str]
    tests: str
    guards: Mapping[str, str]


def _entries(raw: Mapping[str, Any], key: str, where: str) -> list[Mapping[str, Any]]:
    """The mappings of a list that must not be empty."""
    value = raw.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{where}: `{key}` must be a list with at least one entry")
    if not all(isinstance(entry, Mapping) for entry in value):
        raise ValueError(f"{where}: every entry of `{key}` must be a mapping")
    return value


def _part(raw: Mapping[str, Any], where: str) -> Part:
    """One entry of `parts`."""
    keys = {"title", "text", "groups"} | ({"configs"} & set(raw))
    check_keys(raw, keys, where)
    groups = []
    for entry in _entries(raw, "groups", where):
        check_keys(entry, {"title", "files"}, f"{where}, groups")
        groups.append(Group(get_str(entry, "title", where), get_str_list(entry, "files", where)))
    configs = get_str_list(raw, "configs", where) if "configs" in raw else ()
    title, text = get_str(raw, "title", where), get_str(raw, "text", where).strip()
    return Part(title, text, tuple(groups), configs)


def _words(raw: Mapping[str, Any], key: str, where: str) -> dict[str, str]:
    """A mapping whose values are texts."""
    entries = get_mapping(raw, key, where)
    return {name: get_str(entries, name, f"{where}: {key}") for name in entries}


def load_map_settings(root: Path) -> MapSettings:
    """Read and check configs/code_map.yaml.

    Args:
        root: The root of the repository.

    Returns:
        The settings of the map.

    Raises:
        ValueError: If a key is missing, unknown or of the wrong type.
    """
    raw = load_yaml(root / CONFIG)
    expected = {"file", "folders", "weekly_run", "opening", "names", "before_reading", "reading",
                "layers", "parts", "lines", "around", "tests", "guards"}  # fmt: skip
    check_keys(raw, expected, CONFIG)
    reading = []
    for entry in _entries(raw, "reading", CONFIG):
        check_keys(entry, {"file", "why"}, f"{CONFIG}: reading")
        reading.append(Step(get_str(entry, "file", CONFIG), get_str(entry, "why", CONFIG)))
    lines = {}
    for file, entry in get_mapping(raw, "lines", CONFIG).items():
        where = f"{CONFIG}: lines, {file}"
        check_keys(entry, {"line", "because"}, where)
        lines[file] = OtherLine(get_str(entry, "line", where), get_str(entry, "because", where))
    return MapSettings(
        file=get_str(raw, "file", CONFIG),
        folders=get_str_list(raw, "folders", CONFIG),
        weekly_run=get_str_list(raw, "weekly_run", CONFIG),
        opening=get_str(raw, "opening", CONFIG).strip(),
        names=_words(raw, "names", CONFIG),
        before_reading=get_str(raw, "before_reading", CONFIG).strip(),
        reading=tuple(reading),
        layers=get_str(raw, "layers", CONFIG).strip(),
        parts=tuple(_part(entry, f"{CONFIG}: parts") for entry in _entries(raw, "parts", CONFIG)),
        lines=lines,
        around=_words(raw, "around", CONFIG),
        tests=get_str(raw, "tests", CONFIG).strip(),
        guards=_words(raw, "guards", CONFIG),
    )
