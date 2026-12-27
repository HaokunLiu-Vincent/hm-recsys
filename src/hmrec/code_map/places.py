"""Where every file stands in the map: once, in one group of one part (configs/code_map.yaml)."""

from collections.abc import Iterable, Mapping, Sequence
from fnmatch import fnmatchcase


def is_pattern(name: str) -> bool:
    """True for a name that stands for several files, for example src/hmrec/final/*.py."""
    return "*" in name


def _taker(file: str, patterns: Iterable[str]) -> str | None:
    """The pattern that takes a file: of those that fit it the longest, or None if none does."""
    fitting = [pattern for pattern in patterns if fnmatchcase(file, pattern)]
    return max(fitting, key=len) if fitting else None


def _reading_order(file: str) -> tuple[bool, str]:
    """The order inside a pattern: a package's __init__.py, which says what it is, comes first."""
    return not file.endswith("/__init__.py"), file


def place_files(names: Sequence[str], files: Sequence[str]) -> Mapping[str, tuple[str, ...]]:
    """Give every file to the one name of the config that takes it.

    Args:
        names: Every name of the config, in its order: full paths, and patterns with a *. A
            pattern takes the files it fits that no full name takes. If two patterns fit a file,
            the longer one takes it.
        files: Every file that needs a place, by its path from the root.

    Returns:
        Name -> its files, in the order in which they are shown.

    Raises:
        ValueError: If a name stands twice, a file has no place, or a name takes no file.
    """
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise ValueError(f"these names stand twice in the config of the map: {twice}")
    full = {name for name in names if not is_pattern(name)}
    patterns = [name for name in names if is_pattern(name)]
    taken: dict[str, list[str]] = {name: [] for name in names}
    without_place = []
    for file in files:
        name = file if file in full else _taker(file, patterns)
        if name is None:
            without_place.append(file)
        else:
            taken[name].append(file)
    if without_place:
        raise ValueError(f"these files need a place in the config of the map: {without_place}")
    empty = [name for name, own in taken.items() if not own]
    if empty:
        raise ValueError(f"these names of the config of the map fit no file: {empty}")
    return {name: tuple(sorted(own, key=_reading_order)) for name, own in taken.items()}
