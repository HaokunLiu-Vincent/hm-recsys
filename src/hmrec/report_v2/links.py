"""The links of a markdown text, as seen from another file (v2-s7-m3).

A source text writes its links as seen from the folder it lies in, so they work there, too. The file
that is written from it can lie elsewhere: README.md lies in the root, its source text below docs/.
"""

import re
from collections.abc import Callable
from posixpath import dirname, join, normpath, relpath

# The target of [a link](target) and of ![a picture](target); no target here holds a bracket.
TARGET = re.compile(r"(?<=\]\()[^()<>\s]+(?=\))")
PICTURE = re.compile(r"!\[[^\[\]]*\]\(([^()<>\s]+)\)")
# A block of code, with its first and last line. What looks like a link inside it is none.
CODE_BLOCK = re.compile(r"^```.*?^```$", flags=re.MULTILINE | re.DOTALL)
WEB_ADDRESS = re.compile(r"[a-z][a-z0-9+.-]*:", flags=re.IGNORECASE)


def with_links(text: str, change: Callable[[str], str]) -> str:
    """A text with the target of every link changed; its blocks of code stay as they are."""
    parts: list[str] = []
    end = 0
    for block in CODE_BLOCK.finditer(text):
        parts += [_changed(text[end : block.start()], change), block.group()]
        end = block.end()
    return "".join([*parts, _changed(text[end:], change)])


def _changed(text: str, change: Callable[[str], str]) -> str:
    """The same for a text without a block of code."""
    return TARGET.sub(lambda found: change(found.group()), text)


def pictures(text: str) -> list[str]:
    """The targets of the pictures that a text shows, in their order."""
    return PICTURE.findall(CODE_BLOCK.sub("", text))


def leads_into_the_repository(target: str) -> bool:
    """Whether a link leads to a file or folder here: no web address, no heading of its own page."""
    return not target.startswith("#") and WEB_ADDRESS.match(target) is None


def path_from_root(target: str, file: str) -> str:
    """Where a link leads, from the root of the repository; its heading stays behind it.

    Args:
        target: The target as the file writes it, for example "../../configs/v2/#x".
        file: The file that holds the link, from the root.

    Returns:
        For example "configs/v2/#x". A folder keeps its "/" at the end.
    """
    path, mark, heading = target.partition("#")
    folder = "/" if path.endswith("/") else ""
    return normpath(join(dirname(file), path)) + folder + mark + heading


def seen_from(path: str, file: str) -> str:
    """The target of a link from a file to a path from the root; the other way round.

    Args:
        path: Where the link leads, as `path_from_root` gives it.
        file: The file that will hold the link, from the root.
    """
    place, mark, heading = path.partition("#")
    folder = "/" if place.endswith("/") else ""
    return relpath(place, dirname(file) or ".") + folder + mark + heading


def moved(text: str, old_file: str, new_file: str) -> str:
    """A text whose links are written as seen from one file, as another file must write them."""
    if dirname(old_file) == dirname(new_file):
        return text
    return with_links(
        text,
        lambda target: (
            seen_from(path_from_root(target, old_file), new_file)
            if leads_into_the_repository(target)
            else target
        ),
    )
