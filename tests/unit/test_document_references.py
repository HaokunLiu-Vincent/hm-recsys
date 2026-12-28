"""The references to the documents: links, paths and cited sections (v2-s7-m1).

On 2026-12-26 the documents moved to docs/v1/ and docs/v2/. The old paths in code, configs,
result tables and older prose were not rewritten: one rule reads them. It stands in AGENTS.md
§1 and at the top of docs/README.md. These tests hold what the repository relies on since then:

- every markdown link of docs/, AGENTS.md and README.md leads to a file of the repository, and
  to a heading of it where the link names one. A web address is not opened (no network here);
- the rule is the same in its two places, its old paths are gone and its new paths exist;
- AGENTS.md, README.md, docs/README.md and docs/running.md name no document that is not there, and
  no make target or script that is not there;
- a document that is cited with a section, anywhere in the repository, has that section. For
  an old path it is the document that the rule names.
"""

import functools
import os
import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from posixpath import dirname, join, normpath
from urllib.parse import unquote

import pytest

from hmrec.code_tree import CODE_TREE_ENTRIES
from hmrec.git_state import IMAGE_COMMIT_VARIABLE

REPO = Path(__file__).resolve().parents[2]
# What a container image holds (.dockerignore; tests/unit/test_code_tree.py compares the two).
IMAGE_ENTRIES = (*CODE_TREE_ENTRIES, "results")

# The pages that say what holds today. Their text is kept up to date, so they name new paths.
LIVING_PAGES = ("AGENTS.md", "README.md", "docs/README.md", "docs/running.md")
RULE_PAGES = ("AGENTS.md", "docs/README.md")
RULE_TITLE = "How an old path is read"
RULE_TABLE_HEADER = "| Old path | Means now |\n|---|---|\n"
# The last entry of v1's log was written after the first move of 2026-12-01, so the table of
# the rule reads its paths, not the exception for v1's frozen files.
V1_LOG = "docs/v1/decisions_v1.md"
V1_CLOSING_ENTRY = "\n## 2026-12-01 v1 closed"

# Documents the living pages name although they are not there, and why.
NOT_THERE = {
    "docs/decisions.zh-CN.md",  # v1's Chinese archive, deleted on 2026-12-01 (AGENTS.md §11)
}
# Cited sections that the rule does not lead to, and why.
KNOWN_EXCEPTIONS = {
    # The design of the reference repository, not ours (AGENTS.md §1 and §13).
    "configs/v2/r12_search.yaml: docs/proposal.md §3.2",
    "configs/v2/r12_search.yaml: docs/proposal.md §3.3",
    "configs/v2/recall_search.yaml: docs/proposal.md §3.2",
    "src/hmrec/recall_v2/__init__.py: docs/proposal.md §3.2",
    # Merged into v1's MLOps design as its §18 on 2026-12-01 (the closing entry of v1's log).
    "docs/v1/decisions_v1.md: docs/m10_calibration_plan.md §9",
}
OWN_FILE = "tests/unit/test_document_references.py"  # its examples are no references

# ---------------------------------------------------------------- reading markdown

FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", flags=re.DOTALL)
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)(?:\s+#+)?\s*$", flags=re.MULTILINE)
# [text](target), also with a "title" after the target; an image is the same with a "!".
INLINE_LINK = re.compile(
    r"\]\(\s*<?([^()<>\s]+(?:\([^()\s]*\)[^()<>\s]*)*)>?(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)"
)
# [name]: target, on a line of its own ("[^1]: ..." is a footnote, not a link).
REFERENCE_LINK = re.compile(r"^ {0,3}\[(?!\^)[^\]]+\]:\s*<?([^<>\s]+)>?", flags=re.MULTILINE)
HTML_LINK = re.compile(r"<(?:a|img)\s[^>]*?(?:href|src)=\"([^\"]+)\"")
WEB_ADDRESS = re.compile(r"[a-z][a-z0-9+.-]*:", flags=re.IGNORECASE)


@dataclass(frozen=True)
class Link:
    """One link of a markdown file to something in the repository."""

    file: str  # the file the link stands in, from the root of the repository
    target: str  # the target as it is written
    path: str  # the file or folder it leads to, from the root of the repository
    anchor: str  # the heading it leads to, or ""


def _without_fenced_code(text: str) -> str:
    """The text without its fenced code blocks: in one, "#" is no heading and "](" no link."""
    kept: list[str] = []
    fence = ""
    for line in text.splitlines():
        found = FENCE.match(line)
        if fence == "" and found:
            fence = found.group(1)
            kept.append("")
        elif fence != "":
            # A block ends with a line of the same sign only, at least as many as it began with.
            closing = line.strip()
            if closing.startswith(fence) and set(closing) == {fence[0]}:
                fence = ""
        else:
            kept.append(line)
    return "\n".join(kept)


def _links(file: str, text: str) -> list[Link]:
    """Every link of a markdown text that leads into the repository (no web address)."""
    # Inline code can go on over a line break, but never over an empty line.
    paragraphs = re.split(r"\n\s*\n", _without_fenced_code(text))
    prose = "\n\n".join(INLINE_CODE.sub(" ", paragraph) for paragraph in paragraphs)
    links: list[Link] = []
    for pattern in (INLINE_LINK, REFERENCE_LINK, HTML_LINK):
        for target in pattern.findall(prose):
            if WEB_ADDRESS.match(target):
                continue
            path, _, anchor = target.partition("#")
            resolved = normpath(join(dirname(file), unquote(path))) if path else file
            links.append(Link(file, target, resolved, unquote(anchor)))
    return links


def _anchors(text: str) -> set[str]:
    """The anchors GitHub gives the headings of a markdown text.

    Lower case, without punctuation, spaces as hyphens. A heading that comes again gets
    "-1", "-2" and so on, in the order of the text.
    """
    anchors: set[str] = set()
    for heading in HEADING.findall(_without_fenced_code(text)):
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)  # of a link, its text only
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        anchor, repeated = slug, 0
        while anchor in anchors:
            repeated += 1
            anchor = f"{slug}-{repeated}"
        anchors.add(anchor)
    return anchors


def _dead_links(links: Iterable[Link], files: frozenset[str], root: Path) -> list[str]:
    """Every link that leads nowhere, with the reason. Letter case counts, as on GitHub."""
    folders = {str(parent) for file in files for parent in PurePosixPath(file).parents}
    dead: list[str] = []
    for link in links:
        if link.path not in files | folders:
            dead.append(f"{link.file}: {link.target}: no such file")
        elif link.anchor:
            is_markdown = link.path.endswith(".md")
            text = (root / link.path).read_text(encoding="utf-8") if is_markdown else ""
            if link.anchor not in _anchors(text):
                dead.append(f"{link.file}: {link.target}: no such heading")
    return dead


# ---------------------------------------------------------------- the repository and the rule


def _in_image() -> bool:
    """True inside a container image, which holds no .git, no infra/ and no .github/."""
    return IMAGE_COMMIT_VARIABLE in os.environ


def _repository_files() -> frozenset[str]:
    """Every file of the repository, by its path from the root.

    On the laptop: what git has and what it would take (a new file that is not ignored). A
    link to an ignored file, for example below artifacts/, works here and nowhere else, so
    such a file is not in the set. In an image there is no git: the files the image holds.
    """
    if _in_image():
        entries = [REPO / entry for entry in IMAGE_ENTRIES]
        inside = [path for entry in entries if entry.is_dir() for path in entry.rglob("*")]
        found = [path for path in (*entries, *inside) if path.is_file()]
        return frozenset(path.relative_to(REPO).as_posix() for path in found)
    command = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    listing = subprocess.run(command, cwd=REPO, check=True, capture_output=True, text=True)
    names = [name for name in listing.stdout.split("\0") if name]
    return frozenset(name for name in names if (REPO / name).is_file())


@pytest.fixture(scope="module")
def files() -> frozenset[str]:
    """The files of the repository, listed once for all tests of this module."""
    return _repository_files()


def _read(file: str) -> str:
    """The text of a file of the repository."""
    return (REPO / file).read_text(encoding="utf-8", errors="replace")


@functools.cache
def _split_at_the_rule(page: str) -> tuple[str, str]:
    """(The section of a page that states the rule, the rest of the page)."""
    text = _read(page)
    start = text.find(RULE_TITLE)
    if start == -1:
        return "", text
    end = text.index("\n## ", start)
    return text[start:end], text[:start] + text[end:]


def _rule(page: str) -> dict[str, str]:
    """Old path -> the path it means now, from the table of the rule in one page."""
    section, _ = _split_at_the_rule(page)
    assert section.count(RULE_TABLE_HEADER) == 1, page
    rows = section.split(RULE_TABLE_HEADER)[1].split("\n\n")[0].splitlines()
    matches = [re.fullmatch(r"\| `([^`]+)` \| `([^`]+)` \|", row) for row in rows]
    pairs = [(match.group(1), match.group(2)) for match in matches if match]
    assert len(pairs) == len(rows) == len(dict(pairs)), page
    return dict(pairs)


def _section_numbers(document: str) -> set[str]:
    """The numbers of a document's sections: "5.3" for the heading "### 5.3 v2-s2-m0: ..."."""
    headings = HEADING.findall(_without_fenced_code(_read(document)))
    numbers = [re.match(r"(\d+(?:\.\d+)*)\.?\s", heading) for heading in headings]
    return {number.group(1) for number in numbers if number}


def _is_frozen_v1(file: str) -> bool:
    """True for a frozen file of v1, where `docs/X.md` means a document of v1 (AGENTS.md §1)."""
    section, _ = _split_at_the_rule("AGENTS.md")
    if file in re.findall(r"`(configs/[^`]+\.yaml)`", section):
        return True
    if file.startswith("results/"):
        return not file.startswith("results/v2_")
    return file.startswith(("configs/locks/", "configs/platforms/", "docs/v1/"))


def _meant_document(path: str, rule: dict[str, str], by_v1s_exception: bool) -> str:
    """The document that a path means now: by the exception for v1, by the table, or itself."""
    if by_v1s_exception and dirname(path) == "docs":
        return f"docs/v1/{PurePosixPath(path).stem}_v1.md"
    return rule.get(path, path)


# ---------------------------------------------------------------- the tests


def test_the_reader_finds_every_kind_of_dead_link(tmp_path: Path) -> None:
    text = """# Title of A
## 2. Rules, and `why`
## 2. Rules, and `why`

[a file](b.md), [one above](../README.md#the-top), [a folder](../docs/), [here](#title-of-a),
[the second of two equal headings](#2-rules-and-why-1), [the web](https://example.org/gone.md)

[no file](gone.md), [wrong case](B.md), [no heading](b.md#gone), [ignored](../artifacts/x.csv),
[a third equal heading](#2-rules-and-why-2), ![no picture](figures/gone.png "a title")

In code nothing is a link: `[x](gone_too.md)`, and in a block neither:

```bash
# [x](gone_too.md)
```

[by name]: gone_by_name.md
<img src="gone.svg" width="600">
"""
    pages = {"docs/a.md": text, "docs/b.md": "# B\n", "README.md": "# The top\n"}
    for name, content in pages.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(content, encoding="utf-8")
    dead = _dead_links(_links("docs/a.md", text), frozenset(pages), tmp_path)
    assert dead == [
        "docs/a.md: gone.md: no such file",
        "docs/a.md: B.md: no such file",
        "docs/a.md: b.md#gone: no such heading",
        "docs/a.md: ../artifacts/x.csv: no such file",
        "docs/a.md: #2-rules-and-why-2: no such heading",
        "docs/a.md: figures/gone.png: no such file",
        "docs/a.md: gone_by_name.md: no such file",
        "docs/a.md: gone.svg: no such file",
    ]


def test_every_markdown_link_leads_to_a_file_and_a_heading_that_exist(
    files: frozenset[str],
) -> None:
    pages = [file for file in files if file.startswith("docs/") and file.endswith(".md")]
    links = [
        link for page in (*pages, "AGENTS.md", "README.md") for link in _links(page, _read(page))
    ]
    # The two pages that hold links today: a reader that finds none would prove nothing.
    assert {"README.md", "docs/README.md"} <= {link.file for link in links}
    if _in_image():
        # README.md also links to infra/, which no image holds. The laptop checks that link.
        outside = [link for link in links if link.path.split("/")[0] not in IMAGE_ENTRIES]
        assert not any((REPO / link.path).exists() for link in outside)
        links = [link for link in links if link not in outside]
    assert _dead_links(links, files, REPO) == []


def test_the_rule_is_the_same_in_its_two_places_and_names_what_exists(
    files: frozenset[str],
) -> None:
    rule, copy = (_rule(page) for page in RULE_PAGES)
    assert rule == copy
    assert len(rule) == 9 == len(set(rule.values()))
    assert not set(rule) & files, "an old path is a file again"
    assert set(rule.values()) <= files


def test_a_living_page_names_no_document_that_is_not_there(files: frozenset[str]) -> None:
    named: set[str] = set()
    for page in LIVING_PAGES:
        _, text = _split_at_the_rule(page)
        named |= set(re.findall(r"docs/[\w./-]+?\.md", text))
    # Equal, not only contained: when a document to come is written, its line here goes.
    assert {path for path in named if path not in files} == NOT_THERE


def test_a_living_page_names_no_command_that_is_not_there(files: frozenset[str]) -> None:
    targets = set(re.findall(r"^([a-z][\w-]*):", _read("Makefile"), flags=re.MULTILINE))
    named: set[str] = set()
    for page in LIVING_PAGES:
        text = _read(page)
        # Only inside code: in a sentence, "make" is a verb.
        code = "\n".join(re.findall(r"^ *```.*?^ *```|`[^`\n]+`", text, flags=re.M | re.S))
        named |= set(re.findall(r"\bmake ([a-z][\w-]*)", code))
        assert set(re.findall(r"\bscripts/[\w/]+\.py\b", text)) <= files, page
    assert {"setup", "test", "report"} <= named <= targets


def test_the_rule_reads_an_old_path_by_the_file_it_stands_in() -> None:
    rule = _rule("AGENTS.md")
    design_v2, design_v1 = "docs/v2/milestone_designs_v2.md", "docs/v1/proposal_v1.md"
    cases = {
        ("src/hmrec/paths.py", "docs/proposal.md"): design_v2,
        ("results/v2_s1_m0/jobs.csv", "docs/proposal.md"): design_v2,
        ("configs/v2/tick.yaml", "docs/v1/proposal.md"): design_v1,
        # The frozen files of v1: a config, a lock, a result table.
        ("configs/ranker.yaml", "docs/proposal.md"): design_v1,
        ("configs/locks/ranker.lock.yaml", "docs/decisions.md"): V1_LOG,
        ("results/m12_replay/label_access.csv", "docs/mlops.md"): "docs/v1/mlops_v1.md",
        # A new path means itself, wherever it stands.
        ("configs/ranker.yaml", design_v2): design_v2,
    }
    for (file, path), document in cases.items():
        assert _meant_document(path, rule, _is_frozen_v1(file)) == document, (file, path)


def test_a_document_that_is_cited_with_a_section_has_that_section(
    files: frozenset[str],
) -> None:
    # A path, then one or more sections: "docs/X.md` §5.1, §5.3 and §6". A comment sign or a
    # line break may stand between them.
    section = r"[\s`#(,]*(?:and\s+|[-–]\s*)?(?:§\s*|section\s+)\d+(?:\.\d+)*"
    citation = re.compile(rf"(docs/(?:v[12]/)?\w+\.md)((?:{section})+)")
    rule = _rule("AGENTS.md")
    # Every document that is there, not only the nine of the rule: a new one is cited too.
    documents = [file for file in files if file.startswith("docs/") and file.endswith(".md")]
    sections = {document: _section_numbers(document) for document in documents}
    assert set(rule.values()) <= sections.keys()
    missing: set[str] = set()
    cited = 0
    for file in files - {OWN_FILE}:
        if b"docs/" not in (REPO / file).read_bytes():
            continue
        text = _read(file)
        frozen = _is_frozen_v1(file)
        closing = text.index(V1_CLOSING_ENTRY) if file == V1_LOG else len(text)
        for match in citation.finditer(text):
            document = _meant_document(match.group(1), rule, frozen and match.start() < closing)
            for number in re.findall(r"\d+(?:\.\d+)*", match.group(2)):
                cited += 1
                if number not in sections.get(document, set()):
                    missing.add(f"{file}: {match.group(1)} §{number}")
    assert missing == KNOWN_EXCEPTIONS
    assert cited > 1000  # there are about 1,700: a reader that finds none would prove nothing
