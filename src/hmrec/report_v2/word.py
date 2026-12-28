"""The Word version of the final report: the text that pandoc writes it from (v2-s7-m3).

pandoc makes the Word file from the report's Markdown file (scripts/v2_final_report.py runs it).
It cannot know everything that paper needs, so the report goes through this module on its way:

    pandoc reads the report -> prepared() changes what it has read -> pandoc writes the Word file

The changes: links into this repository lead to GitHub, a picture and its caption become one
figure, small print gets a style, a day stays on one line, and a table's columns get widths that fit
their texts. How the file looks is hmrec.report_v2.word_look, and what is in it
hmrec.report_v2.word_record.

A text that pandoc has read is a tree of nodes: `t` names the sort of a node and `c` holds its
content. The sorts and their contents are described in pandoc's module Text.Pandoc.Definition.
"""

import copy
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from posixpath import basename
from typing import Any

from hmrec.config import check_keys, get_date, get_float, get_str, load_yaml
from hmrec.report_v2.formats import MONTHS
from hmrec.report_v2.links import leads_into_the_repository, path_from_root

CONFIG = "v2/final_report_word.yaml"
ORIGINAL = "{original}"  # the place of the link in the note on the first page

Tree = dict[str, Any]  # a node of a text as pandoc has read it, or the whole text

TABLE_TEXT, SMALL_PRINT = "Table Text", "Small Print"  # styles that word_look adds to pandoc's
NO_ATTRIBUTES = ["", [], []]

# A day as the report writes it, with a bracket before it or a sign after it.
DAY = re.compile(rf"\(?\d{{1,2}} (?:{'|'.join(MONTHS)}) \d{{4}}\D*")
DAY_SORTS = ["Str", "Space", "Str", "Space", "Str"]  # the nodes that pandoc reads it as
NO_BREAK = "\u00a0"  # a space at which no line ends

POINTS_PER_CM = 72 / 2.54
# As a share of the size of the type. With Word's fonts an average letter of the report's tables
# takes 0.46, and one of its widest words, bold or made of digits, up to 0.54.
LETTER_WIDTH = 0.55
CELL_MARGIN = 3  # letters that the two margins of a cell take
LONGEST_WORD = 34  # letters; a longer word, which only a path is, may break inside its cell


@dataclass(frozen=True)
class WordSettings:
    """configs/v2/final_report_word.yaml.

    Attributes:
        text: The original, by its path from the root.
        file: The Word file, by its path from the root.
        record: The table that says what the Word file was made from.
        repository: The address of this repository on GitHub.
        branch: The branch that its links lead to.
        note: What stands below the title. It names the original with {original}.
        day: The day that the file's properties name.
        language: The language that Word checks the spelling by.
        paper_cm: The width and the height of the paper.
        margin_cm: The margin on each side of it.
        title_points: The size of the title's type.
        text_points: The size of the type.
        table_points: The size of the type in tables and in small print.
    """

    text: str
    file: str
    record: str
    repository: str
    branch: str
    note: str
    day: date
    language: str
    paper_cm: tuple[float, float]
    margin_cm: float
    title_points: float
    text_points: float
    table_points: float

    @property
    def line_cm(self) -> float:
        """The width of a line of text, and of a figure."""
        return self.paper_cm[0] - 2 * self.margin_cm

    @property
    def letters_in_a_table(self) -> int:
        """How many letters of a table's type stand side by side on a line."""
        return int(self.line_cm * POINTS_PER_CM / (self.table_points * LETTER_WIDTH))

    @property
    def clock(self) -> str:
        """The day in seconds since 1970: pandoc takes it from SOURCE_DATE_EPOCH as its clock."""
        return str(int(datetime.combine(self.day, time(), tzinfo=UTC).timestamp()))


def load_word_settings(configs_dir: Path) -> WordSettings:
    """Read and check configs/v2/final_report_word.yaml."""
    return parse_word_settings(load_yaml(configs_dir / CONFIG))


def parse_word_settings(raw: Mapping[str, Any]) -> WordSettings:
    """Check the fields of the config.

    Raises:
        ValueError: If a field is missing or unknown, or the note does not name the original once.
    """
    check_keys(raw, set(WordSettings.__dataclass_fields__), CONFIG)
    note = get_str(raw, "note", CONFIG)
    if note.count(ORIGINAL) != 1:
        raise ValueError(f"{CONFIG}: the note names the original as {ORIGINAL}, once")
    width, height = (float(length) for length in raw["paper_cm"])
    return WordSettings(
        text=get_str(raw, "text", CONFIG),
        file=get_str(raw, "file", CONFIG),
        record=get_str(raw, "record", CONFIG),
        repository=get_str(raw, "repository", CONFIG),
        branch=get_str(raw, "branch", CONFIG),
        note=note,
        day=get_date(raw, "day", CONFIG),
        language=get_str(raw, "language", CONFIG),
        paper_cm=(width, height),
        margin_cm=get_float(raw, "margin_cm", CONFIG),
        title_points=get_float(raw, "title_points", CONFIG),
        text_points=get_float(raw, "text_points", CONFIG),
        table_points=get_float(raw, "table_points", CONFIG),
    )


# ---------------------------------------------------------------- the text


def prepared(tree: Tree, settings: WordSettings) -> Tree:
    """The report as pandoc gets it back, to write the Word file from.

    Args:
        tree: The report as `pandoc -t json` gives it.
        settings: Where links lead, and how wide a line is.

    Returns:
        The same report. Its first heading is the title of the document, and the note that names
        the original stands below it.

    Raises:
        ValueError: If the report does not begin with its title, a picture has no caption, or the
            text holds HTML, which pandoc would leave out of a Word file without a word.
    """
    # The one block of HTML is the comment that says which script wrote the Markdown file.
    blocks = copy.deepcopy([block for block in tree["blocks"] if block["t"] != "RawBlock"])
    if not blocks or blocks[0]["t"] != "Header" or blocks[0]["c"][0] != 1:
        raise ValueError(f"{settings.text} does not begin with its title")
    title = blocks[0]["c"][2]
    blocks = [_small_print(block) for block in _with_captions(_with_whole_days(blocks[1:]))]
    for node in _nodes(blocks):
        content: Any = node.get("c")
        if node["t"] == "Header":
            content[0] -= 1  # the first heading is the title now, so the others move up
        elif node["t"] == "Link":
            content[2][0] = on_github(content[2][0], settings)
        elif node["t"] == "Image":
            content[2][0] = basename(content[2][0])  # so that the Word file names no folder
        elif node["t"] == "Table":
            _fit(node, settings.letters_in_a_table)
        elif node["t"] in ("RawInline", "RawBlock"):
            raise ValueError(f"a Word file cannot hold this HTML: {content[1]!r}")
    meta = {"title": {"t": "MetaInlines", "c": title},
            "lang": {"t": "MetaString", "c": settings.language}}  # fmt: skip
    return {**tree, "meta": meta, "blocks": [_note(settings), *blocks]}


def _nodes(value: object) -> Iterator[Tree]:
    """Every node inside a value, a node before its own content."""
    if isinstance(value, dict):
        yield value
        yield from _nodes(value.get("c"))
    elif isinstance(value, list):
        for item in value:
            yield from _nodes(item)


def plain_text(value: object) -> str:
    """The words of a node or of a list of them, without any markup."""
    words = {"Space": " ", "SoftBreak": " ", "LineBreak": " "}
    parts = [node["c"] if node["t"] == "Str" else node["c"][1] if node["t"] == "Code"
             else words.get(node["t"], "") for node in _nodes(value)]  # fmt: skip
    return "".join(parts)


def printed_text(tree: Tree) -> str:
    """The words that a Word file prints of a prepared text; a picture's description is not one."""
    blocks = copy.deepcopy(tree["blocks"])
    for node in _nodes(blocks):
        if node["t"] == "Image":
            node["c"][1] = []
    return plain_text(tree["meta"]["title"]) + plain_text(blocks)


def on_github(target: str, settings: WordSettings) -> str:
    """The target of a link in the Word file: what leads into the repository leads to GitHub."""
    if not leads_into_the_repository(target):
        return target
    path = path_from_root(target, settings.text)
    view = "tree" if path.partition("#")[0].endswith("/") else "blob"  # a folder, or a file
    return f"{settings.repository}/{view}/{settings.branch}/{path}"


def _with_whole_days(value: Any) -> Any:
    """The same nodes, with the three words of each day made one, so that no line ends inside it."""
    if isinstance(value, dict):
        return {name: _with_whole_days(content) for name, content in value.items()}
    if not isinstance(value, list):
        return value
    nodes = [_with_whole_days(item) for item in value]
    # Three words and the two spaces between them; from the end, because a day takes away places.
    for start in range(len(nodes) - 5, -1, -1):
        day = _day(nodes[start : start + 5])
        if day:
            nodes[start : start + 5] = [{"t": "Str", "c": day.replace(" ", NO_BREAK)}]
    return nodes


def _day(nodes: Sequence[Any]) -> str:
    """The day that these nodes are, such as "3 Jun 2020"; "" if they are something else."""
    sorts = [node["t"] if isinstance(node, dict) else "" for node in nodes]
    # Where a line of the Markdown file ends inside a day, pandoc reads a "SoftBreak".
    if ["Space" if sort == "SoftBreak" else sort for sort in sorts] != DAY_SORTS:
        return ""
    text = plain_text(nodes)
    return text if DAY.fullmatch(text) else ""


def _with_captions(blocks: Sequence[Tree]) -> list[Tree]:
    """The blocks with each picture and the paragraph below it made into one figure.

    So the caption gets the style of a caption and stays on the page of its picture. The picture's
    description stays its alternative text and is not printed.
    """
    changed: list[Tree] = []
    rest = iter(blocks)
    for block in rest:
        if block["t"] == "Para" and [node["t"] for node in block["c"]] == ["Image"]:
            below = next(rest, None)
            if below is None or not plain_text(below).startswith("Figure "):
                raise ValueError(f"no caption below the picture {block['c'][0]['c'][2][0]}")
            caption = [None, [{"t": "Plain", "c": below["c"]}]]
            picture = [{"t": "Plain", "c": block["c"]}]
            block = {"t": "Figure", "c": [NO_ATTRIBUTES, caption, picture]}
        changed.append(block)
    return changed


def _small_print(block: Tree) -> Tree:
    """A paragraph between <sub> and </sub> in a style of its own; any other block as it is."""
    if block["t"] != "Para":
        return block
    if block["c"][0] != _html("<sub>") or block["c"][-1] != _html("</sub>"):
        return block
    return _styled(SMALL_PRINT, [{"t": "Para", "c": block["c"][1:-1]}])


def _html(tag: str) -> Tree:
    """The node of one HTML tag inside a paragraph."""
    return {"t": "RawInline", "c": ["html", tag]}


def _styled(style: str, blocks: Sequence[Tree]) -> Tree:
    """Blocks in a named style of the Word file."""
    return {"t": "Div", "c": [["", [], [["custom-style", style]]], list(blocks)]}


def _note(settings: WordSettings) -> Tree:
    """The paragraph below the title: which file is the original, and where it lies."""
    before, after = settings.note.split(ORIGINAL)
    address = f"{settings.repository}/blob/{settings.branch}/{settings.text}"
    name = {"t": "Code", "c": [NO_ATTRIBUTES, settings.text]}
    link = {"t": "Link", "c": [NO_ATTRIBUTES, [name], [address, ""]]}
    return {"t": "Para", "c": [*_words(before), link, *_words(after)]}


def _words(text: str) -> list[Tree]:
    """A text as nodes: its words, with a space wherever it has one."""
    nodes: list[Tree] = []
    for number, word in enumerate(text.split(" ")):
        if number > 0:
            nodes.append({"t": "Space"})
        if word:
            nodes.append({"t": "Str", "c": word})
    return nodes


# ---------------------------------------------------------------- the tables


def _fit(table: Tree, letters: int) -> None:
    """Give a table's columns their widths, and its cells the style of a table's text."""
    _, _, columns, head, bodies, foot = table["c"]
    rows = [*head[1], *(row for body in bodies for row in (*body[2], *body[3])), *foot[1]]
    texts = [[plain_text(row[1][number][4]) for row in rows] for number in range(len(columns))]
    for column, width in zip(columns, column_widths(texts, letters), strict=True):
        column[1] = {"t": "ColWidth", "c": width}
    # Bold by the text itself: not every program follows a style that is for the first row only.
    for block in (block for row in head[1] for cell in row[1] for block in cell[4]):
        block["c"] = [{"t": "Strong", "c": block["c"]}]
    for cell in (cell for row in rows for cell in row[1] if cell[4]):
        # pandoc gives a "Plain" block a style of its own, whatever stands around it.
        cell[4] = [_styled(TABLE_TEXT, [{**block, "t": "Para"} for block in cell[4]])]


def column_widths(columns: Sequence[Sequence[str]], letters: int) -> list[float]:
    """The widths of a table's columns, as shares of the width of a line.

    If every cell fits on one line, a column is as wide as its longest cell, and the table can be
    narrower than the page. Otherwise a column gets the width of its longest word, so that no
    number breaks, and the rest of the line goes to the columns in proportion to what they lack.

    Args:
        columns: The texts of the cells, column by column.
        letters: How many letters of the table's type stand side by side on a line.

    Raises:
        ValueError: If the longest words do not fit on a line side by side.
    """
    whole = [max(len(text) for text in column) + CELL_MARGIN for column in columns]
    if sum(whole) <= letters:
        return [width / letters for width in whole]
    # split(" ") and not split(): that one would also part a day at its spaces without a break.
    words = [max((len(word) for text in column for word in text.split(" ")), default=0)
             for column in columns]  # fmt: skip
    least = [min(word, LONGEST_WORD) + CELL_MARGIN for word in words]
    left = letters - sum(least)
    if left < 0:
        raise ValueError(f"{len(columns)} columns do not fit on {letters} letters: {least}")
    lacking = [need - width for need, width in zip(whole, least, strict=True)]
    return [(width + left * lack / sum(lacking)) / letters
            for width, lack in zip(least, lacking, strict=True)]  # fmt: skip
