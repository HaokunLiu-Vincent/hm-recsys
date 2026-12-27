"""How the Word version of the final report looks (v2-s7-m3).

pandoc takes the paper and the styles of a Word file from a reference document. Its own names no
paper, so Word would take the one of its own settings, and a table's text would be as large as any
other. reference_document() changes pandoc's own document by code: A4, smaller type, lines in
tables, page numbers, and no claim that Word wrote the file. So no Word file has to be kept only for
its look.

A Word file is a .zip file with a file of XML for each of its parts.
"""

import io
import re
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass

from hmrec.report_v2.word import POINTS_PER_CM, SMALL_PRINT, TABLE_TEXT, WordSettings

DOCUMENT, STYLES, FOOTER = "word/document.xml", "word/styles.xml", "word/footer1.xml"
RELATIONS, CONTENT_TYPES = "word/_rels/document.xml.rels", "[Content_Types].xml"
PROGRAM = "docProps/app.xml"
FOOTER_ID = "rIdFooter1"
OFFICE = "application/vnd.openxmlformats-officedocument.wordprocessingml"
WORD = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
RELATION = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PROPERTIES = "http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"

TWIPS_PER_CM = POINTS_PER_CM * 20  # Word counts lengths in twentieths of a point
PANDOC_LINE = 7920  # twips: the line that pandoc reckons a table's columns with, 5.5 inches
GRID_COLUMN = re.compile(r'<w:gridCol w:w="(\d+)" />')


@dataclass(frozen=True)
class Change:
    """One change of pandoc's reference document.

    Attributes:
        part: The part of the file.
        old: A text that stands in it once, or once in one of its styles.
        new: What stands there instead.
        style: The style that holds the text; "" for a text that the part holds once.
    """

    part: str
    old: str
    new: str
    style: str = ""


def reference_document(default: bytes, settings: WordSettings) -> bytes:
    """The reference document of this project: pandoc's own, with every change made.

    Args:
        default: What `pandoc --print-default-data-file reference.docx` gives.
        settings: The paper, its margins and the sizes of the type.

    Raises:
        ValueError: If a text that has to change is not there once. Another version of pandoc may
            have another reference document, and the change must be written for it again.
    """
    parts = parts_of(default)
    for change in _changes(settings):
        parts[change.part] = _changed(parts[change.part].decode("utf-8"), change).encode("utf-8")
    parts[FOOTER] = _footer().encode("utf-8")
    parts[PROGRAM] = _program().encode("utf-8")
    return as_file(parts)


def with_true_columns(made: bytes, settings: WordSettings) -> bytes:
    """A Word file that pandoc has written, with its tables' columns measured on this page.

    pandoc writes a table's width as a share of the line, and its columns as if a line had 5.5
    inches. The two disagree on any other line, and it is left to the program that shows the file
    which of them holds. Here both say the same.
    """
    parts = parts_of(made)
    stretch = settings.line_cm * TWIPS_PER_CM / PANDOC_LINE
    parts[DOCUMENT] = GRID_COLUMN.sub(
        lambda column: f'<w:gridCol w:w="{round(int(column.group(1)) * stretch)}" />',
        parts[DOCUMENT].decode("utf-8"),
    ).encode("utf-8")
    return as_file(parts)


def parts_of(file: bytes) -> dict[str, bytes]:
    """The parts of a Word file by name, in their order."""
    with zipfile.ZipFile(io.BytesIO(file)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def as_file(parts: Mapping[str, bytes]) -> bytes:
    """A Word file of these parts. The same parts always give the same bytes."""
    written = io.BytesIO()
    with zipfile.ZipFile(written, "w") as archive:
        for name, content in parts.items():
            # A ZipInfo has a fixed date, where the name alone would get the time of the build.
            archive.writestr(zipfile.ZipInfo(name), content, zipfile.ZIP_DEFLATED)
    return written.getvalue()


def _changed(text: str, change: Change) -> str:
    """A part of the file with one change made."""
    start, end = 0, len(text)
    if change.style:
        start = text.index(f'w:styleId="{change.style}"')
        end = text.index("</w:style>", start)
    if text.count(change.old, start, end) != 1:
        where = f"{change.part}, style {change.style}" if change.style else change.part
        raise ValueError(f"pandoc's reference document does not hold this once ({where}): "
                         f"{change.old}")  # fmt: skip
    place = text.index(change.old, start)
    return text[:place] + change.new + text[place + len(change.old) :]


def _changes(settings: WordSettings) -> list[Change]:
    """Every change, the paper first."""
    width, height, margin = (round(length * TWIPS_PER_CM)
                             for length in (*settings.paper_cm, settings.margin_cm))  # fmt: skip
    sides = " ".join(f'w:{side}="{margin}"' for side in ("top", "right", "bottom", "left"))
    title, text = (_size(points) for points in (settings.title_points, settings.text_points))
    lines = "".join(f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
                    for side in ("top", "bottom", "insideH"))  # fmt: skip
    return [
        Change(DOCUMENT, "<w:sectPr>", f'<w:sectPr><w:footerReference xmlns:r="{RELATION}" '
               f'w:type="default" r:id="{FOOTER_ID}"/>'),
        Change(DOCUMENT, "</w:sectPr>", f'<w:pgSz w:w="{width}" w:h="{height}"/><w:pgMar {sides} '
               'w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>'),
        Change(RELATIONS, "</Relationships>", f'<Relationship Id="{FOOTER_ID}" '
               f'Type="{RELATION}/footer" Target="{FOOTER.partition("/")[2]}"/></Relationships>'),
        Change(CONTENT_TYPES, "</Types>", f'<Override PartName="/{FOOTER}" '
               f'ContentType="{OFFICE}.footer+xml"/></Types>'),
        # The size of all type that no style sets.
        Change(STYLES, '<w:sz w:val="24" />\n        <w:szCs w:val="24" />\n        <w:lang',
               f"{text}<w:lang"),
        Change(STYLES, '<w:sz w:val="56" />\n      <w:szCs w:val="56" />', title, "Title"),
        # Code as large as the text around it, also in a table.
        Change(STYLES, '<w:sz w:val="22" />', "", "VerbatimChar"),
        # Less space between paragraphs.
        Change(STYLES, '<w:spacing w:before="180" w:after="180" />',
               '<w:spacing w:before="120" w:after="120" />', "BodyText"),
        # Lines between the rows of a table, because its cells go over several lines.
        Change(STYLES, '<w:tblInd w:w="0" w:type="dxa" />',
               f'<w:tblInd w:w="0" w:type="dxa" /><w:tblBorders>{lines}</w:tblBorders>', "Table"),
        Change(STYLES, "</w:styles>", _style(TABLE_TEXT, settings.table_points, 40)
               + _style(SMALL_PRINT, settings.table_points, 120) + "</w:styles>"),
    ]  # fmt: skip


def _size(points: float) -> str:
    """The size of type, which Word counts in half points."""
    half_points = round(points * 2)
    return f'<w:sz w:val="{half_points}" /><w:szCs w:val="{half_points}" />'


def _style(name: str, points: float, space: int) -> str:
    """A style of a paragraph: the size of its type, and the space above and below it in twips."""
    return (f'<w:style w:type="paragraph" w:customStyle="1" w:styleId="{name.replace(" ", "")}">'
            f'<w:name w:val="{name}"/><w:basedOn w:val="Normal"/><w:qFormat/>'
            f'<w:pPr><w:spacing w:before="{space}" w:after="{space}"/></w:pPr>'
            f"<w:rPr>{_size(points)}</w:rPr></w:style>")  # fmt: skip


def _program() -> str:
    """The property that says which program wrote the file.

    pandoc's pattern says that Word did, and it holds the counts of the pattern's own words.
    """
    head = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    return f'{head}<Properties xmlns="{PROPERTIES}"><Application>pandoc</Application></Properties>'


def _footer() -> str:
    """The foot of every page: its number, in the middle."""
    number = "".join(f"<w:r>{part}</w:r>" for part in (
        '<w:fldChar w:fldCharType="begin"/>',
        '<w:instrText xml:space="preserve"> PAGE </w:instrText>',
        '<w:fldChar w:fldCharType="end"/>'))  # fmt: skip
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:ftr xmlns:w="{WORD}">'
            f'<w:p><w:pPr><w:jc w:val="center"/></w:pPr>{number}</w:p></w:ftr>')  # fmt: skip
