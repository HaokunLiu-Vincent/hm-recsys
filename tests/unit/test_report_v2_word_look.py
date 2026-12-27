"""The look of the Word version of the report (hmrec.report_v2.word_look; v2-s7-m3).

The parts below hold the texts of pandoc 3.15's own reference document that this project changes.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from hmrec.report_v2.word import load_word_settings
from hmrec.report_v2.word_look import as_file, parts_of, reference_document, with_true_columns

SETTINGS = replace(load_word_settings(Path(__file__).resolve().parents[2] / "configs"),
                   paper_cm=(21.0, 29.7), margin_cm=2.2, title_points=22.0, text_points=10.5,
                   table_points=8.5)  # fmt: skip
STYLES = """<w:styles><w:docDefaults>
        <w:sz w:val="24" />
        <w:szCs w:val="24" />
        <w:lang w:val="en-US" />
</w:docDefaults>
<w:style w:type="paragraph" w:styleId="BodyText">
      <w:spacing w:before="180" w:after="180" />
</w:style>
<w:style w:type="paragraph" w:styleId="Title">
      <w:sz w:val="56" />
      <w:szCs w:val="56" />
</w:style>
<w:style w:type="character" w:styleId="TitleChar">
      <w:sz w:val="56" />
      <w:szCs w:val="56" />
</w:style>
<w:style w:type="character" w:styleId="VerbatimChar">
      <w:sz w:val="22" />
</w:style>
<w:style w:type="table" w:styleId="Table">
      <w:tblInd w:w="0" w:type="dxa" />
</w:style></w:styles>"""
PATTERN = {
    "[Content_Types].xml": "<Types></Types>",
    "word/document.xml": "<w:body><w:sectPr></w:sectPr></w:body>",
    "word/_rels/document.xml.rels": "<Relationships></Relationships>",
    "word/styles.xml": STYLES,
}


def word_file(parts: dict[str, str]) -> bytes:
    return as_file({name: text.encode() for name, text in parts.items()})


def test_the_reference_document_gets_the_paper_the_sizes_and_the_lines() -> None:
    parts = {name: content.decode()
             for name, content in parts_of(reference_document(word_file(PATTERN), SETTINGS)).items()
             }  # fmt: skip
    # In twentieths of a point: 21.0 cm are 11,906, 29.7 cm are 16,838, and 2.2 cm are 1,247.
    assert '<w:pgSz w:w="11906" w:h="16838"/>' in parts["word/document.xml"]
    assert 'w:right="1247"' in parts["word/document.xml"]
    styles = parts["word/styles.xml"]
    # In half points. The style of the title has a twin for single letters, which stays as it is.
    assert styles.count('<w:sz w:val="21" />') == 1
    assert styles.count('<w:sz w:val="44" />') == styles.count('<w:sz w:val="56" />') == 1
    assert styles.count('<w:sz w:val="17" />') == 2  # a table's text, and small print
    assert '<w:sz w:val="22" />' not in styles  # code is as large as the text around it
    assert "<w:insideH " in styles
    for name in ("Table Text", "Small Print"):
        assert f'<w:name w:val="{name}"/>' in styles


def test_every_page_gets_its_number() -> None:
    parts = parts_of(reference_document(word_file(PATTERN), SETTINGS))
    assert b" PAGE " in parts["word/footer1.xml"]
    assert b'Target="footer1.xml"' in parts["word/_rels/document.xml.rels"]
    assert b'PartName="/word/footer1.xml"' in parts["[Content_Types].xml"]
    assert b"<w:footerReference " in parts["word/document.xml"]


def test_the_file_does_not_say_that_word_wrote_it() -> None:
    pattern = {**PATTERN, "docProps/app.xml": "<Properties><Words>83</Words><Application>"
               "Microsoft Word 12.0.0</Application></Properties>"}  # fmt: skip
    program = parts_of(reference_document(word_file(pattern), SETTINGS))["docProps/app.xml"]
    assert b"<Application>pandoc</Application>" in program
    assert b"Microsoft" not in program and b"<Words>" not in program


def test_another_pattern_of_pandoc_is_refused() -> None:
    for style, old in (("Title", '<w:sz w:val="56" />'), ("Table", "<w:tblInd ")):
        other = STYLES.replace(old, "<other ")
        with pytest.raises(ValueError, match=rf"word/styles.xml, style {style}\)"):
            reference_document(word_file({**PATTERN, "word/styles.xml": other}), SETTINGS)


def test_a_tables_columns_are_measured_on_this_page() -> None:
    # A line of 27.94 cm is 11 inches, twice the line that pandoc reckons with.
    wide = replace(SETTINGS, paper_cm=(27.94, 40.0), margin_cm=0.0)
    grid = '<w:tblGrid><w:gridCol w:w="{}" /><w:gridCol w:w="{}" /></w:tblGrid>'
    made = word_file({"word/document.xml": grid.format(3000, 4920), "word/media/a.png": "a"})
    changed = with_true_columns(made, wide)
    assert parts_of(changed) == {"word/document.xml": grid.format(6000, 9840).encode(),
                                 "word/media/a.png": b"a"}  # fmt: skip
    assert with_true_columns(made, wide) == changed  # the same bytes, whenever it is made
