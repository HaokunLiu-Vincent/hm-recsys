"""v2's texts against the committed files their numbers come from (v2-s7-m2, m3).

This is the test that fails when a table and a text disagree. It computes every number again from
its source, fills every text again and compares all with the committed files, and it finds a figure
that is older than a number, a word or the code it was drawn from. If it fails after a change that
was meant, `make report` writes the files again.

    configs/v2/final_report.yaml  ->  final_report_v2.numbers.csv  ->  every text it names
                                  ->  figures/*.png, figures.csv, figure_inputs.csv
"""

import ast
import csv
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from hmrec.code_tree import CODE_TREE_ENTRIES
from hmrec.ranking.dcn_model import Dcnv2, parameter_count
from hmrec.ranking.dcn_settings import DcnModel
from hmrec.report_v2.build import (
    BuiltTexts,
    ReportFiles,
    build_texts,
    places_in_all,
    read_table,
)
from hmrec.report_v2.figure_record import (
    NOTE,
    SERIES,
    TITLE,
    code_sha256,
    file_sha256,
    outdated_inputs,
    png_size,
)
from hmrec.report_v2.figures import DRAWINGS, code_files
from hmrec.report_v2.numbers import needed_for
from hmrec.report_v2.settings import KEY, ReportSettings
from hmrec.report_v2.tables import SourceFiles
from hmrec.report_v2.text import described_files, figures_in, typed_numbers

REPO = Path(__file__).resolve().parents[2]
FILES = ReportFiles(REPO)
AGAIN = "run `make report` if the change was meant"
COLOUR = re.compile(r"#[0-9a-f]{6}")


@pytest.fixture(scope="module")
def built() -> BuiltTexts:
    """Every text and its numbers as the committed sources give them now."""
    return build_texts(FILES)


# ---------------------------------------------------------------- the numbers and the text


def test_every_number_is_what_its_source_says(built: BuiltTexts) -> None:
    committed = {row["key"]: row for row in read_table(FILES.numbers)}
    now = {row["key"]: row for row in csv.DictReader(built.numbers_table.splitlines())}
    changed = [f"{key}: {committed.get(key, {}).get('shown')} -> {row['shown']}"
               for key, row in now.items() if committed.get(key) != row]  # fmt: skip
    assert not changed, f"{AGAIN}: {changed}"
    assert FILES.numbers.read_text(encoding="utf-8") == built.numbers_table, AGAIN


def test_every_text_is_its_source_text_with_these_numbers(built: BuiltTexts) -> None:
    for name, text in built.texts.items():
        committed = (REPO / text.spec.file).read_text(encoding="utf-8").splitlines()
        now = text.content.splitlines()
        changed = [line for line in now if line not in committed]
        assert not changed, f"{name}: {AGAIN}: {changed[:5]}"
        assert committed == now, f"{name}: {AGAIN}"


def test_no_number_is_typed_by_hand(built: BuiltTexts) -> None:
    for name, text in built.texts.items():
        assert typed_numbers(text.source_text) == [], name
    for figure in built.settings.figures:
        words = f"{figure.title} {figure.note} {figure.caption} {figure.alt}"
        assert typed_numbers(words) == [], f"figures.{figure.name}"
    for name, source in built.settings.sources.items():
        assert typed_numbers(source.holds) == [], f"sources.{name}"


def test_a_value_in_a_name_is_the_one_of_its_row(built: BuiltTexts) -> None:
    # "leaves of at least 2,000 rows" names the option S3-mdl2000@500, "learning rate 0.1" the
    # option S1-lr0p1@200: such a value is part of a name, and the row it stands for has it too.
    for items in built.settings.names.values():
        for item in items.values():
            for value in typed_numbers(f"{item.get('words', '')} {item.get('against', '')}"):
                assert value.replace(",", "").replace(".", "p") in item["row"], item


def test_every_number_is_used(built: BuiltTexts) -> None:
    # Shown in a text or by a figure of one, or an ingredient of a number that is.
    needed = needed_for(places_in_all(built.texts), built.settings.numbers)
    assert [key for key in built.material.numbers if key not in needed] == []


# ---------------------------------------------------------------- the sources


def test_every_source_is_a_committed_record(built: BuiltTexts) -> None:
    paths = [path.relative_to(REPO).as_posix() for path in _source_paths(built.settings)]
    assert not [path for path in paths if not path.startswith(("results/", "configs/"))]
    if not (REPO / ".git").exists():  # a container image holds no .git
        return
    listed = subprocess.run(["git", "ls-files", "results", "configs"], cwd=REPO, check=True,
                            capture_output=True, text=True)  # fmt: skip
    assert set(paths) <= set(listed.stdout.splitlines())


def test_every_source_is_used(built: BuiltTexts) -> None:
    of_numbers = {file for number in built.material.numbers.values() for file in number.files}
    of_series = {series.source for series in built.settings.series}
    assert [name for name, source in built.settings.sources.items()
            if source.file not in of_numbers and name not in of_series] == []  # fmt: skip


def test_the_channels_are_in_the_text_and_in_their_order(built: BuiltTexts) -> None:
    text = built.texts["report"].source_text
    channels = built.settings.names["channels"]
    assert [item["words"] for item in channels.values() if f"| {item['words']} |" not in text] == []
    numbers = built.material.numbers
    finds = [float(numbers[f"recall_{channel}_last"].value) for channel in channels]
    assert finds == sorted(finds, reverse=True)
    # `last` is the longest list for which the record has a value of the channel.
    table = SourceFiles(REPO).table(built.settings.sources["channel_recall"].file)
    for channel in channels.values():
        filled = [int(row["k"]) for row in table if row["channel"] == channel["row"]
                  and row["scope"] == "pooled" and row["recall"]]  # fmt: skip
        assert max(filled) == int(channel["last"]), channel["row"]


def test_the_front_page_shows_the_table_of_the_reports_summary(built: BuiltTexts) -> None:
    # The same results in two texts: a row that changes in one has to change in the other.
    tables = {name: _first_table(built.texts[name].source_text) for name in ("report", "readme")}
    assert tables["readme"] == tables["report"]
    assert "{{map_blend_test}}" in tables["readme"]


def test_the_design_and_the_report_name_the_same_choices_of_a_person(built: BuiltTexts) -> None:
    # What a person chose after seeing results. Both texts give the list in the same words.
    chosen = {name: _choices_of_a_person(built.texts[name].source_text)
              for name in ("report", "design")}  # fmt: skip
    assert len(chosen["report"]) == 3
    assert chosen["design"] == chosen["report"]


def test_every_section_of_the_design_names_the_files_it_describes(built: BuiltTexts) -> None:
    # So a reader can hold every statement of the design against the code, and a file that is
    # renamed or removed is found here.
    described = described_files(built.texts["design"].source_text)
    numbered = {name: paths for name, paths in described.items() if name.startswith("section ")}
    assert list(numbered) == [f"section {number}" for number in range(1, len(numbered) + 1)]
    assert [name for name, paths in numbered.items() if not paths] == []
    for name, paths in numbered.items():
        assert len(set(paths)) == len(paths), f"{name} names a file twice"
        assert [path for path in paths if _is_there_to_see(path) and not _exists(path)] == [], name


# ---------------------------------------------------------------- the figures


def test_every_figure_stands_in_a_text_and_in_no_text_twice(built: BuiltTexts) -> None:
    declared = [figure.name for figure in built.settings.figures]
    assert declared == list(DRAWINGS)
    shown = {name: figures_in(text.source_text) for name, text in built.texts.items()}
    for name, figures in shown.items():
        assert len(set(figures)) == len(figures), name
    # The report shows the first of them, in the order of the config; the others are other texts'.
    assert list(shown["report"]) == declared[: len(shown["report"])]
    assert {figure for figures in shown.values() for figure in figures} == set(declared)


def test_every_figure_was_drawn_from_the_numbers_and_words_of_now(built: BuiltTexts) -> None:
    rows = read_table(FILES.figure_inputs)
    assert outdated_inputs(rows, built.settings.figures, built.material) == [], AGAIN


def test_every_picture_holds_its_title_and_its_note(built: BuiltTexts) -> None:
    # A picture also stands alone, in the README and in a Word file. So what a reader needs to
    # read it is drawn into it, and is not left to the caption.
    rows = read_table(FILES.figure_inputs)
    for word in (TITLE, NOTE):
        holding = [row["figure"] for row in rows if row["what"] == word]
        assert holding == [figure.name for figure in built.settings.figures], word


def test_the_parameters_of_dcnv2s_parts_are_the_models_own(built: BuiltTexts) -> None:
    # The lock holds only their sum, so the figure's parts are formulas. Here they are counted on
    # the model, built with the lock's settings. How many codes each category has stands in no
    # committed file; the embeddings hold what the other parts leave, however the rows are split.
    value = {key: number.value for key, number in built.material.numbers.items()
             if key.startswith("dcn_")}  # fmt: skip
    width, codes = int(value["dcn_code_width"]), int(value["dcn_codes"])
    rows = int(value["dcn_code_parameters"]) // width
    settings = DcnModel(
        cross_layers=int(value["dcn_cross_layers"]), cross_rank=int(value["dcn_rank"]),
        deep_dims=(int(value["dcn_deep_first"]), int(value["dcn_deep_second"])),
        dropout=float(value["dcn_dropout"]),
    )  # fmt: skip
    sizes = (rows - 2 * (codes - 1), *(2,) * (codes - 1))
    model = Dcnv2(int(value["dcn_values"]), sizes, width, settings)
    parts = {"cross": model.cross, "deep": model.deep, "output": model.output,
             "code": model.embeddings}  # fmt: skip
    for name, part in parts.items():
        assert parameter_count(part) == value[f"dcn_{name}_parameters"], name
    assert parameter_count(model) == value["dcn_parameters"]
    assert model.width == value["dcn_input_width"]


def test_every_series_is_drawn(built: BuiltTexts) -> None:
    drawn = {row["name"] for row in read_table(FILES.figure_inputs) if row["what"] == SERIES}
    assert drawn == {series.name for series in built.settings.series}


def test_every_figure_is_the_file_that_was_drawn(built: BuiltTexts) -> None:
    rows = read_table(FILES.figure_table)
    assert [row["figure"] for row in rows] == [figure.name for figure in built.settings.figures]
    assert {row["file"] for row in rows} == {path.name for path in FILES.figures.glob("*.png")}
    for row in rows:
        file = FILES.figures / row["file"]
        assert file_sha256(file) == row["sha256"], row["figure"]
        assert png_size(file) == (int(row["width_px"]), int(row["height_px"])), row["figure"]
        assert code_sha256(code_files(row["figure"])) == row["code_sha256"], AGAIN


def test_the_drawing_code_types_no_number() -> None:
    # The scale of an axis is made from numbers in the code; every other digit in a picture is
    # taken from the numbers, so no text of the code holds one.
    for name in DRAWINGS:
        texts = _texts_of(code_files(name)[1])
        assert [text for text in texts if typed_numbers(text)] == [], name


# ---------------------------------------------------------------- the check itself


def test_a_changed_table_is_found(tmp_path: Path, built: BuiltTexts) -> None:
    source_texts = [REPO / text.spec.source for text in built.texts.values()]
    for path in (*_source_paths(built.settings), *source_texts, FILES.figure_inputs,
                 FILES.configs / "v2" / "final_report.yaml"):  # fmt: skip
        copy = tmp_path / path.relative_to(REPO)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copy)
    files = ReportFiles(tmp_path)
    assert build_texts(files).texts == built.texts  # the copy is complete
    (spec,) = (spec for spec in built.settings.numbers if spec.key == "map_blend_test")
    _change_one_cell(tmp_path / built.settings.sources[spec.source].file, spec.rows or {},
                     spec.column, "0.05")  # fmt: skip
    changed = build_texts(files)
    now, before = changed.material.numbers, built.material.numbers
    assert now["map_blend_test"].shown == "0.050000"
    assert now["gain_blend_test"].shown != before["gain_blend_test"].shown
    assert changed.texts["report"].content != built.texts["report"].content
    rows = read_table(files.figure_inputs)
    old = outdated_inputs(rows, changed.settings.figures, changed.material)
    assert {line.partition(":")[0] for line in old} >= {"system", "test_weeks"}


def _first_table(source_text: str) -> str:
    """The first table of a text, as its source holds it."""
    found = re.search(r"(?:^\|.*\n)+", source_text, flags=re.MULTILINE)
    assert found is not None
    return found.group(0)


def _choices_of_a_person(source_text: str) -> list[str]:
    """The items "**in recall**, ...", "**in pre-ranking**, ..." and "**in ranking**, ...".

    Without their line breaks: a nested list breaks its lines at other places.
    """
    items = re.findall(r"\*\*in (?:recall|pre-ranking|ranking)\*\*,.*?[;.]$", source_text,
                       flags=re.MULTILINE | re.DOTALL)  # fmt: skip
    return [" ".join(item.split()) for item in items]


def _is_there_to_see(path: str) -> bool:
    """False for what a container image does not hold: infra/, orchestration/, the Dockerfiles."""
    return (REPO / ".git").exists() or path.split("/")[0] in CODE_TREE_ENTRIES


def _exists(path: str) -> bool:
    """True if a path of the design is there: a folder ends with a slash, a file does not."""
    return (REPO / path).is_dir() if path.endswith("/") else (REPO / path).is_file()


def _source_paths(settings: ReportSettings) -> list[Path]:
    """Every file that a number or a series comes from, each once."""
    files = SourceFiles(REPO)
    paths = [path for source in settings.sources.values() for path in files.paths(source.file)]
    return list(dict.fromkeys(paths))


def _change_one_cell(path: Path, rows: object, column: str, text: str) -> None:
    """Write another text into the one cell of a table that these conditions name."""
    assert isinstance(rows, dict)
    with path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    (found,) = (row for row in table if all(row[name] in allowed for name, allowed in rows.items()))
    found[column] = text
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def _texts_of(path: Path) -> list[str]:
    """The texts in a module's code that a picture could show.

    Left out: its docstrings, the keys of numbers and lists, colours, and the form of an axis's
    ticks (the ".0f" of f"{tick:.0f}").
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    forms = {id(part) for node in ast.walk(tree)
             if isinstance(node, ast.FormattedValue) and node.format_spec is not None
             for part in ast.walk(node.format_spec)}  # fmt: skip
    documented = (ast.Module, ast.FunctionDef, ast.ClassDef)
    docstrings = {ast.get_docstring(node, clean=False) for node in ast.walk(tree)
                  if isinstance(node, documented)}  # fmt: skip
    texts = [node.value for node in ast.walk(tree)
             if isinstance(node, ast.Constant) and isinstance(node.value, str)
             and id(node) not in forms]  # fmt: skip
    return [text for text in texts if text not in docstrings and not KEY.fullmatch(text)
            and not COLOUR.fullmatch(text)]  # fmt: skip
