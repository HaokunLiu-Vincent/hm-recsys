"""Computing every number of the report (hmrec.report_v2.numbers; v2-s7-m2)."""

from pathlib import Path

import pytest

from hmrec.report_v2.numbers import COLUMNS, compute_numbers, needed_for, table_rows
from hmrec.report_v2.settings import NumberSpec, Source
from hmrec.report_v2.tables import SourceFiles

SOURCES = {
    "scores": Source("results/scores.csv", "the scores by week"),
    "lock": Source("configs/lock.yaml", "the locked settings"),
}
SCORES = """week,name,ap_sum,queries
T1,blend,0.42,10
T2,blend,0.78,20
T1,v1,0.40,10
T2,v1,0.72,20
"""


def _map_of(key: str, name: str) -> NumberSpec:
    return NumberSpec(key=key, what=f"MAP@12 of {name}", kind="map", source="scores",
                      rows={"name": (name,)}, column="ap_sum", over="queries",
                      take="ratio")  # fmt: skip


BLEND, V1 = _map_of("map_blend", "blend"), _map_of("map_v1", "v1")
GAIN = NumberSpec(
    key="gain", what="the blend against v1", kind="change", formula="map_blend / map_v1 - 1"
)
DEPTH = NumberSpec(key="depth", what="the depth", kind="count", source="lock", at="depth")
START = NumberSpec(key="start", what="the first day", kind="day", source="lock", at="start")


@pytest.fixture
def files(tmp_path: Path) -> SourceFiles:
    (tmp_path / "results").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "results" / "scores.csv").write_text(SCORES, encoding="utf-8")
    (tmp_path / "configs" / "lock.yaml").write_text(
        "depth: 1500\nstart: 2020-08-26\n", encoding="utf-8"
    )
    return SourceFiles(tmp_path)


def test_numbers_are_computed_at_full_precision_and_then_written(files: SourceFiles) -> None:
    # The formula stands first: the parts are computed when they are needed.
    numbers = compute_numbers([GAIN, BLEND, V1, DEPTH, START], SOURCES, files)
    assert list(numbers) == ["gain", "map_blend", "map_v1", "depth", "start"]
    assert numbers["map_blend"].shown == "0.040000"  # (0.42 + 0.78) / 30
    # 1.20 / 1.12 - 1 = 0.0714286; from the shown 0.040000 / 0.037333 it would be 0.0714382
    assert numbers["gain"].value == pytest.approx(1.20 / 1.12 - 1, rel=1e-12)
    assert (numbers["depth"].shown, numbers["start"].shown) == ("1,500", "26 Aug 2020")


def test_a_derived_number_rests_on_the_files_of_its_parts(files: SourceFiles) -> None:
    both = NumberSpec(key="both", what="a mix", kind="setting", formula="gain * depth")
    numbers = compute_numbers([both, GAIN, BLEND, V1, DEPTH], SOURCES, files)
    assert numbers["both"].files == ("results/scores.csv", "configs/lock.yaml")
    assert numbers["both"].taken == "= gain * depth"


def test_an_error_names_the_number(files: SourceFiles) -> None:
    lost = NumberSpec(key="lost", what="?", kind="count", source="lock", at="budget")
    with pytest.raises(ValueError, match=r"numbers\.lost: .*no 'budget' there"):
        compute_numbers([lost], SOURCES, files)
    with pytest.raises(ValueError, match="no number is declared as"):
        compute_numbers([GAIN, BLEND], SOURCES, files)


def test_a_number_may_be_read_on_a_curve_at_a_place_that_another_number_gives(
    files: SourceFiles,
) -> None:
    # v1's rows are a curve here: at 10 queries 0.40, at 20 queries 0.72. At 15, half way: 0.56.
    place = NumberSpec(key="place", what="where", kind="times", formula="depth / 100")
    on_curve = NumberSpec(key="on_curve", what="the sum there", kind="share", source="scores",
                          rows={"name": ("v1",)}, column="ap_sum", along="queries",
                          place="place")  # fmt: skip
    numbers = compute_numbers([on_curve, place, DEPTH], SOURCES, files)
    assert numbers["on_curve"].value == pytest.approx(0.56)
    assert numbers["on_curve"].files == ("results/scores.csv", "configs/lock.yaml")
    assert numbers["on_curve"].taken == (
        "ap_sum at queries = place, on a straight line between two of the rows where name=v1"
    )
    # Its place is needed with it, and what the place is computed from.
    assert needed_for(["on_curve"], [on_curve, place, DEPTH]) == {"on_curve", "place", "depth"}
    with pytest.raises(ValueError, match=r"numbers\.on_curve: no number is declared as"):
        compute_numbers([on_curve], SOURCES, files)


def test_formulas_in_a_circle_are_refused(files: SourceFiles) -> None:
    first = NumberSpec(key="first", what="?", kind="times", formula="second + 1")
    second = NumberSpec(key="second", what="?", kind="times", formula="first - 1")
    with pytest.raises(ValueError, match="circle"):
        compute_numbers([first, second], SOURCES, files)


def test_a_text_is_no_part_of_a_formula(files: SourceFiles) -> None:
    later = NumberSpec(key="later", what="?", kind="count", formula="start + 1")
    with pytest.raises(ValueError, match="no numbers"):
        compute_numbers([later, START], SOURCES, files)


def test_the_table_says_what_a_number_is_and_where_it_was_taken(files: SourceFiles) -> None:
    numbers = compute_numbers([BLEND, DEPTH], SOURCES, files)
    blend, depth = table_rows(numbers, {"map_blend": ["section 1", "figure 2"]})
    assert tuple(blend) == COLUMNS
    assert blend["taken"] == "sum of ap_sum / sum of queries where name=blend"
    assert blend["file"] == "results/scores.csv"
    assert blend["used_in"] == "section 1; figure 2"
    assert (depth["taken"], depth["used_in"]) == ("depth", "")
    # Reading the cell gives the same float again.
    assert float(blend["value"]) == numbers["map_blend"].value


def test_a_number_that_only_a_formula_uses_is_needed() -> None:
    specs = [GAIN, BLEND, V1, DEPTH]
    assert needed_for(["gain"], specs) == {"gain", "map_blend", "map_v1"}
    assert needed_for([], specs) == set()
