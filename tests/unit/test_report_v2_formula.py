"""The arithmetic of derived numbers (hmrec.report_v2.formula; v2-s7-m2)."""

import pytest

from hmrec.report_v2.formula import evaluate, keys_in


def test_a_relative_change() -> None:
    # 0.0414 / 0.0400 - 1 = 0.035
    assert evaluate("new / old - 1", {"new": 0.0414, "old": 0.0400}) == pytest.approx(0.035)


def test_the_operations_the_brackets_and_the_functions() -> None:
    values = {"a": 1.0, "b": 2.0, "c": 6.0}
    assert evaluate("(a + b) * 2 - -c", values) == 12.0  # 3 * 2 + 6
    assert evaluate("sum(a, b, c)", values) == 9.0
    assert evaluate("mean(a, b, c)", values) == 3.0
    assert evaluate("max(a, c) - min(b, c)", values) == 4.0  # 6 - 2


def test_within_counts_the_ends() -> None:
    assert evaluate("sum(within(1, 1, 2), within(2, 1, 2), within(2.1, 1, 2))", {}) == 2.0
    with pytest.raises(ValueError, match="a value, a low and a high end"):
        evaluate("within(1, 2)", {})


def test_the_keys_of_a_formula_are_its_names_without_the_functions() -> None:
    assert keys_in("sum(b, a) / b - min(a, c)") == ("b", "a", "c")


@pytest.mark.parametrize(
    "formula",
    ["a ** 2", "a if a else b", "a.real", "open('x')", "'a'", "a > b", "True", "sum()", "[a]"],
)
def test_anything_but_arithmetic_is_refused(formula: str) -> None:
    with pytest.raises(ValueError, match="only"):
        evaluate(formula, {"a": 1.0, "b": 2.0})


def test_what_is_no_formula_is_refused() -> None:
    with pytest.raises(ValueError, match="not a formula"):
        evaluate("a +", {"a": 1.0})
    with pytest.raises(KeyError):
        evaluate("a + b", {"a": 1.0})
