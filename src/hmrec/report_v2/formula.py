"""The formulas of derived numbers: arithmetic over the keys of other numbers (v2-s7-m2).

A derived number of configs/v2/final_report.yaml says how it was derived, for example
`map_blend_test / map_v1_test - 1`. Only arithmetic is read: the four operations, brackets, whole
numbers and decimals, sum, mean, min and max, and within(value, low, high), which is 1 for a value
inside the range, its ends included, and 0 otherwise. Everything else is refused, so a formula can
neither call nor read anything.
"""

import ast
from collections.abc import Callable, Mapping, Sequence
from statistics import fmean

OPERATIONS: Mapping[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: lambda first, second: first + second,
    ast.Sub: lambda first, second: first - second,
    ast.Mult: lambda first, second: first * second,
    ast.Div: lambda first, second: first / second,
}


def _within(arguments: Sequence[float]) -> float:
    """1 if the first of three values lies between the other two, 0 otherwise."""
    if len(arguments) != 3:
        raise ValueError(f"within needs a value, a low and a high end, not {len(arguments)} values")
    value, low, high = arguments
    return 1.0 if low <= value <= high else 0.0


FUNCTIONS: Mapping[str, Callable[[Sequence[float]], float]] = {
    "sum": sum,
    "mean": fmean,
    "min": min,
    "max": max,
    "within": _within,
}


def keys_in(formula: str) -> tuple[str, ...]:
    """The keys of the numbers a formula names, each once, in their order."""
    names = [node.id for node in ast.walk(_parsed(formula)) if isinstance(node, ast.Name)]
    return tuple(dict.fromkeys(name for name in names if name not in FUNCTIONS))


def evaluate(formula: str, values: Mapping[str, float]) -> float:
    """The value of a formula.

    Args:
        formula: For example "map_blend_test / map_v1_test - 1".
        values: Key -> value, for every key the formula names.

    Raises:
        ValueError: If the formula holds anything but arithmetic.
        KeyError: If a key has no value.
    """
    return _value(_parsed(formula).body, formula, values)


def _parsed(formula: str) -> ast.Expression:
    """The formula as Python reads it (it is never run)."""
    try:
        return ast.parse(formula.strip(), mode="eval")
    except SyntaxError as error:
        raise ValueError(f"not a formula: {formula!r}") from error


def _value(node: ast.expr, formula: str, values: Mapping[str, float]) -> float:
    """The value of one part of a formula."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)  # pyright: ignore[reportArgumentType]  # checked on this line
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_value(node.operand, formula, values)
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
        first = _value(node.left, formula, values)
        return OPERATIONS[type(node.op)](first, _value(node.right, formula, values))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        arguments = [_value(argument, formula, values) for argument in node.args]
        if node.func.id in FUNCTIONS and arguments:
            return float(FUNCTIONS[node.func.id](arguments))
    raise ValueError(f"{formula!r}: only + - * / and {sorted(FUNCTIONS)} are read")
