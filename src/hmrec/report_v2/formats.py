"""How a number is written in the report and its figures: one form for one kind (v2-s7-m2).

Every number of configs/v2/final_report.yaml names its kind, and nothing else decides how it looks.
A number therefore has the same form in the text, in a table and in a figure.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, localcontext

# The typographic minus, as the other documents of v2 write it.
MINUS = "\N{MINUS SIGN}"
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen", "twenty")  # fmt: skip
SECONDS_PER_MINUTE = 60
MINUTES_PER_HOUR = 60


@dataclass(frozen=True)
class Kind:
    """One kind of number.

    Attributes:
        what: What is written this way, in words, for the reader of the report.
        form: The form, in words.
        write: Turns a value into its form.
    """

    what: str
    form: str
    write: Callable[[float], str]


def _fixed(value: float, form: str, scale: int = 1) -> str:
    """A number in a form such as ".2f", rounded half up on its decimal digits.

    Python's own format rounds the binary value, which turns the 0.245 of a table into 0.24. A
    reader who rounds the table by hand gets 0.25.
    """
    with localcontext(rounding=ROUND_HALF_UP):
        return format(Decimal(repr(float(value))) * scale, form)


def _signed(text: str) -> str:
    """The text of a number with the typographic minus."""
    return text.replace("-", MINUS)


def _change(value: float) -> str:
    """A relative change with its sign: 0.0588 -> "+5.88%"."""
    return _signed(f"{_fixed(value, '+.2f', 100)}%")


def _count(value: float) -> str:
    """A whole number with separators: 1371980 -> "1,371,980"."""
    if value != int(value):
        raise ValueError(f"{value!r} is not a whole number")
    return f"{int(value):,}"


def _word(value: float) -> str:
    """A small whole number as a word: 4 -> "four"."""
    if value != int(value) or not 0 <= value < len(WORDS):
        raise ValueError(f"{value!r} is not a whole number from 0 to {len(WORDS) - 1}")
    return WORDS[int(value)]


def _duration(value: float) -> str:
    """Seconds as hours and minutes: 7746 -> "2 h 9 min"; under an hour as minutes."""
    minutes = round(value / SECONDS_PER_MINUTE)
    if minutes < MINUTES_PER_HOUR:
        return f"{minutes} min"
    return f"{minutes // MINUTES_PER_HOUR} h {minutes % MINUTES_PER_HOUR} min"


KINDS: Mapping[str, Kind] = {
    "map": Kind("MAP@12", "six decimals", lambda value: _fixed(value, ".6f")),
    "kaggle": Kind("a Kaggle score", "five decimals, as Kaggle gives it",
                   lambda value: _fixed(value, ".5f")),
    "change": Kind("a relative change", "percent, two decimals, with its sign", _change),
    "spread": Kind("a spread", "percent, two decimals, no sign",
                   lambda value: f"{_fixed(value, '.2f', 100)}%"),
    "recall": Kind("a share of the purchases found (recall)", "percent, two decimals, no sign",
                   lambda value: f"{_fixed(value, '.2f', 100)}%"),
    "points": Kind("a difference of two such shares", "points, two decimals, with its sign",
                   lambda value: _signed(f"{_fixed(value, '+.2f', 100)} points")),
    "percent": Kind("a limit or a setting in percent", "as short as its config writes it",
                    lambda value: _signed(f"{value * 100:g}%")),
    "share": Kind("any other share", "percent, one decimal",
                  lambda value: f"{_fixed(value, '.1f', 100)}%"),
    "count": Kind("a count", "whole, with separators", _count),
    "word": Kind("a small count in a sentence", "a word", _word),
    "per_customer": Kind("candidates per customer", "whole", lambda value: _fixed(value, ",.0f")),
    "times": Kind("a ratio, or an average count", "two decimals",
                  lambda value: _fixed(value, ".2f")),
    "usd": Kind("a cost of a stage, a run or a bill", "USD, two decimals",
                lambda value: _fixed(value, ",.2f")),
    "usd_unit": Kind("a cost of one job or of one model a week", "USD, three decimals",
                     lambda value: _fixed(value, ".3f")),
    "price": Kind("a list price an hour", "USD, four decimals",
                  lambda value: _fixed(value, ".4f")),
    "gib": Kind("a size", "GiB, one decimal", lambda value: _fixed(value, ",.1f")),
    "hours": Kind("machine time", "hours, one decimal", lambda value: _fixed(value, ".1f")),
    "seconds": Kind("a wait", "seconds, one decimal", lambda value: _fixed(value, ".1f")),
    "minutes": Kind("a run time under an hour", "minutes, one decimal",
                    lambda value: _fixed(value, ".1f")),
    "duration": Kind("a longer run time", "hours and minutes", _duration),
    "setting": Kind("a setting", "as its config writes it", lambda value: _signed(f"{value:g}")),
}  # fmt: skip
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _day(text: str) -> str:
    """A date: "2020-08-26" -> "26 Aug 2020"."""
    day = date.fromisoformat(text[:10])
    return f"{day.day} {MONTHS[day.month - 1]} {day.year}"


# Values that are no numbers: a date, and a text that is shown as its source writes it.
TEXT_KINDS: Mapping[str, Callable[[str], str]] = {"day": _day, "text": str}


def shown(value: float | str, kind: str) -> str:
    """A value in the form of its kind.

    Raises:
        ValueError: If the kind is unknown, or the value does not fit it.
    """
    if kind in TEXT_KINDS and isinstance(value, str):
        return TEXT_KINDS[kind](value)
    if kind in KINDS and not isinstance(value, str):
        return KINDS[kind].write(value)
    raise ValueError(f"{value!r} does not fit the kind {kind!r}; the kinds of numbers are"
                     f" {sorted(KINDS)}, those of texts {sorted(TEXT_KINDS)}")  # fmt: skip
