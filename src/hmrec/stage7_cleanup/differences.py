"""Two listings of the cloud side by side: what is new, gone or changed since a table (v2-s7-m0).

The lists of the clean-up are made from new listings. Before that, the tables of stage 6 are made
again from them by stage 6's own command and compared with the committed ones, row by row. Every
difference is named with its cause in the milestone's table; one without a cause stops the work.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence

DIFFERENCE_COLUMNS = (
    "table",
    "rows_then",
    "rows_now",
    "gone",
    "new",
    "changed",
    "what_differs",
)
# When a listing was made is no property of what it lists.
MEASURED = "measured_at_utc"
SHOWN = 8


def by_key(
    rows: Sequence[Mapping[str, str]], key: Sequence[str], table: str
) -> dict[tuple[str, ...], Mapping[str, str]]:
    """The rows of a table by their key columns.

    Raises:
        ValueError: If two rows have the same key.
    """
    found = {tuple(row[name] for name in key): row for row in rows}
    if len(found) != len(rows):
        raise ValueError(f"{table}: two rows have the same {', '.join(key)}")
    return found


def difference_row(
    table: str,
    then: Sequence[Mapping[str, str]],
    now: Sequence[Mapping[str, str]],
    key: Sequence[str],
) -> dict[str, str]:
    """One row of differences.csv: how the table of today differs from the committed one.

    Args:
        table: The table's file name.
        then: The committed rows.
        now: The rows made from the new listing.
        key: The columns that name a row.
    """
    old, new = by_key(then, key, table), by_key(now, key, table)
    gone, added = sorted(set(old) - set(new)), sorted(set(new) - set(old))
    changed = []
    for name in sorted(set(old) & set(new)):
        columns = [
            column
            for column in old[name]
            if column != MEASURED and old[name][column] != new[name].get(column)
        ]
        changed.extend(
            f"{' '.join(name)}: {column} {old[name][column]} -> {new[name].get(column)}"
            for column in columns
        )
    words = [f"gone: {' '.join(name)}" for name in gone]
    words.extend(f"new: {' '.join(name)}" for name in added)
    words.extend(changed)
    more = f"; and {len(words) - SHOWN} more" if len(words) > SHOWN else ""
    return {
        "table": table,
        "rows_then": str(len(then)),
        "rows_now": str(len(now)),
        "gone": str(len(gone)),
        "new": str(len(added)),
        "changed": str(len({entry.split(": ", 1)[0] for entry in changed})),
        "what_differs": "; ".join(words[:SHOWN]) + more,
    }
