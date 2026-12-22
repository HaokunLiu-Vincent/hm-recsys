"""The tick's four new alert kinds (docs/mlops_v2.md §12.1, §12.6).

    release_degraded    a release that serves the LightGBM arm alone was published
    publish_refused     a release failed one of its checks and was not published
    tick_cost           a full-customer tick costs more than its worst case
    score_source_flag   an update or a score column of a score source is outside its fixed limits
                        (v2-s6-m3; docs/mlops_v2.md §12.4): one line a flag, in the week of the tick

A line has the shape of every alert line (hmrec.structured_logs): severity ERROR, the fixed field
hmrec_alert with the kind, the fields, and the field note when HMREC_ALERT_NOTE is set (a drill).
The kinds live here, not in hmrec.structured_logs, because the alert policies of infra/setup.sh
match the kinds of that module (tests/unit/test_infra_rules.py compares the two): the policies of
these four are m4's proposal of infra/setup.sh. A line changes nothing: no alert changes a
configuration. This module imports only the standard library and hmrec.structured_logs.
"""

import os
from collections.abc import Mapping

from hmrec.structured_logs import (
    ALERT_FIELD,
    ALERT_NOTE_VARIABLE,
    NOTE_FIELD,
    SEVERITY_ERROR,
    Scalar,
    json_line,
    write_line,
)

RELEASE_DEGRADED = "release_degraded"
PUBLISH_REFUSED = "publish_refused"
TICK_COST = "tick_cost"
SCORE_SOURCE_FLAG = "score_source_flag"
TICK_ALERT_KINDS = (RELEASE_DEGRADED, PUBLISH_REFUSED, TICK_COST, SCORE_SOURCE_FLAG)


def tick_alert_line(
    kind: str, message: str, fields: Mapping[str, Scalar], environment: Mapping[str, str]
) -> str:
    """The line of one of the tick's alerts.

    Raises:
        ValueError: If the kind is not one of TICK_ALERT_KINDS, or a field has a reserved name.
    """
    if kind not in TICK_ALERT_KINDS:
        raise ValueError(f"unknown tick alert kind {kind!r}; the kinds are {TICK_ALERT_KINDS}")
    reserved = {ALERT_FIELD, NOTE_FIELD} & set(fields)
    if reserved:
        raise ValueError(f"an alert field may not be named {sorted(reserved)}")
    content: dict[str, Scalar] = {ALERT_FIELD: kind, **fields}
    note = environment.get(ALERT_NOTE_VARIABLE, "")
    if note:
        content[NOTE_FIELD] = note
    return json_line(SEVERITY_ERROR, message, content)


def emit_tick_alert(kind: str, message: str, fields: Mapping[str, Scalar]) -> None:
    """Write one of the tick's alert lines to the process's output."""
    write_line(tick_alert_line(kind, message, fields, os.environ))
