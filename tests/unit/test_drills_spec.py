"""What a run may change in the compiled spec of its control (hmrec.drills.spec).

A small spec in the shape kfp compiles: two tasks, each with its component (labels, the machine and
the environment of its container, the time limit) and its executor.
"""

import json
from typing import Any

from hmrec.drills.spec import (
    IMAGES,
    INPUTS,
    LIMIT,
    NAMES,
    NOTE,
    OTHER,
    RunNames,
    flat,
    spec_rows,
    unknown,
)

SMOKE = RunNames("s6m3-smoke", "v2-s6-m3")
DRILL = RunNames("s6m4-drill-8", "v2-s6-m4", "on purpose", {"o3-lgb": 3})


def spec(run: RunNames, tasks: tuple[str, ...] = ("c1-ingest", "o3-lgb")) -> dict[str, Any]:
    """The compiled spec of a run."""
    components = {}
    for task in tasks:
        minutes = (run.limits or {}).get(task, 45)
        env = [
            {"name": "HMREC_PIPELINE_INPUTS_ROOT", "value": f"/m/{run.inputs or 'inputs'}"},
            {"name": "HMREC_PIPELINE_STATE_ROOT", "value": f"/m/states/{run.state}"},
        ]
        if run.note:
            env.insert(0, {"name": "HMREC_ALERT_NOTE", "value": run.note})
        parameters = {
            "labels": {"defaultValue": {"state": run.state, "milestone": run.milestone}},
            "timeout": {"defaultValue": f"{60 * minutes}s"},
            "worker_pool_specs": {"defaultValue": [{
                "replica_count": 1.0,
                "container_spec": {"image_uri": f"i@{(run.images or ('sha256:1',))[0]}",
                                   "env": env},
            }]},
        }  # fmt: skip
        components[f"comp-{task}"] = {"inputDefinitions": {"parameters": parameters}}
    executors = {f"exec-{task}": {"container": {"image": "launcher"}} for task in tasks}
    return {"components": components, "deploymentSpec": {"executors": executors},
            "root": {"dag": {"tasks": {task: {} for task in tasks}}}}  # fmt: skip


def as_the_api_gives_it(one: dict[str, Any]) -> dict[str, Any]:
    """The same spec with 1.0 written as 1, and the API's own copy of the deployment."""
    text = json.dumps(one).replace('"replica_count": 1.0', '"replica_count": 1')
    return {**json.loads(text), "deploymentConfig": {"@type": "x", **one["deploymentSpec"]}}


def counts(mine: RunNames, changed: dict[str, Any] | None = None, only: bool = False,
           tasks: tuple[str, ...] = ("c1-ingest", "o3-lgb")) -> dict[str, int]:  # fmt: skip
    """Kind -> how many values differ, without the zeros."""
    rows = spec_rows(as_the_api_gives_it(spec(SMOKE)), changed or spec(mine, tasks),
                     (SMOKE, mine), only)  # fmt: skip
    return {row["difference"]: int(row["count"]) for row in rows if row["count"] != "0"}


def test_the_same_run_has_no_difference_and_an_added_variable_moves_no_other() -> None:
    assert counts(SMOKE) == {}
    paths = flat({"env": [{"name": "A", "value": "1"}], "args": ["x", "y"], "on": True})
    assert paths == {"/env/A": '"1"', "/args/0": '"x"', "/args/1": '"y"', "/on": "true"}


def test_a_drills_run_changes_the_names_the_note_and_its_one_limit() -> None:
    # Two tasks: the state in the label and in a variable, the milestone in the label.
    assert counts(DRILL) == {NAMES: 6, NOTE: 2, LIMIT: 1}
    inputs = RunNames("s6m4-drill-1", "v2-s6-m4", "on purpose", None, "s6m4-drill-1-inputs")
    assert counts(inputs) == {NAMES: 6, NOTE: 2, INPUTS: 2}


def test_anything_else_is_not_known_and_stops_the_run() -> None:
    changed = spec(DRILL)
    part = changed["components"]["comp-c1-ingest"]["inputDefinitions"]["parameters"]
    part["worker_pool_specs"]["defaultValue"][0]["container_spec"]["image_uri"] = "i@sha256:2"
    part["timeout"]["defaultValue"] = "180s"  # the limit of a task the run does not name
    assert counts(DRILL, changed)[OTHER] == 2
    rows = spec_rows(spec(SMOKE), changed, (SMOKE, DRILL))
    assert unknown(rows) == 2 and unknown(spec_rows(spec(SMOKE), spec(DRILL), (SMOKE, DRILL))) == 0
    # A row holds a path, never a value: the values hold the project's names.
    assert all(set(row) == {"values", "difference", "count", "first_path"} for row in rows)
    assert "sha256:2" not in json.dumps(rows)


def test_other_images_are_a_known_difference_of_a_run_that_names_them() -> None:
    # m5's smoke runs from m5's images, its control from m3's.
    named = (RunNames("s6m3-smoke", "v2-s6-m3", images=("sha256:1", "sha256:7")),
             RunNames("s6m5-smoke", "v2-s6-m5", images=("sha256:2", "sha256:8")))  # fmt: skip
    theirs, mine = (spec(run) for run in named)
    rows = {row["difference"]: int(row["count"]) for row in spec_rows(theirs, mine, named)}
    assert list(rows) == [NAMES, IMAGES, NOTE, LIMIT, INPUTS, OTHER]
    assert (rows[NAMES], rows[IMAGES], rows[OTHER]) == (6, 2, 0)
    # A drill runs from its control's images: there, another digest is not known.
    plain = (RunNames("s6m3-smoke", "v2-s6-m3"), RunNames("s6m5-smoke", "v2-s6-m5"))
    rows = {row["difference"]: int(row["count"]) for row in spec_rows(theirs, mine, plain)}
    assert IMAGES not in rows and rows[OTHER] == 2
    # Nor is a third image, that neither run names.
    part = mine["components"]["comp-o3-lgb"]["inputDefinitions"]["parameters"]
    part["worker_pool_specs"]["defaultValue"][0]["container_spec"]["image_uri"] = "i@sha256:3"
    assert unknown(spec_rows(theirs, mine, named)) == 1


def test_the_chains_alone_are_compared_task_by_task() -> None:
    chains = RunNames("s6m4-drill-7", "v2-s6-m4", "on purpose")
    assert counts(chains, only=True, tasks=("c1-ingest",)) == {NAMES: 3, NOTE: 1}
    # Compared as whole pipelines, the task that is missing would show.
    assert OTHER in counts(chains, tasks=("c1-ingest",))
