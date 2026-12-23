"""o8-publish: the checks, the release's manifest, the pointer (docs/mlops_v2.md §8, §9.1, §12.2).

o8-publish builds the manifest from the attempt's records and runs every check of
hmrec.tick_v2.release. If one that stops fails, the release is REFUSED: refused.json is written in
the attempt (which closes it), one line publish_refused, and nothing else; the pointer does not
move. Otherwise the manifest is written once, then the pointer is moved to it (a buyers-mode
release: in its own rehearsal state only; it is never served), one row of pointer_moves.csv, and
one line release_degraded if the LightGBM arm alone is served.

A full-customer release (v2-s6-m2) adds the checks and the manifest's fields of
hmrec.tick_v2.publish_full: R5's one fit, the shards' partition, the serving form (built once into
releases/<id>/serving/ and loaded with the service's own loader before the manifest is written),
the shards' ranges, the training windows' samples, the chains' parent release, the monitoring
counts. A state whose releases are not served (the smoke) makes rehearsal releases.

Every check is a row of {pipeline state}/results/release_checks.csv. This module imports neither
torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from hmrec.csv_records import append_row, append_rows
from hmrec.r6_search.records import output_record, verified_folder
from hmrec.ranking.steps import MODELS_RUN
from hmrec.tick_v2.alerts import PUBLISH_REFUSED, RELEASE_DEGRADED, emit_tick_alert
from hmrec.tick_v2.chain_weeks import named_week, says_week, week_problem
from hmrec.tick_v2.guard import REFUSED_FILE, RunIdentity, TickPlan, previous_release
from hmrec.tick_v2.layout import DCN_MODEL_DIR, LGB_MODEL_DIR, PipelineState, release_id
from hmrec.tick_v2.publish_full import (
    ReleaseRef,
    check_partition,
    check_r5_full,
    model_records,
    serving_form,
    shard_entries,
    training_windows,
)
from hmrec.tick_v2.records import FileEntry, bucket_key, read_json, utc_now, write_new_json
from hmrec.tick_v2.release import (
    CHECK_COLUMNS,
    DEGRADED,
    PUBLISHED,
    REHEARSAL,
    Check,
    attempt_records,
    check_coverage,
    check_files,
    check_models,
    check_next_week,
    check_one_tick,
    check_ranker,
    release_files,
    served_rows,
)
from hmrec.tick_v2.release_trace import check_trace
from hmrec.tick_v2.settings import BUYERS, TickSettings, changed_frozen_files, file_sha256
from hmrec.tick_v2.steps_plain import BLEND
from hmrec.tick_v2.view import BOOT, PREV, TickView, chain_week

CHAINS = ("r6", "r12")
WEEK_DAYS = 7
RELEASE_CHECKS_TABLE = "release_checks.csv"
POINTER_MOVES_TABLE = "pointer_moves.csv"
POINTER_COLUMNS = ("moved_at_utc", "release", "state", "manifest_sha256", "by", "run")
R5_FOLDER = "r5_factors"


@dataclass(frozen=True)
class PublishInputs:
    """What o8-publish is given.

    Attributes:
        settings: configs/v2/tick.yaml.
        state_name: The pipeline state's name.
        state: The pipeline state.
        plan: guard's plan.
        identity: The run and its code.
        served: o7-decide's answer ("blend" or "lightgbm").
        bucket_root: The bucket's mount.
        project_root: The repository (the image's copy of it).
    """

    settings: TickSettings
    state_name: str
    state: PipelineState
    plan: TickPlan
    identity: RunIdentity
    served: str
    bucket_root: Path
    project_root: Path

    def shards(self) -> tuple[str, ...]:
        """Every shard of the tick (the plan names only the shards a run still had to run)."""
        week = self.plan.week
        return self.settings.shards_of(self.state_name, week)


def chain_checkpoint(view: TickView, chain: str) -> tuple[Path, dict[str, Any]]:
    """The work state's checkpoint that predicts the tick's week, and its record."""
    week = chain_week(view, chain)
    folder = verified_folder(view.paths.state_root / "chains" / chain / week)
    return folder / f"{week}.pt", output_record(folder)


def check_chains(view: TickView) -> Check:
    """Each checkpoint predicts the tick's week, and its parent is the previous release's.

    On the state's first tick, the checkpoint is the bootstrap's own file. The row says which week
    each FILE names itself, and passes only if that is the expected one (v2-s6-m5): the file is
    asked, not its record, so a record written for another file changes nothing here.
    """
    named, problems = [], []
    for chain in CHAINS:
        file, record = chain_checkpoint(view, chain)
        expected = chain_week(view, chain)
        named.append(says_week(chain, named_week(chain, file), expected))
        problem = week_problem(chain, file, expected)
        if problem:
            problems.append(problem)
        if record.get("predicts") != view.tick.week:
            problems.append(f"{chain} predicts {record.get('predicts')}")
        start = view.settings.chains[chain].start
        source_state, relative = start.split("/", 1)
        source = view.state(source_state).state_root / relative
        source_sha = file_sha256(source)
        if source_state == BOOT and file_sha256(file) != source_sha:
            problems.append(f"{chain} is not the bootstrap's checkpoint")
        if source_state == PREV and record.get("parent_sha256") != source_sha:
            problems.append(f"{chain}'s parent is not the previous release's checkpoint")
    return Check("chains", not problems, f"{'; '.join(named)}; problems: {problems}")


def check_r5(view: TickView, mode: str) -> Check:
    """Buyers mode (r5_source frozen): the work state's R5 fit is the bootstrap's, file for file."""
    week = view.tick.week
    mine = output_record(verified_folder(view.paths.search_week_dir(week) / R5_FOLDER))
    if mode != BUYERS:
        return Check("r5", False, "full-customer R5 is v2-s6-m2's")
    theirs = output_record(view.state(BOOT).search_week_dir(week) / R5_FOLDER)
    same = mine["files"] == theirs["files"]
    return Check("r5", same, f"the fit of {week} is the bootstrap's (frozen): {same}")


def run_checks(inputs: PublishInputs, view: TickView) -> list[Check]:
    """Every check of the release (docs/mlops_v2.md §8.3, §12.2)."""
    plan, mode = inputs.plan, inputs.settings.state(inputs.state_name).mode
    shards = list(inputs.shards())
    full = mode != BUYERS
    code = (inputs.identity.git_commit, inputs.identity.pipeline_digest, inputs.identity.gpu_digest)
    changed = changed_frozen_files(inputs.project_root, inputs.settings.frozen)
    rows = served_rows(view, inputs.served, shards)
    checks = [
        check_one_tick(attempt_records(inputs.state, plan), plan, code),
        Check("one_configuration", not changed, f"changed: {changed}"),
        check_chains(view),
        check_trace(view, shards, {chain: chain_checkpoint(view, chain)[0] for chain in CHAINS}),
        check_r5_full(view, shards) if full else check_r5(view, mode),
        *([check_partition(view, shards)] if full else []),
        check_models(view, shards, inputs.served),
        *check_coverage(view, rows, view.settings.top_k),
        check_ranker(inputs.served, view.lock),
        check_files(
            release_files(view, inputs.served, shards, inputs.bucket_root), inputs.bucket_root
        ),
        check_next_week(inputs.state, plan),
        check_week_after(inputs.state, plan),
    ]
    return checks


def check_week_after(state: PipelineState, plan: TickPlan) -> Check:
    """Publishing moves the pointer only to the week after the latest published release (§9.1).

    On the state's first tick there is no earlier release; otherwise the latest release before
    the anchor that is not withdrawn must be the week before it.
    """
    if plan.anchor is None:
        return Check("week_after", False, "no anchor")
    previous = previous_release(state, plan.anchor)
    if previous is None:
        return Check("week_after", plan.first, f"no earlier release; first tick: {plan.first}")
    gap = (plan.anchor - date.fromisoformat(previous[:10])).days
    return Check(
        "week_after", gap == WEEK_DAYS, f"the latest earlier release {previous}: {gap} days"
    )


def release_state(serves: bool, served: str) -> str:
    """A release's state.

    Rehearsal (a state whose releases are not served: buyers mode, the smoke), published, or
    degraded (the LightGBM arm alone).
    """
    if not serves:
        return REHEARSAL
    return PUBLISHED if served == BLEND else DEGRADED


def manifest_of(
    inputs: PublishInputs, view: TickView, files: Sequence[FileEntry], extra: Mapping[str, Any]
) -> dict[str, Any]:
    """The release's manifest (docs/mlops_v2.md §8.1).

    Args:
        inputs: What o8-publish is given.
        view: The tick's view.
        files: The files the release names, by key and sha256.
        extra: "state" (the release's), "serving" (the serving field, or None), "monitoring"
            (the counts of this tick's flags and alerts).
    """
    plan, week = inputs.plan, view.tick.week
    mode = inputs.settings.state(inputs.state_name).mode
    anchor = plan.anchor.isoformat() if plan.anchor else ""
    previous = previous_release(inputs.state, plan.anchor) if plan.anchor else None
    shards = list(inputs.shards())
    return {
        "release": {
            "id": release_id(plan.anchor, plan.attempt) if plan.anchor else "",
            "anchor": anchor,
            "week": week,
            "attempt": plan.attempt,
            "mode": mode,
        },
        "state": extra["state"],
        "ranker_served": inputs.served,
        "code": {
            "git_commit": inputs.identity.git_commit,
            "run": inputs.identity.run,
            "pipeline_digest": inputs.identity.pipeline_digest,
            "gpu_digest": inputs.identity.gpu_digest,
        },
        "locks_and_configs": [
            {"path": path, "sha256": sha} for path, sha in inputs.settings.frozen
        ],
        "training_window": list(view.settings.windows[week]),
        "training_windows": training_windows(view),
        "r5": {
            "week": week,
            "files": output_record(view.paths.search_week_dir(week) / R5_FOLDER)["files"],
        },
        "chains": chain_fields(view, inputs.bucket_root, previous),
        "models": model_fields(view, inputs.served),
        "model_records": model_records(view),
        "shards": shard_entries(view, inputs.served, shards) if mode != BUYERS else shards,
        "files": [entry.plain() for entry in files],
        "serving": extra["serving"],
        "closed_week": "none" if plan.first else view.settings.windows[week][-1],
        "monitoring": dict(extra["monitoring"]),
        "written_at_utc": utc_now(),
    }


def chain_fields(view: TickView, bucket_root: Path, previous: str | None) -> dict[str, Any]:
    """Each chain's checkpoint, its sha256, its parent and its parent release (§8.1, §9.4)."""
    chains = {}
    for chain in CHAINS:
        file, record = chain_checkpoint(view, chain)
        chains[chain] = {
            "checkpoint": bucket_key(file, bucket_root),
            "sha256": file_sha256(file),
            "start": view.settings.chains[chain].start,
            "parent_sha256": record.get("parent_sha256", ""),
            "parent_release": previous or "bootstrap",
            "update_weeks": list(view.settings.chains[chain].update_weeks),
            "update": {key: value for key, value in record.items() if key != "files"},
        }
    return chains


def model_fields(view: TickView, served: str) -> dict[str, dict[str, Any]]:
    """The models' files by sha256 (the pre-ranker, S2-f1, and C when the blend serves)."""
    week = view.tick.week
    models = {
        "prerank": output_record(view.paths.prerank_search_dir(MODELS_RUN, week)),
        "lightgbm": output_record(view.paths.final_test_dir(LGB_MODEL_DIR, week)),
    }
    if served == BLEND:
        models["dcnv2"] = output_record(view.paths.final_test_dir(DCN_MODEL_DIR, week))
    return {name: {"files": record["files"]} for name, record in models.items()}


def move_pointer(
    state: PipelineState, release: str, release_state_name: str, run: str, by: str = "o8-publish"
) -> None:
    """Replace pointer/current.json (staging file, then rename) and record the move.

    The pointer's writers are o8-publish, the rollback and the withdrawal (docs/mlops_v2.md §9.1);
    `by` names which one moved it.
    """
    manifest_sha = file_sha256(state.manifest_file(release))
    content = {
        "release": release,
        "state": release_state_name,
        "manifest_sha256": manifest_sha,
        "moved_at_utc": utc_now(),
        "by": by,
        "run": run,
    }
    pointer = state.pointer_file
    staging = pointer.with_name(pointer.name + ".partial")
    if staging.exists():
        staging.unlink()
    write_new_json(staging, content)
    staging.replace(pointer)
    append_row(
        state.results / POINTER_MOVES_TABLE,
        POINTER_COLUMNS,
        {column: str(content[column]) for column in POINTER_COLUMNS},
    )


def record_checks(state: PipelineState, release: str, checks: Sequence[Check]) -> None:
    """One row of release_checks.csv per check, all in one write (docs/mlops_v2.md §6.6)."""
    append_rows(
        state.results / RELEASE_CHECKS_TABLE,
        CHECK_COLUMNS,
        [
            {
                "release": release,
                "check": check.name,
                "passed": str(check.passed),
                "detail": check.detail[:500],
            }
            for check in checks
        ],
    )


def refuse(inputs: PublishInputs, release: str, failed: list[str]) -> dict[str, Any]:
    """A refused release: refused.json closes the attempt; one publish_refused line; no more."""
    plan = inputs.plan
    if plan.anchor is None:
        raise ValueError("o8-publish runs only inside a tick")
    write_new_json(
        inputs.state.attempt_dir(plan.anchor, plan.attempt) / REFUSED_FILE,
        {"release": release, "failed": failed, "refused_at_utc": utc_now()},
    )
    emit_tick_alert(
        PUBLISH_REFUSED,
        f"the release {release} is refused: {failed}",
        {"release": release, "run": inputs.identity.run},
    )
    return {"release": release, "published": False, "failed": failed}


def publish(inputs: PublishInputs, view: TickView, monitoring: Mapping[str, int]) -> dict[str, Any]:
    """o8-publish (see the module docstring); what it did.

    Args:
        inputs: What o8-publish is given.
        view: The tick's view.
        monitoring: The counts of this tick's flags and alerts, for the manifest.
    """
    plan = inputs.plan
    if plan.anchor is None:
        raise ValueError("o8-publish runs only inside a tick")
    release = release_id(plan.anchor, plan.attempt)
    state_name = release_state(inputs.settings.serves(inputs.state_name), inputs.served)
    full = inputs.settings.state(inputs.state_name).mode != BUYERS
    shards = list(inputs.shards())
    checks = run_checks(inputs, view)
    serving = None
    if full and all(check.passed for check in checks):
        base = inputs.settings.full.query_id_base[plan.week]
        ref = ReleaseRef(inputs.state, release, state_name, inputs.served, base)
        built = (inputs.identity.run, inputs.identity.git_commit)
        check, serving = serving_form(view, ref, shards, built)
        checks.append(check)
    record_checks(inputs.state, release, checks)
    failed = [check.name for check in checks if not check.passed]
    if failed:
        return refuse(inputs, release, failed)
    files = release_files(view, inputs.served, shards, inputs.bucket_root)
    extra = {"state": state_name, "serving": serving, "monitoring": monitoring}
    manifest = manifest_of(inputs, view, files, extra)
    write_new_json(inputs.state.manifest_file(release), manifest)
    move_pointer(inputs.state, release, manifest["state"], inputs.identity.run)
    if manifest["state"] == DEGRADED:
        emit_tick_alert(
            RELEASE_DEGRADED,
            f"the release {release} serves the LightGBM arm alone",
            {"release": release, "run": inputs.identity.run},
        )
    return {
        "release": release,
        "published": True,
        "state": manifest["state"],
        "manifest_sha256": file_sha256(inputs.state.manifest_file(release)),
    }


def read_pointer(state: PipelineState) -> dict[str, Any] | None:
    """pointer/current.json, or None before the first publish."""
    return read_json(state.pointer_file) if state.pointer_file.exists() else None
