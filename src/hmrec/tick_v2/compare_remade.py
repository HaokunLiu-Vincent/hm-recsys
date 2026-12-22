"""The chains made again after a withdrawn release (docs/mlops_v2.md §9.4, §15 drill 7; torch side).

m4's drill 7 withdraws the K release of a drill state and runs the pipeline tick-chains
(orchestration/tick.py): guard opens the next attempt at K, and the two chains' tasks make the
withdrawn week's updates again, from the checkpoints of the latest release before K that is not
withdrawn (T4's: the checkpoints after T3). The part remade-chains then compares the remade
checkpoints with the withdrawn release's, by the rule of §9.4 (configs/v2/tick.yaml, acceptance.
chain_without_labels). m4 changes no code of the tick, so the part was built in v2-s6-m3:

    exact       each update's parent (sha256), its new rows and its replay rows equal the withdrawn
                update's; every file of the withdrawn release's manifest still has its sha256
    the rule    both checkpoints' vectors of the queries of m2's first shard of K, dotted over that
                shard's panel pairs (the reference panel): a Pearson correlation and a mean absolute
                difference within the config's limits, R6 on tt_dot and R12 on seq_dot
    reported    the checkpoints bit for bit, their tensors, and the share of those queries whose R6
                list at the lock's quota is the same, in the same order

It writes acceptance_remade-chains.csv of the drill state and reads no label. Torch side; no
lightgbm.
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from hmrec.frozen_candidates.week import v1_inputs
from hmrec.serving_release import read_manifest
from hmrec.tick_v2.compare import AcceptanceSettings, Outcome, acceptance_row
from hmrec.tick_v2.compare_chains import (
    PREDICTED_WEEK,
    R6,
    R12,
    cpu_view,
    dot_row,
    exact_rows,
    panel_dots,
    r6_list_row,
    r6_lists,
    r6_vectors,
    r12_vectors,
    reference_pairs,
)
from hmrec.tick_v2.guard import release_work_state, withdrawn
from hmrec.tick_v2.layout import PipelineState, release_id, state_root_of
from hmrec.tick_v2.pointer import changed_files
from hmrec.tick_v2.settings import TickSettings
from hmrec.tick_v2.view import TickView

PART, DRILL = "remade-chains", "7"
CHAIN_TASKS = ("c4-chain-r6", "c4-chain-r12")


@dataclass(frozen=True)
class Remade:
    """The attempt that made the chains again, and the withdrawn release.

    Attributes:
        anchor: The anchor of both (K's).
        attempt: The number of the attempt that made the chains again.
        release: The withdrawn release's id.
        against: The withdrawn release's work state ("states/<name>"), which is only read.
        theirs: Its root.
    """

    anchor: date
    attempt: int
    release: str
    against: str
    theirs: Path


def remade_of(settings: TickSettings, state: PipelineState) -> Remade:
    """The latest attempt at K, and the withdrawn release before it.

    Raises:
        ValueError: If no release at K is withdrawn, no later attempt was opened, or that attempt
            has not finished its two chains.
    """
    anchor = settings.replay_anchors[-1]
    attempts = state.attempts(anchor)
    gone = [number for number in attempts if withdrawn(state, release_id(anchor, number))]
    if not gone or attempts[-1] in gone:
        raise ValueError(f"{PART} needs a withdrawn release at {anchor} and a later attempt")
    latest = attempts[-1]
    missing = [task for task in CHAIN_TASKS if not state.task_file(anchor, latest, task).exists()]
    if missing:
        raise ValueError(f"attempt {latest} at {anchor} has not finished {missing}")
    release = release_id(anchor, gone[-1])
    against = release_work_state(state, release)
    return Remade(anchor, latest, release, against, state_root_of(state.root, against))


def untouched_row(state: PipelineState, remade: Remade) -> dict[str, str]:
    """The rule: every file the withdrawn release's manifest names still has its sha256."""
    manifest, _ = read_manifest(state.manifest_file(remade.release))
    changed = changed_files(state, manifest)
    count = len(manifest["files"])
    measured = f"{count} files, {len(changed)} changed" + (f": {changed[:5]}" if changed else "")
    compared = ("the withdrawn release's files", f"the manifest of {remade.release}")
    return acceptance_row(PART, DRILL, compared, "exact", Outcome(not changed, measured))


def remade_rows(
    view: TickView, acceptance: AcceptanceSettings, state: PipelineState, remade: Remade
) -> list[dict[str, str]]:
    """The rows of acceptance_remade-chains.csv (see the module docstring).

    Args:
        view: The view of the attempt that made the chains again (its inputs are the tick's).
        acceptance: The acceptance section of configs/v2/tick.yaml.
        state: The drill's pipeline state.
        remade: The two attempts.
    """
    reference = {key: str(value) for key, value in acceptance.reference.items()}
    panel_root = state_root_of(state.root, reference["state"])
    against, roots = remade.against, (view.paths.state_root, remade.theirs)
    rows = [row for chain in (R6, R12) for row in exact_rows(view, remade.theirs, chain, against)]
    queries, pairs = reference_pairs(panel_root, reference, view.paths)
    frozen = cpu_view(view)
    inputs = v1_inputs(frozen, view.manifest.get(PREDICTED_WEEK))
    for chain, vectors_of in ((R6, r6_vectors), (R12, r12_vectors)):
        mine, theirs = (vectors_of(view, frozen, queries, inputs, root) for root in roots)
        dots = (panel_dots(view, pairs, theirs), panel_dots(view, pairs, mine))
        rows.append(dot_row(chain, dots, acceptance.chain_rules[chain], against))
        if chain == R6:
            lists = [r6_lists(frozen, queries, (one, inputs.active_pool)) for one in (mine, theirs)]
            rows.append(r6_list_row(lists[0], lists[1], queries.height, against))
    # The shared rows are named as m1's row 5; here they are the drill's.
    return [{**row, "part": PART, "row": DRILL} for row in rows] + [untouched_row(state, remade)]
