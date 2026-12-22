"""Which checkpoint a table's features came from (v2-s6-m3; docs/mlops_v2.md §8.4).

tt_dot, seq_dot, wals_dot and icf_pair_score are computed from four folders of a week: R6's vectors,
R12's vectors, R5's factors and R4's neighbour lists. The record of a vectors folder names the
sha256 of the checkpoint it was made from, but until v2-s6-m2 the record of a table or of a samples
folder named only its run. Now each output computed from those folders carries the trace:

    the table            "sources": for each of the four, the sha256 of the folder's record and,
                         where a model made it, the model's sha256 (R6, R12: the checkpoint; R5:
                         the record of the week's one fit; R4's lists have no model)
    the wide table,      "made_from": the sha256 of the record of the folder it was computed from
    the samples          (the table, or the wide table), and that folder's "sources"

An output computed from a table without a trace (one made before v2-s6-m3) says "frozen".

This module imports only the standard library and hmrec.r6_search.records; no value is computed.
"""

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import output_record

SOURCES, MADE_FROM = "sources", "made_from"
RECORD_SHA256, MODEL_SHA256 = "record_sha256", "model_sha256"
FROZEN = "frozen"
R6, R12, R5, R4 = "r6", "r12", "r5", "r4"
FIT_RECORD_SHA256 = "fit_record_sha256"  # a shard's rows of R5's one fit name the fit's record


def record_sha256(folder: Path) -> str:
    """The sha256 of a committed folder's record (<folder>.json)."""
    record = RecallDiagnosisPaths.r6_record_file(folder)
    return hashlib.sha256(record.read_bytes()).hexdigest()


def source_folders(
    candidates: RecallDiagnosisPaths, prerank: RecallDiagnosisPaths, week: str
) -> dict[str, Path]:
    """Where a week's four sources lie.

    R6's vectors and R5's factors lie with the candidates, R12's vectors and R4's lists with the
    pre-ranking table; in a tick both are the work state.
    """
    return {
        R6: candidates.search_week_dir(week) / "r6v2_vectors",
        R12: prerank.prerank_output_dir(week, "r12_vectors"),
        R5: candidates.search_week_dir(week) / "r5_factors",
        R4: prerank.prerank_output_dir(week, "r4_source"),
    }


def source_entry(name: str, folder: Path) -> dict[str, str]:
    """One source of a table: its record's sha256 and the sha256 of what made it.

    Raises:
        ValueError: If the record of R6's or R12's vectors names no checkpoint.
    """
    record, own = output_record(folder), record_sha256(folder)
    if name == R4:
        return {RECORD_SHA256: own}
    if name == R5:
        # A shard's rows name the week's fit; the fit itself is its own model.
        return {RECORD_SHA256: own, MODEL_SHA256: str(record.get(FIT_RECORD_SHA256, own))}
    if MODEL_SHA256 not in record:
        raise ValueError(f"the record of {folder.name} names no checkpoint")
    return {RECORD_SHA256: own, MODEL_SHA256: str(record[MODEL_SHA256])}


def table_sources(folders: Mapping[str, Path]) -> dict[str, dict[str, str]]:
    """The "sources" of a table's record, from the four folders it was computed from."""
    return {name: source_entry(name, folder) for name, folder in folders.items()}


def carried(folder: Path) -> dict[str, Any]:
    """What the record of an output computed from `folder` says of its trace."""
    return {
        MADE_FROM: record_sha256(folder),
        SOURCES: output_record(folder).get(SOURCES, FROZEN),
    }


def models_of(sources: Any) -> dict[str, str]:
    """Source -> the sha256 of its model ({} for an output without a trace)."""
    if not isinstance(sources, Mapping):
        return {}
    return {name: entry[MODEL_SHA256] for name, entry in sources.items() if MODEL_SHA256 in entry}


def merged(records: Sequence[Mapping[str, Any]]) -> Any:
    """The "sources" of an output put together from several records (a week from its shards).

    Every one must name the same models; the folders' own records differ, so only the models are
    kept. "frozen" if none has a trace.

    Raises:
        ValueError: If they name different models, or only some have a trace.
    """
    found = [models_of(record.get(SOURCES)) for record in records]
    if any(models != found[0] for models in found):
        raise ValueError(f"the parts were made from different models: {found}")
    if not found or not found[0]:
        return FROZEN
    return {name: {MODEL_SHA256: sha256} for name, sha256 in found[0].items()}
