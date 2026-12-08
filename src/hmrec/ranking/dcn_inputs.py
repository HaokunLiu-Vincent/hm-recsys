"""The inputs of a DCNv2 training: local copies, the training rows, the transform (v2-s4-m2).

docs/proposal.md §5.12; configs/v2/ranking_dcnv2.yaml (inputs). The inputs are the LightGBM
arm's: the columns of S2-f1's groups (F0+F1: 69, of which 63 numeric and 6 article codes) of
m0's wide table, the training rows of m0's samples at 40 negatives per positive, the four weeks
before the target (m1's reader, hmrec.ranking.search_inputs, with the raw reader).

    local copies   every folder a target reads (its training weeks' wide parts and samples, its
                   own wide parts) is copied from the bucket's mount to the local disk first, each
                   file's sha256 checked against the folder's record (stage 3's LocalCopies)
    the rows       one pass over the training parts: the numeric columns' raw values into one
                   float32 array [N, V] allocated once, the codes into int16 [N, C], the labels
    the moments    per numeric column, the float64 mean and population std of its finite values
                   over THE TRAINING ROWS ONLY, in blocks of read_block_rows (stage 3's
                   add_moments, finish_moments: 1 for a constant or empty column)
    the transform  the reference's (stage 3's cold_timing.transform), block by block in place:
                   z = clip((v - mean) / std, -clip, clip) where v is finite, else 0, with the
                   missing flag 1 where v is not finite; a code's embedding row is the code,
                   0 for a missing, negative or unknown code

The target week's rows are never read here: the moments come from the training rows alone.

Torch side (it imports stage 3's transform, whose module loads torch); no lightgbm.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hmrec.preranking.cold_search import INT16_LIMIT, Prepared
from hmrec.preranking.cold_timing import Inputs, add_moments, finish_moments, transform
from hmrec.preranking.context import CATEGORY_CODES_KEY
from hmrec.preranking.lookups import read_category_codes
from hmrec.preranking.search_job import LocalCopies
from hmrec.ranking.context import RankingRun
from hmrec.ranking.dcn_settings import DcnInputs
from hmrec.ranking.search_inputs import (
    SAMPLES,
    WIDE,
    Features,
    TrainingIndex,
    index_of,
    part_values,
)
from hmrec.union_search.parts import part_files


@dataclass(frozen=True)
class Layout:
    """Which of the model's columns are numeric and which are codes.

    Attributes:
        features: The model's columns (raw, no z-scores), in the wide table's order.
        values: Positions of the numeric columns among them, int64 [V].
        categories: Positions of the code columns, in the settings' order, int64 [C].
        cardinalities: Rows of each code's embedding: the vocabulary's size + 1 (row 0).
    """

    features: Features
    values: np.ndarray
    categories: np.ndarray
    cardinalities: tuple[int, ...]


def layout_of(m0: RankingRun, inputs: DcnInputs) -> Layout:
    """The columns of the inputs' groups, split into numeric columns and codes.

    Raises:
        ValueError: If a code column is not among the groups' columns, or a vocabulary does not
            fit int16.
    """
    raw = m0.columns.of_groups(inputs.groups)
    names = list(raw)
    missing = [name for name in inputs.categorical if name not in names]
    if missing:
        raise ValueError(f"the code columns {missing} are not in the groups {inputs.groups}")
    categories = np.array([names.index(name) for name in inputs.categorical], dtype=np.int64)
    values = np.array([i for i, name in enumerate(names) if name not in inputs.categorical],
                      dtype=np.int64)  # fmt: skip
    vocabularies = read_category_codes(m0.paths.inputs_file(CATEGORY_CODES_KEY)).values
    cardinalities = tuple(len(vocabularies[name]) + 1 for name in inputs.categorical)
    if max(cardinalities) > INT16_LIMIT:
        raise ValueError(f"a code table of {max(cardinalities)} rows does not fit int16")
    return Layout(Features(raw, (), ""), values, categories, cardinalities)


def local_week_parts(m0: RankingRun, week: str, copies: LocalCopies) -> list[tuple[Path, Path]]:
    """The week's (wide part, sample part) pairs from their local copies.

    Raises:
        ValueError: If the two folders hold another number of parts.
    """
    wide = part_files(copies.folder(m0.paths.ranking_output_dir(week, WIDE)))
    samples = part_files(copies.folder(m0.paths.ranking_output_dir(week, SAMPLES)))
    if len(wide) != len(samples):
        raise ValueError(f"{week}: {len(wide)} wide parts against {len(samples)} sample parts")
    return list(zip(wide, samples, strict=True))


def local_target_parts(m0: RankingRun, week: str, copies: LocalCopies) -> list[Path]:
    """The target week's wide parts (its whole panel) from their local copy."""
    return part_files(copies.folder(m0.paths.ranking_output_dir(week, WIDE)))


def local_index(
    m0: RankingRun, weeks: Sequence[str], negatives: int, copies: LocalCopies
) -> TrainingIndex:
    """The training rows of the weeks, from local copies (m1's index_of)."""
    return index_of([(week, local_week_parts(m0, week, copies)) for week in weeks], negatives)


def codes_only(layout: Layout, clip: float) -> Inputs:
    """Inputs that map the codes alone (no numeric column): for the first pass."""
    empty = np.zeros(0)
    return Inputs(np.zeros(0, dtype=np.int64), layout.categories, empty, empty,
                  layout.cardinalities, clip)  # fmt: skip


def values_only(layout: Layout, moments: tuple[np.ndarray, np.ndarray], clip: float) -> Inputs:
    """Inputs over an array holding the numeric columns alone, in order: for the transform."""
    means, scales = moments
    width = layout.values.size
    return Inputs(np.arange(width, dtype=np.int64), np.zeros(0, dtype=np.int64), means, scales,
                  (), clip)  # fmt: skip


def model_inputs(layout: Layout, moments: tuple[np.ndarray, np.ndarray], clip: float) -> Inputs:
    """The inputs of a model over rows of the model's columns: for the scoring."""
    means, scales = moments
    return Inputs(layout.values, layout.categories, means, scales, layout.cardinalities, clip)


@dataclass(frozen=True)
class Training:
    """A target's prepared training rows and the transform's moments.

    Attributes:
        prepared: The rows transformed (float32 values, uint8 flags, int16 codes, labels).
        query_ids: int32 [N]: each row's query (a query's rows are consecutive).
        moments: (means, scales), float64 [V] each, of the training rows.
        unknown_codes: Codes outside their vocabulary, mapped to row 0 (a check: expected 0).
        seconds: (the first pass, the moments and the transform).
    """

    prepared: Prepared
    query_ids: np.ndarray
    moments: tuple[np.ndarray, np.ndarray]
    unknown_codes: int
    seconds: tuple[float, float]


def count_unknown(values: np.ndarray, layout: Layout) -> int:
    """How many finite codes of the block lie outside their vocabulary (or are negative)."""
    codes = values[:, layout.categories]
    finite = np.isfinite(codes)
    limits = np.array(layout.cardinalities, dtype=np.float64)
    return int((finite & ((codes < 0) | (codes >= limits))).sum())


def read_rows(index: TrainingIndex, layout: Layout, clip: float) -> tuple[Prepared, int]:
    """The first pass: raw numeric values, mapped codes and labels, in arrays allocated once."""
    rows, width = index.rows, layout.values.size
    standard = np.empty((rows, width), dtype=np.float32)
    flags = np.empty((rows, width), dtype=np.uint8)
    codes = np.empty((rows, layout.categories.size), dtype=np.int16)
    mapping = codes_only(layout, clip)
    row, unknown = 0, 0
    for part in index.parts:
        values = part_values(part, layout.features, index.negatives)
        stop = row + values.shape[0]
        standard[row:stop] = values[:, layout.values]
        _, code = transform(values, mapping)
        codes[row:stop] = code
        unknown += count_unknown(values, layout)
        row = stop
    return Prepared(standard, flags, codes, index.labels.astype(np.float32)), unknown


def fit_moments(standard: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """The float64 means and population scales of the finite raw values, in blocks of rows."""
    sums = np.zeros((3, standard.shape[1]), dtype=np.float64)
    for start in range(0, standard.shape[0], block):
        add_moments(sums, standard[start : start + block])
    return finish_moments(sums)


def transform_in_place(prepared: Prepared, inputs: Inputs, block: int) -> None:
    """Replace the raw values by their z-scores and fill the missing flags, block by block."""
    width = prepared.standard.shape[1]
    for start in range(0, prepared.standard.shape[0], block):
        rows = slice(start, start + block)
        numeric, _ = transform(prepared.standard[rows], inputs)
        prepared.standard[rows] = numeric[:, :width]
        prepared.flags[rows] = numeric[:, width:]


def prepare_training(index: TrainingIndex, layout: Layout, settings: DcnInputs) -> Training:
    """The target's training rows, prepared (see the module docstring)."""
    started = time.perf_counter()
    prepared, unknown = read_rows(index, layout, settings.clip)
    first = time.perf_counter() - started
    started = time.perf_counter()
    moments = fit_moments(prepared.standard, settings.read_block_rows)
    transform_in_place(prepared, values_only(layout, moments, settings.clip),
                       settings.read_block_rows)  # fmt: skip
    return Training(prepared, index.query_ids, moments, unknown,
                    (first, time.perf_counter() - started))  # fmt: skip
