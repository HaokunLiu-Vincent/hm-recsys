"""A week's allocation material on the disk, and its signatures counted chunk by chunk (v2-s2-m3).

docs/proposal.md §5.6, the second run of part A. A week job counts the signatures of its pairs
one chunk of queries at a time (SignatureCounter: a chunk's distinct keys and counts are merged
into the week's, so no process holds a week's pairs), and writes the week's material
(hmrec.union_search.allocate.WeekMaterial) into {state}/ceiling/{fold}/material/ as .npy files
with the bands it was built with (bands.json). The tables job reads the four weeks back
(load_material refuses other bands) and merges them (allocate.union_data_from_material).

This module imports neither polars, torch nor lightgbm.
"""

import json
from pathlib import Path

import numpy as np

from hmrec.union_search.allocate import Bands, WeekMaterial

# Merge the pending chunks once they hold this many keys (memory only: about 0.8 GB of keys
# and counts, and the result is the same for any value).
MERGE_KEYS = 50_000_000
ARRAYS = (
    "sig_keys", "sig_counts", "label_bands", "label_query", "label_weight", "label_new",
    "no_history",
)  # fmt: skip
BANDS_FILE = "bands.json"


def merge_counts(keys: list[np.ndarray], counts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The distinct keys of several (keys, counts) parts and their summed counts (int64)."""
    joined = np.concatenate(keys)
    unique, inverse = np.unique(joined, return_inverse=True)
    summed = np.bincount(inverse, weights=np.concatenate(counts), minlength=unique.size)
    return unique, np.rint(summed).astype(np.int64)


class SignatureCounter:
    """The distinct signature keys of a week and their pair counts, added chunk by chunk."""

    def __init__(self, merge_keys: int = MERGE_KEYS) -> None:
        """Start empty (merge_keys: pending keys that trigger a merge; memory only)."""
        self.keys: list[np.ndarray] = []
        self.counts: list[np.ndarray] = []
        self.pending = 0
        self.merge_keys = merge_keys

    def add(self, keys: np.ndarray, counts: np.ndarray) -> None:
        """Add one chunk's distinct keys (int64) and counts (int64)."""
        self.keys.append(keys)
        self.counts.append(counts.astype(np.int64))
        self.pending += keys.size
        if self.pending >= self.merge_keys and len(self.keys) > 1:
            self.merge()

    def merge(self) -> None:
        """Replace the parts by their merge."""
        if not self.keys:
            return
        keys, counts = merge_counts(self.keys, self.counts)
        self.keys, self.counts, self.pending = [keys], [counts], keys.size

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        """(keys ascending, counts) of everything added."""
        if not self.keys:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        self.merge()
        return self.keys[0], self.counts[0]


def bands_document(bands: Bands) -> dict[str, object]:
    """What the material was built with (checked when it is read)."""
    return {
        "channels": list(bands.channels),
        "step": bands.step,
        "max_bands": [int(band) for band in bands.max_bands],
        "whole": [bool(flag) for flag in bands.whole],
        "max_cutoffs": [int(cutoff) for cutoff in bands.max_cutoffs],
    }


def save_material(material: WeekMaterial, folder: Path, bands: Bands) -> None:
    """Write a week's material into an empty folder (the run's staging area)."""
    folder.mkdir(parents=True, exist_ok=False)
    for name in ARRAYS:
        np.save(folder / f"{name}.npy", getattr(material, name))
    (folder / BANDS_FILE).write_text(json.dumps(bands_document(bands)), encoding="utf-8")


def load_material(folder: Path, fold: str, bands: Bands) -> WeekMaterial:
    """Read a week's material (the caller checks the folder against its record first).

    Raises:
        ValueError: If the material was built with other bands.
    """
    written = json.loads((folder / BANDS_FILE).read_text(encoding="utf-8"))
    if written != bands_document(bands):
        raise ValueError(f"{folder}: built with other bands than the run's")
    arrays = {name: np.load(folder / f"{name}.npy", allow_pickle=False) for name in ARRAYS}
    return WeekMaterial(fold=fold, **arrays)
