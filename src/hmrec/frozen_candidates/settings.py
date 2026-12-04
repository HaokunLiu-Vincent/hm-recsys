"""The settings of the frozen candidates (v2-s2-m3, part C; docs/proposal.md §5.6).

configs/v2/frozen_candidates.yaml names the weeks, the state and the first update week;
everything else comes from the lock (hmrec.frozen_candidates.lock).

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from hmrec.data.folds import FoldManifest

T_PHASE = "T"


@dataclass(frozen=True)
class ChainRecords:
    """Where the lock reads the records of a chain's kept models (copies in results/).

    Attributes:
        milestone: The records folder, e.g. "v2_s2_m1".
        base: The base's model folder in the stage-2 state, e.g. "search/D1/r6v2_model".
        start: The folder of the model that predicts D4, e.g. "search/D4/r6v2_model".
    """

    milestone: str
    base: str
    start: str


@dataclass(frozen=True)
class FrozenSettings:
    """configs/v2/frozen_candidates.yaml.

    Attributes:
        weeks: The generated weeks, in order.
        state: The kept state of the candidates (states/<name>).
        first_update_week: The week of the first update (the week before the first week).
        chain_records: "r6" / "r12" -> where the lock reads its kept models' records.
    """

    weeks: tuple[str, ...]
    state: str
    first_update_week: str
    chain_records: Mapping[str, ChainRecords]

    def update_weeks(self, manifest: FoldManifest) -> tuple[str, ...]:
        """The weeks the chains update on: each week before a generated week, in order.

        Raises:
            ValueError: If the weeks are not consecutive in the manifest from the first
                update week.
        """
        names = [fold.name for fold in manifest.folds]
        start = names.index(self.first_update_week)
        expected = tuple(names[start : start + len(self.weeks) + 1])
        if expected[1:] != self.weeks:
            raise ValueError(f"the weeks {self.weeks} must follow {self.first_update_week}")
        # No T week is generated or trained on: T1-T4 are read once in v2, by the final test.
        t_weeks = [name for name in expected if manifest.get(name).phase == T_PHASE]
        if t_weeks:
            raise ValueError(f"part C never touches a T week: {t_weeks}")
        return expected[:-1]


def load_frozen_settings(path: Path) -> FrozenSettings:
    """Read configs/v2/frozen_candidates.yaml."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return FrozenSettings(
        weeks=tuple(raw["weeks"]),
        state=str(raw["state"]),
        first_update_week=str(raw["first_update_week"]),
        chain_records={
            chain: ChainRecords(str(entry["milestone"]), str(entry["base"]), str(entry["start"]))
            for chain, entry in raw["chain_records"].items()
        },
    )
