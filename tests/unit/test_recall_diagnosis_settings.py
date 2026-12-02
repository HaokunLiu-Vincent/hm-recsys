"""configs/v2/recall_diagnosis.yaml and the R6 model manifest (settings, r6_models)."""

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest

from hmrec.config import load_base_config, load_yaml
from hmrec.data_manifest import FileEntry, read_data_manifest
from hmrec.locks import ALL_CHANNELS, load_channels_lock, load_twotower_lock
from hmrec.paths import build_paths, get_paths
from hmrec.recall_diagnosis.r6_models import (
    chain_input_key,
    chain_models_needed,
    entry_for_week,
    listing_problems,
    local_problems,
    manifest_entries,
)
from hmrec.recall_diagnosis.settings import (
    MAX_PROFILE,
    V1_PROFILE,
    load_recall_diagnosis_settings,
    parse_recall_diagnosis_settings,
    union_profiles,
)

PATHS = get_paths()


def raw_settings() -> dict[str, Any]:
    return copy.deepcopy(load_yaml(PATHS.recall_diagnosis_config_file))


def v1_quotas() -> dict[str, int]:
    channels = load_channels_lock(PATHS.channels_lock_file).channels
    quotas = {c: channels[c].quota for c in ALL_CHANNELS[:-1]}
    quotas["r6_twotower"] = load_twotower_lock(PATHS.twotower_lock_file).channel.quota
    return quotas


def test_the_committed_settings_fit_v1_s_locks() -> None:
    settings = load_recall_diagnosis_settings(PATHS.recall_diagnosis_config_file)
    assert settings.folds == ("D1", "D2", "D3", "D4")
    assert settings.max_cutoffs == {
        "r1_popularity": 200,
        "r2_repurchase": 100,
        "r3_sibling": 100,
        "r4_itemcf": 400,
        "r5_wals": 400,
        "r6_twotower": 500,
    }
    profiles = union_profiles(settings, v1_quotas())
    names = [name for name, _ in profiles]
    assert names[0] == V1_PROFILE and names[-1] == MAX_PROFILE
    assert profiles[0][1] == {
        "r1_popularity": 100,
        "r2_repurchase": 30,
        "r3_sibling": 50,
        "r4_itemcf": 100,
        "r5_wals": 100,
        "r6_twotower": 100,
    }
    assert settings.r6_predicts == {"D1": "base", "D2": "D1", "D3": "D2", "D4": "D3"}
    assert chain_models_needed(settings) == ("D1", "D2", "D3")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda raw: raw.update(folds=["D1", "V1"]), "distinct D weeks"),
        (lambda raw: raw["depth_ladders"].update(r4_itemcf=[100, 50, 400]), "strictly rising"),
        (lambda raw: raw["depth_ladders"].update(r4_itemcf=[100, 300]), "to the maximum 400"),
        (lambda raw: raw["deeper_profiles"]["deeper_2"].update(r6_twotower=100), "nested"),
        (lambda raw: raw["deeper_profiles"].pop("max_cutoffs"), "every maximum"),
        (lambda raw: raw["r6_models"]["predicts"].update(D2="D3"), "earlier D week"),
        (lambda raw: raw.update(extra=1), "unknown"),
    ],
)
def test_broken_settings_are_refused(change: Any, message: str) -> None:
    raw = raw_settings()
    change(raw)
    with pytest.raises(ValueError, match=message):
        parse_recall_diagnosis_settings(raw)


def test_v1_quotas_must_sit_on_every_ladder_and_below_the_first_profile() -> None:
    settings = load_recall_diagnosis_settings(PATHS.recall_diagnosis_config_file)
    with pytest.raises(ValueError, match="must hold v1's quota"):
        union_profiles(settings, {**v1_quotas(), "r4_itemcf": 150})
    with pytest.raises(ValueError, match="nested"):
        union_profiles(settings, {**v1_quotas(), "r6_twotower": 250})


def test_the_committed_manifest_names_the_three_chain_models() -> None:
    settings = load_recall_diagnosis_settings(PATHS.recall_diagnosis_config_file)
    entries = read_data_manifest(PATHS.r6_chain_manifest_file)
    assert [entry.path for entry in entries] == [
        chain_input_key("835ef201ee4d", fold) for fold in ("D1", "D2", "D3")
    ]
    assert entry_for_week(entries, settings, "D1") is None
    d3 = entry_for_week(entries, settings, "D3")
    assert d3 is not None and d3.path == "v1_r6_chain/835ef201ee4d/D2.pt"
    with pytest.raises(ValueError, match="not in configs/v2/r6_chain_manifest.json"):
        entry_for_week(entries[:1], settings, "D4")


def test_the_manifest_is_computed_from_the_local_files_and_checks_a_listing(
    tmp_path: Path,
) -> None:
    settings = load_recall_diagnosis_settings(PATHS.recall_diagnosis_config_file)
    paths = build_paths(load_base_config(PATHS.base_config_file), tmp_path)
    for fold in ("D1", "D2", "D3"):
        model = paths.twotower_chain_checkpoint_file("835ef201ee4d", fold)
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(fold.encode())
    entries = manifest_entries(paths, settings)
    assert [e.size_bytes for e in entries] == [2, 2, 2]
    # The md5 in hexadecimal, as configs/data_manifest.json stores it.
    assert entries[0].md5 == hashlib.md5(b"D1", usedforsecurity=False).hexdigest()
    assert local_problems(paths, settings, entries) == []
    changed = [FileEntry(e.path, e.size_bytes, "0" * 64, e.md5) for e in entries]
    assert len(local_problems(paths, settings, changed)) == 3
    listing = [(f"inputs/{e.path}", e.size_bytes, e.md5) for e in entries]
    assert listing_problems(entries, listing, "inputs") == []
    assert listing_problems(entries, listing[:2], "inputs") == [f"{entries[2].path}: missing"]
    with pytest.raises(ValueError, match="not below inputs/v1_r6_chain/"):
        listing_problems(entries, [("inputs/data/x.parquet", 1, "0" * 32)], "inputs")
