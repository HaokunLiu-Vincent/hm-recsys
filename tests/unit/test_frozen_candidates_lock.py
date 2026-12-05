"""The lock of v2's recall and part C's settings (hmrec.frozen_candidates; v2-s2-m3).

The lock of the user's choice (2026-12-06) is built from the committed tables of part A's
second run: its quotas, its four nested depths, its values and the channels outside it. The
chain models are read from the record copies committed in results/ (v2-s2-m1, v2-s2-m2);
their sha256 must equal the models of the committed update tables: the model updated on D3
(it predicts D4) and the base checkpoint the chain began with.
"""

import csv
from pathlib import Path

import pytest
import yaml

from hmrec.data.folds import load_fold_manifest
from hmrec.frozen_candidates.lock import (
    LockDepth,
    chain_entry,
    check_nested,
    depth_entries,
    load_recall_lock,
    lock_document,
    new_entry,
    union_from_row,
    update_fields,
    v1_entry,
    vector_entry,
    write_lock,
)
from hmrec.frozen_candidates.lock_inputs import Choice, chain_models, lock_from_tables
from hmrec.frozen_candidates.settings import FrozenSettings, load_frozen_settings
from hmrec.paths import get_paths

PATHS = get_paths()
CHANNELS = ("r1_popularity", "r2_repurchase", "r6_twotower", "r7_coldstart", "r12_sequential")


def row(**quotas: int) -> dict[str, str]:
    """A row of part A's tables with these quotas (0 for the other channels)."""
    values = {"candidates": "900.5", "recall": "0.3", "zero_hit": "0.4", "rrf_recall": "0.25",
              "new_article": "0.1", "no_history": "0.2"}  # fmt: skip
    fields = {f"q_{name}": str(quotas.get(name, 0)) for name in CHANNELS}
    return {"budget": "1000", "dropped": "r7_coldstart", "step": "17", **fields, **values}


def test_a_row_gives_the_quotas_in_order_and_the_union() -> None:
    quotas, union = union_from_row(row(r6_twotower=500, r1_popularity=200), CHANNELS, "curve")
    assert list(quotas.items()) == [("r1_popularity", 200), ("r6_twotower", 500)]
    assert union["budget"] == 1000 and union["step"] == 17 and union["dropped"] == []
    assert union["candidates_per_query"] == 900.5 and union["rrf_recall_at_300"] == 0.25
    _, proposed = union_from_row(row(r1_popularity=200), CHANNELS, "proposed")
    assert proposed["dropped"] == ["r7_coldstart"]
    with pytest.raises(ValueError):
        union_from_row(row(r1_popularity=200), CHANNELS, "other")
    with pytest.raises(ValueError):
        union_from_row(row(), CHANNELS, "curve")


def model() -> dict[str, object]:
    """A chain's model entry from two one-file records."""
    records = {
        "base": ("search/D1/m", {"files": {"epoch_2.pt": "a" * 64}}),
        "start": ("search/D4/m", {"files": {"D3.pt": "b" * 64}}),
    }
    return chain_entry("h50@2", update_fields("lr", 0.001, 2, 42), records)


def test_the_lock_is_written_once_and_read_back(tmp_path: Path) -> None:
    selected = {"selected": "r7.x", "config": {"scorer": "tt_new", "quota": 200}}
    channels = {
        "r1_popularity": v1_entry(200, "configs/locks/channels.lock.yaml", "c" * 64),
        "r6_twotower": vector_entry(500, "r6_twotower.v2_1000", model()),
        "r7_coldstart": new_entry(150, selected, "r7.x.r6v2"),
    }
    union = {"budget": 1000, "form": "curve", "dropped": []}
    document = lock_document(union, channels, {"stage2_state": "states/s2m0-recall"})
    path = tmp_path / "recall.lock.yaml"
    sha256 = write_lock(path, document)
    assert len(sha256) == 64 and path.read_text().startswith("# The lock of v2's recall")
    lock = load_recall_lock(path)
    assert lock.budget == 1000 and dict(lock.quotas) == {
        "r1_popularity": 200, "r6_twotower": 500, "r7_coldstart": 150,
    }  # fmt: skip
    assert lock.configs["r7_coldstart"] == {"scorer": "tt_new", "quota": 150}
    assert lock.configs["r6_twotower"] == {"pool": "active"}
    chain = lock.chains["r6"]
    assert chain.start_file == "search/D4/m/D3.pt" and chain.start_sha256 == "b" * 64
    assert dict(chain.update) == {"name": "lr", "learning_rate": 0.001, "epochs": 2, "seed": 42}
    assert "r12" not in lock.chains and lock.entries["r1_popularity"]["lock_sha256"] == "c" * 64
    with pytest.raises(FileExistsError):
        write_lock(path, document)


def test_the_lock_refuses_a_zero_quota_or_an_unknown_channel(tmp_path: Path) -> None:
    for channels in ({"r1_popularity": {"quota": 0}}, {"r99": {"quota": 5}}):
        path = tmp_path / f"{len(str(channels))}.yaml"
        path.write_text(yaml.safe_dump({"union": {"budget": 1}, "channels": channels,
                                        "source": {"stage2_state": "s"}}))  # fmt: skip
        with pytest.raises(ValueError):
            load_recall_lock(path)


def test_a_chain_entry_needs_one_model_file_per_record() -> None:
    records = {"base": ("f", {"files": {"a.pt": "1", "b.pt": "2"}}), "start": ("g", {"files": {}})}
    with pytest.raises(ValueError):
        chain_entry("h50@2", {}, records)


def test_the_chains_update_on_d4_to_v3_and_never_touch_a_t_week() -> None:
    manifest = load_fold_manifest(PATHS.fold_manifest_file)
    settings = load_frozen_settings(PATHS.frozen_candidates_config_file)
    assert settings.weeks == ("F1", "F2", "F3", "F4", "V1", "V2", "V3", "V4")
    assert settings.update_weeks(manifest) == ("D4", "F1", "F2", "F3", "F4", "V1", "V2", "V3")
    into_t = FrozenSettings(("V4", "T1"), settings.state, "V3", settings.chain_records)
    with pytest.raises(ValueError, match="T week"):
        into_t.update_weeks(manifest)
    gap = FrozenSettings(("F1", "F3"), settings.state, "D4", settings.chain_records)
    with pytest.raises(ValueError):
        gap.update_weeks(manifest)


def table_sha(path: Path, column: str, **match: str) -> str:
    """The value of `column` in the one row of a committed table that matches."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if all(r[k] == v for k, v in match.items())]
    assert len(rows) == 1, (path, match)
    return rows[0][column]


def test_the_chain_models_are_the_committed_kept_models() -> None:
    selected = yaml.safe_load(PATHS.recall_selected_file.read_text())["channels"]
    models = chain_models(PATHS, selected, "s2m0-recall")
    m1, m2 = PATHS.v2_records_dir("v2_s2_m1"), PATHS.v2_records_dir("v2_s2_m2")
    r6, r12 = models["r6"], models["r12"]
    assert r6["start_file"] == "search/D4/r6v2_model/D3.pt"
    assert r6["start_sha256"] == table_sha(
        m1 / "r6_update_lr3e-4_e2.csv", "model_sha256", trained_week="D3"
    )
    assert r6["base_sha256"] == table_sha(
        m1 / "r6_training_history_50.csv", "checkpoint_sha256", epoch="2"
    )
    assert r6["update"] == {"name": "lr3e-4_e2", "learning_rate": 0.0003, "epochs": 2, "seed": 42}
    assert r12["start_file"] == "search/D4/r12_model/D3.pt"
    assert r12["start_sha256"] == table_sha(
        m2 / "r12_update_lr1e-4_e1.csv", "model_sha256", trained_week="D3"
    )
    assert r12["base_sha256"] == table_sha(
        m2 / "r12_training_gru4rec_mm_h50.csv", "checkpoint_sha256", epoch="5"
    )
    assert r12["update"] == {"name": "lr1e-4_e1", "learning_rate": 0.0001, "epochs": 1, "seed": 42}


def test_the_depths_must_be_nested_and_end_at_the_union(tmp_path: Path) -> None:
    rows = [
        {**row(r1_popularity=0, r6_twotower=700), "budget": "800", "step": "16"},
        {**row(r1_popularity=50, r6_twotower=900), "budget": "1000", "step": "21"},
    ]
    depths = depth_entries(list(reversed(rows)), CHANNELS)
    assert [depth["budget"] for depth in depths] == [800, 1000]
    assert depths[0]["quotas"] == {"r6_twotower": 700} and depths[1]["union_recall"] == 0.3
    with pytest.raises(ValueError, match="above its quota"):
        check_nested([LockDepth(800, {"r6_twotower": 900}), LockDepth(1000, {"r6_twotower": 700})])
    channels = {
        "r1_popularity": v1_entry(50, "configs/locks/channels.lock.yaml", "c" * 64),
        "r6_twotower": vector_entry(900, "ceiling", model()),
    }
    outside = {"r4_itemcf": {"configuration": "v1's lock"}}
    source = {"stage2_state": "states/s2m0-recall", "ceiling_state": "scratch/s2m3-ceiling"}
    path = tmp_path / "recall.lock.yaml"
    write_lock(path, lock_document({"budget": 1000}, channels, source, depths, outside))
    lock = load_recall_lock(path)
    assert [depth.budget for depth in lock.depths] == [800, 1000]
    assert dict(lock.depths[-1].quotas) == dict(lock.quotas)
    assert lock.ceiling_state == "scratch/s2m3-ceiling" and set(lock.not_candidates or {}) == {
        "r4_itemcf"
    }
    shallow_only = tmp_path / "shallow.yaml"
    write_lock(shallow_only, lock_document({"budget": 1000}, channels, source, depths[:1]))
    with pytest.raises(ValueError, match="deepest depth"):
        load_recall_lock(shallow_only)
    both = tmp_path / "both.yaml"
    write_lock(both, lock_document({"budget": 1000}, channels, source, depths,
                                   {"r6_twotower": {}}))  # fmt: skip
    with pytest.raises(ValueError, match="both in and outside"):
        load_recall_lock(both)


def test_the_lock_of_the_users_choice_from_the_committed_tables() -> None:
    # The user's choice of 2026-12-06: the proposed union of the second run at 1,500.
    choice = Choice(1500, "proposed", "2026-12-06", "docs/decisions.md, 2026-12-06")
    document = lock_from_tables(PATHS, choice, "0" * 40)
    quotas = {name: entry["quota"] for name, entry in document["channels"].items()}
    assert quotas == {"r1_popularity": 100, "r2_repurchase": 100, "r3_sibling": 100,
                      "r5_wals": 100, "r6_twotower": 1350, "r7_coldstart": 100}  # fmt: skip
    assert [depth["budget"] for depth in document["depths"]] == [800, 1000, 1200, 1500]
    assert document["depths"][0]["quotas"] == {"r2_repurchase": 100, "r3_sibling": 100,
                                               "r5_wals": 50, "r6_twotower": 700,
                                               "r7_coldstart": 50}  # fmt: skip
    union = document["union"]
    assert round(union["candidates_per_query"], 2) == 1493.45
    assert round(union["union_recall"], 4) == 0.5702 and round(union["zero_hit_share"], 4) == 0.1944
    assert round(union["rrf_recall_at_300"], 4) == 0.2525
    assert round(union["new_article_recall"], 4) == 0.5718
    assert round(union["no_history_recall"], 4) == 0.4614
    outside = document["not_candidates"]
    assert outside["status"].startswith("not candidates")
    assert list(outside["channels"]) == [
        "r4_itemcf", "r8_category_pop", "r9_content_active", "r10_transition", "r11_trending",
        "r12_sequential",
    ]  # fmt: skip
    assert "quota" not in outside["channels"]["r8_category_pop"]["config"]
    assert outside["channels"]["r12_sequential"]["model"]["start_file"].endswith("D3.pt")
    assert document["source"]["ceiling_state"] == "scratch/s2m3-ceiling"
    assert document["channels"]["r6_twotower"]["model"]["update"]["name"] == "lr3e-4_e2"


def test_the_committed_lock_is_the_one_the_tables_give() -> None:
    # configs/v2/recall.lock.yaml, written once on 2026-12-06: its content is the document the
    # committed tables give for the user's choice, with the commit and the decision it names.
    path = PATHS.recall_lock_file
    written = yaml.safe_load(path.read_text())
    source = written["source"]
    choice = Choice(1500, "proposed", source["chosen_on"], source["decision"])
    assert lock_from_tables(PATHS, choice, source["commit"]) == written
    lock = load_recall_lock(path)
    assert set(lock.chains) == {"r6"} and lock.quotas["r6_twotower"] == 1350
    assert [depth.budget for depth in lock.depths] == [800, 1000, 1200, 1500]
