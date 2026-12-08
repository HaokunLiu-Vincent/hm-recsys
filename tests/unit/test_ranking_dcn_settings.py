"""Tests for phase A's settings and walk (hmrec.ranking.dcn_settings, dcn_plan; v2-s4-m2)."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from hmrec.eval.label_access import RANK_DCN_LABELS_PURPOSE
from hmrec.paths import get_paths
from hmrec.ranking.dcn_plan import require_runnable, resolve
from hmrec.ranking.dcn_records import blend_run_name, lgb_run_name, ref_run_name, run_name
from hmrec.ranking.dcn_settings import check_settings, load_dcn_settings

PROJECT = get_paths()
SETTINGS = load_dcn_settings(PROJECT.ranking_dcn_file)


def test_the_committed_config() -> None:
    settings = SETTINGS
    assert settings.state == "states/s4m2-dcn"
    assert (settings.ranking_state, settings.lgb_state) == (
        "states/s4m0-ranking",
        "states/s4m1-lgb",
    )
    assert settings.targets["V1"] == ("F1", "F2", "F3", "F4")
    assert settings.targets["V4"] == ("F4", "V1", "V2", "V3")
    # The LightGBM arm's inputs: F0+F1 at 40 negatives, the six article codes embedded in 8.
    assert settings.inputs.groups == ("f0", "f1") and settings.inputs.negatives == 40
    assert len(settings.inputs.categorical) == 6 and settings.inputs.embedding_dim == 8
    # The reference settings of hm_recsys_v2/configs/v2_m2_dcnv2.yaml.
    model, training = settings.model, settings.training
    assert (model.cross_layers, model.cross_rank, model.deep_dims, model.dropout) == (
        3, 32, (256, 128), 0.15)  # fmt: skip
    assert (training.batch_rows, training.epochs, training.learning_rate) == (4096, 5, 0.001)
    assert (training.weight_decay, training.listwise_weight) == (1e-4, 0.7)
    assert training.seeds == (42, 43, 44) and training.data_order == "shuffled"
    assert settings.lightgbm_arm.trees == 600 and settings.lightgbm_arm.rule_trees == 400
    assert settings.labels_purpose == RANK_DCN_LABELS_PURPOSE
    assert (settings.parallel_gpu_jobs, settings.cap_usd) == (4, 8.0)


def test_the_parts() -> None:
    parts = SETTINGS.parts
    assert list(parts) == ["unit-gpu", "unit-cpu", "lgb600", "ref-V1", "ref-V2", "ref-V3",
                           "ref-V4", "gate"]  # fmt: skip
    assert (parts["unit-gpu"].machine, parts["unit-gpu"].device) == ("n1-standard-8", "cuda")
    assert parts["unit-gpu"].seeds == (42,) and parts["unit-gpu"].epochs == 5
    cpu = parts["unit-cpu"]
    assert (cpu.machine, cpu.device, cpu.epochs, cpu.score_parts) == ("c4-highcpu-16", "cpu", 1, 1)
    assert not cpu.measured and cpu.keep == ()
    assert all(part.measured for name, part in parts.items() if name != "unit-cpu")
    for ref in SETTINGS.ref_parts():
        assert ref.seeds == (42, 43, 44) and ref.device == "cuda" and len(ref.targets) == 1
    assert not parts["lgb600"].trains and not parts["gate"].trains


def test_the_run_names() -> None:
    assert run_name("unit-gpu", 42) == "unit-gpu-seed42"
    assert run_name("ref-V3", 43) == ref_run_name(43) == "ref-seed43"
    assert lgb_run_name("S2-f1", 600) == "S2-f1-600"
    assert blend_run_name(44) == "blend-seed44"


def test_the_checks_refuse_another_order_or_schedule(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="shuffled"):
        check_settings(replace(SETTINGS, training=replace(SETTINGS.training,
                                                          data_order="week_blocked")))  # fmt: skip
    too_long = replace(SETTINGS.parts["unit-gpu"], epochs=6)
    with pytest.raises(ValueError, match="epochs"):
        check_settings(replace(SETTINGS, parts={**SETTINGS.parts, "unit-gpu": too_long}))
    raw = yaml.safe_load(PROJECT.ranking_dcn_file.read_text(encoding="utf-8"))
    raw["parts"]["gate"]["device"] = "tpu"
    path = tmp_path / "ranking_dcnv2.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="cuda or cpu"):
        load_dcn_settings(path)


def test_the_walk() -> None:
    status = resolve(SETTINGS, [])
    assert status.stage == "unit" and status.runnable == ("unit-gpu", "unit-cpu")
    status = resolve(SETTINGS, ["unit-gpu"])
    assert status.runnable == ("unit-cpu",)
    status = resolve(SETTINGS, ["unit-gpu", "unit-cpu"])
    assert status.stage == "arms"
    assert status.runnable == ("lgb600", "ref-V1", "ref-V2", "ref-V3", "ref-V4")
    arms = ["unit-gpu", "unit-cpu", "lgb600", "ref-V1", "ref-V2", "ref-V3"]
    assert resolve(SETTINGS, arms).runnable == ("ref-V4",)
    status = resolve(SETTINGS, [*arms, "ref-V4"])
    assert (status.stage, status.runnable) == ("gate", ("gate",))
    done = resolve(SETTINGS, [*arms, "ref-V4", "gate"])
    assert done.is_finished and done.runnable == ()
    with pytest.raises(ValueError, match="not runnable"):
        require_runnable(SETTINGS, [], "ref-V1")
    with pytest.raises(ValueError, match="outside"):
        resolve(SETTINGS, ["S2-f1"])
