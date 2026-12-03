"""The device rule applied to benchmark tables (hmrec.gpu_compute.devices; v2-s1-m2).

The tables are small and hand-made; the prices are those of configs/v2/cloud.yaml:
c4-highcpu-16 0.7824784 USD per hour, n1-standard-8 0.4369977 + one T4 0.4025 =
0.8394977 USD per hour.
"""

from pathlib import Path

import pytest

from hmrec.cloud_costs import load_v2_cloud_config
from hmrec.gpu_compute.devices import (
    DEVICE_RULE_COLUMNS,
    NOT_MEASURED,
    BenchTable,
    bench_table,
    device_rows,
)
from hmrec.gpu_compute.settings import load_gpu_compute_settings

REPO = Path(__file__).resolve().parents[2]
SETTINGS = load_gpu_compute_settings(REPO / "configs" / "v2" / "gpu_compute.yaml")
PRICES = load_v2_cloud_config(REPO / "configs" / "v2" / "cloud.yaml")
CPU_MACHINE = {"machine_type": "c4-highcpu-16", "accelerator": "none", "accelerator_count": "0"}
GPU_MACHINE = {
    "machine_type": "n1-standard-8",
    "accelerator": "NVIDIA_TESLA_T4",
    "accelerator_count": "1",
}


def _row(step: str, seconds: float, machine: dict[str, str]) -> dict[str, str]:
    return {"step": step, "step_seconds": repr(seconds), **machine}


def _tables() -> dict[str, BenchTable]:
    """The bench tables of the four jobs, indexed by step key.

    Every CPU step takes 100 s; on the GPU the scorings take 40 s, the fine-tune 50 s,
    the R6 vectors 2 s and the end-to-end run 150 s; there is no GPU fit.
    """
    cpu: list[dict[str, str]] = []
    gpu: list[dict[str, str]] = []
    for fold in SETTINGS.folds:
        for channel in ("r5_wals", "r6_twotower"):
            for arm in ("numpy", "torch"):
                cpu.append(_row(f"score:{fold}:{channel}:cpu:{arm}", 100.0, CPU_MACHINE))
            gpu.append(_row(f"score:{fold}:{channel}:cpu:torch", 40.0, GPU_MACHINE))
        cpu.append(_row(f"r5_fit:{fold}:r5_wals:cpu:", 100.0, CPU_MACHINE))
        cpu.append(_row(f"r6_vectors:{fold}:r6_twotower:cpu:", 100.0, CPU_MACHINE))
        gpu.append(_row(f"r6_vectors:{fold}:r6_twotower:cuda:", 2.0, GPU_MACHINE))
    cpu.append(_row("fine_tune::r6_twotower:cpu:", 100.0, CPU_MACHINE))
    gpu.append(_row("fine_tune::r6_twotower:cuda:", 50.0, GPU_MACHINE))
    e2e_key = f"e2e:{SETTINGS.end_to_end_week}:::"
    return {
        "cpu": bench_table(cpu),
        "gpu": bench_table(gpu),
        "e2e-cpu": bench_table([_row(e2e_key, 100.0, CPU_MACHINE)]),
        "e2e-gpu": bench_table([_row(e2e_key, 150.0, GPU_MACHINE)]),
    }


def _equivalence(inside_fine_tune: str) -> list[dict[str, str]]:
    rows = []
    for fold in SETTINGS.folds:
        for channel in ("r5_wals", "r6_twotower"):
            rows.append(
                {"benchmark": "scoring", "fold": fold, "channel": channel, "arm": "torch-cuda"}
                | {"inside": "True"}
            )
    rows.append(
        {"benchmark": "fine_tune", "fold": SETTINGS.evaluate_week, "channel": "r6_twotower"}
        | {"arm": "fine-tune-cuda", "inside": inside_fine_tune}
    )
    for channel in ("r5_wals", "r6_twotower"):
        rows.append(
            {"benchmark": "e2e", "fold": SETTINGS.end_to_end_week, "channel": channel}
            | {"arm": "e2e-cuda", "inside": "True"}
        )
    return rows


def _find(rows: list[dict[str, str]], step: str, cpu_arm: str = "") -> dict[str, str]:
    found = [row for row in rows if row["step"] == step and cpu_arm in ("", row["cpu_arm"])]
    return found[0]


def test_an_equivalent_cheaper_step_moves_to_the_gpu() -> None:
    rows = device_rows(SETTINGS, _tables(), _equivalence("True"), PRICES)
    assert all(list(row) == list(DEVICE_RULE_COLUMNS) for row in rows)
    scoring = _find(rows, "scoring", "numpy")
    # CPU: 100 / 3600 x 0.7824784 = 0.021735511 USD. GPU: 40 / 3600 x 0.8394977 = 0.009327752.
    cpu_cost, gpu_cost = 100 / 3600 * 0.7824784, 40 / 3600 * (0.4369977 + 0.4025)
    assert float(scoring["cpu_cost_usd"]) == pytest.approx(cpu_cost, rel=1e-12)
    assert float(scoring["gpu_cost_usd"]) == pytest.approx(gpu_cost, rel=1e-12)
    assert float(scoring["cost_ratio"]) == pytest.approx(gpu_cost / cpu_cost, rel=1e-12)
    assert float(scoring["time_ratio"]) == 0.4
    assert (scoring["equivalent"], scoring["device"]) == ("True", "gpu")
    # Both CPU arms of every week and channel get a row.
    assert len([row for row in rows if row["step"] == "scoring"]) == len(SETTINGS.folds) * 4


def test_the_fine_tune_and_the_end_to_end_run() -> None:
    rows = device_rows(SETTINGS, _tables(), _equivalence("True"), PRICES)
    # 50 s against 100 s: time ratio 0.5, cost ratio 0.5 x 0.8394977 / 0.7824784 = 0.536.
    fine_tune = _find(rows, "fine_tune")
    assert float(fine_tune["cost_ratio"]) == pytest.approx(0.5 * 0.8394977 / 0.7824784)
    assert fine_tune["device"] == "gpu"
    # 150 s against 100 s: slower and dearer, so the CPU, although equivalent.
    e2e = _find(rows, "e2e")
    assert (e2e["equivalent"], e2e["device"]) == ("True", "cpu")
    assert "too expensive" in e2e["reason"]
    # A fine-tune outside the equivalence at one cutoff stays on the CPU.
    rows = device_rows(SETTINGS, _tables(), _equivalence("False"), PRICES)
    fine_tune = _find(rows, "fine_tune")
    assert (fine_tune["equivalent"], fine_tune["device"]) == ("False", "cpu")


def test_a_step_without_a_gpu_run_or_a_measured_equivalence_stays_on_the_cpu() -> None:
    rows = device_rows(SETTINGS, _tables(), _equivalence("True"), PRICES)
    fit = _find(rows, "r5_fit")
    assert (fit["device"], fit["equivalent"], fit["gpu_seconds"]) == ("cpu", NOT_MEASURED, "")
    assert "not run on the GPU" in fit["reason"]
    # The R6 vectors ran on both, but their equivalence is not measured: 2 s does not decide.
    vectors = _find(rows, "r6_vectors")
    assert (vectors["device"], vectors["equivalent"]) == ("cpu", NOT_MEASURED)
    assert "not measured" in vectors["reason"]
    # Without the scoring rows of the equivalence table, scoring is not decided either.
    without_scoring = [row for row in _equivalence("True") if row["benchmark"] != "scoring"]
    rows = device_rows(SETTINGS, _tables(), without_scoring, PRICES)
    assert _find(rows, "scoring", "numpy")["equivalent"] == NOT_MEASURED


def test_a_missing_cpu_step_a_missing_table_and_a_repeated_step_are_refused() -> None:
    tables = _tables()
    cpu = dict(tables["cpu"])
    del cpu["fine_tune::r6_twotower:cpu:"]
    with pytest.raises(ValueError, match="the CPU job has no step"):
        device_rows(SETTINGS, {**tables, "cpu": cpu}, _equivalence("True"), PRICES)
    with pytest.raises(ValueError, match="bench tables"):
        device_rows(SETTINGS, {"cpu": tables["cpu"]}, _equivalence("True"), PRICES)
    with pytest.raises(ValueError, match="appears twice"):
        bench_table([_row("e2e:D3:::", 1.0, CPU_MACHINE), _row("e2e:D3:::", 2.0, CPU_MACHINE)])
