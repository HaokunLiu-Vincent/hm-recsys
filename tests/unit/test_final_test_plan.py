"""The settings, the walk and the records of v2-s5-m0 (hmrec.final_test; docs/proposal.md §5.14).

The committed configs/v2/final_test.yaml loads and passes its checks; its time rule refuses a
window that is not the four weeks before its target and a window that holds T4; every part of a
T week waits for the rehearsal of the evaluation; the walk runs no T part before the rehearsal
row says passed; a blind record refuses a field that counts labelled rows.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from hmrec.csv_records import append_row
from hmrec.data.folds import load_fold_manifest
from hmrec.final_test import plan, records, settings
from hmrec.paths import get_paths

PROJECT = get_paths()
MANIFEST = load_fold_manifest(PROJECT.fold_manifest_file)


def loaded() -> settings.FinalTestSettings:
    return settings.load_final_test_settings(
        PROJECT.final_test_config_file, MANIFEST, PROJECT.project_root
    )


def test_the_committed_config_loads_and_names_its_weeks() -> None:
    config = loaded()
    assert config.rehearsal_week == "V4" and config.targets == ("T1", "T2", "T3", "T4")
    assert config.windows["T2"] == ("V2", "V3", "V4", "T1")
    assert config.weeks_with_samples() == ("V4", "T1", "T2", "T3")
    assert len(config.parts) == 36
    assert config.depends_on("predictions-T", "r-eval")
    assert not config.depends_on("r-lgb", "r-eval")


def test_a_window_must_be_the_four_weeks_before_its_target() -> None:
    config = loaded()
    wrong = replace(config, windows={**config.windows, "T2": ("V1", "V2", "V3", "V4")})
    with pytest.raises(ValueError, match="not the four weeks before"):
        settings.check_windows(wrong, MANIFEST)


def test_no_part_of_a_t_week_runs_before_the_rehearsal() -> None:
    config = loaded()
    parts = dict(config.parts)
    parts["chain-r6"] = replace(parts["chain-r6"], after=())
    with pytest.raises(ValueError, match="does not wait for r-eval"):
        settings.check_parts(replace(config, parts=parts))


def test_a_changed_lock_is_refused(tmp_path: Path) -> None:
    lock = tmp_path / "configs" / "v2" / "rank.lock.yaml"
    lock.parent.mkdir(parents=True)
    lock.write_text("changed\n", encoding="utf-8")
    checked = (settings.Checked("configs/v2/rank.lock.yaml", "0" * 64),)
    with pytest.raises(ValueError, match="sha256"):
        settings.check_committed(tmp_path, checked)


def test_the_walk_runs_no_t_part_before_the_rehearsal_passed(tmp_path: Path) -> None:
    config = loaded()
    everything_but_eval = {name for name, part in config.parts.items() if part.is_rehearsal}
    everything_but_eval.discard("r-eval")
    status = plan.resolve(config, everything_but_eval | {"r-eval"}, passed=False)
    assert status.runnable == ()
    status = plan.resolve(config, everything_but_eval | {"r-eval"}, passed=True)
    assert status.runnable == ("chain-r6", "chain-r12")
    first = plan.resolve(config, set(), passed=False)
    assert first.runnable == ("r-candidates", "r-week", "r-chain-r6", "r-chain-r12")
    with pytest.raises(ValueError, match="not runnable"):
        plan.require_runnable(first, "chain-r6")
    table = tmp_path / "final_eval_rehearsal.csv"
    assert not plan.rehearsal_passed(table)
    row = {column: "x" for column in plan.REHEARSAL_COLUMNS}
    append_row(table, plan.REHEARSAL_COLUMNS, {**row, "status": "failed"})
    assert not plan.rehearsal_passed(table)
    append_row(table, plan.REHEARSAL_COLUMNS, {**row, "status": "passed"})
    assert plan.rehearsal_passed(table)


def test_a_blind_record_refuses_a_count_of_labelled_rows(tmp_path: Path) -> None:
    assert records.blind_fields({"target": "T2", "files": {}}, blind=True)
    with pytest.raises(ValueError, match="train_rows"):
        records.blind_fields({"target": "T2", "train_rows": 10}, blind=True)
    assert records.blind_fields({"train_rows": 10}, blind=False)
    folder = tmp_path / "state" / "final_test" / "lgb_model" / "T1"
    folder.mkdir(parents=True)
    (folder / "model.txt").write_text("trees\n", encoding="utf-8")
    rows = records.folder_rows("lgb-T1", "lgb_model", "T1", folder, tmp_path / "state")
    assert rows[0]["folder"] == "final_test/lgb_model/T1" and rows[0]["bytes"] == "6"
    results = tmp_path / "results"
    records.write_rows(results, records.PARTS, "r-lgb", records.PART_COLUMNS,
                       [{column: "x" for column in records.PART_COLUMNS}])  # fmt: skip
    assert records.finished_parts(results) == {"r-lgb"}


def test_part_c_refuses_a_t_week_unless_stage_5s_view_says_so() -> None:
    from hmrec.frozen_candidates.settings import load_frozen_settings  # noqa: PLC0415

    frozen = load_frozen_settings(PROJECT.frozen_candidates_config_file)
    t_weeks = replace(frozen, weeks=("T1", "T2"), first_update_week="V4")
    with pytest.raises(ValueError, match="never touches a T week"):
        t_weeks.update_weeks(MANIFEST)
    stage5 = replace(t_weeks, stage5_t_weeks=True)
    assert stage5.update_weeks(MANIFEST) == ("V4", "T1")
