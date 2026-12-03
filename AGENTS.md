# AGENTS.md

This file binds every coding agent working in this repository (Claude Code and others). **The rules here take precedence over your default habits.** Where it conflicts with the design reference of the work at hand (§1), the design reference prevails, and you must point out the conflict in your reply.

---

## 1. What the project is

Personalized fashion recommendation for H&M (Kaggle H&M dataset). Goal: predict the 12 articles each customer will buy in the following week; the main metric is MAP@12.

System structure:

```
6 recall channels (R1 Popularity, R2 Repurchase, R3 Sibling, R4 ItemCF, R5 WALS, R6 Two-Tower)
  → union + dedup (one row per (query, article))
  → wide-table features
  → LightGBM LambdaMART
  → Top-12
```

**Two projects, one repository.** v1 is finished (tag `v0.3`): the system drawn above, its weekly pipeline and its cloud set-up. v2 started on 2026-12-01 as a project of its own: a cascade of recall, pre-ranking and ranking with DCNv2 as the main ranker (§13).

**Which document governs what:**

| Work | Design reference | Decision log | Also maintained |
|---|---|---|---|
| v2 work | `docs/proposal.md` | `docs/decisions.md` (append-only) | `docs/status.md`, `docs/final_report.md` |
| The code and the rules of v1 (everything that existed at tag `v0.3`) | `docs/v1/proposal.md` (stages 1 and 2) and `docs/v1/mlops.md` (stage 3), unchanged | `docs/v1/decisions.md` (closed on 2026-12-01) | nothing: `docs/v1/` is a closed archive |

Read the relevant sections of the design reference before writing code. Do not change the design from memory or because of "common practice". `docs/README.md` says what every document is.

**How an old reference is read** (stated once, here):

- Inside a frozen v1 file and inside an entry of the v1 decision log, a path `docs/X.md` means `docs/v1/X.md`. (The closing entry of the v1 log, 2026-12-01, writes its paths as they are after the move.) The frozen v1 files are:
  - the files of §3.3 (the lock files, the platform records, `configs/fold_manifest.yaml`, `configs/selection_rule.yaml`, `configs/m8_final.yaml`), everything under `docs/v1/` and everything under `results/` that v1 wrote;
  - the eight configs that v2-s0-m0 left unchanged because the label gate of M8 (`src/hmrec/diagnostics/access.py`) requires every file under `configs/` that existed at the commit of the formal run to keep its content: `configs/base.yaml`, `configs/catalog.yaml`, `configs/features.yaml`, `configs/hpo/d_phase.yaml`, `configs/hpo/v_phase.yaml`, `configs/m4_union_check.yaml`, `configs/ranker.yaml`, `configs/recall/r6_twotower.yaml`. Their comments keep the old paths.
- In code that existed at tag `v0.3`, a reference without a path ("proposal §N", "mlops §N") means the v1 document: `docs/v1/proposal.md` §N, `docs/v1/mlops.md` §N.
- Code and comments written for v2 always give the full path (`docs/proposal.md` §N).

## 2. Before starting any task

1. Read the sections of the design reference (§1) that are relevant to the task: `docs/proposal.md` for v2 work, `docs/v1/proposal.md` and `docs/v1/mlops.md` for the code of v1.
2. Read the modules you are going to modify, and their tests.
3. If more than 1 file will change, **give a short plan first** (which files, why, how it will be tested), then start.
4. Where the proposal is not clear, **ask first; do not guess**.

---

## 3. Hard rules (must never be broken)

### 3.1 Preventing temporal leakage

- Any computation for an anchor `a` (recall, features, model training) **may use only data with `t_dat < a`**. The anchor day belongs to the label week.
- Transactions are filtered by date **only through `src/hmrec/data/asof.py`**, for both the history (`history_window`, `[anchor − N, anchor)`) and the label week (`label_week_transactions`, `[anchor, label_end]`). Do not write your own date filter anywhere else.
- **The only exception**: the independent check scripts under `scripts/checks/` derive the date windows themselves with `datetime`, without asof / queries / day_index, so that they do not repeat a bug of the code they check (see `scripts/checks/README.md`). This code must not be copied into `src/`.
- `label_week_transactions` reads the answers and **may be called only by `src/hmrec/data/queries.py`**. `tests/unit/test_asof.py` scans `src/hmrec/` and `scripts/`; the test fails if any other file references it.
- Every as-of function must check that the dates of the data it returns are inside the window (the latest date of a history is before the anchor) and raise an error otherwise (use `raise`, not `assert`, which `python -O` removes).
- Tables under `data/processed/` **must be read through `hmrec.data.metadata.scan_processed_parquet`**. It first checks `day_zero`, the age buckets and the hash of the preprocessing config against `data/processed/metadata.json`, and raises an error on any mismatch. Do not call `pl.scan_parquet` / `pl.read_parquet` directly on processed files.
- Dates in the processed data are the int16 column `t_dat_day` (days since `day_zero`). Conversion between dates and day numbers **must call `src/hmrec/data/day_index.py`**; do not write formulas such as `(d - day_zero).days` yourself.
- **Recall and feature code never reads labels.** Labels are read only in `src/hmrec/eval/` and `src/hmrec/ranker/sampling.py`.
- The candidates and features of a fold are frozen once generated. When they are later used for training, **regenerating them with a newer model is not allowed**.

### 3.2 Phase rules

| Phase | Allowed | Not allowed |
|---|---|---|
| D1–D4 | Ablation and HPO of recall | Training the ranker on data of the D weeks |
| F1–F4 | Generating candidates with the locked configuration | Any tuning |
| V1–V4 | HPO of the ranker | Changing the recall configuration |
| T1–T4 | Final evaluation with all locked configurations | **Any tuning, any selection**; no T fold may appear in the HPO code path |

**T1–T4 has been used once** (the formal run of M8, 2026-11-18, results in `results/t_phase*.csv`). From now on:

- **M8 is not re-run.** Do not retrain the models of the T weeks, and do not recompute the metrics of the T weeks to replace the existing records. `results/t_phase*.csv` and `results/m8_*.csv` are the original records and are not modified.
- **Any later change (candidates, features, ranker, any parameter) may only be compared and selected on V1–V4.** Results of the T weeks may not be used to pick, to tune, or to decide whether to adopt a change.
- Descriptive diagnostics of the T-week results are allowed (describe only; select nothing, modify nothing); reading the labels of the T weeks again must be recorded, and needs the user's consent first.

**The descriptive diagnostics after M8 have a second entry point for reading T labels** (2026-11-19, with the user's consent; details in proposal §10.2):

- The entry point is `load_diagnostic_evaluator` in `src/hmrec/eval/diagnostic_labels.py`. Reading the labels of a T week requires a `DiagnosticAccess`, which is issued only by `src/hmrec/diagnostics/access.py`. `eval/final_eval.py` (the entry point of the M8 formal run) is not touched.
- Conditions for issuing it: `results/t_phase_goals.csv` already holds the three verdicts G1–G3; the working tree is clean; the content of the M8 files and of the files under `configs/` that existed at the commit of the formal run has not changed (new files are allowed); and a row is appended to `results/t_diag_label_access.csv` **first** (time, commit, purpose, script), one row per run.
- **Only the diagnostics code may use this entry point**: `src/hmrec/diagnostics/` and `scripts/m8_diagnostics.py`. No other code (any module or script of M0–M8) may import `hmrec.diagnostics` or `hmrec.eval.diagnostic_labels`. The diagnostics code may not import code that trains, samples or scores with a model, nor the M8 trial, the gate or `eval/final_eval.py`; it writes only `results/t_diag_*.csv`. `tests/unit/test_diag_code_rules.py` checks these; **a newly written diagnostics module must be added to its file list**.
- The results of the diagnostics (`results/t_diag_*.csv`) are for description only; **they may not be used to select, to tune, or to decide whether to adopt a change**.
- **Once the diagnostics code is committed, `scripts/checks/check_ranker_eval.py --area t_phase` can no longer run at the current HEAD**: to read T labels it has to pass the M8 gate, and the gate requires the code to equal the commit of the formal run. To re-run it, first check out tag `m8-run-v1` (`git checkout m8-run-v1`), run it, then switch back. This check was already run once after the formal run; the result is in `docs/v1/decisions.md`.

**The M9 evaluation on T1–T4 has a third entry point for reading T labels** (2026-11-20, with the user's consent; details in proposal §16.12):

- It evaluates **one** configuration, the DeepFM configuration chosen on V (`configs/m9_t_eval.yaml`), once; the result is reported only. **T1–T4 is the final test set, not a second validation set: no other arm is run on T, and nothing may be changed after the T result is seen.**
- The entry point is `load_t_eval_evaluator` in `src/hmrec/eval/t_eval_labels.py`. Reading the labels of a T week requires a `TEvalPermit`, which is issued only by `src/hmrec/t_eval/gate.py`. The M8 entry point and the diagnostics entry point are not touched.
- Conditions for issuing it: the latest row of `results/m9_t_rehearsal_check.csv` says `passed` and was written **at the commit of HEAD** from a clean working tree; the working tree is clean; and a row was appended to `results/m9_t_label_access.csv` **first** (time, commit, purpose, script) by the driver. A formal run that was started is continued only at the same commit.
- **Only the code of this evaluation may use this entry point**: `src/hmrec/t_eval/` and `scripts/m9_t_*.py`; no other code may import `hmrec.t_eval` or `hmrec.eval.t_eval_labels`. This code may not import the M8 code, the diagnostics, their label entry points or LightGBM. `tests/unit/test_t_eval_code_rules.py` checks these; **a newly written module of the evaluation must be added to its file lists**.

**The replay of the weekly pipeline has a fourth way to read the answers of T weeks** (stage 3, M12; the user's consent of 2026-11-21, `docs/v1/mlops.md` invariant 3 and decision D1):

- **T labels are read only by the replay**: the closing steps of a tick (C2 evaluate, C3 sample), the query list of an `eval`-mode tick (who buys in the week), and the comparison with the M8 records. **Nothing is selected or tuned with them, and the monitoring thresholds are not changed after a result** (`configs/m12_monitoring.yaml`, fixed on 2026-11-22). T numbers of the replay are a verification of the pipeline, not a new evaluation.
- **The pipeline does not open the stage-1 label files** (`artifacts/labels/`). It builds the label sets of a week it closes from the transactions its own tick ingested (`hmrec.weekly.data_steps.closed_week_answers`, through `hmrec.data.queries`) and reads them through `hmrec.eval.pipeline_labels`, which checks the simulated clock: the labels of a week only by a tick whose anchor is after the week's last day. The driver appends a row to `results/m12_replay/label_access.csv` **before** a step reads answers.
- **Only the code of the pipeline may use this entry**: `src/hmrec/weekly/`. It may not import the label entry points of M6, M7, M8, the diagnostics or the M9 evaluation (`tests/unit/test_weekly_code_rules.py`). Those entry points are untouched.

### 3.3 Things that must not be changed

- The dates in `configs/fold_manifest.yaml`.
- Any file under `configs/locks/`. Files may only be added, never modified or deleted.
- Any file under `configs/platforms/` (platform records, stage 3, see §12). **Platform records are append-only like lock files**: files may only be added, never modified or deleted. A changed runtime gets a new record file.
- `configs/selection_rule.yaml` (the selection rule was committed before any score was seen).
- `configs/m8_final.yaml` (the target weeks of M8, the rehearsal week and the criteria of G1–G3, committed before any label of a T week was read).
- After the M8 formal run has started: the existing rows of `results/t_phase*.csv` and `results/m8_*.csv`, and the logic of the M8 code (`src/hmrec/final/`, `eval/final_eval.py`, `ranker/final_window.py`, `scripts/m8_final_eval.py`, `scripts/m8_step.py`; `scripts/m8_diagnostics.py` is the descriptive diagnostics after M8 and is not part of the M8 code). The formal run is done once; a bug that is found is only recorded, not fixed; stop and let the user decide.
- **`docs/v1/` is a closed archive** (from 2026-12-01): its files are not edited, and its decision log, `docs/v1/decisions.md`, takes no new entry.
- `docs/decisions.md`, the decision log of v2, is append-only: entries may only be appended, and earlier entries are not edited.

When any of the above needs to change, stop, explain why, and wait for the user's confirmation.

**Rules of M8 (the final evaluation on T1–T4)** (details in proposal §10.1):

- The labels of the T weeks may be read only through `src/hmrec/eval/final_eval.py`, and only with a `FormalRunPermit` issued by `src/hmrec/final/gate.py`. The protection against T folds in the entry points of M6 and M7 stays unchanged. Do not construct a permit anywhere else, and do not bypass it by opening the label files of the T weeks directly. (The descriptive diagnostics after M8 have another entry point, see §3.2.)
- A rehearsal must come before the formal run (`scripts/m8_final_eval.py --stage rehearsal`, target week V4, reads no T label), and its result must be bit-identical to the M7 records. If the rehearsal has not passed, if the code or configuration changed after the rehearsal, or if the working tree is not clean, the code refuses the formal run. **Do not modify or delete the rehearsal records in order to let the formal run start.**
- The formal run (`--stage formal`) is done once. After an interruption it can be resumed with the same command; it cannot be resumed once the code or configuration has changed.
- What "no T fold may appear in the HPO code path" means in M8: no T fold may appear in the modules that tune and select (`hpo/v_phase.py`, `hpo/v_lock.py`, `hpo/speed_test.py`, `hpo/runner.py`, `hpo/d_phase.py`), and M8 may not import them either. The steps in `hpo/v_trial.py` that do not depend on which week is predicted (training a model, scoring, saving) and the reading and writing of result tables in `hpo/v_records.py` are shared by M7 and M8; they do no fold check and make no selection, and the fold checks are in the respective entry points.

**After M5, the configuration of the six recall channels may be obtained only through `src/hmrec/recall/locked.py`** (it reads only `configs/locks/`; the lock files are parsed in `src/hmrec/locks.py`). Code of M6 and later may no longer read the defaults in `configs/recall/`, nor obtain a configuration by replaying the selection over `results/d_phase.csv`. The model files of R6 must be loaded through this entry point: it checks the sha256 before loading the weights and raises an error on a mismatch. `tests/unit/test_locked.py` scans the scripts of M6–M8 and `fusion/`, `features/`, `ranker/`.

**After M7, the configuration of the ranker may be obtained only through `load_locked_ranker` in `src/hmrec/ranker/locked.py`** (it reads `configs/locks/ranker.lock.yaml`; `configs/ranker.yaml` supplies only two values that affect only memory and logging). The M8 code may no longer read the tuning defaults and fixed parameters of `configs/ranker.yaml`, nor `configs/hpo/v_phase.yaml`, nor obtain a configuration by replaying the selection over `results/v_phase*.csv` (`src/hmrec/hpo/v_lock.py` is only a check used by tests; M8 does not call it). Before returning a configuration, this entry point checks that: the `config_id` computed from the settings in the lock file equals the recorded one; the sha256 of the referenced features / channels / twotower lock files match; and the LightGBM version, the libomp version and `num_threads` of the running process equal the recorded ones; on any mismatch it raises an error. `tests/unit/test_final_code_rules.py` scans the M8 code; **a newly written M8 module must be added to its `M8_FILES`**.

### 3.4 Other prohibitions

- Do not delete files under `data/`, `artifacts/` or `results/`.
- Do not add dependencies (modify `pyproject.toml`) without the user's consent.
- Do not run heavy tasks on the full data (full recall, Two-Tower training, ranker training) without the user's consent. Development and tests use only the small data in `tests/fixtures/`.
- **After writing or modifying code, you must stop and wait for the user to commit; only when the working tree is clean may anything run on the full data.** Stop even if this run has already been authorised. Reason: a result must correspond to one definite commit (the `git_commit` in the run record, with `git_dirty=False`); a result produced by uncommitted code cannot be reproduced, and it cannot be checked afterwards which code produced it.
- Do not leave `print` statements used for debugging in the code.
- Do not change the expected value of a test to make the test pass, unless you can show that the original expected value was wrong.
- After modifying `.gitignore`, you must run two checks and report the results in your reply:
  1. Use `git check-ignore` to confirm that no file under `src/` or `tests/` is ignored. The following command must produce **no output at all**:
     `find src tests -type f -not -path '*/__pycache__/*' | git check-ignore --stdin`
  2. Confirm that the number of files ruff checks has not gone down: compare the file count printed by `uv run ruff format --check src tests scripts` before and after the change.

  Reason: ruff skips files listed in `.gitignore`. Once, the line `data/` also ignored `src/hmrec/data/`, so that package neither went into git nor was checked by ruff, while `make lint` still reported success.

---

## 4. Runtime environment constraints

| Resource | Limit |
|---|---|
| Memory | **The project's memory budget is 12 GB, shared by CPU and GPU** (a budget the project sets for itself; the machine has 32 GB of physical memory). The limit on the true peak of a single process is **12 GB**, equal to the budget. The limit is an alert threshold and affects no computed result; chunk sizes are not relaxed with it |
| CPU | 6 threads: `num_threads=6`, `n_jobs=6`, `OMP_NUM_THREADS=6` |
| GPU | Apple M1 Max, PyTorch **MPS** (`device="mps"`). No CUDA |
| Python | **3.12** (`.python-version`); the environment is managed by **uv** (`.venv` + `uv.lock`) |

These are the limits of v1 and of the laptop, and they hold for every process without the v2 setting. **A v2 job** (§13) runs with the thread count and the memory line of its v2 runtime instead: the CPUs of its cloud machine and the memory line of its machine type (`configs/v2/runtime.yaml`, `docs/proposal.md` §7.3), on CPU only.

When writing code:

- **IDs are always int32**, and floating-point numbers are always **float32** (MPS does not support float64). float32 applies to large arrays such as features, model inputs and embeddings.
  - **Exception: metric values and aggregated results use float64** (`src/hmrec/eval/metrics.py`). Reason: the data are small, computed on CPU only, and the "strictly better" comparison of §4.2 is sensitive to rounding.
- Data that may exceed 1 GB **must be processed in chunks**, with chunk sizes read from `configs/base.yaml`.
- Prefer the lazy API of Polars (`scan_parquet`), and read only the columns that are needed.
- Write large intermediate results to disk (Parquet); do not keep them all in memory.
- Record the memory peak at the start and at the end of a long task (use `src/hmrec/memory.py`).
- Do not use `faiss-gpu` or any library that depends on CUDA. `implicit` uses the CPU version, and so does LightGBM.

---

## 5. Directories and layering

The full directory tree is in `docs/v1/proposal.md` §14. The key rules:

```
scripts/  →  src/hmrec/{recall, fusion, features, ranker, hpo, final, diagnostics, deepfm, t_eval, pipeline, bootstrap_state, tracking, weekly, serving, service_check}  →  src/hmrec/{data, eval, vectors, locks, csv_records, run_records, feature_files, git_state, data_manifest, run_manifest, serving_set, structured_logs, service_probe}  →  config / paths
```

- An upper layer may import a lower layer; **a lower layer may not import an upper layer**.
- `recall/`, `features/` and `ranker/` **do not import one another**; they hand over through files in `artifacts/`.
- `fusion/` (union + dedup, the expressions of `n_channels` / `best_rank` / `rrf_score`, the ordering of the RRF baseline) is outside the restriction of the previous rule: **both `features/` and `ranker/` may import `fusion/`**, and `fusion/` imports none of the three. `ranker/` uses it to recompute the three aggregate features when R6 is removed (`ranker/ablation.py`), and `hpo/` uses it to compute the RRF baseline, so the wide table, the ablation and the baseline use the same set of expressions.
- `src/hmrec/vectors.py` (user / item vectors, batched dot products, saving / loading) belongs to the bottom layer; both `recall/` and `features/` may import it (see proposal §14.1). The recall scores of R5 / R6 and the `wals_dot` / `tt_dot` of §8.3 are computed only through it.
- `src/hmrec/locks.py` (reading and validating the lock files in `configs/locks/`, checking the sha256 of files) also belongs to the bottom layer, on the same level as `vectors.py`, and depends only on `config.py` and the standard library; `recall/`, `features/` and `ranker/` may all import it. **Building** the ranker configuration from the lock file is in `src/hmrec/ranker/locked.py` (see §3.3); **building** the channels from the lock files is in `src/hmrec/recall/locked.py` (see §3.3).
- `src/hmrec/csv_records.py` (reading and writing the append-only result tables `results/*.csv` with a fixed header) and `src/hmrec/run_records.py` (run records with one row per process: run time, sampled peak, true peak) also belong to the bottom layer and depend only on the standard library and `memory.py`; any upper-layer module and `eval/` may import them.
- `src/hmrec/feature_files.py` (the record `features.json` of each fold's feature files, and the verification function) also belongs to the bottom layer and depends only on the standard library, polars and `locks.py`: `features/` writes the record, and `ranker/` calls `verify_feature_files` to verify it before reading features; the two do not import each other.
- `src/hmrec/git_state.py` (reading the HEAD commit and whether the working tree has uncommitted changes; inside a container image, the commit the image was built from, see §12) also belongs to the bottom layer and depends only on the standard library and `logging_utils.py`. `hpo/runner.py` still re-exports these two functions, so the scripts of M2–M6 need no change.
- `src/hmrec/final/` (the final evaluation of M8: gate, trial, rehearsal comparison, recall monitoring, the G1–G3 verdict, driver) belongs to the upper layer, on the same level as `hpo/`. It may import `eval/`, `ranker/`, `fusion/`, the bottom-layer modules, and `hpo/v_records.py` and `hpo/v_trial.py` (see the M8 rules in §3.3); it may not import `recall/`, torch, or the `hpo` modules that make selections. The code of M6 and M7 may not import `final/`, `eval/final_eval.py` or `ranker/final_window.py`. `tests/unit/test_final_code_rules.py` checks these; **a newly written M8 module must be added to its `M8_FILES`**.
- `src/hmrec/diagnostics/` (the descriptive diagnostics after M8: recording and checking the read of T labels, computing the four descriptive tables, driver) belongs to the upper layer, on the same level as `final/` and `hpo/`. It may import `eval/`, `fusion/`, `data/`, the bottom-layer modules, `hpo/v_records.py` (reading result tables), `hpo/selection.py` (only the tolerance constant), `ranker/locked.py`, `ranker/runtime.py`, `ranker/ablation.py` (only to get the id of the locked configuration, the number of trees, the Top-K and the column names of the wide table) and `final/goals.py` (only the column names of the verdict table). It may not import code that trains, samples or scores, the other modules of `final/`, `eval/final_eval.py`, `recall/`, `features/` or torch; no other code may import it (see §3.2).
- **The M7 code may not import torch** (neither may the M8 code): `ranker/`, `hpo/v_records.py`, `hpo/v_trial.py`, `hpo/v_phase.py`, `hpo/speed_test.py`, `eval/ranker_eval.py` and `scripts/m7_*.py` may not import torch, nor any module that loads torch (`recall/`, `hpo/runner.py`, `hpo/d_phase.py` and so on). Reason: torch and LightGBM each load their own copy of the OpenMP runtime (libomp), and two copies in one process exit immediately (`OMP: Error #15`), hang or segfault. `tests/unit/test_m7_code_rules.py` checks this rule.
- `src/hmrec/deepfm/` (stage 2, M9: DeepFM as an alternative ranker, proposal §16) belongs to the upper layer and is on the **torch side**. It may import `eval/`, `ranker/window.py`, `ranker/sampling.py`, `ranker/ablation.py` (none of which loads LightGBM), `hpo/selection.py` and the bottom-layer modules. **It may not import lightgbm or any module that does** (`ranker/dataset.py`, `ranker/train.py`, `ranker/predict.py`, `ranker/locked.py`, `hpo/v_*.py`, `final/` and so on), and no code of M0–M8 imports it. It works with V folds only: its entry points use the M7 fold guard and the M7 evaluator, so a T fold is refused. `tests/unit/test_deepfm_code_rules.py` checks these; **a newly written DeepFM module must be added to its `MODULES`**. Its test files start with `test_deepfm_` and run on the torch side. It may also import `hpo/lgb_arm_records.py` (the result tables of the LightGBM arms; it loads neither LightGBM nor torch). **From 2026-11-20 a DeepFM run of T epochs is evaluated once, after its last epoch** (cosine schedule over the whole run, proposal §16.8); the encoded inputs of a target week are cached under `artifacts/deepfm/cache/` and verified by sha256 before reuse (`deepfm/cache.py`). **The input-representation extension of 2026-11-20** (proposal §16.10: 255 bins and the standardised input, `deepfm/extension.py`, `configs/hpo/deepfm_extension.yaml`) trains and reports only: it tunes nothing and selects nothing. **When scoring, the scoring chunk (`scoring.rows_per_chunk`) is not a memory knob**: the last bits of a matrix product depend on the number of rows in the call, so the MLP and the first-order term always run once per chunk; only the field embeddings are built in blocks (`scoring.rows_per_block`, bit-identical for every block size). `deepfm/rescore.py` checks a finished trial against a new scoring, bit for bit.
- `src/hmrec/t_eval/` (stage 2, M9 step 4: the single evaluation on T1–T4 of the DeepFM configuration chosen on V, proposal §16.12) belongs to the upper layer and is on the **torch side** (`t_eval/trial.py`; `plan`, `gate`, `rehearsal`, `run` and `compare` load neither torch nor LightGBM). It may import `deepfm/`, `eval/t_eval_labels.py`, `ranker/window.py`, `hpo/selection.py` (only the tolerance constant) and the bottom-layer modules. It trains through `deepfm/trial.py::run_trial_through` with its own door (training folds, the Dataset record of M8 that names the sample files, the label loader); the V-phase entry point `run_trial` still uses the M7 fold guard and refuses every T fold. It may not import lightgbm or a module that loads it, `final/`, `diagnostics/`, `eval/final_eval.py` or `eval/diagnostic_labels.py`, and no other code imports it (see §3.2). It writes only `results/m9_t_*.csv` and files under `artifacts/deepfm/m9_t*/`. Its test files start with `test_t_eval_` and run on the torch side.
- `src/hmrec/hpo/lgb_arms.py`, `hpo/lgb_arms_run.py` and `hpo/lgb_arm_records.py` (stage 2, M9: the two LightGBM arms of the 2×2 comparison, proposal §16.8) belong to the upper layer and are on the **LightGBM side**. `lgb_arms.py` gets the Ranker configuration **only through `ranker/locked.py`**, changes nothing but the objective (arm `binary`) and the `seed`, reuses the M7 binary Datasets, the M7 fold guard and the M7 evaluator (**a T fold is refused**), and writes only `results/m9_lgb_*.csv` and files under `m9_lgb/`; it never writes `results/v_phase*.csv`. It may import `eval/`, `ranker/`, `hpo/v_trial.py`, `hpo/selection.py` and the bottom-layer modules; it may not import torch, `recall/`, `deepfm/`, `final/` or `diagnostics/`. `tests/unit/test_lgb_arms.py` checks these; its test files start with `test_lgb_arm` and run on the LightGBM side.
- `src/hmrec/platform_records.py` (reading and checking the platform records in `configs/platforms/`) also belongs to the bottom layer and depends only on `config.py` and the standard library; it loads neither torch nor LightGBM.
- `src/hmrec/code_tree.py` (the hash of the code tree of a container image), `src/hmrec/platform_fields.py` (OS, architecture, OpenMP runtime, BLAS, image commit and code-tree hash of a process) and `src/hmrec/blas_threads.py` (the one-thread limit of scipy's BLAS during an R5 fit on Linux) also belong to the bottom layer. `code_tree.py` imports only the standard library; **all three must stay free of torch and lightgbm**, because both sides use them (see §12).
- `src/hmrec/ranker/platform_entry.py` (stage 3: the tolerance-accepted entry to the locked Ranker configuration, see §12) is on the **LightGBM side**. It reuses the check functions of `ranker/locked.py`; `ranker/locked.py` does not import it. **Only `src/hmrec/calibration/ranker_items.py` (mode `calibration`) and `src/hmrec/weekly/ranker_steps.py` (mode `accepted`; mode `calibration` for a calibration tick, M13) import it.**
- `src/hmrec/calibration/` (stage 3, M10: the calibration of one week in a container, `docs/v1/mlops.md` §8.3) belongs to the upper layer. It has **two sides**: `recall_items.py` and `r6_repeatability.py` (the synthetic reproducer of R6 fine-tuning) are on the torch side and may import `recall/`, `eval/`, `fusion/` and the bottom-layer modules; `ranker_items.py` is on the LightGBM side and may import `ranker/`, `hpo/v_trial.py`, `eval/` and the bottom-layer modules. The shared modules (`records`, `compare`, `references`, `context`, `run`, `repeat`, and `feature_items`, which may import `features/`) import neither side at the top; `run.py` imports one side's module inside the function that runs it. It computes nothing of the system itself: it calls the stage-1 functions with a second `ProjectPaths` (`hmrec.paths.calibration_output_paths`) and compares. It may not import the M8 code, the diagnostics, the M9 T evaluation, their label entry points, or a module that tunes or selects; no other code imports it (its scripts are `scripts/m10_calibrate.py` and `scripts/m10_r6_repeatability.py`). It writes only under `artifacts/m10_calibration/` and `results/m10_calibration/`. `tests/unit/test_calibration_code_rules.py` checks these; **a newly written calibration module must be added to its module lists**. Its torch-side test files start with `test_calibration_`; its LightGBM-side test file is `tests/unit/test_ranker_calibration_items.py`.
- `src/hmrec/cloud_costs.py` (stage 3, M13: the cost of an execution of the Cloud Run job from its run time and list prices, one row per execution in `results/m13_cloud/executions.csv`; `configs/m13_cloud.yaml`) also belongs to the bottom layer and imports only the standard library and `config.py`. It names no project, bucket or account. Its script is `scripts/m13_record_execution.py`.
- `src/hmrec/data_manifest.py` (stage 3, M11: path, size, sha256 and md5 of every DVC-tracked file; reading, writing and verifying `configs/data_manifest.json`) and `src/hmrec/run_manifest.py` (the record one tick of the weekly pipeline writes: schema, writer, reader) also belong to the bottom layer. `data_manifest.py` imports only the standard library; `run_manifest.py` imports only `data_manifest.py`, `git_state.py`, `memory.py` and `platform_fields.py`. **Both must stay free of torch and lightgbm**: both sides write step records.
- `src/hmrec/bootstrap_state.py` (stage 3, M11: which stage-1 files the first tick of the replay needs, copying them into `data/bootstrap/`, its manifest) belongs to the upper layer. It imports `data/folds.py`, `locks.py`, `data_manifest.py`, `config.py` and `paths.py`; it loads neither torch nor lightgbm, reads no label, and only READS stage-1 files.
- `src/hmrec/tracking/` (stage 3, M11: the local MLflow view over run manifests and result tables) belongs to the upper layer. It imports `run_manifest.py`, `locks.py`, `data/folds.py`, `config.py` and `paths.py`; it loads neither torch nor lightgbm, and **it never imports MLflow statically** (`tracking/store.py` loads it with `importlib` when a function needs it: MLflow is not installed in the image). **No other code imports it**, except `scripts/m11_mlflow.py`. `tests/unit/test_versioning_rules.py` checks these; its test files (`test_tracking_*`, `test_data_manifest`, `test_bootstrap_state`, `test_run_manifest`, `test_versioning_rules`) run on the torch side.
- `src/hmrec/weekly/` (stage 3, M12: the weekly pipeline, `docs/v1/mlops.md` §6) belongs to the upper layer. It has **two sides**: `recall_steps.py` and `shard_recall.py` are on the torch side and may import `recall/` and the bottom-layer modules; `ranker_steps.py` is on the LightGBM side and may import `ranker/`, `hpo/v_trial.py`, `eval/` and the bottom-layer modules. Every other module (`calendar`, `steps`, `storage`, `state`, `context`, `data_steps`, `feature_steps`, `shard_features`, `shards`, `outputs`, `serving_build`, `rollback`, `monitoring`, `history`, `driver`, `run_step`, `volume_check`) imports neither side at the top; `run_step.py` imports one side's module inside the function that runs it. **It computes nothing of the system itself**: it calls the stage-1 functions with `hmrec.paths.PipelinePaths` and wires the stop conditions that already exist. It may not import the M8 code, the diagnostics, the M9 T evaluation, the calibration, `hmrec.tracking`, their label entry points, or a module that tunes or selects; no other code imports it (its scripts are `scripts/weekly.py`, `scripts/m12_step.py`, `scripts/m12_replay_compare.py`, `scripts/m13_volume_check.py`, `scripts/m14_serving_set.py` and `scripts/m14_rollback.py`). It writes only under `artifacts/pipeline/` and `results/m12_replay/`, or, when the environment gives a state root or the tick is a calibration tick (M13, §12), only under that state root. `tests/unit/test_weekly_code_rules.py` checks these; **a newly written module of the pipeline must be added to its module lists**. Its test files start with `test_weekly_` (torch side); its LightGBM-side test file is `tests/unit/test_ranker_weekly_steps.py`.
- `src/hmrec/structured_logs.py` (stage 3, M14: one JSON object per log line; the alert lines with the fixed field `hmrec_alert`) and `src/hmrec/serving_set.py` (the serving form of a prediction set: its three array files and its record; write, load and every check) also belong to the bottom layer. `structured_logs.py` imports only the standard library, `serving_set.py` the standard library and numpy. **Both must stay free of torch, lightgbm, polars and every other module of the project**: the pipeline (both sides) and the small image of the service use them.
- `src/hmrec/serving/` (stage 3, M14: the recommendation service, `docs/v1/mlops.md` §9) belongs to the upper layer and is a world of its own. It imports **only** the standard library, numpy, FastAPI, `hmrec.serving_set` and `hmrec.structured_logs`: its image (`Dockerfile.serving`) holds nothing else. **No other code imports it** (no script either: uvicorn starts it), and it reads no config file: its settings come from the environment. `tests/unit/test_serving_code_rules.py` checks these; **a newly written module of the service must be added to its `SERVICE_MODULES`, and a new project module it imports to `Dockerfile.serving` and `Dockerfile.serving.dockerignore`**. Its test files (`test_serving_*`, `test_structured_logs`) run on the torch side.
- `src/hmrec/service_probe.py` (stage 3, M14: timing synthetic requests to the service, nearest-rank percentiles, the service's own latencies from its log lines) belongs to the bottom layer and imports only the standard library. `src/hmrec/service_check.py` (the answers the service SHOULD give, derived from the prediction file and R1's score table, not from the serving form) belongs to the upper layer and imports polars; nothing imports it but `scripts/m14_probe_service.py`. Neither loads torch or lightgbm; their test file is `tests/unit/test_service_probe.py`. **Their tables (`results/m14_serving/probe_*.csv`) hold no customer id**: a request is recorded by its position and kind.
- `src/hmrec/eval/pipeline_labels.py` (the pipeline's label entry, §3.2) and `src/hmrec/eval/hit_value.py` (the hit value of `docs/v1/mlops.md` §10) belong to `eval/`; `hmrec.data.queries.label_week_purchase_values` is the second caller of `label_week_transactions` inside `data/queries.py`.
- `src/hmrec/recall_diagnosis/` (v2-s1-m1: the six v1 channels on D1–D4 at maximum cutoffs, and the recall diagnosis tables; `docs/proposal.md` §5) belongs to the upper layer. `generate.py` is on the **torch side** (it builds the channels through `recall/locked.py` and generates them); every other module (`settings`, `records`, `context`, `r6_models`, `measure`, `tables`, `evaluate`, `prefix_check`) loads neither torch nor lightgbm. **Only `evaluate.py` imports the D-week label entry `hmrec.eval.d_week_labels`**, which refuses every week that is not a D week and records the read first; `generate.py` builds the query list of a D week with `hmrec.data.queries` and drops its label sets, as the pipeline's `eval` mode does. No module of it imports the Ranker, lightgbm, the pipeline, the label entries of M6–M9 or a module that tunes or selects, and no other code imports it (its scripts are `scripts/v2_recall_generate.py`, `v2_recall_diagnosis.py`, `v2_recall_prefix_check.py` and `v2_r6_chain.py`). It writes only into its v2 state root (`hmrec.paths.RecallDiagnosisPaths`) and `results/v2_s1_m1/`. `tests/unit/test_recall_diagnosis_code_rules.py` checks these; **a newly written module of it must be added to its module lists**. `src/hmrec/eval/slices.py`, `eval/label_access.py` and `eval/d_week_labels.py` belong to `eval/` and import nothing above it.
- `src/hmrec/gpu_compute/` (v2-s1-m2: the GPU profile's smoke test and benchmarks; `docs/proposal.md` §5.2, §7.8) belongs to the upper layer, next to `recall_diagnosis/`, whose batch path it uses. `device`, `scoring`, `smoke` and `bench` are on the **torch side**; `plan`, `records`, `settings`, `rule`, `devices`, `equivalence`, `compare`, `inputs_bench` and `image_check` load no torch (`image_check`, the build-time library check of the GPU image, imports only the standard library), and no module loads lightgbm, the Ranker, the weekly pipeline or a label entry of M6–M9. **Only `compare.py` reads labels** (`hmrec.eval.d_week_labels`, D weeks only, each read recorded first). Its scripts are `scripts/v2_gpu_smoke.py`, `scripts/v2_gpu_bench.py`, `scripts/v2_gpu_devices.py` (the device rule applied to the copied tables, on the laptop) and `scripts/v2_gpu_image_check.py` (run only by the Dockerfile, in the GPU image); `recall_diagnosis/context.py` imports its settings (the local-inputs folder). It writes only into its v2 state root and `results/v2_s1_m2/`, and reads the frozen state of v2-s1-m1 without writing it. `tests/unit/test_gpu_compute_code_rules.py` checks these; **a newly written module of it must be added to its module lists**. `src/hmrec/local_inputs.py` (copy the inputs of a batch job to the local disk and check them against their manifests) belongs to the bottom layer and imports only the standard library and `hmrec.data_manifest`. `src/hmrec/job_once.py` (a v2 job's work runs once, also when Vertex AI starts its container again) belongs to the bottom layer and imports only the standard library and `hmrec.logging_utils`.
- `src/hmrec/recall_v2/` (v2-s2-m0: the recall channels R7-R11, ported from the reference repository; `docs/proposal.md` §5.3) belongs to the upper layer, next to `recall/`, whose bottom pieces it imports (`recall/base.py`, `recall/r1_popularity.py`'s decayed scores, `vectors.py`, `data/`). `content`, `r7_coldstart` and `r9_content_active` are on the **torch side**; `settings`, `histories`, `inputs`, `r8_category_pop`, `r10_transition` and `r11_trending` load no torch. **No module of it reads a label, imports lightgbm, the Ranker, the weekly pipeline or `recall_search`**, and v1's `recall/` does not import it. `inputs.py` reads the processed tables with the taxonomy (v1's `recall/inputs.py` is not edited) and the departments table, an input v2 adds (`configs/v2/article_departments_manifest.json`, `scripts/v2_departments.py`, `infra/operate.sh v2-upload-departments`). Every channel has a poison-row test (`tests/unit/test_recall_v2_*.py`). **A newly written module of it must be added to the lists of `tests/unit/test_recall_search_code_rules.py`.**
- `src/hmrec/recall_search/` (v2-s2-m0: the recall search on D1-D4 and its tables; `docs/proposal.md` §5.3) belongs to the upper layer, next to `recall_diagnosis/`, whose batch path (state, records, step runner) it uses, and `gpu_compute/scoring.py` (the torch path on the CPU). `generate.py` is on the **torch side**; `settings`, `records`, `measure`, `select` and `evaluate` load no torch, and no module loads lightgbm, the Ranker, the weekly pipeline or a label entry of M6-M9. **Only `evaluate.py` reads labels** (`hmrec.eval.d_week_labels`, D weeks only, each read recorded first with the purpose of the search). The grids are `configs/v2/recall_search.yaml`, committed before the first run and never extended after a result. Its scripts are `scripts/v2_search_generate.py` (one job per D week) and `scripts/v2_search_evaluate.py`; no other code imports it. It writes into its kept state root, a scratch state root named with `--scratch-state` (the non-default configurations), and `results/v2_s2_m0/`. `tests/unit/test_recall_search_code_rules.py` checks these; **a newly written module of it must be added to its lists.**
- `src/hmrec/pipeline.py` (running the steps of one fold one after another, each in its own process, and writing a summary per fold) belongs to the upper layer, on the same level as `recall/` and `hpo/`: it may import `eval/` and the bottom-layer modules, but `recall/`, `features/` and `ranker/` may not import it.
- `scripts/` does only three things: parse command-line arguments, call functions in `src/`, write results. **No business logic in scripts.**
- `notebooks/` is only for exploration and plotting; `src/` may not depend on any code in a notebook.
- All file paths come from `src/hmrec/paths.py`; do not hand-write path strings in the code.
- All numeric parameters are read from `configs/`; do not hard-code them.

---

## 6. Code conventions

The reader of this code is a **junior MLE**. Readability comes before brevity and cleverness.

### 6.1 Basic requirements

- Python 3.12, with type annotations everywhere.
- Formatted with `ruff format`; `ruff check` reports no errors; `pyright` (standard mode) reports no errors.
- Do not hide type errors with `# type: ignore` / `# pyright: ignore`; when ignoring is really necessary, state the reason on the same line.
- Each function does one thing and is normally no more than 50 lines. Split it if it is longer.
- Names are complete and plain: `item_purchase_count_7d`, not `ipc7`; `anchor_date`, not `ad`.
- Do not use hard-to-read constructs (multi-level nested comprehensions, metaprogramming, show-off method chaining). Write step by step, and give intermediate variables meaningful names.
- Separate computation from IO: a computation function receives and returns DataFrames or arrays and does not read or write files inside.

### 6.2 Docstring

Every public function and class must have a docstring (Google style, English, simple words). It must state clearly:

- what the function does;
- the **grain** of the input and output tables (what one row stands for) and the key columns;
- the **time window** used (open or closed interval);
- the **shape** and dtype of arrays.

Example:

```python
def compute_repurchase_scores(
    transactions: pl.DataFrame,
    anchor_date: date,
    lookback_days: int,
    decay_tau_days: float,
) -> pl.DataFrame:
    """Score articles that each customer bought before, for R2 Repurchase.

    Only purchases in the window [anchor_date - lookback_days, anchor_date)
    are used. The anchor date itself is NOT included, because it belongs to
    the label week.

    Each purchase line adds exp(-age_days / decay_tau_days) to the score,
    where age_days = (anchor_date - t_dat).days. So yesterday has age 1.
    Duplicate purchase lines are counted separately on purpose: buying the
    same item twice is a stronger repurchase signal.

    Args:
        transactions: One row per purchase line.
            Columns: customer_idx (int32), article_idx (int32), t_dat (date).
        anchor_date: First day of the week we predict.
        lookback_days: Length of the history window in days.
        decay_tau_days: Time constant of the exponential decay (not half-life).

    Returns:
        One row per (customer_idx, article_idx).
        Columns: customer_idx (int32), article_idx (int32), score (float32).
    """
```

### 6.3 Comments

- **Write "why", not only "what".** For example:

```python
# Bad:  filter dates
# Good: Keep only rows before the anchor. Rows on the anchor date belong to
#       the label week, so including them would leak the answer.
history = transactions.filter(pl.col("t_dat") < anchor_date)
```

- A comment is **mandatory** in these cases: time-window boundaries, dtype choices, the reason for chunking, the grain of a deduplication, any code that "looks redundant but has to be this way".
- Formulas are written out in mathematical form in a comment, with the section of the design reference they correspond to (`docs/proposal.md` §N in v2 code, with the full path; v1 code cites `docs/v1/proposal.md`), for example `# See proposal §5 R4: s(i->j) = C_w / (n_w(i)^alpha * n_w(j)^(1-alpha))`.

### 6.4 Configuration, logging, randomness

- Config files are read into typed dataclasses (`src/hmrec/config.py`); do not pass dicts around the code.
- Use `logging` (`src/hmrec/logging_utils.py`). A long task records: start, progress, run time, memory peak, output file paths.
- Every place that uses random numbers must take a `seed` parameter, fixed in the config (NumPy, PyTorch, LightGBM, sampling).

### 6.5 Error handling

- When an input is not what is expected, **raise an error as early as possible**; the message must say what is wrong and what was expected. For example: `raise ValueError(f"history contains t_dat={max_date}, which is not before anchor {anchor_date}")`.
- Do not swallow errors with `try/except`.
- Before a recall output is written to disk, use the schema validation function in `src/hmrec/recall/base.py` to check the column names, the dtypes, that `article_idx` does not repeat within a query, and that `rank` starts at 1 and is consecutive.

---

## 7. Testing requirements

- Every `src/` module must have a corresponding test file under `tests/unit/`.
- Test data go in `tests/fixtures/` and are **small enough to compute by hand** (a few dozen rows). The test states how the expected values were computed.
- The following tests are **mandatory**:
  1. **Time cut-off test**: add "poison" data on the anchor day and after it; the result must be exactly unchanged.
  2. **Metric tests**: verify Recall@K, AP@12 and NDCG@K with small hand-computed examples, including edge cases such as "fewer than K outputs" and "empty label set".
  3. **Recall output schema test**: deduplication, ordering, tie-break (`score DESC, article_idx ASC`).
  4. **Negative sampling test**: all positives are kept, the number of negatives per query is correct, and the result is reproducible with a fixed seed.
  5. **Integration test**: run one fold on small data from candidate generation to evaluation.
- Tests must be fast: the whole of `make test-fast` should finish within 1 minute.
- **Tests run in two processes** (for the same reason as "the M7 code may not import torch" in §5): `uv run pytest tests/unit` runs only the torch-side tests, and `uv run pytest tests/unit --lightgbm-side` runs only the LightGBM-side tests (file names starting with `test_ranker_`, `test_v_`, `test_speed_test`, `test_m7_`, `test_final_`, `test_diag_`, `test_lgb_arm`, see `tests/conftest.py`; `test_lgb_arm` is the two LightGBM arms of M9; `test_diag_` is the diagnostics after M8, which train no model, but the modules that read the locked configuration and the result tables load lightgbm). `make test-fast` and `make test` run both. A newly written test that trains a LightGBM model must use one of these prefixes in its file name and may not import torch; when both torch and lightgbm appear in one test process, `tests/conftest.py` fails the run.

---

## 8. Common commands

The environment is managed by [uv](https://docs.astral.sh/uv/): the Python version is in `.python-version`, dependencies are written in `pyproject.toml`, and exact versions are locked in `uv.lock` (in git). All commands in the Makefile run through `uv run`.

```bash
make setup        # uv sync --group serving: create / update .venv from uv.lock (the dev group and the serving group)
make format       # uv run ruff format + ruff check --fix
make lint         # uv run ruff format --check, ruff check, pyright
make test-fast    # uv run pytest tests/unit, then once more with --lightgbm-side (two processes, see §7)
make test         # uv run pytest tests (unit + integration)
```

- Run any ad-hoc Python command with `uv run ...` too; do not call the system Python or `pip install` directly.
- **Adding a dependency needs the user's consent first** (see §3.4); after consent, use `uv add <package>` (for development tools, `uv add --group dev <package>`), so that `pyproject.toml` and `uv.lock` are updated together. Do not edit `uv.lock` by hand.

**After any code change, you must run `make lint` and `make test-fast` and report the results in your reply.**

---

## 9. Definition of Done

A task is done only when all of the following hold:

- [ ] The code follows the conventions of section 6, and `make lint` passes.
- [ ] New code has corresponding tests, and `make test-fast` passes.
- [ ] No hard rule of section 3 is broken.
- [ ] If the design changed (not just an implementation detail), an entry has been appended at the end of `docs/decisions.md`: date, decision, reason. (The v1 log is closed.)
- [ ] For v2 work, at the end of every milestone: `docs/status.md` is rewritten, `docs/proposal.md` is brought up to date, and `docs/final_report.md` gets the results that exist, from result tables only.
- [ ] The reply states: which files changed, why, how it was verified, and what is still not done or uncertain.

---

## 10. Git

- **The agent does not commit on its own** (nor push, nor tag). After finishing a task, list in the reply:
  1. the files suggested for the commit (if a task should be split into several commits, list them grouped by commit);
  2. the commit message of each commit (format in the next rule).

  The user commits. The agent may commit only when the user explicitly asks it to in the conversation.
- **Branches**: one branch per milestone. v2: the milestone id `v2-s<stage>-m<milestone>` plus a short slug, for example `v2-s0-m0-docs`. v1 used `m<number>-<content>`, for example `m1-recall-r1-r3`. The agent may create and switch branches, but **does not commit and does not merge**. When a milestone is finished, the user fast-forward merges it into main (`git merge --ff-only <branch>`).
- Each commit does one thing; commit messages are in English. v2: they start with the milestone id, `v2-s<stage>-m<milestone>: <what changed>`, for example `v2-s0-m0: move the four v1 documents into docs/v1/`. v1 used `<scope>: <what changed>`, for example `recall/r2: add decayed-frequency scoring`.
- A tag is created when a configuration is locked (at points such as M5 and M7), for example `lock-channels-v1` (created by the user; the agent only suggests the tag name).
- Do not commit files under `data/` or `artifacts/`.
- Do not push unless the user asks.

---

## 11. Documentation language

**The repository keeps English documents only (from 2026-11-21; English had been the primary language since 2026-11-19).**

- **Write in English.** All documents, entries in `docs/decisions.md`, commit messages and code comments (including docstrings) are written in English.
- **No translations.** No Chinese version, or version in any other language, of a document is written or maintained. The translations and Chinese archives that existed before 2026-11-21 were deleted; they remain in the git history up to tag `v0.2`.
- **No Chinese file is kept.** The Chinese archive of the v1 decision log, `docs/decisions.zh-CN.md`, was deleted on 2026-12-01; it remains in the git history at tag `v0.3`. The `decision_record` fields of the lock files under `configs/locks/` still quote entry titles in Chinese, and lock files may not be modified (§3.3): the table in the closing entry of `docs/v1/decisions.md` (2026-12-01) resolves each quoted title to the date and English title of its entry, and `tests/unit/test_locks.py` checks the pointer of every lock against that table.
- `docs/decisions.md` (v2) is append-only, in English; `docs/v1/decisions.md` is closed.
- This rule is about files in the repository. It does not decide the language of replies in a conversation: reply in the language the user writes in, unless the user asks for another.

---

## 12. Stage 3: MLOps on GCP (M10–M15)

**The design of stage 3 is `docs/v1/mlops.md`** (approved by the user on 2026-11-21; `docs/v1/proposal.md` §17 points to it). Read its relevant sections before any stage-3 task. Stage 3 changes how the system runs, not what it computes; everything in §1–§11 above still holds.

**Stage 3 was closed on 2026-11-23 (M15).** Its report is `docs/v1/final_report.md` §11; the designs that were written and not implemented are `docs/v1/mlops.md` §17. The rules below stay in force for any later work on this code. What the close adds:

- **The cloud is a demo, not torn down** (the user's decision of 2026-11-23, `docs/v1/decisions.md`; `infra/README.md`, "The demo state"). The state prefix of the bucket is the record of the replay on Cloud Run: **do not run a tick, a replay or a `serve` tick there, do not resume the scheduler job, and do not delete or change anything of the state, the inputs, the DVC data, the images, the job, the service, the scheduler job, IAM, alerting or the budget** unless the user asks for exactly that. Reading, listing and calling the service are what a demo needs. The teardown is the owner's (`infra/teardown.sh`).
- **`infra/operate.sh delete-prefix` can name only the calibration prefix and the drill prefix.** Both were emptied at the close; keep the command limited to these two.
- **A version tag (`v*`) starts the deploy workflow**, which builds both images again from the tagged commit and updates the job and the service. Tags are created by the user.
- **`docs/v1/mlops.md` §17 is a design that was not implemented or tested.** Do not cite it as a result, and do not add a number to it that no record of the project holds.
- **Every number in a document comes from a result table or a decisions entry, with the same value** (the user's rule for the close). A derived number says how it was derived.

- **The invariants of `docs/v1/mlops.md` §4 are binding**, all eight of them. In short: only data from before the anchor; lock files, existing result tables and the history of `docs/v1/decisions.md` are not modified, and new records go to new tables; **T1–T4 labels are read only by the replay, for monitoring and verification, never to select or tune anything, with thresholds fixed and recorded before the first replay tick**; code names no cloud project, bucket or region (they come from configuration); no token, key or credential file goes into the repository, an image, a log or a document; full-data runs start from committed code and record their commit and image digest; a budget alert exists before any billable resource is created.
- **Milestone branches**: `m10-…` to `m15-…`, one per milestone (§10), for example `m10-container-ci`. All six are merged into main; stage 3 has no open milestone.
- **The stage-1 records made on the laptop are the reference** (Apple silicon, macOS, Homebrew libomp). **A result of a container or of the cloud is accepted against them by `docs/v1/mlops.md` §8.3** (the user's decision of 2026-11-22): a relative difference of **at most 1.0%** for each of the recall of a channel in a week, the union recall, MAP@12 of a single week and the pooled MAP@12 over the replayed weeks; and two structural checks (feature rows equal the deduplicated candidates of the same run; no duplicate key). Pair overlap of the candidates, the deduplicated candidate count and bit-equality of scores are **reported and are not acceptance criteria**. Bit-level reproduction is not the goal: a container result is never described as bit-identical to the laptop, and bit-identical repetition on one platform is not required and not verified by extra runs. **The thresholds are fixed for the arm64 container and are not changed after a replay result is seen**; a difference above them stops the milestone and is investigated.
- **A test or a run-time check is never loosened, skipped or deleted to make a container or CI run pass.** A platform assumption (a path, Homebrew, a `.git` directory) is made platform-aware explicitly, with a test for the Linux branch; a bit-exact number that differs on Linux and a test that needs data the container does not have are listed for the user's decision.
- **New dependencies need the user's explicit approval in the prompt of each milestone** (§3.4; `docs/v1/mlops.md` D6).

**The container image (M10; `docs/v1/mlops.md` §8.1):**

- **An image is built only with `make image-build`**, which refuses a working tree that differs from HEAD and passes the commit into the image. There is no `.git` inside an image: `hmrec.git_state.git_state` returns the commit in `HMREC_IMAGE_GIT_COMMIT` there (and `git_dirty=False`), and refuses to run if a `.git` directory is found next to the code. **Do not mount the repository over `/app`**, and do not set that variable anywhere else.
- **`.dockerignore` is an allow-list.** A new top-level folder is not in the image until it is added there on purpose. `data/`, `artifacts/`, `.git`, `.venv`, model files and credentials never enter an image; data are mounted read-only or read from Cloud Storage.
- **Versions that can change a result are pinned in the `Dockerfile`**: the base image by digest, uv by version and digest, `libgomp1` by package version (the build fails if Debian replaces it; change it on purpose and calibrate again).
- `src/hmrec/native_libraries.py` (which OpenMP runtimes and BLAS libraries a process has loaded; the Debian package version of a file) belongs to the bottom layer and imports only the standard library; **it must stay free of torch and lightgbm**, because both sides use it. `src/hmrec/platform_report.py` (the report of `scripts/image_info.py` and `make image-info`) imports each side's libraries inside the function that reports that side, never at the top of the module. Its LightGBM-side test is `tests/unit/test_ranker_platform_report.py`.
- **`hmrec.ranker.runtime.read_lightgbm_runtime` refuses any process in which torch is imported**, also where only one OpenMP runtime file is loaded (in the arm64 image torch and LightGBM would share one libgomp). On Linux it records the OpenMP runtime as `<package> <version>` (`libgomp1 14.2.0-19`).
- **`load_locked_ranker` refuses in a Linux container, by design**: the lock records the Homebrew libomp of the laptop. Do not relax the check, do not edit the lock and do not build the configuration another way; a Linux process gets the locked configuration through the tolerance-accepted entry below.
- **A test that behaves differently in a container has an explicit branch per platform** (`if sys.platform == "darwin": … else: …`), each with its own assertions; it is not skipped. Tests of the container branch that do not need a container (they set the variable or replace `dpkg-query`) run on the laptop too.
- **The image carries the hash of its code tree** (`hmrec.code_tree`; decision of 2026-11-22). The `Dockerfile` stores it in `/opt/hmrec/code-tree.sha256`; inside an image `hmrec.git_state.git_state` computes it again and **refuses the run on a mismatch** (a folder mounted over the code, a changed file). Run records hold it next to the commit (`code_tree_of_run`; `not an image` on the laptop). The hashed entries are the allow-list of `.dockerignore` without `results/`; **a folder added to `.dockerignore` must be added to `CODE_TREE_ENTRIES`** (a test compares the two). Do not weaken or bypass this check to make a run start.
- **When the `libgomp1` pin breaks a build** (Debian replaced the version): change `LIBGOMP_VERSION` in the `Dockerfile` in a commit of its own, run calibration item D again with the new image, and record both in `docs/v1/decisions.md`. Never remove the pin to make a build pass.

**The tolerance-accepted entry to the locked Ranker (decision of 2026-11-22):**

- `hmrec.ranker.platform_entry.load_locked_ranker_for_platform` is how a Linux process gets the locked Ranker configuration. **The strict entry `load_locked_ranker` and every lock file are untouched**; on macOS the strict entry is the only one, and the second entry refuses to run there.
- It checks the configuration id and the sha256 of the referenced lock files with the strict entry's own functions, and requires the LightGBM version and `num_threads` of the lock. It does not compare the OpenMP runtime with the lock.
- **Mode `accepted` needs a platform record** (`configs/platforms/{platform}.yaml`, read by `hmrec.platform_records`). The process must be the platform its record describes: OS, architecture, LightGBM version, the OpenMP runtime LightGBM loaded, `num_threads`, and the sha256 of the Ranker lock file; otherwise the entry refuses (`PlatformNotAccepted`). Its outputs may not go to a stage-1 folder. **`configs/platforms/linux-arm64.yaml` exists (2026-11-22). A platform record is created only after the user accepted that platform; do not create, edit or delete one on your own, and do not make this mode pass for a platform without a record** (`configs/platforms/linux-amd64.yaml` exists since 2026-11-22: x86-64 on Cloud Run, written after the calibration of M13 as the prompt of M13 asked; any other platform still needs its own calibration and the user's acceptance first).
- **Mode `calibration`** records the OpenMP runtime it finds and may write only into a calibration location (the entry refuses any other output location): `artifacts/m10_calibration/` and `results/m10_calibration/` for the M10 calibration, or the calibration state of the weekly pipeline for a calibration tick (M13: the folder next to the state, named `{state folder}-calibration`).
- **Everything produced through this entry carries the platform fields of `hmrec.platform_fields` and goes to new tables only. It is never compared bit by bit with a laptop result and never written to a stage-1 table.**

**The calibration (M10 part 2; `docs/v1/mlops.md` §8.3 and §18):**

- **A calibration item runs only in a container, with `make image-calibrate ARGS="…"`**, from an image built with `make image-build`. The target fixes the mounts: `data/processed` and `artifacts` **read-only**, the two calibration folders writable, `--cpus 6 --memory 12g`. Do not run an item with other mounts.
- **A calibration measures; it selects and tunes nothing.** "inside / outside" in `results/m10_calibration/comparisons.csv` refers to the *provisional*, tiered tolerance the rows were written with (`configs/m10_calibration.yaml`); **the acceptance in force is the one of `docs/v1/mlops.md` §8.3 and of the platform record** (decided by the user on 2026-11-22). The acceptance of another platform is decided by the user after its calibration; do not write that decision. If an acceptance quantity is outside its threshold: do not tune anything and do not run it again with other settings; diagnose read-only from the outputs, starting from the first step that differs, and report.
- **A calibration run never reuses or replaces an output.** An existing output stops the item; nothing is deleted automatically (§3.4 also covers `artifacts/m10_calibration/`).
- **No label of a T week is read.** Labels of the calibration week (a V fold) are read only through `hmrec.eval.monitor.load_label_evaluator` and `hmrec.eval.ranker_eval.load_m7_evaluator`, which refuse a T fold.
- **On Linux the R5 fit limits the BLAS of scipy to one thread** (`hmrec.blas_threads`); `implicit`'s OpenMP threads stay at `num_threads`. Only scipy's BLAS is limited: limiting every BLAS changes torch's thread count on arm64. On the laptop nothing is limited. Do not replace this by `OPENBLAS_NUM_THREADS` or by a limit on all BLAS libraries.
- **On Linux an R6 fine-tune runs with `torch.use_deterministic_algorithms(True)`** (`hmrec.recall.twotower.fine_tune_runtime.r6_fine_tune_runtime`, used in `chain.fine_tune_on_week`; decision of 2026-11-22), so that two fine-tunes of the same week give the same weights. **On macOS nothing is switched on: the laptop's fine-tune must run exactly as in stage 1.** The scope is the fine-tune only; do not widen it to prediction, base training or other code, and do not apply any such setting on macOS. The only criterion for such a setting is bit-identical weights of two runs in fresh processes (`scripts/m10_r6_repeatability.py`, synthetic data); recall and loss are never used to choose one.
- **Calibration item E** (`e2e-features`, then `e2e-ranker`) builds the features from the container's own candidates with the locked feature code and scores them with the model of item D. It reads R1–R5 from the run named in `configs/m10_calibration.yaml` (`end_to_end.statistical_run`) and R6 from the run it is started for. A repeat item names the earlier run with `--against`.
- **CI** (`.github/workflows/ci.yml`) builds the linux/amd64 image on every push and pull request and runs `make lint` and both test suites inside it. It uses no secret, `permissions: contents: read`, and third-party actions pinned by commit hash; keep it that way. `make image-lint`, `make image-test` and `make image-info` do the same on the laptop for the arm64 image.

**The weekly pipeline (M12; `docs/v1/mlops.md` §6, §10):**

- **One command**: `scripts/weekly.py --anchor DATE --mode eval|serve`. **A tick on the full data runs only in a container, with `make image-weekly ARGS="…"`**, from an image built with `make image-build`. The target fixes the mounts: `data/processed`, `data/bootstrap` and `artifacts/features/category_codes.json` **read-only**, `artifacts/pipeline` and `results/m12_replay` writable, `--cpus 6 --memory 12g`. **No other stage-1 artifact is mounted**, so a tick cannot read a stage-1 candidate, feature, label or model; do not add mounts.
- **The anchor is the only clock, and it is enforced by construction.** Step C1 writes the purchase lines with `t_dat` before the anchor into the tick's folder; every later step reads that file through `hmrec.paths.PipelinePaths.transactions_file`, never `data/processed/transactions.parquet`. **Only two functions read the full table**: `run_ingest` (C1) and `eval_queries` (the query list of `eval` mode), both in `hmrec.weekly.data_steps`; a test counts the callers. Do not add a third, and do not pass the project paths (`context.paths`) to a stage-1 function that reads transactions: pass `context.view`.
- **State**: `artifacts/pipeline/` (`hmrec.paths.StateLayout`), reached only through `hmrec.weekly.storage.StateStore`. **A step writes into its staging folder; the driver renames it when the step ended without an error. An existing output is never overwritten.** The staging folder of a failed attempt is moved to `.failed/`: do not delete it and do not reuse it. `state/current.json` is replaced only by step O5 and by the rollback command (`hmrec.weekly.rollback`, M14; a test counts the callers). The one intermediate that is removed on purpose is a shard's features after the shard was scored (`serve` mode, `docs/v1/mlops.md` §8.4).
- **Do not delete or edit anything under `artifacts/pipeline/` to make a tick start or pass** (§3.4 covers it). A tick that stopped is resumed with the same command; a tick refuses to start if the tick before it has not finished.
- **The stop conditions are the existing ones.** Do not add a check to a step and do not loosen one. The two structural checks of `docs/v1/mlops.md` §8.3 are made in `hmrec.weekly.feature_steps` for every tick.
- **The monitoring rules are `configs/m12_monitoring.yaml`: the user's decision of 2026-11-22, recorded before the first replay tick. Do not change a threshold, a window or a rule there**, whatever a result shows. A flag or an alert is a row in `results/m12_replay/monitoring.csv` and a metric line in the run manifest; **no alert changes a configuration**.
- **The Ranker steps get their configuration through `load_locked_ranker_for_platform` in mode `accepted` on Linux and through the strict entry on macOS** (`hmrec.weekly.ranker_steps.load_locked_for_this_platform`, one explicit branch per platform). Do not make either branch pass for a platform it refuses.
- **The replay** (`configs/m12_pipeline.yaml`): eight `eval` ticks V1 … T4 in order, then one `serve` tick at 2020-09-23. Its acceptance is `docs/v1/mlops.md` §8.3 as it stands; `scripts/m12_replay_compare.py` writes the comparison with the stage-1 records and reads no label. If an acceptance quantity is outside 1.0% or a structural check fails: do not tune anything and do not run it again with other settings; diagnose read-only from the first step that differs, and report.
- **A week opened in `serve` mode cannot be closed** (its features were removed); the driver refuses. Changing this is a design decision of the user.

**The pipeline in the cloud (M13; `docs/v1/mlops.md` §5, §8.4, §11, §12; `infra/README.md`):**

- **The repository is public. The project id, the bucket names (of stage 3 and, from v2-s1-m0, of v2) and every service-account address are written ONLY in `infra/.env`** (ignored by git). Never write one of them into a tracked file, a commit message, a decisions entry, a workflow file, a test, or anything that is published: a workflow log, a notice, an MLflow export, a document. Documents write `<project>`, `gs://<bucket>/` and "the operator account". `tests/unit/test_infra_rules.py` scans the tracked files on a machine that has an `infra/.env`; run it before every commit that touches `infra/`, `.github/` or a document.
- **Three scripts, two roles.** `infra/setup.sh` and `infra/teardown.sh` change IAM, APIs and service accounts and **are run only by the user**: do not run them, and do not run any single command of them. `infra/operate.sh` is what an agent runs: **every `gcloud` command goes through its function `g`, which impersonates the operator account.** Do not call `gcloud` for a cloud action in any other way, and never without `--impersonate-service-account`. If a permission is missing, stop and give the user the exact command; do not look for another way.
- **`setup.sh` keeps its rules**: no Owner or Editor role, no key file, nothing public, and a comment `# GRANT: ... WHY: ...` above every command that adds a role binding (`tests/unit/test_infra_rules.py`).
- **The roots of a tick come from the environment**, never from code: `HMREC_PIPELINE_INPUTS_ROOT` (a folder with `data/processed/`, `data/bootstrap/`, `artifacts/features/category_codes.json`) and `HMREC_PIPELINE_STATE_ROOT` (the state and its result tables, `{state}/results/`), read only by `hmrec.paths.tick_root_paths`. **Neither is set on the laptop**, where a tick behaves exactly as in M12. Code names no bucket, project or region (`docs/v1/mlops.md` invariant 5).
- **A state outside the repository goes through `hmrec.weekly.storage.MountedStateStore`.** A mounted bucket has no folders, so it never renames one: a commit moves the files one by one and the step's record (`step.json`) last, **an output is complete only if its record is there**, and a commit that began and did not end is completed by the next run without computing the step again. Do not replace this by a folder rename, and do not set aside or delete a staging folder whose commit began.
- **`--next` takes the anchor from the state** (one week after the current prediction set; the first tick if nothing is published). It is what the scheduler runs. It never asks a clock.
- **A calibration tick (`scripts/weekly.py --calibration`) measures a platform that has no platform record.** It writes only into the calibration state (`{state folder}-calibration`), its Ranker steps use the tolerance-accepted entry in mode `calibration`, and its run manifest holds the metric `tick/calibration`. **A calibration is declared before it runs; it selects and tunes nothing; its result decides only whether the user's acceptance of `docs/v1/mlops.md` §8.3 holds for the platform.** A platform record is created only after that (§12 above).
- **The image for the cloud is built only by `.github/workflows/image.yml`** (a tag `image-*` or a manual run), from a committed tree, and **a job is deployed from the image digest, never from a tag**. The workflow authenticates with Workload Identity Federation, stores no key, pins every action by commit hash, has the permissions `contents: read` and `id-token: write` only, and **takes the names of the project from three repository secrets** (they are names, not credentials; a secret is masked in the public log, a repository variable is not). Keep it that way. The CI workflow still uses no secret.
- **The records of a cloud run** are the copies under `results/m13_cloud/` (the pipeline's tables as they were in the bucket, the comparison with the stage-1 records, and `executions.csv`: one row per execution, appended with `scripts/m13_record_execution.py`, never edited). The cost in it is computed from run times and list prices (`hmrec.cloud_costs`); never call it the bill. The small records of a state are copied with `bash infra/operate.sh download-records` into `artifacts/m13_cloud/` (not in git) and compared with `scripts/m12_replay_compare.py --platform linux-amd64 --without-candidates`; **the comparison needs a clean working tree, so commit or finish edits before a tick of a running replay ends.**
- **The MLflow view keeps the cloud replay apart** (`hmrec.tracking.cloud`): experiments, record ids and registered models of its own. A cloud model version is a pointer by key and sha256; its file is in the bucket and is not hashed on the laptop, and the check says so.
- **Cloud runs of stage 3 follow the same rules as local ones** (the rules of v2 jobs are in §13): one execution at a time; no automatic retry; a tick that stopped is diagnosed read-only and resumed with the same arguments; nothing under the state prefixes of the bucket is deleted or edited to make a tick start or pass; the `dvc/` prefix is never touched. Download only manifests and small result tables to the laptop.

**Serving, rollback, alerting and deployment (M14; `docs/v1/mlops.md` §9, §10, §11; `infra/README.md`):**

- **The service looks up; it computes nothing.** Step O5 writes the serving form of a prediction set next to it (`predictions/{anchor}/serving/`, `hmrec.weekly.serving_build`): the original customer and article ids, and the fallback list for unknown customers. **The fallback list is read from the tick's own R1 candidates** (the list of a customer in the "age missing" bucket); it is never computed again and never taken from another week. A week without such a customer stops O5.
- **A serving set is written once and never replaced**; its record `serving.json` is written last, and loading checks the sha256 of every file. The prediction sets of the replay got their serving form once with `scripts/m14_serving_set.py` (`bash infra/operate.sh serving-set <anchor>`), which runs no step of a tick again.
- **The service's image is `Dockerfile.serving`, with an ignore file of its own (`Dockerfile.serving.dockerignore`, an allow-list).** It installs only the dependency group `serving` (`uv sync --only-group serving`) and is pinned like the pipeline image (the same two `FROM` lines). **The group `serving` is not a default group**: `make setup` and the pipeline's `Dockerfile` install it with `--group serving`, because the service's tests run in `.venv` and in the pipeline image. Do not add it to `[tool.uv] default-groups` (`tests/unit/test_versioning_rules.py` forbids the key) and do not add a package to it without the user's approval.
- **Health routes: `/healthz` and `/v1/health` give the same answer.** On a Cloud Run `run.app` address Google's front end answers `/healthz` itself and the request never reaches the container; call `/v1/health` there. Do not give the service another route whose path ends with "z".
- **No customer id in a log line.** The service logs the route's template, never the path; uvicorn's access log is off wherever the server is started (`--no-access-log`). Keep both. (Cloud Run's own request log holds the URL; that is the platform's log, not the service's.)
- **Rollback is one command and moves only the pointer**: `scripts/m14_rollback.py --to previous|next|DATE` (`make rollback ARGS=...`; in the cloud `bash infra/operate.sh rollback ...`, one execution of the job). It refuses a target that does not exist, was never published, fails its checksum or has no loadable serving form; every move is a row of `pointer_moves.csv` next to the pipeline's tables. **Do not edit `state/current.json` by hand or with `gcloud storage`**, and do not move the pointer while a tick runs. After a rollback the next tick is still the one after the latest PUBLISHED week (`next_tick_anchor`).
- **Alert lines** (`hmrec.structured_logs`): the driver writes one line for a tick that stopped (`step_failed`, or `input_check_failed` when the input check of C1 stopped it) and one for every labelled flag raised in 3 consecutive weeks (`quality_alert`); the service writes `prediction_set_load_failed`. **The field `hmrec_alert` and its four values are what the alert policies of `infra/setup.sh` match: do not rename them without changing the policies** (`tests/unit/test_infra_rules.py` compares the two). A line changes nothing: no alert changes a configuration, and the monitoring rules of `configs/m12_monitoring.yaml` are untouched. A drill is labelled with `HMREC_ALERT_NOTE` in the environment and runs in a state of its own (`{state prefix}-drill`), never in the replay's state: `infra/operate.sh` has a drill job, a drill service and commands that can write only below the drill prefix (`create-drill-job`, `execute-drill`, `drill-copy`, `drill-upload`, `create-drill-service`, `delete-drill`). A drill that would touch a T week's label file is built on V weeks instead.
- **The notification channel and the alert policies are created only by `infra/setup.sh`** (the owner); the operator creates none. `ALERT_EMAIL` is private like the project's names: it is written only in `infra/.env`.
- **Deployment on a tag** (`.github/workflows/deploy.yml`; tags `deploy-*` and `v*`, or a manual run): it builds and pushes both images and changes the IMAGE of the existing job and service, from digests. The job and the service themselves (mounts, accounts, limits, "authenticated calls only") are created by the operator (`infra/operate.sh create-job`, `create-service`). The workflow keeps the rules of the image workflow: Workload Identity Federation, no key, actions pinned by commit hash, `contents: read` and `id-token: write`, the project's names only from the three repository secrets, gcloud's output kept out of the public log. **The agent may push tags `image-*` and `deploy-*` only when the user allowed it for the milestone; version tags (`v*`) are the user's.**
- **The records of M14 are `results/m14_serving/`** (the probe tables, the rollback drill, the provoked alerts, a copy of the state's `pointer_moves.csv`, and `executions.csv`, appended with `scripts/m13_record_execution.py --records m14_serving`). They are appended, never edited; `results/m13_cloud/` is not written by M14.
- **The service stays private and scales to zero**: `--no-allow-unauthenticated`, minimum instances 0, a small maximum, the state prefix mounted read-only, a runtime account that can only read objects and write logs. Do not make it public and do not give it a minimum instance.

**Versioning (M11; `docs/v1/mlops.md` §7):**

- **DVC tracks the data; git tracks the pointer files** (`data/raw.dvc`, `data/processed.dvc`, `data/bootstrap.dvc`, `artifacts/features/category_codes.json.dvc`) **and the data manifest** `configs/data_manifest.json` (path, size, sha256 and md5 of every tracked file). When a pointer file changes, write the manifest again with `make data-manifest` and commit the two together. `tests/unit/test_data_manifest.py` compares them.
- **The repository is public: the bucket name and the project id are never written to a tracked file**, also not in a document, a decisions entry, a commit message or a log that is committed. The URL of the DVC remote is in `.dvc/config.local` (ignored by git); the tracked `.dvc/config` holds only the remote's name (`storage`). Documents write `gs://<bucket>/`. `tests/unit/test_versioning_rules.py` scans the code tree for a bucket URL.
- **`.gitignore` uses `/data/?*` and `/artifacts/?*`, not `/data/*`.** For git the two are the same; DVC reads `.gitignore` with its own matcher, which takes the folder `data/` itself as ignored by `/data/*` and then finds no pointer file. Do not change it back, and run the two checks of §3.4 after any change of `.gitignore`.
- **DVC and MLflow are in dependency groups of their own (`versioning`, `tracking`) and in an environment of their own, `.venv-tools`** (`make setup-tools`, `make dvc ARGS="..."`, `make mlflow-sync`). **Do not install either group into `.venv`** (no `uv sync --group ...`, no `uv run --group ...` without `UV_PROJECT_ENVIRONMENT=.venv-tools`): with pandas installed the type checker reads LightGBM's optional types differently and `make lint` fails on unchanged M7 code. The image installs neither group.
- **The bootstrap state `data/bootstrap/` is built once** (`scripts/m11_bootstrap_state.py`) and never replaced: stage-1 files are copied, never moved or changed, each compared with its stage-1 sha256 record before the copy. Its content is fixed by `hmrec.bootstrap_state` and `configs/m11_versioning.yaml`; another content is a design change and needs the user's decision.
- **A run manifest is written once and never replaced** (`hmrec.run_manifest.write_run_manifest`). A change of its fields raises `SCHEMA_VERSION`; the reader refuses an unknown version or key.
- **MLflow is a view.** The result tables and the run manifests are the record; nothing reads MLflow to decide anything, and the store (`artifacts/mlflow/`, not in git) can be deleted and rebuilt. Records that were made before the weekly pipeline existed are logged as `imported_record` in experiments named "(imported)"; do not log them as pipeline runs. After a sync, `make mlflow-check` must report 0 differences.
- **Neither tool reports usage from this repository**: DVC's analytics are off in `.dvc/config`, MLflow's telemetry is off in the Makefile and in `hmrec.tracking.store`. Keep both off.

---

## 13. v2

**The design of v2 is `docs/proposal.md`** (a plan, started on 2026-12-01). Read its relevant sections before any v2 task. Where v2 stands is `docs/status.md`; its decisions are `docs/decisions.md`; its report is `docs/final_report.md`; `docs/README.md` is the index.

- **v2 is a project of its own.** It has its own lock files, runtime settings and bucket. **v1's code paths, lock files, platform records and result tables are not modified**, and a v1 result is never recomputed to replace its record. Everything in §1–§12 still binds the code of v1.
- **Naming** (§10): milestones `v2-s<stage>-m<milestone>: <content>`; a branch is the id plus a short slug; every commit message starts with the id.
- **Selections** use only a stage's own four weeks (`docs/proposal.md` §3), with the rule committed before a result is seen. **The labels of T1–T4 are read once in v2, by the final test**; every other read of a T label needs the user's consent first and is recorded.
- **Documents** (§9): a design change is an entry of `docs/decisions.md`; at the end of every milestone `docs/status.md` is rewritten, `docs/proposal.md` is brought up to date and `docs/final_report.md` gets the results that exist. **Every number in a document comes from a result table or a decisions entry, with the same value**; a derived number says how it was derived.
- **References**: v2 code and comments give the full path (`docs/proposal.md` §N); old references are read by the rule of §1.
- **Where an older rule of this file says to record something in the v1 decision log**, it is recorded in `docs/decisions.md`: the v1 log takes no new entry.
- **The cloud of v2** (from v2-s1-m0; `docs/proposal.md` §7, `infra/README.md` §8). The v1 cloud stays the demo of §12: read, list and call the service only. v2 shares the project, the image repository, the image workflow and the operator account with it, and has the rest of its own:
  - **The v2 bucket** (`EXPERIMENT_BUCKET` of `infra/.env`, private like `BUCKET`) holds a copy of the inputs prefix of the stage-3 bucket and everything v2 writes. **After that one copy, nothing of v2 reads or writes the stage-3 bucket**: never give the runtime account of v2 jobs a role on it, never point a v2 job at it, never write a v2 output into it. The stage-3 state prefix and `dvc/` are not copied. **The copy exists** (made and checked on 2026-12-01, `results/v2_s1_m0/inputs_copy.csv`): it is not made again, and nothing that exists below `inputs/` is changed. An input of its own is only ADDED, in a folder of its own below `inputs/`, by an `infra/operate.sh` command limited to that folder that never replaces an object, with a manifest in `configs/v2/` (v2-s1-m1: the R6 chain models of the D weeks, `inputs/v1_r6_chain/`, `configs/v2/r6_chain_manifest.json`, `v2-upload-r6-chain`).
  - **Every v2 job goes through `infra/operate.sh v2-submit`** (as the operator, through `g`): the image by its digest, a named machine type, **an explicit time limit** (at most 8 hours), no retry and no restart, standard machines (no Spot unless the user decides otherwise), **always the runtime account of v2 jobs**, labels that name the milestone. **An image for v2 jobs is tagged only after its branch was pushed and the branch's `ci` run passed** (the user's rule of 2026-12-02): push the branch, ci passes, then the image tag. Never create a custom job in another way or without a service account: it would run as the Vertex AI Custom Code Service Agent, which reaches every bucket of the project. **Run only the cloud jobs the milestone's prompt lists, within its cost cap**; estimate the cost of each before it runs (`configs/v2/cloud.yaml`) and stop if the running total would pass the cap. One job at a time per state root, except that jobs on one state root may run side by side when each writes only its own week's files and tables, as the week jobs of stage 2 do (`v2-submit --week`; the user's rule of 2026-12-03).
  - **Deleting**: the only v2 command that deletes is `v2-delete-scratch` (one state under `scratch/`). Nothing under `inputs/` or `states/` is deleted or edited, also not to make a run start or pass. `infra/setup.sh` and `infra/teardown.sh` stay the owner's; a missing permission is reported with the exact command, never worked around.
  - **Copying a state** (from v2-s1-m1): only with `infra/operate.sh v2-copy-state`, bucket to bucket, into a NEW state root below `states/` (a target that holds any object is refused, and no object is replaced), while no job runs on the source. The copy is compared with its source file by file (size, md5, crc32c; the empty folder markers of a mounted bucket are not compared, rsync does not copy them) and recorded in the milestone's `results/v2_s<n>_m<n>/` (`state_copy_<name>.csv`, written once, and a row of `state_copies.csv`; `hmrec.bucket_listing`, `scripts/v2_state_copy.py`). A run that continues a copy first checks it against its record (`v2-verify-state`). The copy of v2-s1-m1, the state of the v1 baseline after tick V4, is where the final test's v1 comparison starts (`docs/proposal.md` §5.1).
  - **The v2 runtime**: `HMREC_V2_THREADS` (a number or `all`), `HMREC_V2_MACHINE_TYPE` and `HMREC_IMAGE_DIGEST` in the environment are read only by `hmrec.v2_runtime.read_v2_runtime`; the numbers are in `configs/v2/runtime.yaml`. **The limits of §4 are v1's and the laptop's**: a v2 job uses the CPUs of its machine (the thread count of its runtime, for Polars, torch, implicit and LightGBM) and the memory line of its machine type, which stops a step of the weekly pipeline exactly where the 12 GB line does. Without the v2 setting every code path behaves as before; `configs/base.yaml` is not changed for v2. **The container's CPU quota can be below the machine's vCPUs**: 13 of 16 on `c4-highcpu-16` (measured in v2-s1-m0). `all`, the default count, is the floor of the quota (cgroup v2 `cpu.max`, the v1 files as a fallback) and the affinity count without one; a number overrides it, and every record names the source (`thread_source`; the user's decision of 2026-12-02). The thread count of v2 is the user's choice; do not change a thread setting or the runtime config because of it.
  - **The entries, locks and platform records of v1 are not modified.** A v2 run gets the Ranker configuration only through `hmrec.ranker.v2_entry.load_locked_ranker_for_v2` (LightGBM side; only `hmrec.weekly.ranker_steps` imports it, `tests/unit/test_ranker_v2_entry.py`): the hyperparameters of the v1 lock, checked with the strict entry's own functions, the thread count of the v2 runtime, outputs only below a v2 state root. Do not relax `load_locked_ranker` or `load_locked_ranker_for_platform` for v2, and do not create a platform record for a v2 machine: v2 does not use `configs/platforms/`.
  - **A v2 state root** lies directly in `states/` or `scratch/` of a bucket outside the repository; a v2 tick refuses any other state, and a calibration tick of stage 3.
  - **Records**: every v2 run records its machine type, logical CPUs, thread count and image digest (`step.json`, `{state}/results/v2_runtime.csv`, the model record). They go to v2 tables only: the tables of a v2 state, and `results/v2_s<n>_m<n>/` in the repository (`jobs.csv` of `scripts/v2_record_job.py`, copies of small state tables). Never a v1 table. **All runs of one comparison use the same machine type and thread count, and every record names them**; the machine type and thread count are chosen by the user (`c4-highcpu-16` provisionally, reviewed when a stage's workload is known; 2026-12-02). The sanity check against the stage-1 record is `scripts/m12_replay_compare.py --v2` (1.0%, `docs/v1/mlops.md` §8.3): a quantity outside it is reported with what is known about its cause, nothing is changed to make it pass, and the user decides. The prices of `configs/v2/cloud.yaml` were read on 2026-12-02. The pricing page's training table lists no C4, so they are its C4 prices of the prediction table; every cost of a job is an estimate, never the bill.
  - **Modules**: `hmrec.v2_runtime` belongs to the bottom layer and imports only the standard library and `hmrec.config`; it must stay free of polars, torch and lightgbm (`hmrec.threads` imports it before polars). `hmrec.bucket_listing` (listings of a folder of a bucket: compare, record; v2-s1-m1) belongs to the bottom layer and imports only the standard library.
  - **Analysis**: one BigQuery dataset (`BQ_DATASET`), external tables over parquet files of the v2 bucket only, nothing public. Aggregates of a query may be recorded, with the bytes it processed; rows of the competition data may not. A missing float value of the pipeline's parquet files is NaN, not NULL: a count of present values filters with `IS_NAN`. No notebook is committed, and never a notebook output.
- **No absolute path of this machine in a tracked file** (the user's rule of 2026-12-02): the repository is public. A document names a folder outside the repository by its path relative to the repository (the reference repository is `../hm_recsys_v2`), and nothing v2 writes to a tracked file holds a path of the user's home folder on this machine.
- **The reference repository** (the user's decision 1 of 2026-12-02). `../hm_recsys_v2`, a sibling folder of this repository on the user's machine, is an abandoned research copy of this project, forked from `v0.2`: code and tests for the recall channels R7–R12, a slice evaluator, a D-week recall evaluator, light and heavy feature tiers, a pre-ranker, DCNv2, and the tables of a pilot. It is a code source and a design reference only:
  - **read-only**: never run, modify or commit anything in it;
  - **none of its result tables** is copied into this repository or used to select anything; a document of this repository that mentions a pilot finding says that the pilot selected on V weeks and is design evidence only;
  - **where its protocol differs from `docs/proposal.md`** (the weekly-mean statistic, cross-fitting, COLD-MLP, R6 retraining), `docs/proposal.md` governs;
  - **code taken from it enters as v2 code under this repository's rules** (layering, tests, a poison-row test for anything that reads transactions), and the decision entry names the reference commit and the files taken.
- **R6 is not retrained in v2** (the user's decision 3 of 2026-12-02): v2 uses v1's base and chain models as they are (the base saw only purchases before D1; its settings were selected on D1–D4 in v1). v2 selects only R6's cutoff and its pool. A D week is predicted with the model v1's chain predicted it with (`configs/v2/recall_diagnosis.yaml`, `hmrec.recall_diagnosis.r6_models`), checked by sha256 before its weights are loaded.
- **Snapshot fields** (the user's decision 4 of 2026-12-02): `fn`, `active`, `club_member_status` and `fashion_news_frequency` of the customer table are values at export time. The feature tables v2 builds for its pre-ranker and ranker exclude them; R6 keeps the two it uses (`club_member_status`, `fashion_news_frequency`), a stated limit (`docs/proposal.md` §8); the v1 comparison keeps v1's 71 features unchanged.
- **The GPU profile of v2** (from v2-s1-m2; `docs/proposal.md` §4, §7.8; the user's decisions of 2026-12-02):
  - **Two builds of torch, one lock**: torch is the one package of the extras `cpu` and `gpu` of `pyproject.toml`, which exclude each other. `make setup` and the pipeline image install `--extra cpu`; only the GPU image (`TORCH_EXTRA=gpu`, built by the image workflow, pushed as `<image>-gpu`) has the CUDA build. Both pin the same torch version. The `gpu` extra also holds `rmm-cu13`, which implicit's GPU model imports (the user's decision of 2026-12-03, on the condition that it changes no locked version and leaves the `cpu` export unchanged), pinned to `26.2.*` with the `cuda-python` and `cuda-core` it brings (option A of 2026-12-03: implicit 0.7.3's CUDA extension does not load with rmm 26.10). Adding any other package to the GPU image needs the user's consent like any dependency (§3.4).
  - **The device**: `HMREC_V2_DEVICE` (`cpu`/`cuda`), read only by `hmrec.v2_runtime`; absent means `cpu` and nothing changes. `RUNTIME_COLUMNS` is not changed (the weekly pipeline's records keep their header); new v2 records add `DEVICE_COLUMNS`.
  - **The weekly pipeline of the v1 configuration stays as it is and runs on the CPU only**: its code, its lock files, its records. Every change for the GPU goes into v2 code paths; `v2-submit` refuses `scripts/weekly.py` on a GPU machine type.
  - **A GPU job** runs on a machine type with an accelerator (`configs/v2/runtime.yaml`), always with the GPU image and `HMREC_V2_DEVICE=cuda` (`v2-submit` sets both). At most `max_parallel_jobs` jobs of a machine type run at once (the region's quotas: 3 of `c4-highcpu-16`, 2 GPU jobs); on one state root, one job at a time, except week jobs that each write only their own week's files and tables. No Spot or preemptible machine.
  - **The device rule** decides each step (`docs/proposal.md` §4, `configs/v2/gpu_compute.yaml`): equivalence (recall within 1.0% at every cutoff of the channel's depth ladder) and cost. A model trained on a GPU is not bit-reproducible: its seed-to-seed difference is measured before any selection among such models, and the selection margin is at least that.
  - **Inputs on the local disk**: the v2 batch path copies its inputs from the mount to `local_inputs.folder` and checks each against its manifest (`hmrec.local_inputs`) before reading them; never read a mismatching copy.
  - **Vector scoring with top-k in v2 uses the torch path on the CPU** (`hmrec.gpu_compute.scoring`; the user's decision of 2026-12-03, from v2-s1-m2: the same lists as numpy in 0.65–0.75 of its time). The numpy path stays for the v1 configuration: the weekly pipeline, its code and its records. **The R5 fit stays on the CPU**: implicit 0.7.3's GPU model has no kernel for the T4 (`r5_fit_on_gpu: false`); nothing further is tried for it.
  - **The NVIDIA driver and the GPU image's libraries** (after the first smoke test, `docs/decisions.md` 2026-12-03): the job spec of a GPU job names the driver's folders (`LD_LIBRARY_PATH`, `NVIDIA_VISIBLE_DEVICES`, `NVIDIA_DRIVER_CAPABILITIES`; `driver` of `configs/v2/gpu_compute.yaml`), and the GPU image registers its wheels' library folders with the dynamic linker. The `gpu` extra holds `nvidia-curand` (cuRAND for implicit's CUDA extension; approved on 2026-12-03 on the conditions of `rmm-cu13`), and the GPU image alone installs `libquadmath0` at the pinned `libgomp1` version (torch's `libgfortran.so.5` needs it; approved on 2026-12-03). A new Python or OS package of the GPU image needs the user's approval first. **The GPU image's build fails if a shared library that torch's CUDA build, implicit's GPU extension or rmm links does not resolve** (`scripts/v2_gpu_image_check.py`; `ldd` follows their dependencies into the NVIDIA wheels), except the driver's own; never remove the check or widen its allowed prefixes to make a build pass.
  - **A v2 job's work runs once** (`hmrec.job_once`): `v2-submit` gives every job a key (`HMREC_V2_JOB_KEY`); the v2 batch entry points (`scripts/v2_gpu_smoke.py`, `v2_gpu_bench.py`, `v2_recall_generate.py`, `v2_recall_diagnosis.py`) run their work through `run_once`, which records its start and end in `{state}/jobs/`; a container started again in the same job exits at once and writes nothing. A step process gets no key (`without_job_key`). A new v2 batch entry point uses it too; v1 code does not.
- **The recall search of stage 2** (v2-s2-m0; `docs/proposal.md` §5.3; the user's decisions of 2026-12-03 in `docs/decisions.md`):
  - **R1-R6 keep v1's hyperparameters**; only their quotas, and R6's pool, are chosen again. R7-R11 are searched by the rule of decision 5 on D1-D4 over the grids of `configs/v2/recall_search.yaml`, which are committed before the first run and never extended after a result is seen; ablations select nothing.
  - **The states**: the kept state starts as a copy of `states/s1m1-d-recall` (`v2-copy-state`) and holds the frozen v1 files, R6's vectors, the deeper R1, the defaults and, after the evaluation, the selected configurations; every other configuration is written to a scratch state, which is deleted once its records are in `results/v2_s2_m0/`. Up to three week jobs run side by side on the kept state (`v2-submit --week`): each writes only its own week's files and tables (`search_generation_{fold}.csv`), which the rule of one job at a time per state root allows.
  - **The selected configurations** go to `configs/v2/recall_selected.yaml`; they are not a lock (the lock is written in v2-s2-m2).
- **A close-only tick** (`scripts/weekly.py --close-only`, v2 `eval` ticks only; `hmrec.weekly.driver`) runs C1–C4 and stops: it closes and evaluates the week before its anchor without opening its own week, so it reads none of that week's answers and publishes nothing. Its week's `tick.json` records the mode `close-only`, and the state takes no later tick of that week. It is how a run's last week is evaluated (V4 at T1's anchor) without reading the next week's labels; never use it to close a T week.
