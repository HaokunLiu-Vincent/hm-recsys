# Running the code

What can be run, what it needs, and how. One code tree holds both versions of the project, so most
of this page serves both. The instructions for v1 come from the old front page, which stays readable
[at the tag `v0.3`](https://github.com/HaokunLiu-Vincent/hm-recsys/blob/v0.3/README.md).

## 1. What runs, and what it needs

| With | You can run | Sections |
|---|---|---|
| a clone and [uv](https://docs.astral.sh/uv/), and Docker for section 5 | the linters and the tests; every document that a script writes; the searches of v2's pre-ranker and rankers, decided again from the result tables | 3 to 5 |
| the competition's files, and vectors of the articles' pictures and texts | v1's data preparation, and its five simple recall channels | 6, 7 |
| this project's private storage, which holds those files and what v1's weekly run starts from | v1's weekly run and its service, on a laptop | 6, 8 |
| that storage and a Google Cloud project | v2's stages, computed again from the inputs, and only after them its weekly run; both services and their alerts, in the cloud | 9 |

**What was tried for this page.** On 2026-12-28 `make setup` and every command of sections 3 and 4
ran in a fresh clone on a Mac, without the data, and ended without an error. ci does what section 5
does, on every push. Nothing of sections 6 to 9 was run again: v1's commands there are those of its
own runs in November 2026.

## 2. Install

The code was written on macOS on Apple silicon, and v1 was run there. On another system use the
container image (section 5), which is what ci tests.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), for example:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Make the environment, `.venv`. uv takes the version of Python from `.python-version`, downloads
   that Python if it is missing, and installs the exact versions of `uv.lock`:

   ```bash
   make setup
   ```

3. Install the OpenMP runtime that LightGBM needs. Its package holds none, and on macOS it loads
   Homebrew's:

   ```bash
   brew install libomp
   ```

   `uv.lock` does not pin this one, so `brew upgrade` can change it without any change in this
   repository. **v1's locked ranker was made with libomp 22.1.4, and on a Mac it refuses to run with
   another version.** `brew list --versions libomp` shows yours.

Do not install anything into `.venv` by hand. A new package comes in through `uv add`, after
agreement ([`AGENTS.md`](../AGENTS.md), §3.4 and §8).

## 3. Check the code

```bash
make lint                  # ruff (format and lint) and pyright
make test-fast             # the unit tests, in parts side by side
make test                  # the unit and the integration tests, one after another
make format                # format the code
make orchestration-check   # lint and compile the definition of v2's weekly run, without the cloud
make install-hooks         # once per clone, before a commit: tests that keep private names out
```

- **The tests need no data.** Their rows are made up (`tests/fixtures/`).
- **They run on two sides that never share a process.** torch brings an OpenMP runtime of its own,
  and two of them in one process abort, hang or crash. So the code of the LightGBM rankers never
  imports torch, and `tests/suite_sides.py` says on which side a test file runs.

## 4. Without the data

### The documents

The final report, the design, the front page and the map of the code are written by scripts, from
the committed result tables, the configs and the code itself.

```bash
make setup-tools    # a second environment, .venv-tools: matplotlib, MLflow and DVC
make report         # the final report, the design, the front page, and their figures
make report-check   # draw every figure again and compare it with the committed file
make code-map       # the map of the code
make report-word ARGS="--into <folder>"   # the Word version of the report; needs pandoc
```

- **To change one of them**, change its source text or its config, never the file itself.
  [The index](README.md) names both for each document.
- **`make report-check` holds on the machine that drew the committed figures.** On another one
  (Linux, x86-64) the same content came out with some other pixels, and the command then ends with
  an error.
- **pandoc** comes from Homebrew (`brew install pandoc`; the committed Word file was made with
  3.15). Without `ARGS`, the command replaces the committed Word file and its record.

### The searches, decided again

The searches of v2's pre-ranker and rankers can be decided again from the result tables. These
scripts go through each search with the code that decided at the time, and print its comparisons and
what the rule said:

```bash
# the pre-ranker, the LightGBM ranker, DCNv2, and the last runs before the lock
uv run python scripts/v2_prerank_search_status.py --records results/v2_s3_m1
uv run python scripts/v2_rank_search_status.py --records results/v2_s4_m1
uv run python scripts/v2_rank_dcn_search_status.py --records results/v2_s4_m2
uv run python scripts/v2_rank_final_status.py --records results/v2_s4_m3 --m2 results/v2_s4_m2
# are the files that the lock of the rankers was written from still the same?
uv run python scripts/v2_rank_lock.py check
# v1's final evaluation, from its tables: only on a Mac with libomp 22.1.4 (section 2)
uv run python scripts/m8_final_eval.py --stage report
```

- **They show what the rule decided.** A few settings were then chosen by a person.
  [The report lists them](v2/final_report_v2.md#2-the-problem-and-the-protocol).
- **They use the names of the work.** `S2-f1` is the LightGBM ranker that is served, `C-combined`
  the DCNv2 beside it. [The results, milestone by milestone](v2/milestone_results_v2.md) explain
  every name.

### The result tables in MLflow

```bash
make mlflow-sync    # copy result tables and run records into a store on this machine
make mlflow-check   # compare every value in the store with its source
make mlflow-ui      # look at it: http://127.0.0.1:5001, and Ctrl-C ends it
```

The store (`artifacts/mlflow/`, not in git) is a view. The result tables and the run records are
what counts, and nothing reads the store to decide anything. It can be deleted and made again.

## 5. The container image

The same code in a Linux image. It is built only from a clean, committed tree, carries its commit,
and holds no data. It needs Docker.

```bash
make image-build   # build hmrec:dev from HEAD
make image-info    # its commit, libraries, OpenMP runtimes, CPUs and memory
make image-lint    # make lint, inside it
make image-test    # make test, inside it
# two weekly updates of v1's neural model on made-up rows, compared bit by bit
make image-r6-repeatability ARGS="--setting implemented --rows 8192"
```

ci (`.github/workflows/ci.yml`) builds it for linux/amd64 on every push and every pull request, and
runs the linters and both sides of the tests inside it. A result computed in a container is not
bit-identical to a laptop's. [v1's MLOps design](v1/mlops_v1.md), §8.3, says how it is accepted.

**The build fails on purpose once Debian has replaced the pinned version of `libgomp1`.** Another
version can change the last digits of a result, so the pin is changed by hand, in a commit of its
own. [`Dockerfile`](../Dockerfile) says how. With another version, v1's locked ranker refuses to run
in the container, until somebody has accepted it.

## 6. The data

**The competition's data are not in this repository, and they may not be passed on.** git ignores
`data/`, which looks like this:

```
data/
├── raw/                         # the competition's files
│   ├── articles.csv
│   ├── customers.csv
│   ├── transactions_train.csv
│   └── sample_submission.csv    # no step reads it
├── processed/                   # made by scripts/m0_preprocess.py, except these two folders:
│   ├── image_features/
│   │   ├── image_embeddings.npy           float32 [105100, 512], every row of length 1
│   │   └── image_article_ids.parquet      embedding_row -> article_id
│   └── text_features/
│       ├── text_embeddings.npy            float32 [105542, 384], every row of length 1
│       └── text_article_ids.parquet       embedding_row -> article_id
└── bootstrap/                   # what v1's weekly run starts from (section 8)
```

`configs/base.yaml` says where the two roots lie (`paths.data_root`, `paths.artifacts_root`), and
the code of the system takes its paths from `src/hmrec/paths.py`.

### From Kaggle

Download the files from
[the competition](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations),
under its rules.

**The two folders of vectors do not come with them.** They hold one vector for each article's
picture (CLIP ViT-B/32) and one for its description (all-MiniLM-L6-v2). They were made outside this
project, no code here makes them, and the data preparation stops without them. Vectors of your own
must have the form above, and the results will then differ from the recorded ones.

### From the project's storage

With access to the project's private bucket, [DVC](https://dvc.org) brings the raw files, the
prepared data and v1's starting state. git holds four small pointer files and
`configs/data_manifest.json`, which lists every file with its size and its hash. The bucket's name
is not in this repository: who gives you access gives you the name.

```bash
make setup-tools                         # DVC, in the second environment
gcloud auth application-default login    # or act as the service account that you were given
make dvc ARGS="remote add --local storage gs://<bucket>/dvc"   # kept in a file that git ignores
make dvc ARGS="pull data/processed data/bootstrap artifacts/features/category_codes.json"
make data-verify ARGS="--only data/processed data/bootstrap artifacts/features/category_codes.json"
```

Without names, `pull` brings everything, about 6 GB. The download is charged to the bucket's
project, so take only what you need.

## 7. v1 from the raw files

**v1's report has [the whole sequence of commands](v1/final_report_v1.md#83-commands), and the time
and memory that each stage took.** From the raw files, today's code goes this far:

```bash
uv run python scripts/m0_preprocess.py       # data/raw/ -> data/processed/
uv run python scripts/m0_build_queries.py    # who buys in each week, and what
# a locked channel for one week, its score compared with the recorded one
uv run python scripts/m5_verify_locks.py --channel r1_popularity
# the candidates of that channel for a later week
uv run python scripts/m6_generate_candidates.py --fold F1 --channel r1_popularity
```

The last two take `r2_repurchase`, `r3_sibling`, `r4_itemcf` and `r5_wals` in the same way. The
first of them asks for exactly the recorded score, and in a Linux container `r5_wals` came out
slightly different.

- **It stops at the neural channel, `r6_twotower`.** v1's lock names its two model files by their
  hash, and neither is in this repository. The features need the candidates of all channels, and the
  ranker needs the features.
  - The base model can be trained again (`scripts/m3_build_twotower_data.py`, then
    `scripts/m3_twotower_base.py`), but the new file is never the old one: it also holds how long
    the training took. So the lock refuses it.
  - The other, an update of it, was made by `scripts/m2_recall_hpo.py`. Here that script skips it,
    because its result already stands in `results/d_phase.csv`.
- **To do v1 over with models and locks of your own**, start from the tag `m8-run-v1`, with empty
  `results/` and `artifacts/`. Write the lock files yourself: those at the tag name v1's models, and
  no script writes them.
- **They treat existing files in different ways.** `m0_preprocess.py` writes its tables in
  `data/processed/` anew each time, over those that are there. `m0_build_queries.py` stops if its
  files exist, and so does `m5_verify_locks.py`, unless it gets `--run-name <name>`.
  `m6_generate_candidates.py` skips what exists.
- **The last two append rows to tables in `results/`.** Those tables are the record of November
  2026, so keep new rows out of a commit.
- **v1's evaluations on its test weeks were made once**, and the scripts refuse to make them again.

## 8. v1's weekly run and its service, on a laptop

**One command runs one week.** It closes the week before its first day and opens the week that
begins with it: it takes in the purchases, measures last week's lists, updates the neural model,
trains the ranker, scores and publishes. The date is its only clock.
[v1's MLOps design](v1/mlops_v1.md), §6, describes each step.

It needs the prepared data, the starting state and the table of category codes from the project's
storage (section 6), and Docker with at least 6 CPUs and 14 GiB of memory. The nine runs below left
27 GB in `artifacts/pipeline/`.

```bash
make image-build    # once, from a clean, committed tree
# one week, for the customers who buy in it
caffeinate -i make image-weekly ARGS="--anchor 2020-07-29 --mode eval"
# one week, for every customer, in groups
caffeinate -i make image-weekly ARGS="--anchor 2020-09-23 --mode serve"
```

- **The order is fixed.** A run refuses to start before the run of the week before has ended: eight
  `eval` runs, from 2020-07-29 to 2020-09-16, then the `serve` run. On the laptop an `eval` run took
  about a quarter of an hour, and the `serve` run about an hour and a half
  (`results/m12_replay/steps.csv`).
- **A run stops at the first step or check that fails, and says why.** The same command goes on from
  there and skips what is finished.
- **Its state is `artifacts/pipeline/`.** It also appends rows to `results/m12_replay/`, which is
  the record of the runs of November 2026: keep new rows out of a commit.
- **The runs from 2020-08-26 on read the purchases of the test weeks**: to know who buys, to measure
  the lists, and to train later rankers. Nothing may be chosen by what they show
  ([`AGENTS.md`](../AGENTS.md), §3.2).
- On a Mac with libomp 22.1.4 (section 2), `make weekly` does the same without a container. It
  refuses code that is not committed.

**The service** computes nothing. It looks a customer up in the lists that the state's pointer
names, and gives a customer whom it does not know the popular articles of that week.

```bash
make serve                                            # on this machine; Ctrl-C ends it
curl http://127.0.0.1:8080/healthz                    # from another terminal
curl http://127.0.0.1:8080/v1/recommendations/<customer id>
make rollback ARGS="--to previous"                    # back to the lists before
make rollback ARGS="--to next"                        # and forward again
make service-image-build && make service-image-run    # the same service in its own container
```

A rollback to lists that do not exist, were never published or fail their hash is refused, and the
pointer stays where it is. So is one from code that is not committed. Each rollback adds a row to
`results/m12_replay/pointer_moves.csv`.

## 9. In the cloud

v2's stages and its weekly run are jobs on Google Cloud, and they have run nowhere else.

- **v2's weekly run cannot simply be started again.** A new state begins with files of two stages
  (`bootstrap` in [`configs/v2/tick.yaml`](../configs/v2/tick.yaml)), and those were deleted in the
  clean-up of 25 and 26 December 2026. The stages have to be computed again first, from the inputs,
  which are still there.
- **The run also reads one small table of the ranking stage**,
  `states/s4m1-lgb/results/search_parts_S2-f1.csv` in the bucket. The clean-up had overlooked it: it
  was deleted on 25 December, found on 28 December by an independent reading, and brought back the
  same day, within the seven days for which the bucket keeps a deleted file.
- **What the run reads outside its own state**, and what of it is still there, is
  [`results/v2_s7_m4/what_a_run_reads.csv`](../results/v2_s7_m4/what_a_run_reads.csv).
- **v1's state in the cloud is the record of its nine runs.** Start no run in it, and leave its
  scheduler paused.

| What | Where it is described |
|---|---|
| setting up a project: its names, accounts and roles, and the images | [`infra/README.md`](../infra/README.md), sections 1 to 4 |
| v1's weekly run as a Cloud Run job, its scheduler, its service, a rollback and a deployment | the same, sections 5 and 6 |
| the environment of v2 and its jobs | the same, section 8 |
| v2's weekly run: how it works | [the design of v2](v2/proposal_v2.md#8-the-weekly-run) |
| v2's weekly run: how it is operated, and what to do when an alert arrives | [the runbook](v2/mlops_v2.md#127-the-runbook-m4) |
| what can no longer be done since the clean-up, and what it would take | [the clean-up](v2/mlops_v2.md#136-the-clean-up-v2-s7-m0) |

The names of the cloud project are in no file of this repository. `infra/env.example` shows which
ones are needed.

## 10. v1's milestones and their scripts

v2's scripts, and the first line of every script, are in [the map of the code](code_map.md).

| Milestone | What | Main scripts |
|---|---|---|
| M0 | the raw files become tables with small ids; who buys in each week | `scripts/m0_preprocess.py`, `scripts/m0_build_queries.py` |
| M1 | the metrics and the five simple channels | the unit tests |
| M2 | the search of the five simple channels | `scripts/m2_recall_hpo.py` |
| M3 | the two-tower model | `scripts/m3_build_twotower_data.py`, `scripts/m3_twotower_base.py` |
| M4 | the union of the six channels | `scripts/m4_union_check.py` |
| M5 | the locks of recall, `configs/locks/` (tag `lock-channels-v1`) | `scripts/m5_verify_locks.py` |
| M6 | candidates and features, week by week | `scripts/m6_run_folds.py`, `scripts/m6_build_features.py` |
| M7 | the search of the ranker | `scripts/m7_speed_test.py`, `scripts/m7_ranker_hpo.py` |
| M8 | the one evaluation on the test weeks | `scripts/m8_final_eval.py` |
| M9 | DeepFM as another ranker | `scripts/m9_deepfm_study.py`, `scripts/m9_lgb_comparison.py`, `scripts/m9_t_eval.py` |
| M10 | the container image and ci | `make image-build`, `scripts/m10_calibrate.py` |
| M11 | versions of the data, the starting state, MLflow | `scripts/m11_data_manifest.py`, `scripts/m11_bootstrap_state.py`, `scripts/m11_mlflow.py` |
| M12 | the weekly run and its replay over nine weeks | `scripts/weekly.py`, `scripts/m12_replay_compare.py` |
| M13 | the weekly run on Cloud Run | `infra/setup.sh`, `infra/operate.sh`, `scripts/m13_record_execution.py` |
| M14 | the service, rollback, alerts, deployment by tag | `scripts/m14_serving_set.py`, `scripts/m14_rollback.py`, `scripts/m14_probe_service.py` |
| M15 | the close of v1 | [its report](v1/final_report_v1.md), section 11 |
