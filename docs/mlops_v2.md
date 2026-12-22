# MLOps for v2 (stage 6): the design

**Status**: v2-s6-m0, 2026-12-17. **Phase 1 was approved by the advisor's review on 2026-12-17**; the answers to the eight questions are in §21 and in `docs/decisions.md` ("v2-s6-m0: phase 1 approved"). **Phase 2, the trial of the orchestrator, ran on 2026-12-17** (§17.6; `docs/final_report.md` §10.1): every point of §17.3 held, and the design needs no change. **v2-s6-m1's phase 1 built the tick** (2026-12-18, `docs/decisions.md`, "v2-s6-m1: phase 1 built"), with five points where building it showed the design wrong or missing. **The advisor's review of 2026-12-18 agreed all five as built** (`docs/decisions.md`, "v2-s6-m1: phase 1 approved"), and this document states each of them as built: the work state of an attempt (§6.1), the bootstrap's wide tables (§6.2), training and scoring as separate tasks (§4.2), the LightGBM-alone order's folder (§10), no publish in a close-only tick (§4.2), and o7-decide's plan default (§10). **v2-s6-m1's phase 2 ran on 2026-12-18** (`docs/final_report.md` §10.2): every rule of §14.1 held. It added, by the user's decisions of 2026-12-18, the supersede command (§6.3) and rule 8, one writer per object (§2, §6.6). **v2-s6-m2's phase 1 built full-customer mode, the releases' commands, the service, retention and the comparisons of §14.2** (2026-12-19, `docs/decisions.md`, 2026-12-19, "v2-s6-m2: phase 1 built"); its points that differ from this design were agreed as built and are stated where they apply. **v2-s6-m2's phase 2 ran both full-customer ticks** (2026-12-18 to 2026-12-22; `docs/final_report.md` §10.3): every comparison of §14.2 passed, two by rules corrected after a result, and v2's service answers from the published release. **v2-s6-m3 is finished** (2026-12-22): its phase 1 built the tick's fixes, the score sources' monitoring (§12.4) and the measurement of R12's repeats (§12.5) (`docs/decisions.md`, 2026-12-22, "v2-s6-m3: phase 1 built"). The advisor's review approved it on 2026-12-22 with four additions, built before its first job, so that m4 changes no code of the tick ("v2-s6-m3: phase 1 approved"): an alert line of its own for a score source (§12.4), every alert kind with the place that writes it (§12.6), what this code can do with a state of m2 (§8.4), a killed task's own traces (§6.3), the degraded path as it can run (§10), and what the drills need (§15). **v2-s6-m3's phase 2 ran on 2026-12-22** (`docs/final_report.md` §10.4): every rule of §14.3 held, R12's update runs under torch's deterministic algorithms from its final images on (§12.5), and the score sources' limits are in force (§12.4). m4 holds the alert policies, the nine drills and the close of stage 6. The user's decisions and the rules of stage 6 are recorded in `docs/decisions.md` (2026-12-17, "v2-s6-m0 starts"). Where this document and `docs/proposal.md` differ, `docs/proposal.md` governs the system and this document governs how the system runs.

Every number here comes from a result table or a decisions entry. A derived number says how it was derived. A threshold without a formal source says so.

Contents:

1. Purpose and scope
2. The rules of stage 6
3. The architecture
4. The tick
5. The two modes
6. State and resuming
7. Closing a full-customer week
8. The release
9. The pointer: publishing, rollback, withdrawal, and the chains' recovery
10. The degraded release
11. The service of v2
12. Monitoring and the publish checks
13. Retention
14. The acceptance of m1, m2 and m3
15. The nine drills
16. What is designed and not built
17. The trial of the orchestrator
18. The proposed change of `infra/setup.sh`
19. The packages to approve
20. The cost plan of stage 6
21. Questions for the advisor, and the answers
22. The configs this design names

---

## 1. Purpose and scope

Stage 6 runs v2's locked system as a weekly pipeline in the cloud. Each week it publishes a set of predictions (a release) that a service answers from, and it closes the week before against what customers bought. v1 did the same for v1's system in its stage 3 (`docs/v1/mlops.md`). Stage 6 reuses v1's ideas where they hold and changes what v2 needs:

- **More than one machine.** v1 ran a tick as one Cloud Run job on one machine. A v2 tick needs CPU machines (`c4-highcpu-16`) and the GPU profile (`n1-standard-8` with a T4), and about 48 tasks, 36 of them over 18 shards. So v2 needs an orchestrator: **Vertex AI Pipelines** (the user's decision 1).
- **Several models.** A v2 tick trains or updates seven models: R5's weekly fit, R6's and R12's chains, the pre-ranker, and two ranker arms. A **release manifest** binds the models of one week, so that a release is published, rolled back or withdrawn as a whole.
- **Two ranker arms.** The lock serves the blend of S2-f1 and C (`configs/v2/rank.lock.yaml`, `serve: blend`) and names the LightGBM arm alone as its alternative (`alternative: serve: lightgbm`). When the DCNv2 arm fails, the alternative is published and marked **degraded**.

**Nothing of the system changes.** No lock, feature or model setting is touched. Every value of the system comes from the functions of stages 2–5, called by import, as stage 5's full-customer run (v2-s5-m2, `hmrec.kaggle`) and its buyers path (v2-s5-m0, `hmrec.final_test`) already call them. New code moves files, checks them, records them and decides what to publish. It computes no candidate, feature, score or metric of its own.

**The milestones** (the user's task of 2026-12-17; the old m3 was split into m3 and m4 by the user's decision 1 of 2026-12-22):

| Milestone | What it does |
|---|---|
| m0 | This design, the rules fixed before any tick, the trial of the orchestrator (§17) |
| m1 | The tick as a pipeline, rehearsed in buyers mode on T4 (§14.1) |
| m2 | The two full-customer ticks of the replay (anchors 2020-09-16 and 2020-09-23, started by the scheduler), the releases, publishing, the service, the retention of the pipeline's own state (§14.2) |
| m3 | The tick's fixes (§4.4, §6.3, §6.6, §7), the monitoring of the score sources (§12.4), R12's reproducibility (§12.5), the smoke again (§14.3) |
| m4 | The alert policies, the nine drills (§15), the lists of old states and images (§13.3, §13.4), the close |

## 2. The rules of stage 6

These hold for every milestone of stage 6 (the user's task of 2026-12-17; `docs/decisions.md`):

1. **Nothing of the system changes**: no lock, feature or model setting. The pipeline calls the functions of stages 2–5. No value of the system is computed by new code.
2. **Frozen states are read, never written.** The pipeline has a state root of its own, and every drill a state of its own.
3. **The anchor is the only clock.** No task asks the real date. The scheduler only starts a run; the run takes its anchor from the state (§6.4).
4. **The monitoring rules and the publish checks are committed before the first tick** (`configs/v2/tick_monitoring.yaml`, §12) and are not changed after a result.
5. **T is open.** T4's labels are read again only to close T4 inside the pipeline, through a door of stage 6's own, each read recorded first (§4.2). Those numbers verify the pipeline; they are not a new evaluation. Nothing is submitted to Kaggle.
6. **`infra/setup.sh` is changed only as a proposal in m0** (§18). The advisor reads it and the user runs it. Every new resource, API, account and role is listed, with the least privilege that works.
7. **Every new package is listed for the user's approval before it is installed** (§19).
8. **No two tasks that can run at the same time ever write the same object** (the user's rule of 2026-12-18). What many tasks report is a file per writer, read by listing. §6.6 checks the tick against it.
9. **A comparison of one float value computed along two paths uses the project's float tolerance, not "exact"**, unless the two paths share every input and every call (the advisor's rule of 2026-12-22, from the check of §7). The tolerance is `1.0e-6 × max(1, |the value|)` (`configs/v2/kaggle.yaml`, `rehearsal.tolerance`).
10. **A table in the mounted bucket is written in one write, never row by row** (the user's rule of 2026-12-22; §6.6).
11. **Nothing is deleted before the end of the project**: no state, no image, no retention deletion (the user's decision 3 of 2026-12-22). m3 and m4 list; the user decides everything once, at the end.

The rules of v2 jobs still hold for every task of a pipeline:

- the image by its digest;
- a named machine type;
- an explicit time limit (at most 8 hours);
- no automatic retry and no restart;
- standard machines, no Spot;
- the runtime account of v2 jobs;
- labels that name the milestone and the state;
- records relative to the state, never a mount path.

`AGENTS.md` §13 lists them in full.

## 3. The architecture

```mermaid
flowchart LR
    subgraph Laptop
        G["git checkout"]
        ORC["orchestration/ project<br/>(KFP SDK, own lock)"]
        ML["MLflow view (local)"]
    end
    subgraph GH["GitHub"]
        CI["ci: lint, tests in the image"]
        IMG["image workflow on image-* tags<br/>pipeline image, GPU image"]
    end
    subgraph GCP["Google Cloud, one region"]
        AR["Artifact Registry"]
        SCH["Vertex AI schedule"]
        PIPE["Vertex AI pipeline run<br/>(as the pipeline account)"]
        TASK["tasks = Vertex AI custom jobs<br/>(as the runtime account of v2 jobs)"]
        subgraph B2["v2 bucket"]
            IN["inputs/ (read-only)"]
            FROZ["states/ of stages 2-5 (read-only)"]
            ST["states/s6… (the pipeline's state)"]
            PR["pipelines/ (the orchestrator's root)"]
        end
        SVC["Cloud Run service of v2"]
        LOG["Cloud Logging, Monitoring"]
    end
    G --> CI
    G --> IMG --> AR
    ORC -- "compiled spec, REST, operator token" --> PIPE
    SCH --> PIPE
    PIPE --> TASK
    AR --> TASK
    IN --> TASK
    FROZ --> TASK
    TASK --> ST
    PIPE --> PR
    ST --> SVC
    TASK --> LOG
    SVC --> LOG
    ST -- "records downloaded" --> ML
```

| Component | Choice | Why |
|---|---|---|
| Orchestrator | Vertex AI Pipelines, defined with the Kubeflow Pipelines SDK v2 (the user's decision 1) | Dependencies, a parallel loop with a limit, conditions, a run's view and a schedule, without a server of our own. The trial (§17) tests each feature the design needs before m1 builds on it |
| A task | A Vertex AI custom job, created from a container component by `create_custom_training_job_from_component` of Google Cloud Pipeline Components | Its parameters are the machine type, the accelerator, the boot disk, the time limit (`timeout`, default `604800s`), `restart_job_on_worker_restart` (default `False`), the service account, the labels and the environment (the package's reference for 2.23.1). A plain component cannot name a machine type: Vertex picks "the closest match" to its CPU and memory request (the Vertex AI documentation's page on machine types for pipeline steps). The comparisons of v2 need the named machine types of every record |
| Trigger | A Vertex AI schedule (`projects.locations.schedules`: cron, start and end time, the most concurrent runs) | Starts a run of the same compiled spec. It needs no Cloud Scheduler job, no new API, and nothing of v1's demo |
| State | A state root of its own in the v2 bucket, mounted at `/gcs/` in every task | As every v2 job since v2-s1-m0. Write-once outputs and records are the project's own (§6) |
| The orchestrator's own files | `gs://<v2 bucket>/pipelines/<state name>/`, the pipeline root | Vertex writes its task outputs and metadata there. They are not the project's records (§6.5) |
| Images | The pipeline image and the GPU image of one commit, from the image workflow (tag `image-*`), by digest | As every v2 job. A pipeline's compiled spec names both digests |
| Service | A Cloud Run service of v2's own (the user's decision 3), its own runtime account, the state read-only | v1's demo (its state, job, service and scheduler job) is not touched |
| Run tracking | The existing local MLflow view, from downloaded records (the user's decision 4) | v2's ticks and releases join it (§16.1) |

**Cost of the orchestrator itself**: "a run execution fee of $0.03 per Pipeline Run", and the machines of the components "at the same rate as for Managed Training" (Vertex AI pricing page, read on 2026-12-17). The bill of v2-s5-m4 charged the C4 machines under the SKU "Vertex AI: Training/Pipelines on C4 Instance Core/RAM in Iowa", so the pipeline's tasks are billed under the SKUs the computed cost already checked (`docs/final_report.md` §9, Table 5).

**Submitting a run.** No `gcloud` command creates a pipeline job. The run page of the documentation shows only the console and the Python SDK. The schedules API is a REST method (`POST https://<region>-aiplatform.googleapis.com/v1/projects/<project>/locations/<region>/schedules`). So `infra/operate.sh` does two things:

1. It compiles the spec on the laptop, in the `orchestration/` project (§19), into a temporary file outside the repository. The spec holds image URIs, which hold the project's id.
2. It sends the spec to the REST API with an access token of the operator, which its function `g` gives (`g auth print-access-token`).

Every cloud action still goes through `g`, impersonating the operator. **Agreed by the advisor (§21, answer 7), on two conditions:**

- **The operator's token is never printed, logged or written to a file.** It is handed to `curl` on its standard input as a config line (`--config -`), so it appears neither in a command line nor in a file. The same holds for every other command of `infra/operate.sh` that calls an API with the token (`memory` was changed to it, and the command `token`, which printed one and which nothing used, was removed; `docs/decisions.md`, 2026-12-17).
- **The compiled pipeline stays outside the repository.** It is written into a temporary folder outside it and removed after the call; a record holds only its sha256.

## 4. The tick

### 4.1 Two halves

A **tick** at anchor `a` predicts the week `[a, a + 6]`. Like v1's tick (`docs/v1/mlops.md` §6.1), it has two halves:

- **The close half**: the week before, `[a − 7, a − 1]`. Its purchases now exist. The close evaluates the release published for that week, builds that week's training samples from the rows the open half kept (§7), and continues R6's and R12's chains by one locked update on that week's purchases.
- **The open half**: the week `a`. It fits R5 once at `a`, trains the pre-ranker and both ranker arms on the four weeks before `a` (the locks' training rule), runs the shards (candidates, the pre-ranking table at depth 800, the top-300 panel, the wide table, both arms' scores, the blend and the Top-12s), and publishes.

**The first tick of a state has nothing to close.** Its close half starts from a bootstrap state, as v1's V1 tick did (§6.2). In the replay (the user's decision 2), the first tick is T4 (anchor 2020-09-16) and the second is the Kaggle week K (anchor 2020-09-23), which closes T4.

### 4.2 The tasks

Every task is one custom job. Inside it, its steps run each in their own process, as in every stage-5 part (m0's rule: torch and LightGBM never share a process). The task names are those of `configs/v2/tick.yaml`. The machines are the two of `configs/v2/runtime.yaml`: "CPU" is `c4-highcpu-16` with the thread setting `all`; "GPU" is `n1-standard-8` with one T4.

| Task | Half | Machine | Inputs | Outputs | The check that stops it |
|---|---|---|---|---|---|
| `guard` | — | CPU | the state: the pointer, the releases, the attempts | the tick's anchor, week, attempt and mode; the list of shards still to run (§6.3) | the week before is not published (and this is not the first tick); another attempt of this state has not ended; a lock's or a frozen config's sha256 differs from `configs/v2/tick.yaml`; the image digests differ from the run's; the anchor is past the replay's last anchor (then the run ends with "nothing to do") |
| `c1-ingest` | close | CPU | `inputs/data/processed/` | the tick's own transactions file, every row with `t_dat < a`, and its manifest (§4.5) | the new week's row count is outside 50%–200% of the mean of the 4 weeks before; the new week has no purchase on its first or last day (v1's input check, §12); a row on or after `a` |
| `c2-evaluate` | close | CPU | the published release of the closed week; that week's label sets through stage 6's door | the closed week's channel recalls, union recall, the panel's recall at 300, MAP@12 of every order (blend, LightGBM, DCNv2, pre-ranker, RRF), the hit value; the labelled monitoring rows | the release's files differ from its manifest; the query list of the release is not the one the purchases give (buyers mode) |
| `c3-samples` | close | CPU | the closed week's kept shard rows (§7); its label sets through the door | the closed week's pre-ranker samples and ranker samples, by the locks' sampling (seed 42, 40 negatives) | a buyer of the week is missing from the kept rows; the samples' columns differ from the columns configs |
| `c4-chain-r6`, `c4-chain-r12` | close | GPU | the parent checkpoint (§9.4); the closed week's purchases (recorded first, `CHAIN_ROWS_PURPOSE`) | one locked update each: the checkpoint after the closed week, with its parent | the parent's sha256 differs from its record; the update's rows are not that week's; a non-finite loss |
| `o1-base` | open | CPU | the customer map (full-customer) or the frozen buyers list (buyers); the tick's transactions | the query list, the shards table, R5's one fit at `a` with every customer's factors | the shards do not partition the query list |
| `o2-prerank` | open | CPU | the pre-ranker samples of the 4 weeks before `a` | the pre-ranker of `a` by `configs/v2/prerank.lock.yaml` | a window's samples differ from their record |
| `o3-lgb` | open | CPU | the ranker samples of the window | S2-f1 (1,000 trees, read at the lock's 600) | as above; the lock's checks of `hmrec.ranker.v2_entry` |
| `o4-dcn` | open | GPU | the same samples | C, seed 42 (3 epochs at the rate 0.0005) | a non-finite loss (stops the task; the tick goes on degraded, §10) |
| `o4-ready` (m3) | open | CPU | the state | `yes` if C of the week is there, else `no` (§10) | — (it runs even when `o4-dcn` failed) |
| `o5-shard` (one per shard) | open | CPU | the chains' new checkpoints; R5's fit; the three models | the shard's candidates (the six channels of `configs/v2/recall.lock.yaml` at their quotas), table at depth 800, panel, wide table, LightGBM scores at 600 trees | every existing check of stages 2–5's steps (schemas, the panel's 300 rows a query, the columns configs) |
| `o6-dcn` (one per shard; only if `o4-ready` says `yes`) | open | GPU | the shard's panel and wide table; C | the shard's DCNv2 scores, the blend's and the LightGBM arm's Top-12 | as `o4-dcn` |
| `o7-decide` | open | CPU | the state | `blend`, `lightgbm` (degraded) or `stop` (§10) | — (it runs even when a DCNv2 task failed, §10) |
| `o8-publish` | open | CPU | everything of the attempt | the release manifest, the serving form, the same-week monitoring rows, the pointer | every publish check that stops (§12.2) |

**As built in v2-s6-m1, agreed on 2026-12-18** (`docs/decisions.md`, "v2-s6-m1: phase 1 built", points 3 and 5):

- **A model is trained by its own task, and a shard is scored by another.** `o3-lgb` trains S2-f1 with stage 5's training function and commits the model; `o5-shard`'s score step calls stage 5's `commit_target`, which finds the model committed and only scores. `o4-dcn` trains C and keeps its `model.pt`; `o6-dcn` scores its shard with that saved model, as v2-s5-m2 scored K's shards (stage 5's `commit_target` of DCNv2 would train C again when the shard's scores are missing).
- **`o5-shard` runs its steps kind by kind**, each step in its own process: the candidates (part C's steps), the pre-ranking week (stage 4's steps), the panel, the wide table, the LightGBM scores, the LightGBM-alone order. A step whose record exists is skipped by the step itself, so a rerun of a failed `o5-shard` skips its finished steps.
- **A close-only tick has no `o8-publish`.** `guard` runs its close tasks only (`opens: no`); the tick is done when every close task has its record. `c3-samples` is on the torch side (stage 3's week module, as v2-s5-m2's samples module was).

**Stage 6's door to T4's labels** (designed; built in m1): `hmrec.eval.s6_close_labels`. It refuses every week but T4, and every caller but the close tasks `c2-evaluate` and `c3-samples` of a stage-6 tick whose anchor is 2020-09-23. It records each read first, in `label_access_{task}.csv` of the tick's state, with a purpose of its own. It imports no metric. The open half of a buyers-mode tick reads no label: its buyers are a frozen list read as a file (§5). **Since 2026-12-22 the door is open for v2-s6-m3 only** (the user's decision 6 of that day): for the two close tasks and `c3-check`, on the states of m3's smoke and nowhere else, and for one read by `c3-check` on each check state. m1's and m2's jobs are refused. guard, too, refuses a job whose milestone is not its state's (`configs/v2/tick.yaml`, `states`).

### 4.3 The dependency graph

```mermaid
flowchart TD
    guard --> c1[c1-ingest]
    c1 --> c2[c2-evaluate]
    c1 --> c3[c3-samples]
    c1 --> r6[c4-chain-r6]
    c1 --> r12[c4-chain-r12]
    c1 --> o1[o1-base]
    c3 --> o2[o2-prerank]
    c3 --> o3[o3-lgb]
    c3 --> o4[o4-dcn]
    o4 -- "runs even after a failure" --> rd[o4-ready]
    subgraph loop["loop over the shards still to run, parallelism 4"]
        sh[o5-shard] --> dc[o6-dcn]
    end
    o1 --> sh
    o2 --> sh
    o3 --> sh
    r6 --> sh
    r12 --> sh
    rd -- "only if yes" --> dc
    loop -- "runs even after a failure" --> dec[o7-decide]
    c2 --> pub
    dec --> pub[o8-publish]
```

- `c2-evaluate` does not hold up the open half. The publish waits for it, so that a release's record holds the closed week's numbers.
- **The loop's parallelism is 3.** One iteration is a shard and its DCNv2 task. The region's quota for custom training is 48 C4 CPUs, so 3 jobs of `c4-highcpu-16` (`configs/v2/runtime.yaml`). Whether a fourth CPU job waits for the quota or fails is one of the trial's questions (§17.3). If it waits, a parallelism of 4 keeps three CPU jobs and one GPU job busy and shortens the loop. **The probe of v2-s6-m1 answered it: the fourth waits** (`JOB_STATE_QUEUED` while three ran, then it ran; `docs/decisions.md`, 2026-12-18, "the probe's answer"), **so the loop's parallelism is 4.**
- On the first tick, the close tasks start, find nothing to close in the bootstrap state, record that, and end.
- **`o4-ready` was added in m3** (§10). kfp lets a loop wait, as a whole, for every task outside it that a task inside it depends on. As m1 and m2 compiled the graph, `o6-dcn` depended on `o4-dcn`, so a failed `o4-dcn` would have stopped every shard, the LightGBM arm included. The loop now waits for `o4-ready`, which always answers.
- **As built in m2** (`docs/decisions.md`, 2026-12-19, "v2-s6-m2: phase 1 built", point 2): `c2-evaluate` runs after `c3-samples`, in both modes, because in full-customer mode it evaluates the closed week on the buyers' view `c3-samples` moves from the shards (§7).
- **As run in m1**: kfp starts the open half's condition group only when every close task that a task inside it depends on has ended (the chains for o5-shard, `c3-samples` for the trainings, `c2-evaluate` for the publish), so `o1-base` starts after the whole close half although it depends on `c1-ingest` alone. In the T4 tick it started 5 minutes after `c1-ingest` ended (`docs/final_report.md` §10.2).

### 4.4 How many tasks, how long, how much

The size of a full-customer tick, derived from the jobs of the Kaggle week (`results/v2_s5_m2/jobs.csv`). That run is the same work, run as 44 separate jobs:

| Item | From the records | For one tick (derived) |
|---|---|---|
| Tasks | 44 jobs (K's base, two chains, T4's samples, the three trainings, 18 shards, 18 DCNv2 scorings, the files) | **48**: the 44, with the files job replaced by `o8-publish`, plus `guard`, `c1-ingest`, `c2-evaluate` and `o7-decide` |
| A shard (CPU) | 10.1–12.1 minutes, mean 11.5 (18 jobs) | |
| A shard's DCNv2 (GPU) | 3.0–3.5 minutes, mean 3.4 (18 jobs) | |
| The trainings | S2-f1 8.6, C 5.0 (GPU), the pre-ranker 1.5 minutes | |
| A job's start (created to running) | median 44 s on the CPU, 166 s on the GPU, at most 620 s (the 50 jobs of m2) | |
| Wall clock | 2 h 30 min, 15:44:55 to 18:15:19 UTC on 2026-12-13, with submissions by hand and one stop of 12 minutes for K01's plan check | **about 2 h 20 min** with parallelism 3; **about 1 h 50 min** with 4 if a job waits for the quota |
| Computed cost | 4.0151 USD for the 44 jobs | **about 4.15 USD**: 4.0151, plus about 0.10 for the four added small tasks (2 CPU minutes each), plus the run's fee of 0.03 |

How the wall clock is derived:

- Every task waits for the one before it, except that the shard loop overlaps the trainings it does not need.
- One iteration of the loop takes 0.7 + 11.5 + 2.8 + 3.4 = 18.4 minutes (CPU start, shard, GPU start, DCNv2).
- Six waves of three iterations take 110 minutes.
- Before the loop: guard 1.5, c1-ingest 2, c3-samples 3 and o3-lgb 9.3 minutes. After it: o7-decide 1.5 and o8-publish 12.8 minutes (the files job's 12.1 plus a start).
- The total is about 140 minutes.
- With parallelism 4, if the fourth CPU job waits for the quota, three CPU jobs stay busy while the GPU tasks overlap them: six waves of 12.2 minutes (start and shard), and the last DCNv2 task's 6.2 minutes. The loop takes about 79 minutes, and the total about 110.

**Measured in m2** (`docs/final_report.md` §10.3): the full-customer T4 tick took 2 h 9 min and 4.14 USD, and the K tick's resumed run, which skipped the finished tasks of its close half, 2 h 21 min and 4.08 USD. The cost is the plan's. The time is not: machines came up to 10 minutes late, and the fourth job of a wave waited up to 22 minutes behind the quota. **`c3-samples` did not fit its limit of 60 minutes at full size**: it moved T4's buyers out of 79.14 GB of shard files, read twice through the mount (`results/v2_s6_m3/move_rates_m2_k.csv`). m3 reads every file once, 8 at a time (§7), and the limit becomes 3 times a time measured at full size (§14.3). m3 also adds one short CPU task a tick, `o4-ready`: 49 tasks, about 0.013 USD more, and no wall clock, because it runs beside the shards.

A buyers-mode tick (§5) has one shard. From stage 5 m0's T4 week (`results/v2_s5_m0/jobs.csv`):

- the week's steps: candidates 4.0, week 4.0, wide table 4.0, S2-f1 10.1 and C 7.1 minutes;
- with the small tasks, about 14 tasks, about 45 minutes, and **about 0.7 USD** (derived).

### 4.5 The clock, by construction

As in v1 (`docs/v1/mlops.md` §6.3), the anchor is enforced by what a task can read, not only by the as-of filters:

- **`c1-ingest` writes the tick's own transactions file**: every purchase line with `t_dat < a`, in the original row order, with its sha256 in a manifest of the tick's inputs. The manifest names the tick's transactions file, and the `configs/data_manifest.json` entries of every other input.
- **Every later task reads its inputs through that manifest.** The v2 batch path copies its inputs to the local disk and checks each against a manifest (`hmrec.local_inputs`). A tick gives it the tick's manifest instead of the data manifest, so a task cannot read a purchase on or after `a`. The as-of filters of `hmrec.data.asof` still run on top, unchanged.
- **Two readers of later data exist, both by design.** The close's label door reads the closed week's label sets (before `a`, so inside the tick's file). The buyers list of a buyers-mode tick is a frozen file of stage 5 (§5).

Building this view is the one new piece of plumbing m1 needs before the first task runs. The risk is that a reader of stages 2–5 opens `transactions.parquet` by a path that does not go through the manifest. m1's poison-row test covers it: a row on the anchor is added to the inputs, and every task's output must be unchanged.

## 5. The two modes

| Mode | Customers | Purpose | A tick (derived, §4.4) |
|---|---|---|---|
| **full-customer** | All 1,371,980 customers of the customer map, in 18 shards of 76,222 (the last 76,206), as v2-s5-m2 cut them | What production runs. Its release is what the service answers from | about 48 tasks, 2 h 20 min, 4.15 USD |
| **buyers** | Only the customers who bought in the predicted week | Rehearsal only. It makes a tick comparable, query by query, with the frozen buyers-mode records of stage 5 (§14.1) | about 14 tasks, 45 minutes, 0.7 USD |

- **A buyers-mode tick knows who will buy**, which no real system can know (v1's `eval` mode, `docs/v1/mlops.md` §6.2). Its buyers are **read as a file**: stage 5 m0's frozen query list of the week. That is how v2-s5-m2's rehearsal read T4's buyers, and it reads no label.
- **A buyers-mode release is never published to the service** and is never a rollback target of a full-customer state. Its state holds `rehearsal` in place of `published`.
- **A customer's predictions depend on the other customers of the run only in the last float step of R12's vectors** (corrected on 2026-12-22; this line said "do not depend" before). R12 encodes customers in batches, so a customer's vector can differ in its last float32 step with the batch's other rows. v2-s5-m2's rehearsal saw no difference for T4's 7,698 buyers in two shards (`docs/final_report.md` §7.3). m2's check of §7 compared all 68,984 buyers of T4 on the two paths, from the same checkpoint: `seq_dot` differs in 775 of the table's 53,070,198 rows, 262 of the wide table's 20,695,200 and 8 of the pre-ranker's samples' 2,916,257, all of 2 buyers, by at most 1.19e-7, one float32 step at these values. The cause is R12's user vectors: of T4's 63,412 warm buyers, the vectors of exactly those 2 differ, in 140 of 8,116,736 elements, by at most 5.96e-8, while the checkpoint and every item vector are equal (`acceptance_full-check7.csv`). Every other value of the two paths was equal, the panel of 300 included (§7).
- **A week keeps the mode of its first attempt**, as in v1. A state is created for one mode (`configs/v2/tick.yaml`, `states`).

## 6. State and resuming

### 6.1 The layout of the pipeline's state

```
states/<state>/
  bootstrap/                          copied once from frozen states, each file checked by sha256 (§6.2)
  weeks/<anchor>/a<n>/<task>/...      the outputs of attempt n of the tick at <anchor>
  weeks/<anchor>/a<n>/<task>/task.json   the task's record, written LAST: an output is complete iff it is there
  weeks/<anchor>/a<n>/.staging/<task>/   a task's files while it runs
  weeks/<anchor>/a<n>/.failed/<task>.<k>/   a failed try of a task, kept, never reused
  releases/<release id>/manifest.json     written once (§8)
  releases/<release id>/withdrawn.json    written once, only if the release is withdrawn (§9.3)
  pointer/current.json                    replaced only by o8-publish, rollback and withdrawal (§9)
  results/                                the tables: ticks, tasks, monitoring, pointer moves, label access, checks
```

A **release id** is `<anchor>-a<n>`, for example `2020-09-23-a1`.

**As built in v2-s6-m1, agreed on 2026-12-18** (`docs/decisions.md`, "v2-s6-m1: phase 1 built", point 1): stage 5's code runs only on a state root that lies directly in `states/`, so an attempt's outputs are not in `weeks/<anchor>/a<n>/` of the pipeline's state but in a WORK STATE next to it, `states/<pipeline>-<yyyymmdd>-a<n>`, in stage 5's layout; the pipeline's state keeps the pointer, the releases, the attempts (`weeks/<anchor>/a<n>/attempt.json`), the task records (`weeks/<anchor>/a<n>/<unit>/task.json`), the failed tries (`.failed/`) and the tables. **A task's row is a file of its own** (`results/tasks/<anchor>-a<n>.<try key>.<status>.csv`): tasks on different machines that appended to one table through the bucket's mount failed with "Stale file handle" (`docs/decisions.md`, 2026-12-18, "attempt 2 failed on the shared tasks table"), so no table of the pipeline's state is appended by two tasks that can run side by side. The bootstrap is `states/<pipeline>-boot` (`hmrec.tick_v2.layout`).

**Added in m3**: every try also writes a start record, `weeks/<anchor>/a<n>/.started/<unit>.<try key>.json`, before its work, so that a try the platform killed leaves a trace (§6.3).

### 6.2 The bootstrap state

The first tick starts from the state at the end of T3, as stage 5 m0 left it, copied once into `bootstrap/`:

- the chains' checkpoints that predict T4: `chains/r6/T3/T3.pt` and `chains/r12/T3/T3.pt` of `states/s5m0-test`;
- the pre-ranker and ranker samples of V4, T1, T2 and T3 (T4's window): V4's from `states/s4m0-ranking`, T1–T3's from `states/s5m0-test`;
- the monitoring history: the rows of the result tables where a quantity was recorded with the definition §12 uses (§12.3).

Each file is copied, never moved, and compared with its record before the copy, as `data/bootstrap/` was built in v1's M11. The frozen states are read, never written (rule 2).

**As built in v2-s6-m1, agreed on 2026-12-18** (`docs/decisions.md`, "v2-s6-m1: phase 1 built", point 2): the rankers' training reads the window's WIDE TABLES as well as its samples (a ranker sample is a key into the wide table), so the bootstrap also copies the wide tables of V4, T1, T2 and T3: 6.54 GiB of about 7.4 GiB. A buyers-mode state's bootstrap also holds the rehearsal inputs (stage 5 m0's T4 query list and R5 fit). The copy is one job of its own before the first tick (`scripts/v2_tick.py --bootstrap`); guard refuses a tick until the bootstrap's record exists. The monitoring history is read from the repository's result tables (`configs/v2/tick_monitoring.yaml`, `history_sources`), not copied.

**Added in m3**: T3's R6 and R12 vectors, R5 factors and R4 neighbour lists (298 MB), which the first tick's update signals compare T4's with (§12.4). No prediction reads them.

### 6.3 What the orchestrator does, and what the project's state does

| Concern | The orchestrator (Vertex AI Pipelines) | The project's state |
|---|---|---|
| Order and parallelism | The dependency graph, the loop and its parallelism, the conditions | — |
| Starting a task | A custom job with the named machine, image digest, account, time limit and labels | — |
| Whether a task's work is done | **Not used.** Execution caching is on by default ("If the enable caching argument is not specified, execution caching is used"); every run is submitted with `enable_caching=False` | **Decides.** A task whose record `task.json` exists is finished; the task starts, sees it, records "skipped" and ends |
| Which shards run | The loop over a list it is given | `guard` gives the list of shards whose `o6-dcn` record is missing, so a finished shard costs no job on a rerun |
| Retries | **None.** No task calls `set_retry` (retries apply only when it is called); `restart_job_on_worker_restart=False`. Whether a task's custom job can also set `disableRetries`, as `v2-submit` does, is a question of the trial (§17.3) | A container started again in the same task exits at once (`hmrec.job_once`, with the key `<pipeline run>-<task>-<shard>`) |
| A failure | The run ends `FAILED`. With the failure policy "slow" (the default), tasks that do not depend on the failed one finish | The failed try's staging folder is moved to `.failed/`, kept and never reused |
| Resuming | — (no "retry only the failed tasks" was found in the documentation) | **A new run of the same tick**, by hand or by the next scheduled run. `guard` finds the same anchor (its week is not published) and the same attempt; finished tasks skip |
| The anchor | Never: no schedule time or run time is read | `guard` takes it from the state, like v1's `--next` (§9.2) |
| One tick at a time | The schedule's most concurrent runs is 1 | `guard` refuses while another attempt of the state has not ended; `v2-pipeline-submit` refuses while a run with the state's label has not ended |
| A week skipped | — | `guard` refuses a tick whose week before is not published (or is withdrawn, §9.3) |

**A failed attempt.** A failed task leaves the attempt open: its finished tasks stay finished. **An attempt is closed only by its publish, by a refused publish (§12.2), or by withdrawal.** A refused publish or a withdrawal makes the next tick of that week attempt `n + 1`, which starts from nothing of attempt `n`.

**A killed try** (m3; `hmrec.tick_v2.stop_signal`, `.tries`). A task that raises writes its alert line, its failed record and its row. A task the platform stops, at its time limit for example, wrote nothing: in m2's K tick `c3-samples` was cancelled, and the state held no sign that the try had been made. Two things changed:

- **A unit that the platform asks to stop writes the same three, with the status `killed`**, the alert line first and flushed. It is a best effort: Vertex AI does not document that it sends SIGTERM before it kills (31 s passed between the limit and the end of m2's `c3-samples`). A container's first process gets a SIGTERM only if it has a handler for it, and Python would run a handler only after the call it is in returns, which for polars, torch or LightGBM can be minutes. So the signal wakes a thread of its own, which writes and ends the process. Tested on the laptop inside a call that releases Python's lock; whether it works on Vertex AI, drill 8 shows. `guard`, `o4-ready` and `o7-decide` are not watched: they hold no work.
- **Every try writes a start record before its work**, so a try that left nothing is found.

The next run's `guard` completes what is missing. `guard` runs alone at the start of a run, so a start without an end is a try that no longer runs. Before it plans, `guard` gives every such try of the tick's anchor its end: a row `done` or `failed` if the try had written its record and only the row is missing; otherwise a failed record with the status `killed` and a row `killed` (its seconds are not known). Nothing the try had committed is touched. `guard` writes no alert line for such a try, because it is found only when somebody has already started the next run. The run's own ERROR entry exists without the task's help, and m4's policy rests on it (§12.6, §16.1).

**Superseding an attempt** (added to the design on 2026-12-18, the user's decision; `docs/decisions.md`, "v2-s6-m1: the supersede command"). An attempt is continued only with the code it was opened with (guard; consistency check 1, §8.3), so a fix of the tick's code leaves an open attempt that nothing can close. The supersede command closes it:

- `scripts/v2_tick.py --supersede <anchor> --attempt <n> --reason "..."`, a recorded job (`infra/operate.sh v2-submit` on the pipeline state; `hmrec.tick_v2.supersede`). **Each use is a person's decision**, like a withdrawal.
- It writes `weeks/<anchor>/a<n>/superseded.json` once: the reason, the commit (and image digests) that opened the attempt, the commit (and image digest) of the job that supersedes it, the time, and the units the attempt had finished. It writes one row of the state's `results/monitoring.csv` (signal `attempt_superseded`).
- **It refuses** an attempt that does not exist, an attempt that has published (**a release is withdrawn, never superseded**, §9.3), an attempt that is closed already, and an empty reason.
- **It changes and deletes nothing else.** The attempt's records and its work state stay as the record of what happened; retention (§13.1) treats them like any other closed attempt's.
- **guard treats a superseded attempt as closed**, and the tick of its anchor as not done: the next run opens attempt `n + 1` from nothing (a work state of its own). **No output of a superseded attempt is ever reused**: the comparisons of §14.1 skip it too.

### 6.4 The anchor of a run

`guard` computes the anchor from the state alone, as v1's `next_tick_anchor` does after M14:

- **Nothing published** (only the bootstrap): the first anchor of the state (`configs/v2/tick.yaml`, `replay.anchors`).
- **Otherwise**: one week after the latest release that is published (or degraded) and not withdrawn. This holds whatever the pointer shows, so a rollback does not change which tick is next (§9.2).
- **The replay's last anchor is published**: the run ends with "nothing to do" and writes nothing.

### 6.5 The pipeline root

Vertex writes its own files (task outputs, metadata) below `gs://<v2 bucket>/pipelines/<state name>/`. They are the orchestrator's, not the project's records: no record of the project points into them, and no task reads them. Their retention is in §13.

### 6.6 One writer per object (rule 8 of §2), checked

**The rule** (the user's, 2026-12-18, after attempt 2 of m1's T4 tick failed on one shared table): **no two tasks that can run at the same time ever write the same object. What many tasks report is a file per writer, read by listing.** A task reaches the bucket through its mount, which rewrites a whole object on every write; two machines that write one object can fail ("Stale file handle") or lose a write. A table with more than one writer is allowed only where the pipeline's order, or the rule of one run per state, makes the writers sequential.

**What can run at the same time** (`orchestration/tick.py`):

- after `c1-ingest`: `c2-evaluate`, `c3-samples`, `c4-chain-r6`, `c4-chain-r12` and `o1-base`;
- after `c3-samples`: `o2-prerank`, `o3-lgb` and `o4-dcn`, beside whatever of the above still runs;
- the loop: up to `loop.parallelism` items (4), each `o5-shard` then `o6-dcn` of one shard, so the `o6-dcn` of one shard runs beside the `o5-shard` of another;
- `o7-decide` after every `o6-dcn`; `o8-publish` after `o7-decide` and `c2-evaluate`.

**What each writes, checked on paper for both modes on 2026-12-18** (the code of `c68bf58`):

| Object | Its writers | Why no two at once |
|---|---|---|
| `weeks/<anchor>/a<n>/<unit>/task.json` | the unit's task | one per unit; a loop item's unit names its shard (`o5-shard-k01`) |
| `weeks/<anchor>/a<n>/.started/<unit>.<try key>.json` (m3) | the try | one per try, before its work |
| `weeks/<anchor>/a<n>/.failed/<unit>.<try key>.json` | the try that failed or was stopped; for a killed try that wrote none, the next run's `guard` (m3) | one per try; `guard` runs alone, after the killed try's run has ended |
| `results/tasks/<anchor>-a<n>.<try key>.<status>.csv` | the try; for a killed try, `guard` (m3) | one per try (from `c68bf58`; `results/tasks.csv` holds attempts 1 and 2 of m1's T4 tick and is not written again) |
| `jobs/<key>` (`hmrec.job_once`) | the task's container | one per task's key |
| `results/ticks.csv` | `guard` | one `guard` per run, one run per state at a time |
| `results/monitoring.csv` | `c2-evaluate`, `o8-publish`, the supersede job | `o8-publish` runs after `c2-evaluate`; a supersede is a person's job, run after the attempt's run has ended (`v2-submit` refuses it while a task's job of the state has not ended) |
| `pointer/current.json`, `releases/<id>/…` | `o8-publish`; rollback and withdrawal, a person's commands | one task; the commands run when no run of the state runs |
| the work state's `results/tick_values.csv` | `c2-evaluate` | written once |
| the work state's `results/label_access_<task>.csv`, `label_access_chain_<chain>.csv` | `c2-evaluate`, `c3-samples`, each chain | one per task or chain |
| the work state's `results/chain_<chain>.csv`, `final_test_files_<part>.csv`, `final_test_checks_<part>.csv` | one chain; the task of one part of stage 5's code (a chain, a trained model) | one per chain or part |
| a week's tables (`*_generation_<week>.csv`, `wide_stats_<week>.csv`), folders and their records (`<folder>.json`), step files and their records | the steps of one week | per week; **a shard is a week for stage 5's code**, so per shard |
| the models of `o2-prerank`, `o3-lgb` and `o4-dcn`; R5's fit and the query lists of `o1-base` | one task each | written before the loop, which only reads them |
| the Top-12 folders (`final_test/top12-<order>/<shard>`), the scores (`lgb_scores/<shard>`, `dcn_scores/<shard>`) | that shard's `o5-shard` or `o6-dcn` | per shard |
| the work state's `results/score_histograms_<shard>.csv` (m3, §12.4) | that shard's `o5-shard` | per shard; `o8-publish` reads them after the loop |

**As built in m2** (`docs/decisions.md`, 2026-12-19, "v2-s6-m2: phase 1 built"): `c3-samples` writes the closed week's buyers' view into its own tick's work state (one writer; `c2-evaluate` reads it after `c3-samples`); o8-publish writes the serving form `releases/<id>/serving/` once; a retention run writes its own table `results/retention_<anchor>.<run>.csv`; the exact check of §7 writes only its check state `<pipeline>-check` and `acceptance_check7.csv`; the rollback and the withdrawal write the pointer, `pointer_moves.csv` and `withdrawn.json`, as one job while no run of the state runs (point 10).

**As built in m3**: `o4-ready` writes nothing in the state, only the output the orchestrator reads. m3's measurements write only states of their own, and no two jobs write one state at the same time: the move's timing (`move_timing.csv`), the reading of m2's releases (`release_reading.csv`), the signals' history (`history_*.csv`), and C3's parts, where every variant has a state of its own (§12.5).

**A table in the mounted bucket is written in one write, never row by row** (rule 10 of §2): every append uploads the whole object again, about a second a row (`docs/final_report.md` §10.3). **m3 looked for every such write** in the 244 modules a task of m2's tick imports. Three loops appended row by row, and each is one write now (`hmrec.csv_records.append_rows`): the monitoring rows (207 in `o8-publish`, 16 in `c2-evaluate`), `c2-evaluate`'s 55 values and the release's checks. What is left appends one row for one step or event: the generation tables, the label reads, the pointer's moves, `ticks.csv`, a supersede, and a chain's table, which has one row a week and so one a tick.

**So the full-customer path of m2, 18 shards four at a time, adds no shared object**: everything a loop item writes names its shard. Two things m2 builds so that the "one run per state" in the table stays true:

1. **A run started by a schedule** is created by Vertex AI at its time, without the check of `infra/operate.sh` (`require_no_v2_work`) that refuses a hand run beside a run. While a schedule of the state can fire, nothing else is run on the state.
2. **`v2-submit`'s check sees a task's custom job, not a run between two tasks.** m2 makes `v2-submit` refuse a job on a state while a pipeline run of that state has not ended, so a supersede or a comparison can never meet a run's `guard` or `c2-evaluate`.

## 7. Closing a full-customer week

To close week `w` (the week before the anchor), the close half needs the training samples of `w`: the pre-ranker's samples come from the pre-ranking table at depth 800 of `w`'s buyers, and the ranker's samples from their wide table (the locks' sampling, `configs/v2/final_test.yaml` "the path of a week"). In buyers mode those tables hold only buyers. In full-customer mode they hold every customer, in 18 shards, and the buyers are known only after the week.

**The design:**

1. **The open half of week `w` keeps every shard's pre-ranking table and wide table until `w` is closed.** v1 removed a shard's features after scoring, because a Cloud Run job's local files used memory (`docs/v1/mlops.md` §8.4). A v2 task writes to the bucket, so keeping them is possible. They are the largest part of a week (§13.1).
2. **`c3-samples` of the next tick** reads `w`'s query list of buyers through the door (the customers with a purchase in `w`). From each shard's table and wide table it takes those buyers' rows, in the order of the buyers-mode table, with the query id the buyers mode gives a query (`query_id_base` of the week plus `customer_idx`). On those rows it calls the locks' sampling, unchanged.
3. **Only rows are moved.** No feature is computed again, so the samples' values are the shards' values.

**m2 tests that these samples equal the ones built in buyers mode** (the user's task). The comparison has to hold R5's fit fixed: a buyers-mode tick and a full-customer tick each fit R5 once, and two fits are not guaranteed to be bit-identical on Linux (`configs/v2/final_test.yaml`, `not_bit_comparable.r5`). So in m2:

- **Exact**: a check task builds T4's buyers-mode table and wide table from the full-customer T4 tick's own R5 factors and models, then its samples, and compares them with `c3-samples`' output of the K tick. They must be equal value for value, NaN equal to NaN. The four float-sum columns may differ within 1.0e-6 relative, as in every stage-5 comparison.
- **Against the frozen record**: the K tick's T4 samples against `samples-T4` of `states/s5m2-kaggle` (built from m0's T4 buyers-mode table). The share of equal rows is reported. R5's refit on the same machine type and thread count has reproduced its list before (the frozen list's pairs kept: 1.0000 on V4, `docs/final_report.md` §7.1), so equality is expected but not required here.

**As built in m2** (`docs/decisions.md`, 2026-12-19, "v2-s6-m2: phase 1 built", point 1): the buyers mode numbers a week's queries by their position among the week's buyers (the week's base plus the position, `configs/queries.yaml`), not by `customer_idx`. `c3-samples` takes the door's query list of buyers, checks that every buyer is in the shards, and MOVES the buyers' rows of every shard into its own work state as the closed week's buyers-mode folders (its query list, the six channels, the table, the panel, the wide table, every Top-12 of the release), in the buyers mode's parts (`hmrec.tick_v2.buyers_view`); m1's buyers-mode close then runs on that view unchanged. The draws are seeded by `(seed, query_id)`, so the samples are the buyers mode's. **The exact check is a job of its own** (`--compare check7`, point 7): on `states/<pipeline>-check` it builds T4 in buyers mode from the T4 tick's own R5 factors and models with m1's buyers-mode steps, then T4's samples, which read T4's label sets through stage 6's door as `c3-check` (m2 only, for the advisor's decision), and compares everything with the buyers' view value for value.

**The rule for `seq_dot` was corrected after the check's result** (the advisor's correction of 2026-12-22, the third of m2; `docs/decisions.md`, "v2-s6-m2: the rule of §7's check corrected"). "They must be equal value for value" above did not reuse the rule v2-s5-m2's rehearsal held for the same two paths. The rule is now: `seq_dot`, in the table, the wide table and the pre-ranker's samples, within `1.0e-6 × max(1, |the value|)`, NaN equal to NaN; every other value as before (exact, the four float sums within 1.0e-6). The three rows that failed under the first rule stay recorded as failed (`acceptance_check7.csv`). The corrected rule is judged by the part `full-check7` (`hmrec.tick_v2.compare_check7`) on the check's committed outputs, without a label read; it also compares R12's vectors of the two paths, to name the cause. **It passed** (job `777045972818591744`, 302 s): every row within its rule, the cause as §5 says.

**Changed in m3** (`docs/decisions.md`, 2026-12-22, "v2-s6-m3: phase 1 built"):

- **Every shard file is read once, 8 at a time** (`hmrec.tick_v2.read_once`; `configs/v2/tick.yaml`, `buyers_view.readers`). In m2's K tick the move took 59 min 34 s for 79.14 GB: every file was read twice, one after another, at 43 MB/s for the table and 47 MB/s for the wide table over the two readings (`results/v2_s6_m3/move_rates_m2_k.csv`). Now the bytes that are hashed are the bytes that are parsed, and the results arrive in the files' order, so the output is the same. The 8 has no source: a job has 13 CPUs.
- **The time limit of `c3-samples`** is 3 times its time at full size, rounded up to a minute: the move as part F of m3 measures it (§14.3), plus the 147.2 s the samples took in m2's resumed K tick, because part F reads no label and cannot draw them. The 3 is the advisor's correction of 2026-12-22 (the task had said 1.5), made before any measurement: a limit guards against a task that hangs, and the plan's worst case, 1.5 times, is what the cost flag is for. m2's config had the same ratio for this task, 60 minutes to a plan of 20. **Its planned minutes become the measured ones**, and the cost flag stays at 1.5 times them.
- **Measured on 2026-12-22** (part F; `results/v2_s6_m3/state_records/s6m3-move/results/move_timing.csv`): the move took **421.2 s**, against 3,574 s in m2's K tick, and every file of the 15 folders has the sha256 of the K tick's. The table's 36.27 GB came in 137.7 s with its writing (263 MB/s), the wide table's 29.13 GB in 95.5 s (305 MB/s). The true peak was 5.04 GB, against the line of 25 GB. So **the limit is 29 minutes** (it was 60) and the planned minutes are 9.5 (they were 20).
- **The check of §7 is judged by its corrected rule in its own part** (`check7`), which also compares R12's vectors of the two paths. The first rule's code is gone; its failed rows stay recorded.

**After the close.** Once `c3-samples` of the next tick has finished and its record exists, week `w`'s full tables are no longer read by the pipeline. Deleting them is retention's question (§13.1).

## 8. The release

### 8.1 The manifest

`o8-publish` writes `releases/<release id>/manifest.json` once, after every check of §8.3 and §12.2 passed. It names every file by its key relative to the state, or by its key below the bucket for a file of another state (the rule of 2026-12-09), each with its sha256.

| Field | What it holds |
|---|---|
| `release` | the id, the anchor, the week, the attempt, the mode |
| `state` | `published`, `degraded` or (buyers mode) `rehearsal`. `withdrawn` is not written here: it is a separate file (§9.3) |
| `ranker_served` | `blend` (the lock's `serve`) or `lightgbm` (the lock's `alternative`, degraded) |
| `code` | the commit; the digests of the pipeline image and the GPU image; the pipeline run's name |
| `locks` | the sha256 of `configs/v2/recall.lock.yaml`, `prerank.lock.yaml`, `rank.lock.yaml` |
| `feature_columns` | the sha256 of `configs/v2/preranking_columns.yaml` and `ranking_columns.yaml` |
| `training_windows` | for the pre-ranker, S2-f1 and C: the four weeks before the anchor, and each week's samples files with their sha256 |
| `r5` | the fit's anchor, the factors file and its sha256, the customers with factors |
| `chains.r6`, `chains.r12` | the checkpoint and its sha256; **its parent**: the release that holds the parent checkpoint (or `bootstrap`), the parent's key and sha256; the update's week, new rows and replay rows |
| `prerank` | the model and its sha256, the depth (800) |
| `lightgbm` | the model and its sha256, trained trees 1,000, read trees 600, seed 42 |
| `dcnv2` | the model and its sha256, seed 42, epochs 3, rate 0.0005; or, degraded, the failed task and the reason its process gave |
| `shards` | per shard: its name, first and last `customer_idx`, customers, and the sha256 of its Top-12 files and of its records |
| `predictions` | the served order's Top-12 files and the other arm's, with their sha256; the customers covered |
| `serving` | the serving form's folder and the sha256 of its record `serving.json` |
| `closed_week` | the week this tick closed, and the sha256 of `c2-evaluate`'s and `c3-samples`' records (or `none` on the first tick) |
| `monitoring` | the counts of flags and alerts raised by this tick (§12) |

**As built in v2-s6-m1, buyers mode** (`hmrec.tick_v2.publish.manifest_of`; the rehearsal's release `2020-09-16-a3`): the manifest holds `release`, `state`, `ranker_served`, `code`, `locks_and_configs` (the three locks, the two column files and the other frozen configs, 14 files by sha256), `training_window` (the four weeks), `r5`, `chains` (each checkpoint, its sha256, its start, its parent's sha256 and its update weeks), `models` (the pre-ranker's, S2-f1's and C's files), `shards`, `files` (every Top-12 and record file by sha256), `serving` (none in buyers mode) and `closed_week`. m2 adds what the table holds and a buyers-mode release does not: the shards' customer ranges, the training windows' sample files, the chains' parent release and rows, the serving form and the monitoring counts. **The manifest names no work state**: the work state of a release is named by its attempt's record `weeks/<anchor>/a<n>/attempt.json`, from which the next tick reads it (`hmrec.tick_v2.guard.release_work_state`; the K tick of m1 stopped reading it from the manifest).

**As built in m2** (`docs/decisions.md`, 2026-12-19, "v2-s6-m2: phase 1 built", points 5 and 11): a full-customer manifest holds every field of the table above; `serving` is `{"folder": "releases/<id>/serving", "record_sha256": …}`, relative to the pipeline state, where the service reads it; `chains.<chain>.parent_release` names the release of the parent (or `bootstrap`) and `update` its record; `training_windows` names each window week's samples by key and record sha256; `model_records` the models' records by sha256. A state whose releases are not served (the smoke) makes `rehearsal` releases.

### 8.2 The states of a release

| State | Set by | The service may answer from it | A rollback may target it |
|---|---|---|---|
| `published` | `o8-publish`, both arms present | yes | yes |
| `degraded` | `o8-publish`, the DCNv2 arm failed (§10) | yes; every answer says `ranker: lightgbm` | yes |
| `rehearsal` | `o8-publish` of a buyers-mode tick | no | no (only within its own rehearsal state, for a drill) |
| `withdrawn` | `scripts/v2_release.py withdraw` (§9.3) | no | no |

### 8.3 The consistency checks

`o8-publish` builds the manifest from the records of the attempt and **refuses the release if any of these fails**. A refused release is never published, the pointer is not moved, and the attempt is closed (§6.3):

1. **One tick**: every task record names this release's anchor and attempt, the same commit, and the same two image digests.
2. **One configuration**: the locks' and the columns configs' sha256 equal the files of that commit and `configs/v2/tick.yaml`'s.
3. **The chains**: each checkpoint's parent is the checkpoint of the latest release before this anchor that is not withdrawn (or the bootstrap's). Its update week is the week before the anchor, and the parent file's sha256 equals its record.
4. **R5**: the fit's anchor is the release's anchor, and every shard's record names the fit's factors sha256.
5. **The models**: the pre-ranker, S2-f1 and C each record the window of the four weeks before the anchor. Their samples' sha256 equal the samples files of the state, and every shard's records name these three models' sha256.
6. **The shards**: exactly the shards of the shards table. Their customers partition the query list (full-customer: the 1,371,980 of the customer map; buyers mode: the buyers list), without gap or overlap. Every Top-12 file's sha256 equals its record.
7. **The ranker**: `ranker_served` is `blend` iff every shard has DCNv2 scores from this release's C; otherwise it is `lightgbm`, and the DCNv2 failure is recorded.
8. **The serving form** was built from these Top-12 files: its record lists their sha256.
9. **The trace** (m3, §8.4): every shard's table and wide table name this release's R6 and R12 checkpoints and its one R5 fit, and the closed week's two sample folders name the previous release's.

Drill 4 (§15) makes check 5 fail on purpose.

**As built in m2** (`docs/decisions.md`, 2026-12-19, "v2-s6-m2: phase 1 built", point 11): check 4 holds because every shard's R5 rows name the sha256 of the fit's record; check 6 is `partition` (the shards' query lists, in order, are the week's); check 8 is `serving`: the form is built from the served Top-12 files and loaded with the service's own loader (`hmrec.serving_release`) before the manifest is written. A publish check `week_after` holds §9.1's rule. With the trace, a full-customer release has **14 checks** from m3 on (13 in m2).

### 8.4 From a feature to its checkpoint (m3)

`tt_dot`, `seq_dot`, `wals_dot` and `icf_pair_score` are computed from four folders of a week: R6's vectors, R12's vectors, R5's factors and R4's neighbour lists. Until m2 only the vectors' own records named the checkpoint they came from; a table and a samples folder named their run and nothing else. Now the record of each output carries the way back (`hmrec.ranking.trace`):

| Output | Its record names |
|---|---|
| the pre-ranking table | for each of the four folders, the sha256 of its record and of the model behind it (R6 and R12: the checkpoint; R5: the week's one fit; R4's lists have no model) |
| the wide table, and the two samples folders | the folder it was computed from, by the sha256 of its record, and that folder's sources |
| a table the close moved out of the shards (§7) | the models, by sha256, and the shards it was moved from (`moved_from`) |

The check `trace` of a release (`hmrec.tick_v2.release_trace`) then refuses a table left over from another checkpoint, or an R12 served from a wrong one, before the pointer moves (drill 9, §15). The weeks of the bootstrap have no trace, because they were made before m3: their samples are named by the manifest's training windows. **A state made by m2's code cannot be continued by m3's.** What m3's code can and cannot do with one (`states/s6m2-pipeline`, the smoke `states/s6m2-smoke`):

| It can | How this is known |
|---|---|
| load a release as the service does | `hmrec.serving_release` and `hmrec.serving_v2` have not changed since m2. The two manifests, the pointer and the two serving records of `results/v2_s6_m2/state_records` pass its checks in a unit test; one read-only job loads both releases from the bucket (§14.3) |
| roll back, roll forward and withdraw a release (`scripts/v2_release.py`) | the same test finds the targets of both directions; the job makes every check of a rollback to each release, the sha256 of its 618 files included |
| list what retention would delete; compare what is committed (the parts of §14.2 that read no label); show its ticks and releases in the MLflow view; read its shards (part F) | they only read records and files whose form did not change |

| It cannot | Why |
|---|---|
| run a tick on it | `guard` refuses a job whose milestone is not the state's |
| continue an attempt that m2's code opened | `guard` continues an attempt only with the commit and the images that opened it. (Both ticks of m2's two states are done, so none is open.) |
| publish a week that closes one of its weeks | the closed week's tables have no trace, so the check `trace` would refuse the release; and they have no histograms, so the new week's PSI would have no week before |
| read T4's labels for it | stage 6's door is open for m3's smoke states only |

So m4's drills start from copies of m3's smoke states, and only drill 5, which moves a pointer and runs no tick, from m2's releases.

## 9. The pointer: publishing, rollback, withdrawal, and the chains' recovery

### 9.1 Publishing

`pointer/current.json` names one release: its id, its state, and the sha256 of its manifest. It is replaced by exactly three writers:

- **`o8-publish`**, after the manifest is written;
- **`scripts/v2_release.py rollback`** (§9.2);
- **`scripts/v2_release.py withdraw`**, when the withdrawn release is the current one (§9.3).

Every move is a row of `results/pointer_moves.csv` in the state. The pointer is never edited by hand or with `gcloud storage`, as in v1.

**Publishing moves the pointer to the new release only if the new release is the next week after the latest published release**, so a week cannot be skipped.

### 9.2 Rollback and roll forward

**Rollback** (`scripts/v2_release.py rollback --to previous|next|<release id>`) moves the pointer to another release as a whole: every model, the predictions and the serving form of that release together. Like v1's (`docs/v1/mlops.md` §9.1), it is one execution where the state is mounted (a small CPU custom job; the operator submits it with `v2-submit`).

It refuses a target that:

- does not exist;
- is `rehearsal` or `withdrawn`;
- fails its manifest's sha256 or a file's sha256;
- has no serving form that loads with every check.

**Roll forward** is a rollback to a newer release.

**Which tick is next after a rollback**: the tick after the latest published (or degraded) release that is not withdrawn, whatever the pointer shows (§6.4). That tick closes its week by evaluating the release that was published for that week, not the older one that was served during the rollback. Its publish moves the pointer forward again.

### 9.3 Withdrawal

**Withdrawal** (`scripts/v2_release.py withdraw <release id> --reason "..."`) is for a release that should never have been published, for example one built from a wrong input. It does three things:

- it writes `releases/<id>/withdrawn.json` once: the reason, the time, the commit;
- if the release is the current one, it first rolls the pointer back to the latest earlier release that is published and not withdrawn;
- it changes nothing else. The release's files and manifest stay, and nothing is deleted.

A withdrawn release is never served and never a rollback target. **Its week is then unpublished for `guard`**, so the next run of the pipeline makes that week again as attempt `n + 1`.

**As built in m2** (`docs/decisions.md`, 2026-12-19, "v2-s6-m2: phase 1 built", point 8): `scripts/v2_release.py rollback --to …` and `withdraw <id> --reason …` (`hmrec.tick_v2.pointer`), each a recorded job on the pipeline state. The withdrawal of the only servable release is refused (a person decides). In a state whose releases are rehearsals (the smoke, a drill) a rollback may target a rehearsal release.

### 9.4 The chains' recovery (minimal; the user's decision of 2026-12-17 on point 5)

R6 and R12 are chains: the checkpoint after week `w` is the update of the checkpoint after week `w − 1`, on `w`'s purchases. Every other model of a release is trained again from samples each week. A withdrawn release whose chain update was wrong would therefore poison every later week, unless the next tick continues from an earlier checkpoint.

**Built (m2 built the code; m4 drills it):**

1. **The "withdrawn" mark** on a release (§9.3).
2. **The parent rule**: `c4-chain-r6` and `c4-chain-r12` take as parent the checkpoint of **the latest release before the tick's anchor that is not withdrawn** (or the bootstrap's). The manifest records the parent (§8.1), and consistency check 3 holds the rule.
3. **The withdrawn week's update is made again from that parent.** When the withdrawn release is the latest one, `guard` sends the next run to the same anchor as attempt `n + 1` (§9.3). Its close half updates each chain on the same week from the parent of rule 2: the checkpoint that predicted that week.

**Drill 7** (§15) withdraws the K release's update on T4 and makes it again from the checkpoint after T3. The result must equal the original checkpoint by the rule the chains' rehearsal used in v2-s5-m0 (`configs/v2/final_test.yaml`, `rehearsal.chains`):

- **exactly**: the parent's sha256 is the record's, and the update's new rows and replay rows equal the original update's;
- **R12**: `seq_dot` of the remade checkpoint's vectors against the original's on a reference panel: a Pearson correlation of at least 0.999, and a mean absolute difference of at most 1.0e-3 of the mean absolute value.

**R6's part of that rule cannot be applied as written.** It compares the recall at the lock's quota (1,350) of the week the checkpoint predicts. The checkpoint after T4 predicts the Kaggle week, which has no labels. **Agreed by the advisor (§21, answer 1): for a week without labels, R6 takes R12's label-free form on `tt_dot`** (a Pearson correlation of at least 0.999, a mean absolute difference of at most 1.0e-3 of the mean absolute value), and the recall part is reported as not applicable. **Also reported, for both chains:**

- bit equality of the remade checkpoint against the original (on Linux an R6 fine-tune runs with deterministic algorithms, `AGENTS.md` §12, so it may well hold);
- the share of customers whose R6 list (the lock's quota, in order) is identical.

**What drill 7 runs was built in m3**, because m4 changes no code of the tick: the pipeline `tick-chains` (`orchestration/tick.py`: `guard`, `c1-ingest` and the two chain tasks, the tick's own components; `infra/operate.sh` submits it only on a drill state), and the comparison `remade-chains` (`hmrec.tick_v2.compare_remade`), which applies the rule above to the remade checkpoints and the withdrawn release's, and checks that every file of the withdrawn release still has the sha256 of its manifest.

**Designed, not built: catching up more than one missed week.** If `k > 1` consecutive releases are withdrawn, `guard` sends the next run to the earliest withdrawn week, and the ticks are made again one after another. Each tick's close continues the chains from the previous tick's checkpoint, so `k` weeks need `k` full ticks: about 4.15 USD and 2 h 20 min each (§4.4). A faster path would update the chains over the `k` weeks first and then open only the latest week. It would need:

- the chains' updates without the rest of a tick (the close half alone, as v1's close-only tick);
- a rule for the samples of the skipped weeks, whose open halves were withdrawn and so kept no shard rows.

Neither is built.

## 10. The degraded release

**When**: the DCNv2 arm fails. That is `o4-dcn` failing, or any `o6-dcn` failing, by its process's exit or its checks (a non-finite loss or score, a wrong row count).

**What is published**: the lock's alternative, **the LightGBM arm alone, for every customer**. A release is never half blend and half LightGBM. Its state is `degraded`, and `ranker_served` is `lightgbm`.

**How**:

1. With the failure policy "slow", the shard tasks go on after a DCNv2 task fails. `o4-ready` runs after `o4-dcn` even when that failed or was stopped, and says whether C is there; `o6-dcn` runs only if it says `yes`. So if `o4-dcn` fails, no `o6-dcn` runs, and every shard still ends with its LightGBM scores and LightGBM Top-12. (`o4-ready` is m3's; see below.)
2. **`o7-decide` runs even when an upstream task failed** (KFP's `ignore_upstream_failure()` on the task). It reads the state, not the orchestrator's view:
   - if every shard has its LightGBM Top-12 and its DCNv2 scores, the answer is `blend`;
   - if every shard has its LightGBM Top-12 but some have no DCNv2 scores, the answer is `lightgbm`;
   - otherwise the answer is `stop`.
3. `o8-publish` runs under the condition "the answer is not `stop`". It publishes the order the answer names, writes the alert line `release_degraded` when it is `lightgbm` (§12), and records the failure in the manifest.
4. The pipeline run still ends `FAILED`, because a task failed. A degraded release is a release that needs a person's look.

**As built in v2-s6-m1, agreed on 2026-12-18** (`docs/decisions.md`, "v2-s6-m1: phase 1 built", point 4, and "Also found"):

- **The LightGBM-alone order has a folder of its own.** `o5-shard` writes it into `final_test/top12-lightgbm-alone/<shard>` with stage 4's `order_by_score` (float64 scores, as stage 5's writer). Stage 5's `write_week` writes the five orders together and refuses a folder that exists, so the LightGBM order cannot be written into its folder before `o6-dcn` writes the other four. `o7-decide` answers `lightgbm` when every shard has that folder, `blend` when every shard also has its DCNv2 scores and its blend Top-12.
- **`o7-decide`'s plan input has the default `""`.** `kfp` 2.18.3 gives `ignore_upstream_failure()` only to a task whose inputs from upstream tasks have a default. `o7-decide` runs inside `guard`'s conditions, so the plan is always set when it runs.

**Three gaps of this path, found and closed in m3** (`docs/decisions.md`, 2026-12-22, "v2-s6-m3: phase 1 approved"). No run of m1 or m2 had a DCNv2 failure, so none of them showed:

1. **A failed `o4-dcn` would have stopped every shard.** `o6-dcn` depended on `o4-dcn`, and kfp gives a dependency of a task inside a loop to the whole loop, so no `o5-shard` would have started and nothing could have been published. `o4-ready` stands between the two now.
2. **`o8-publish` would have failed if one shard had DCNv2 scores and no Top-12s** (an `o6-dcn` that failed between the two): its signals took a shard's scores as a sign that the arms' orders exist everywhere. A signal of the DCNv2 arm is written now only if every shard holds what it reads.
3. **The next tick could not have closed such a week**: `c3-samples` looked at one shard to decide which orders to move, and would have looked for them in the others. It moves the orders that every shard holds.

A test takes a made-up full-customer week through this path and closes it (`tests/unit/test_tick_v2_degraded.py`). The smoke runs the path where `o4-ready` says `yes`; drill 2 runs the other.

**If Vertex AI does not honour `ignore_upstream_failure()`** (the trial tests it, §17.3), the fallback is a second run of the same tick with the parameter `ranker=lightgbm`. A person decides it and the decision is recorded. That run's `o7-decide` returns `lightgbm` from the same state, and its `o8-publish` publishes the release as degraded.

**The next tick after a degraded release** closes it normally. `c2-evaluate` evaluates the LightGBM order that was served, and the blend's evaluation is recorded as not available. Drill 2 (§15) provokes it.

## 11. The service of v2

A Cloud Run service of v2's own (the user's decision 3). Its design follows v1's (`docs/v1/mlops.md` §9.1), with a v2 package and image:

| Item | Design |
|---|---|
| Code | `hmrec.serving_v2`: the standard library, numpy, FastAPI, `hmrec.serving_set` and `hmrec.structured_logs` only, like `hmrec.serving`. v1's `hmrec.serving` is not changed |
| Image | `Dockerfile.serving-v2` with an ignore file of its own (an allow-list), pinned like the pipeline image. It is built by the image workflow on an `image-*` tag and deployed by the operator from its digest. The deploy workflow (v1's) is not used, so a `deploy-*` or `v*` tag changes nothing of v2 |
| Answer | `GET /v2/recommendations/{customer_id}` returns `{"articles": [12 ids], "release": {"id", "anchor", "state"}, "ranker": "blend" or "lightgbm", "source": "ranker" or "fallback"}`. The ids are the dataset's original ids. `GET /v2/health` |
| Unknown customer | `source: fallback`. The 12 first articles of R1's list for the "age missing" bucket of the release's week, read from the tick's own R1 candidates (a query whose customer has no age), stored in the serving record, as v1 did. `ranker` is the release's |
| A new release | The service reads `pointer/current.json` at start, before it accepts a request, and then every 60 seconds. It loads the named release's serving form completely next to the old one and swaps it in. A form that fails to load leaves the old one in place and writes `prediction_set_load_failed`. With no release loaded it answers 503 |
| What it reads | The pipeline's state prefix, read-only, through a mount. Its runtime account may read objects of the stage-6 states only (§18) |
| Access | Authenticated calls only, minimum instances 0, a small maximum; no customer id in a log line of the service (v1's rules) |

**As built in m2** (`docs/decisions.md`, 2026-12-19, "v2-s6-m2: phase 1 built", point 6): `hmrec.serving_v2` loads a release with `hmrec.serving_release`, the loader o8-publish and the rollback use too, which refuses a withdrawn, a rehearsal and a mismatched release. Its image is `Dockerfile.serving-v2`, built by the image workflow on an `image-*` tag and deployed by `infra/operate.sh v2-create-service <digest>`; it mounts `states/s6m2-pipeline` read-only. `GET /v2/health` answers the release, its ranker, its customers and the image's commit. Phase 1 said that `infra/setup.sh` needs no change, because section 11 had created the service's account and its grants (§18, items 7 to 10). **That was wrong**: the first start (2026-12-21 UTC) was refused at the mount, for a permission the condition of item 8 does not cover (§18, item 11). After the user ran the grant, the service started from the same digest (2026-12-22, `docs/final_report.md` §10.3).

**The check of its answers, changed in m3** (the user's decision of 2026-12-22; `infra/operate.sh v2-ask`, `scripts/v2_service_check.py`). m2's check took 12.8 s a question, because every question read the address and a new token. Now both are read once a check and stay in the command's memory; the token and the URL go to curl on its standard input, and the token is never printed, logged, written to a file or put on a command line. On a first 401 one new token is read; a second 401, or a 403, stops the check. **No other failure is asked again**, so a drill counts every failed request. The download of the serving form has a limit of 300 s a try, which ends its whole process group, and up to 3 more tries; the check compares every file's sha256. The table of times gives the request rate, which drill 5 reports.

**Memory.** v1's full-customer set took 155 MB of files and 0.19 GiB of instance memory (`docs/v1/mlops.md` §9.1). A v2 serving form holds the same shape (1,371,980 × 12) and a few fields more. 1 GiB is planned, and the switch between two full-customer releases is measured in drill 5.

## 12. Monitoring and the publish checks

**Committed before the first tick** in `configs/v2/tick_monitoring.yaml` (rule 4), and never changed after a result. As in v1:

- **a flag** is a row of `monitoring.csv` and a line of the tick's record;
- **an alert** is also one structured log line with the field `hmrec_alert` (`hmrec.structured_logs`), which an alert policy matches (§12.6 lists every kind and what writes it);
- **no flag or alert changes a configuration.**

### 12.1 The signals

"The mean" is the mean over the 4 previous weeks of the same population. A rule with fewer than 4 such weeks records its value and raises nothing (v1's rule). Full-customer weeks and buyers-mode weeks are different populations, and never each other's history.

| Layer | Signal | Threshold | Raises | Source of the threshold |
|---|---|---|---|---|
| Same week | The new week's transaction rows (`c1-ingest`) | below 50% or above 200% of the mean | **alert** `input_check_failed`; the tick stops | `configs/m12_monitoring.yaml` (the user's decision of 2026-11-22, v1) |
| Same week | The new week's date range | no purchase on its first or its last day | **alert** `input_check_failed`; the tick stops | the same |
| Same week | A wide column's missing rate (`configs/v2/ranking_columns.yaml`, 73 columns) | moves by more than 5 percentage points against the mean | flag | the same (v1's feature rule) |
| Same week | A wide column's mean | changes by more than 50% relative | flag | the same |
| Same week | Candidates per query; each channel's rows per query | more than 25% from the mean | flag | the same (v1's output-signal rule) |
| Same week | The share of the Top-12s among the 100 most popular articles of the 7 days before the anchor; the distinct articles of the Top-12s | more than 25% from the mean | flag | the same |
| Same week | The share of new articles (first sold at most 28 days before the anchor) in the Top-12s; the share of customers without history | more than 25% from the mean | flag | **no source**: v1's 25% band applied to two signals of stage 5's label-free table (`configs/v2/kaggle.yaml`, `label_free_table`) |
| Same week | The two arms' agreement: the mean number of articles a customer's blend Top-12 and LightGBM Top-12 share | more than 25% from the mean | flag | **no source** (the same band) |
| Same week | The score means of the pre-ranker, S2-f1 and C | change by more than 50% relative | flag | **no source**: v1's feature-mean rule applied to scores |
| Same week | The score sources (m3, §12.4): an update's signals; the PSI of the four score columns | outside the limits of `configs/v2/score_source_limits.yaml` | flag and **alert** `score_source_flag` (a new kind) | the user's decision 5 of 2026-12-22; its 4 deviations have **no source** |
| Pipeline | A task fails, or a check stops the tick | — | **alert** `step_failed` | v1 (`docs/v1/mlops.md` §10) |
| Pipeline | The DCNv2 arm failed and the release is degraded | — | **alert** `release_degraded` (a new kind) | the user's design point g |
| Pipeline | A publish is refused (§12.2) | — | **alert** `publish_refused` (a new kind) | the user's design point i |
| Cost | A task's minutes | above the worst case of its plan (`configs/v2/tick.yaml`, `plan`) | flag | **no formal source**: the worst-case factors of stage 5's job plans (1.5 to 2 times the realistic minutes) |
| Cost | A tick's computed cost | above 1.5 times its realistic plan; above its worst case | flag; **alert** `tick_cost` (a new kind) above the worst case | **no formal source** (the same) |
| Cost | The billing budget | its thresholds | the budget's own email | the user's budget (not readable by the operator) |
| Serving | A release the service cannot load | — | **alert** `prediction_set_load_failed` | v1 |
| One week late | A channel's recall at its locked quota (the six of `configs/v2/recall.lock.yaml`) | more than 10% below the mean | flag | `configs/m12_monitoring.yaml` (v1's channel rule) |
| One week late | The union's recall at depth 800; the panel's recall at 300 | more than 10% below the mean | flag | **v1's channel rule applied to two v2 quantities**; v1's absolute floor (union recall 24%) belonged to v1's union and is not carried over |
| One week late | The strength of each score source (m3, §12.4) | more than 10% below the mean | flag | v1's channel rule (the user's decision 5 of 2026-12-22) |
| One week late | MAP@12 of the served order not above the RRF order's | — | flag | v1 (`ranker_must_beat_rrf`) |
| One week late | MAP@12 of the blend not above the LightGBM arm's (published releases only) | — | flag | **the lock's rule** (the blend serves because it was above, `configs/v2/rank.lock.yaml`); no threshold of its own |
| One week late | Any labelled flag | the same flag in 3 consecutive weeks | **alert** `quality_alert` | v1 |
| One week late | The hit value | — | recorded only | v1 |

**As built in m2, before the smoke** (the user's answer 2 of 2026-12-19; `docs/decisions.md`, "v2-s6-m2: the signals of point 12"; `hmrec.tick_v2.signals`, `close`, `monitoring`). Where the tick writes the numbers, the records are aggregated and no shard's table is read again:

| Signal | Built from | Its history in the replay |
|---|---|---|
| Candidates per query; each channel's rows per query | the shards' generation tables (the table step's rows; part C's channel steps' rows) | none: two full-customer weeks; records only |
| A wide column's missing rate and mean (73 columns) | the shards' wide statistics (`wide_stats_<shard>.csv`), weighted by rows; the pre-ranker's score mean is the wide column `prerank_score` | none; records only |
| S2-f1's and C's score means | the score folders' records (their sum and rows, written by the tick's scorers from m2 on) | none; records only |
| The popularity share; the new articles' share; the customers without history | the served Top-12 and the tick's own transactions (`hmrec.data.asof`; stage 3's slices: 28 and 30 days); `configs/v2/tick_monitoring.yaml`, `popularity` (7 days, 100 articles) | none; records only |
| A channel's recall at its locked quota (the lock's six), on the three slices | `c2-evaluate`, on the closed week's buyers' view, by `stage_sums` (the union's definition) | none: stage 5's evaluation has orders and stages only; records only |
| The hit value of the served order | `c2-evaluate`; the purchases' values read through stage 6's door, recorded first (`load_close_purchase_values`, c2-evaluate only) | recorded only (v1) |
| A task's minutes; the tick's computed cost (start to end, plus each run's fee) | the attempt's task rows, against `configs/v2/tick.yaml`, `plan.lists` (from `results/v2_s6_m2/job_plan.csv`) | the plan: a flag above a task's worst; a flag above 1.5 times the tick's realistic cost; the alert `tick_cost` above its worst |

**The labelled signals are computed over the closed week's buyers**, which is the same population in both modes. So their history may come from the result tables of earlier weeks where the same quantity was recorded with the same definition (§12.3).

### 12.2 The publish checks

| Check | Effect |
|---|---|
| The consistency checks of the release (§8.3) | **stops** the release; alert `publish_refused` |
| Coverage: one row for every customer of the mode's list (1,371,980 in full-customer mode) and no other | **stops** |
| Every row holds 12 distinct article ids, each in the article map | **stops** |
| The served order is the lock's `serve` (blend) or, degraded, the lock's `alternative` (LightGBM); nothing else | **stops** |
| Every file's sha256 equals its record; the serving form loads with every check; its fallback list holds 12 distinct valid ids | **stops** |
| The release is the next week after the latest published release (§9.1) | **stops** |
| Every same-week flag of §12.1 | flags only |
| A cost flag | flags only |

### 12.3 Monitoring in the replay

- **The same-week signals cannot raise a flag in the replay.** It has two full-customer weeks, and a rule needs 4 previous weeks of the same population. **Agreed by the advisor (§21, answer 4): the same-week rules record their quantities and raise nothing in the replay**, as in v1, which stated the same limit for its one `serve` tick.
- **The labelled signals of T4** (closed by the K tick) can be judged against the earlier buyers-mode weeks where the quantity was recorded with the same definition: V1–V4 (stage 4's records) and T1–T3 (v2-s5-m1's evaluation, `final_eval_t.csv`; the orders' MAP@12). A quantity without 4 such weeks records and raises nothing. Which quantities have their history is listed by `configs/v2/tick_monitoring.yaml` (`history_sources`), from the tables, before the first tick.
- **The two flags that need no history** (served order against RRF; blend against LightGBM) work from the first close.
- **As run in m2** (`docs/final_report.md` §10.3): 430 rows on the pipeline, none raised. The orders and the stages had 3 weeks of history (T1–T3), every other signal 0.
- **What m3 found and fixed** (`hmrec.tick_v2.rules`). The code of m1 and m2 applied no history rule at all: it wrote every signal without a history and without a rule, so no flag of §12.1 that needs a history and no `quality_alert` could have been raised, whatever the values. The rule that the blend must beat the LightGBM arm was always told that the closed week's release was not published. Nothing was missed in the replay: no signal had its 4 weeks, and T4's blend was above RRF and above the LightGBM arm. From m3 on the rules of `configs/v2/tick_monitoring.yaml` are applied, unchanged: a signal's history is the state's own earlier ticks of the same mode, one value an anchor (an anchor's latest attempt), the last 4 of them; the orders and the stages start with T1–T3; a labelled flag raised in 3 consecutive weeks writes one `quality_alert` line.

### 12.4 The score sources (m3)

`seq_dot` (R12) and `icf_pair_score` (R4) feed the pre-ranker and both rankers, and no channel's recall watches them: neither R12 nor R4 has a list in the locked union. So the four score columns, these two with `tt_dot` (R6) and `wals_dot` (R5), are monitored as feature producers. The definitions are `configs/v2/score_sources.yaml`, committed before any history was read and never changed after a result.

| Layer | Signal | Sources | Worse | Computed by |
|---|---|---|---|---|
| The update, same week | the last epoch's mean training loss | R6, R12 | above | `o8-publish`, from the chains' records |
| | vectors whose norm is not within 0.001 of 1, of every article and of the first shard's customers | R6, R12 (their models normalise a vector, so its norm can only say "broken") | above | `o8-publish`, from the first shard's vectors |
| | the mean norm of the probe articles' factors | R5 | both sides | the same |
| | the mean cosine of a probe article's vector before and after the update | R6, R12 | below | the same, against the week before |
| | the mean share of a probe article's 20 nearest neighbours that it keeps | R6, R12, R5; R4 by the first 20 of its own list | below | the same |
| The distribution, same week | the PSI of the column over the table at depth 800, against the week before | all four | above | each `o5-shard` counts its table into fixed bins; `o8-publish` adds the counts |
| The strength, a week late | Recall@300 of the closed week's candidates in the order of this score alone (stage 3's untrained baselines: a pair without a score last, ties to the smaller article) | all four | below | `c2-evaluate` |
| The gain | the column's share of the gain of the pre-ranker (its 50 trees) and of S2-f1 (its first 600) | all four | recorded only | `o2-prerank`, `o3-lgb`, from the model files |

- **The probe articles** are the 1,000 most purchased articles of the last 28 days that both weeks have a vector or a list of; their neighbours are searched among themselves by cosine.
- **The limits** (the user's decision 5 of 2026-12-22). The strength: the channel rule, more than 10% below the mean of the 4 weeks before. The update and the distribution: the mean of the history plus or minus 4 standard deviations, on the side that means worse; for PSI at least 0.1. A signal with fewer than 8 weeks of history records and raises nothing. The limits are computed once by this formula (`scripts/v2_score_limits.py`) into `configs/v2/score_source_limits.yaml`, committed before the first tick they judge; `guard` refuses a tick while that file is missing.
- **What a flag tells, and whom** (the user's addition a of 2026-12-22). A flag of an update's signal or of a PSI writes one alert line of a kind of its own, `score_source_flag`, in the week of the tick, so that an incident can open before the week's purchases exist; m4 adds its policy. It blocks nothing: the release is published. A flag of the strength is a labelled flag: `quality_alert` after 3 weeks in a row. The gain raises nothing.
- **Without a source**: the 4 deviations (wide on purpose: a rule catches a broken update, not a week's normal movement), the 28 days, the 1,000 articles, the 20 neighbours, the tolerance of 0.001, the ten bins (their edges are the deciles of T3) and a bin's smallest share of 0.0001.
- **The history** comes from the kept weeks, by one read-only job (`scripts/v2_score_history.py`): the update's signals of D2–T3 (14 weeks), PSI of F2–T3 (10; the D weeks have no table), the strength of F1–V4 (8; no label of T1–T3 is read), the gain of V1–T3 (7). It ends at T3, so no week the pipeline judges is in its own limits.
- **On a state's first tick** the week before is T3, whose vectors the bootstrap holds. The loss has no value there (no update ran), and a first tick over ALL customers records its PSI without judging it: T3's table holds a week's buyers, another population.

**The limits as computed on 2026-12-22**, once, from the committed history (`results/v2_s6_m3/state_records/s6m3-history/results/`; `configs/v2/score_source_limits.yaml`; a test recomputes them). They judge ticks from the smoke of m3 on.

| Signal | History | Lowest to highest | At T3 | Mean | Deviation | A flag |
|---|---|---|---|---|---|---|
| `update_loss:r6` | D2–T3 (14) | 5.1369–5.3738 | 5.1369 | 5.2511 | 0.0760 | above 5.5553 |
| `update_loss:r12` | D2–T3 (14) | 6.0649–6.2497 | 6.1866 | 6.2049 | 0.0531 | above 6.4172 |
| `broken_vectors:r6` | D2–T3 (14) | 0 | 0 | 0 | 0 | above 0 |
| `broken_vectors:r12` | D2–T3 (14) | 0 | 0 | 0 | 0 | above 0 |
| `item_norm:r5` | D2–T3 (14) | 0.2651–0.2877 | 0.2651 | 0.2805 | 0.0063 | below 0.2554 or above 0.3055 |
| `item_cosine:r6` | D2–T3 (14) | 0.9806–0.9933 | 0.9860 | 0.9889 | 0.0038 | below 0.9737 |
| `item_cosine:r12` | D2–T3 (14) | 0.9850–0.9982 | 0.9962 | 0.9956 | 0.0033 | below 0.9824 |
| `neighbour_overlap:r6` | D2–T3 (14) | 0.7680–0.8467 | 0.7875 | 0.8170 | 0.0258 | below 0.7138 |
| `neighbour_overlap:r12` | D2–T3 (14) | 0.9081–0.9488 | 0.9378 | 0.9329 | 0.0133 | below 0.8796 |
| `neighbour_overlap:r5` | D2–T3 (14) | 0.6130–0.6856 | 0.6214 | 0.6468 | 0.0218 | below 0.5596 |
| `neighbour_overlap:r4` | D2–T3 (14) | 0.8401–0.9276 | 0.8401 | 0.8928 | 0.0277 | below 0.7822 |
| `psi:tt_dot` | F2–T3 (10) | 0.0025–0.0628 | 0.0628 | 0.0207 | 0.0188 | above 0.1000 |
| `psi:seq_dot` | F2–T3 (10) | 0.0003–0.0455 | 0.0257 | 0.0110 | 0.0149 | above 0.1000 |
| `psi:wals_dot` | F2–T3 (10) | 0.0000–0.0015 | 0.0000 | 0.0005 | 0.0004 | above 0.1000 |
| `psi:icf_pair_score` | F2–T3 (10) | 0.0007–0.0025 | 0.0007 | 0.0016 | 0.0007 | above 0.1000 |

The strength has no fixed limit: its rule compares a week with the 4 before it. The history was measured by the definitions above: the strength of `tt_dot` equals stage 3's R6-order baseline sums in F1–F4 (`results/v2_s3_m0/baseline_sums_<week>.csv`).

**What the history shows about the rule.** It is not flat. From F4 to T3, R4's neighbour overlap falls from 0.92 to 0.84, R6's from 0.85 to 0.79 and R5's norm from 0.288 to 0.265, while the PSI of `tt_dot` rises to its highest value, 0.063, in T3. So part of the 4 deviations is the season's drift, and a drift that goes on can raise a flag without a broken update: R5's norm ends T3 1.6 deviations above its lower limit. And for `wals_dot` and `icf_pair_score` the limit of 0.1 is far above anything seen (at most 0.0015 and 0.0025), so for these two columns the PSI is a coarse rule. The limits stay as they are: they are not changed after a result.

**A limit of this history.** The kept weeks are buyers-mode weeks, each with its own buyers, while the pipeline scores the same customers every week. So the history's PSI also holds the change of customers, and its limits are wider than a full-customer pipeline needs: they catch a broken source, not a small drift. **And T4's strength is judged against V1–V4**, four weeks that are not next to it (T1–T3 lie between, and their labels are not read for it), so a slow drift of the season counts as a change of the source. The user accepted this on 2026-12-22.

**What the smoke showed (2026-12-22).** One signal was flagged at K, `psi:icf_pair_score` with 0.205, and nothing was broken. The smoke's customers are T4's 68,984 buyers in both weeks, so at K every one of them had bought in the week before, and that moves R4's scores. On shard S01 of m2's pipeline (76,222 customers, not chosen by a purchase) the same PSI is 0.0001, and the other three columns' are at most 0.0075 (`results/v2_s6_m3/psi_all_customers_s01.csv`). So the PSI's rule fits a state that scores the same customers whoever bought, and not one whose customers were chosen by a week's purchases. No limit was changed. The flag blocked nothing, and its `score_source_flag` line arrived.

**Designed, not built**: limits calibrated on full-customer weeks, once the pipeline has 8 of them; and a periodic ablation, the rankers trained without one of the four columns on the V weeks, which would say what a source is worth and not only that its order got weaker.

### 12.5 R12's update made twice (m3)

m2 found that a second training of the same week changes 4.3% of the lists of each arm, and that every difference it traced came from R12's weekly update: 0 of its 18 tensors were equal, while R6's 19 were, because R6's fine-tune runs under torch's deterministic algorithms.

- **The setting** (`configs/v2/tick.yaml`, `r12_update.deterministic`): R12's update can run inside the same runtime as R6's, on Linux. It changes how torch computes and no hyperparameter, seed or row. **It is on since 2026-12-22**, by decision 4 (below).
- **The measurement** (`configs/v2/r12_repeats.yaml`; `scripts/v2_r12_repeats.py`): V4, with everything but R12's checkpoint held at V4's record (stage 5's rehearsal week). First the control: with the kept checkpoint the path must give the record (the five orders' lists by the float tolerance, their AP@12 sums within 1.0e-9), otherwise m3 stops. Then the update that predicts V4 is made five times, three as today and two under the setting; four of the checkpoints go through R12's vectors, the table, the panel, the wide table, both arms and the five orders, and the fifth is compared with the fourth by its tensors.
- **Decision 4** (the user's, 2026-12-22): the setting is used in later ticks if the two deterministic updates have equal tensors, if the update takes at most 3 times its time today, and if V4's MAP@12 of the served order is not more than 0.5% below the record. The 0.5% has no formal source: it is the LightGBM seed noise (0.48%) used as a yardstick. If one does not hold, m3 stops and asks.
- **If it is adopted, one week is trained twice inside the tick** (`hmrec.tick_v2.compare_repeat`, the part `repeat-k`): after the smoke's T4 tick its state is copied, the K tick runs on both, and the two releases are compared: R12's tensors (equal, a rule), and, reported, every other model, `seq_dot` and both arms' Top-12 for every customer.
- V4's labels chose stage 4's models, so its MAP@12 here measures noise; it is no new estimate of the system.

**Measured on 2026-12-22** (`results/v2_s6_m3/state_records/s6m3-r12/results/`; `docs/decisions.md`, "part C3"). The control gave V4's record exactly. The two deterministic updates have 18 of 18 equal tensors, and no other two of the six checkpoints share one. The deterministic update takes 0.90 times today's time (its training alone 1.07 times). V4's MAP@12:

| V4's MAP@12 | record | as today, 1 | as today, 2 | as today, 3 | deterministic | spread of the three |
|---|---|---|---|---|---|---|
| the served order (the blend) | 0.038086 | 0.038092 (+0.016%) | 0.038088 (+0.004%) | 0.038091 (+0.011%) | 0.038091 (+0.011%) | 0.012% |
| S2-f1 alone | 0.037220 | 0.037224 (+0.010%) | 0.037224 (+0.012%) | 0.037229 (+0.025%) | 0.037224 (+0.011%) | 0.015% |
| DCNv2 alone | 0.037126 | 0.037124 (-0.006%) | 0.037126 (-0.002%) | 0.037132 (+0.015%) | 0.037131 (+0.013%) | 0.021% |
| the pre-ranker's score | 0.033210 | 0.033202 (-0.024%) | 0.033202 (-0.023%) | 0.033203 (-0.019%) | 0.033204 (-0.017%) | 0.004% |
| RRF | 0.023123 | 0.023123 (+0.000%) | 0.023123 (+0.000%) | 0.023123 (+0.000%) | 0.023123 (+0.000%) | 0.000% |

The three updates made as today spread by 0.012% in the served order's MAP@12, against 0.48% of LightGBM's seed noise (0.83% on V4 alone); they change the ordered Top-12 of 1.8–2.0% of the buyers and the set of articles of 0.3%. **All three conditions of decision 4 hold, so later ticks use the setting.** Two equal trainings still give two files with different sha256, because a checkpoint's metadata holds the training's measured seconds: a comparison of two trainings reads the tensors.

**One week trained twice inside the tick, measured on 2026-12-22** (`acceptance_repeat-k.csv` of `states/s6m3-smoke2`): the smoke's K tick and the copy's trained the same week from the same parents on the same rows. R12's 18 tensors and R6's 19 are equal, and so are both LightGBM files, all 53,221,342 values of `seq_dot` and R5's lists. **All 68,984 customers get the same Top-12 in the same order, in both arms.** Against v2-s5-m2's K, whose R12 was trained without the setting, 1.5–1.6% of the same customers' lists differ (`full-k2`, point 4). DCNv2 is still not bit-reproducible (0 of 31 tensors equal, largest difference 0.0000017); it changed no list here. So the setting removes the difference m2 found. For all 1,371,980 customers it has not been measured again.

### 12.6 Every alert kind, and what writes it (m3)

**m4 changes no code of the tick** (the user's addition b of 2026-12-22): with a change the smoke would have to run a third time. So before the final images every kind has its writer, and `tests/unit/test_tick_v2_alert_kinds.py` reads the source files and fails if a kind loses its writer, gets a second one or is added without one.

| Kind | When | Written by | Its policy in `infra/setup.sh` |
|---|---|---|---|
| `step_failed` | a unit raised, or the platform asked it to stop | `hmrec.tick_v2.task` (`write_ending`), every unit | exists (v1's), matches the field |
| | `guard`, `o4-ready` or `o7-decide` failed, or a task failed before its unit began | `hmrec.tick_v2.job` (`alert_on_failure`) | the same |
| `input_check_failed` | `c1-ingest`'s check of the new week; a `step_failed` follows | `hmrec.tick_v2.job_tasks` | exists (v1's) |
| `quality_alert` | a labelled flag raised in 3 consecutive weeks | `hmrec.tick_v2.rules`, in `c2-evaluate` | exists (v1's) |
| `release_degraded` | a release that serves the LightGBM arm alone was published | `hmrec.tick_v2.publish` | **m4** |
| `publish_refused` | a release failed a check; a `step_failed` follows | `hmrec.tick_v2.publish` | **m4** |
| `tick_cost` | a full-customer tick costs more than its worst case | `hmrec.tick_v2.job_signals`, in `o8-publish` | **m4** |
| `score_source_flag` | a score source's update or PSI is outside its limits | `hmrec.tick_v2.job_signals`, in `o8-publish` | **m4** |
| `prediction_set_load_failed` | the service could not load the release the pointer names | `hmrec.serving_v2.store` | exists (v1's) |

Two more signs need no line of the project: **the run's own ERROR entry** (resource type `aiplatform.googleapis.com/PipelineJob`), which is there for every failed run, also when a task was killed before it could write; and the billing budget's own email. **What m4 needs is therefore policies and drills**: a policy for each of the four kinds and one for a failed run. A person's job (a supersede, a rollback, a comparison) writes no alert line: who started it reads its outcome.

What was missing for the drills and was built in m3 is in §15.

## 13. Retention

### 13.1 What the pipeline keeps of a week

| What | Size | Kept | Why |
|---|---|---|---|
| The release manifest, the task records, the result tables | kilobytes | always | they are the record |
| The models: the chains' checkpoints, the pre-ranker, S2-f1, C | 0.033 GiB a chain checkpoint, 0.003 GiB S2-f1 (`results/v2_s5_m2/final_test_files_*.csv`); the pre-ranker and C below 0.001 GiB | always | the chains continue from them; any week can be scored again from them |
| R5's fit (every customer's factors) | not recorded in m2's tables; measured by m1 | always | the week's R5 list is a function of it |
| The week's samples (pre-ranker and ranker) | T4's: 0.135 and 0.049 GiB (`final_test_files_samples-T4.csv`) | always | they are the training window of the next 4 ticks |
| The Top-12s and the serving form | 0.029 GiB an order for 18 shards (m2's records); a serving form about 155 MB (v1's, `docs/v1/mlops.md` §9.1) | always | rollback needs them |
| The arms' scores | DCNv2 1.811 GiB for 18 shards (m2's records) | until the week is closed | the closing evaluation reads the served order, not the scores |
| The shards' candidates, pre-ranking tables, panels and wide tables | **about 4.6 GiB a shard, about 82 GiB a full-customer week (derived)** | until the week is closed and its samples are checked (§7) | the close takes the buyers' rows from them |

How the bulk is derived: `states/s5m2-kaggle` measured 93.616 GiB (`results/v2_s5_m4/bucket_states.csv`). Of it, 2.42 GiB are the files m2's tables record (scores, Top-12s, models, samples). The rest, divided by its 20 shards (K01–K18, R01, R02), gives 4.56 GiB a shard. It is an upper bound, because the rest also holds K's query list and R5's factors. m1 records every task's output bytes, so m2's retention works from measured sizes.

**Decided for m2 (§21, answer 3)**: after a week is closed and `c3-samples` has passed, that week's shard intermediates (the last row of the table above) and its arms' scores may be deleted. That is about 84 GiB, or about 1.7 USD a month, per full-customer week (derived at 0.020 USD per GiB-month). What it costs in reproducibility: a past week's tables can no longer be read again; they can be computed again from the kept models and the inputs, exactly except R5's refit, which has reproduced its list on the same machine type and thread count (§7). **The command (m2 builds it):**

- it is limited to the named folders of a **closed** week of a **stage-6** state; it refuses any other folder, any state of stages 1–5, and a week that is not closed;
- **it lists what it would delete, with the sizes, and deletes nothing by default**;
- **before its first real deletion, the agent stops and asks the user, with the sizes**;
- `AGENTS.md`'s rule against deleting under `states/` (§13) is changed **only for this command**, in m2.

The 12 old states (§13.3) and the registry's images (§13.4) are not touched by it.

**As built in m2** (`docs/decisions.md`, 2026-12-19, "v2-s6-m2: phase 1 built", point 9): `scripts/v2_tick.py --retention <anchor> [--delete]` (`hmrec.tick_v2.retention`), a job on the pipeline state. It lists the named folders of every shard of the closed week's work state with their sizes, one table per run, and deletes them, records included, only with `--delete`. The registry is listed read-only by `infra/operate.sh v2-images-list`. **As run in m2**: the smoke's closed week was listed (355 files). At full size, 3,852 files and 83.63 GiB, the command could not have ended within its hour, because it wrote its table row by row through the mount. With the table in one write it listed them in 31 s, every key and size as in the state's own listing, and deleted nothing (`docs/decisions.md`, 2026-12-22). T4's shard intermediates are kept: m3's part F reads them (§14.3), and **nothing is deleted before the end of the project** (rule 11 of §2).

### 13.2 The orchestrator's files

`pipelines/<state name>/` holds Vertex AI's task outputs and metadata. No record of the project points into it. **Proposal**: keep it while the state's milestone is open, then delete it with the state's records already in `results/`. The cost in reproducibility is none: nothing reads it.

### 13.3 The 12 states that nothing reads any more

From `results/v2_s5_m4/bucket_states.csv` (measured on 2026-12-17). **Nothing is deleted; the user decides, once, with the images (§13.4), at the end of the project** (the user's decision 3 of 2026-12-22; it had been m3).

| State | GiB | What it holds | Proposal | What deleting it costs in reproducibility |
|---|---|---|---|---|
| `states/bench-c4h16-t16` | 5.449 | v2-s1-m2's benchmark state (16 threads) | delete | its timed outputs; the timings and checks are in `results/v2_s1_m2/`. A rerun gives new timings, not the same ones |
| `states/bench-c4h16-t8` | 5.448 | the same, 8 threads | delete | the same |
| `states/s1m1-d-recall` | 2.462 | v1's frozen D-week recall files | delete | none: `states/s2m0-recall` began as its copy, checked file by file |
| `states/s1m1-v1-baseline` | 11.237 | v1's baseline on the v2 runtime (v2-s1-m1) | delete | v1's V-week files on the v2 runtime; their records are in `results/v2_s1_m1/`. Making them again means v1's replay (`docs/v1/mlops.md` §8.6) |
| `states/s1m1-v1-after-v4` | 22.061 | v1's ticks T1–T4 and the close of T4 (v2-s5-m1) | delete | v1's T-week files; their tables are in `results/v2_s5_m1/s1m1-v1-after-v4/` |
| `states/s3m0-prerank` | 27.700 | stage 3 m0's F-week tables, samples and sources | delete | stage 3's and V4's rehearsal inputs (F4's samples). Rebuilding them is stage 3 m0's work again |
| `states/s4m3-final` | 3.716 | the ranker lock's check, the served Top-12 of V1–V4 | delete | the lock's check files; its sums are in `results/v2_s4_m3/` |
| `states/s5m1-eval` | 0.000 (15,884 bytes) | the one evaluation of T1–T4 | **keep** | its table `final_eval_t.csv` is what makes stage 5's gate refuse a second evaluation (`AGENTS.md` §13). Deleting it would reopen the gate |
| `states/s5m3-depth` | 59.044 | the depth-1,500 follow-up | **keep `results/`, delete the rest** | its values table closes m3's T door (`depth_values_eval-T.csv`). The rest is the follow-up's tables and models; its readings are in `results/v2_s5_m3/`. This needs a command that keeps a state's `results/` (§21, question 3) |
| `states/s5m3-depth-control` | 0.153 | the first control attempt (three incomplete copies) | delete | none: it is never written again (`docs/decisions.md`, 2026-12-17) |
| `states/s5m3-depth-control-2` | 4.227 | the control check at depth 800 | delete | the control's files; it passed bit for bit, recorded in `results/v2_s5_m3/` |
| `scratch/smoke` | 0.000 | two empty objects | delete with the existing `v2-delete-scratch` | none |

All 12 together hold 141.50 GiB, about 2.83 USD a month (`docs/final_report.md` §9, Table 6). The proposal would delete 82.45 GiB in the ten states deleted whole, and most of `s5m3-depth`'s 59.04 GiB, keeping `s5m1-eval` whole and `s5m3-depth`'s `results/` (derived from the table above).

### 13.4 The registry's images

**Measured in m2** (read-only, 2026-12-19; `results/v2_s6_m2/registry_images.csv`): 105 images, every one tagged, 194,212,025,640 bytes listed. That sums the images' sizes, and layers shared between images are counted once per image, so the stored bytes are fewer. By role: GPU 45 (158,542,444,157 bytes), pipeline 55 (35,320,055,144), v1's service 3 (209,699,963), v2's service 2 (139,826,376). Committed records name 76 of the 105 digests; 29 are named by none (GPU 16, pipeline 9, v1's service 3, v2's service 1). v1's demo digests are checked against its running job and service in m4, not against records. The registry billed 5.12 AUD in the period of the export, more than the buckets' storage (`docs/final_report.md` §9, Table 5).

**Proposal for the rule:**

- **Keep**:
  - every digest a record names as the image of a kept result (the `image_digest` of every `jobs.csv`, run record, lock and release manifest);
  - the digests v1's demo job and service run (v1's demo is not touched);
  - the current v2 images.
- **Delete**: digests no record names (builds that were superseded before any job ran).

What deleting an image costs in reproducibility: an image can be built again from its commit. The `Dockerfile` pins the base image and uv by digest and `libgomp1` by version, and the packages come from `uv.lock`. So a rebuild holds the same code tree, but its digest differs. Its results are reproduced within the calibration's tolerance, not proven bit-identical.

## 14. The acceptance of m1, m2 and m3

### 14.1 m1: the tick in buyers mode on T4

m1 runs on its own state (`states/s6m1-rehearsal`) from the bootstrap (§6.2):

1. **The T4 tick in buyers mode** (anchor 2020-09-16; the buyers are stage 5 m0's frozen T4 query list, read as a file). It is run with **R5's factors taken from stage 5 m0's T4 fit** (`r5_source: frozen`, a rehearsal input like v2-s5-m0's). That makes everything downstream comparable bit for bit.
2. **A close-only tick at the K anchor in buyers mode.** It closes T4: evaluating T4's rehearsal release, T4's samples and the chains' updates on T4. It opens nothing (v1's close-only tick). It reads T4's labels through stage 6's door, recorded first. That is the first of the two reads of T4's labels inside the pipeline; the second is m2's K tick. **Both are wanted (§21, answer 2).** Both are a verification of the pipeline, through stage 6's door, each read recorded first, and **their numbers must equal the records** by the rules of the table below (m2's by §14.2's).

| Compared | Against | Rule |
|---|---|---|
| The query list, R6's and R12's vectors, the six channels' lists (rank and score), the table at depth 800, the pre-ranker's file sha256, the panel, the wide table, S2-f1's file sha256 and scores at 600 trees, the LightGBM Top-12 | `states/s5m0-test`, T4 | **exact** (the four float-sum columns within 1.0e-6 relative) |
| C retrained on the T4, the blend and its Top-12 | `final_eval_t.csv` of `states/s5m1-eval`, T4: the AP@12 sums of the DCNv2 order and the blend (computed by `c2-evaluate` of the close-only tick) | within the lock's **1.0e-5 relative** (`configs/v2/final_test.yaml`, `gpu_sums`); the largest score difference and the blend Top-12's overlap reported |
| The LightGBM order's AP@12 sum and the other orders' | the same table | within **1.0e-9 relative** (`sums_if_inputs_differ`) |
| T4's samples (the close) | `samples-T4` of `states/s5m2-kaggle` (built from m0's T4 table) | **exact** |
| The chains' updates on T4 | the K models of `states/s5m2-kaggle` (`chains/r6`, `chains/r12`) | the label-free chain rule of §9.4 (both updates are trainings on the T4: not bit for bit) |
| The tick's structure | the design | every task ran once; a rerun after an injected failure resumed without computing a finished task again |

**The result of m1** (2026-12-18; `docs/final_report.md` §10.2, Table 4; the tables `acceptance_t4.csv`, `acceptance_close.csv` and `acceptance_chains.csv` of `states/s6m1-rehearsal`): **every row held.** The T4 week's 17 compared items are equal by sha256; the AP@12 sums of every order, DCNv2 and the blend included, and the stage sums equal `final_eval_t.csv` with relative difference 0.0; T4's samples are equal by sha256; both chains' updates have the records' parent and rows and meet the label-free rule on K01's panel; the failure injected inside `o5-shard` was resumed without computing a finished task or step again.

### 14.2 m2: the two full-customer ticks

m2 runs on the pipeline's state (`states/s6m2-pipeline`) from the same bootstrap. The scheduler starts both ticks (the user's decision 2). R5 is fitted at each anchor for every customer (m0 kept only T4's buyers' factors).

**The rule for float noise** is v2-s5-m2's rehearsal rule (`configs/v2/kaggle.yaml`, `rehearsal`):

- `tol = 1.0e-6 × max(1, |the record's value|)` for every float input;
- ranks equal except among rows whose scores are within `tol` of each other;
- the same ordered Top-12 for **at least 99%** of the compared customers, for the LightGBM arm and for the blend, each.

**The rule for the retrained DCNv2**:

- every AP@12 sum within the lock's **1.0e-5 relative** where labels exist (T4);
- where they do not (K), the blend's Top-12 the same for at least 99% of customers;
- the largest DCNv2 score difference and the share of rows above 1.0e-5 reported.

v2-s5-m0 found C trained again within 5.2e-6 of its kept scores (`docs/final_report.md` §7.1).

| Tick | Compared | Against | Rule |
|---|---|---|---|
| T4 | R5's fit: the frozen list's pairs kept, for T4's buyers | `states/s5m0-test`, T4 | reported; **at least 0.9999** (no formal source; R5's refits on D1–D4 kept 0.99999973 or more of the old file's first 400 rows, `docs/final_report.md` §4.4, and the refit on V4 kept 1.0000, §7.1) |
| T4 | The pre-ranker's and S2-f1's file sha256 | m0's models of T4 | **exact** (the same samples, the same machine type and threads) |
| T4 | T4's buyers' LightGBM and blend Top-12 | m0's frozen T4 predictions | the 99% rule |
| T4 (closed by K) | MAP@12 of every order over T4's buyers | `final_eval_t.csv`, T4 | within 1.0e-5 relative |
| K | T4's samples taken from the shards (§7) | the buyers-mode samples built from the same tick's R5 factors and models | **exact** (the float sums within 1.0e-6); `seq_dot` within 1.0e-6 × max(1, \|the value\|), corrected after the result (below) |
| K | the same samples | `samples-T4` of `states/s5m2-kaggle` | the share of equal rows reported |
| K | The chains' updates on T4 | `states/s5m2-kaggle`'s K models | the label-free chain rule (§9.4) |
| K | The pre-ranker's and S2-f1's file sha256 | `prerank-K` and `lgb-K` of `states/s5m2-kaggle` | **exact** if T4's samples are exact; otherwise reported |
| K | Every customer's LightGBM and blend Top-12 | the two submitted files' Top-12 arrays (`states/s5m2-kaggle`, the shards' `top12-*`) | the 99% rule |
| Both | Releases, pointer, service | §8, §9, §11 | every check passes; the service answers the 12 ids of the current release for a sample of known customers and the fallback for unknown ids, as v1's probe did |

**Corrected before any run** (the advisor's correction of 2026-12-19, `docs/decisions.md`, "v2-s6-m2 starts"): the row "T4 (closed by K): MAP@12 of every order" holds 1.0e-5 relative only where every T4 buyer's Top-12 of the order is identical to stage 5 m0's; where some differ, the 99% rule alone judges, and the sum's difference is reported with the number of buyers that differ. The rules as committed are `configs/v2/tick.yaml`, `acceptance_m2`; the parts are `hmrec.tick_v2.compare_full` and `check7` (§7).

**The rule of the row "K: every customer's LightGBM and blend Top-12" was replaced after the smoke's result and before any real tick** (the advisor's correction of 2026-12-19; `docs/decisions.md`, "v2-s6-m2: the rule of full-k replaced"; `configs/v2/tick.yaml`, `acceptance_m2.full_k`; the part `full-k2`, `hmrec.tick_v2.compare_k`). The 99% rule came from v2-s5-m2's rehearsal, where the chains were frozen; at K, R12 is updated again on a GPU and R5 is fitted again, so two runs of one week cannot give the same lists. The new rule: (1) **exact** for every compared customer: the lists of R1, R2, R3, R6 and R7, and, on the rows both runs hold, every column of the table at depth 800 and of the wide table that is not derived from R12 or R5 (the four float sums within 1.0e-6); (2) R5's fit at K keeps at least 0.9999 of v2-s5-m2's K list's pairs; (3) each derived column (named in the config: `depth`, `wals_rank`, `wals_score`, `wals_dot`, `n_channels`, `best_rank`, `rrf_score`, `seq_dot`, `prerank_score`, `prerank_rank`) on the rows both hold: a correlation of at least 0.999 and a mean absolute difference of at most 1.0e-3 of the mean absolute value (the chain rule's thresholds; for R5's columns they have no source of their own); (4) reported: for both arms, the shares of identical ordered and identical-as-sets Top-12 and the mean shared articles over every customer, and, on the compared customers, the rows only one run holds and the first step that differs. A difference under (1) is a bug, not the trainings: it stops m2. Points 1–3 run on the customers of K01 of `states/s5m2-kaggle` that the state holds. The smoke's row under the old rule stays recorded as failed.

**The rule of the check of §7 was corrected for `seq_dot` after its result on the pipeline** (the advisor's correction of 2026-12-22; `configs/v2/tick.yaml`, `acceptance_m2.check7.corrected`; the part `full-check7`): within 1.0e-6 × max(1, |the value|), as v2-s5-m2's rehearsal held the same two paths. The three rows that failed under the first rule stay recorded as failed.

**A failure of an acceptance rule stops the milestone.** It is diagnosed read-only, from the first step that differs. Nothing is tuned and nothing is run again with other settings (`AGENTS.md` §12, §13).

### 14.3 m3: the fixes on real states

| Part | Compared | Against | Rule |
|---|---|---|---|
| C3 | V4 with the kept R12 checkpoint: the five orders' lists and AP@12 sums | V4's record (`states/s5m0-test`; `results/v2_s5_m0/final_eval_rehearsal_values.csv`) | the lists by the float tolerance, the sums within 1.0e-9 relative; otherwise m3 stops (§12.5) |
| F | the 15 folders of T4's buyers' view, moved by the fixed code out of the 18 shards of `states/s6m2-pipeline-20200916-a1`, with the query list the K tick committed | the same folders of `states/s6m2-pipeline-20200923-a1` | **exact**: only rows move. No label is read. Its time sets the limit and the planned minutes of `c3-samples` (§7). Its true peak memory is reported against the machine type's line of 25 GB, because 8 files are read at once |
| m2's releases | `2020-09-16-a1` and `2020-09-23-a1` of `states/s6m2-pipeline`, read with m3's code by one job on `states/s6m3-releases` (`hmrec.tick_v2.read_releases`) | everything a rollback to them checks, and the pointer as the service reads it | both can be read; otherwise m3 stops, because the live service and drill 5 depend on them (the user's addition c of 2026-12-22) |
| G | the second smoke: `full-t4`, `full-k2`, `check7`, `full-close`, `full-chains`, `releases` on `states/s6m3-smoke` | as in §14.2 | §14.2's rules as they stand, the check of §7 by its corrected rule |
| G | the new signals' rows; every task's log lines | §12.4; Cloud Logging | present for each |
| C4, if the setting is adopted | the K tick on the copy `states/s6m3-smoke2` | the K tick on `states/s6m3-smoke` | R12's parent, rows and tensors equal; the rest reported (§12.5) |

The smoke has m2's customers and shards (T4's 68,984 buyers in 5 shards) and starts from a bootstrap of its own; m2's smoke states are kept as they are. Both ticks are started by their schedules; the copy's K tick is a hand run.

**The result (2026-12-22)**: every rule of the table held (`results/v2_s6_m3/state_records/`; `docs/final_report.md` §10.4).

- **C3**: the control gave V4's record exactly, and decision 4's three conditions held (§12.5).
- **F**: 421.2 s, every file of the 15 folders equal, a true peak of 5.04 GB against the line of 25 GB.
- **m2's releases**: both can be read.
- **G**: every rule held, 62 judged rows: full-t4 5, full-close 7, full-chains 4, full-k2 24, releases 5 and the check of §7 17, the last without one value that differs. All 23 tasks of both ticks wrote log lines. The new signals' rows are all there; one was flagged, `psi:icf_pair_score` at K, because the smoke's customers had all just bought (§12.4).
- **C4**: R12's parent, rows and 18 tensors are equal (the rule). Reported: all 68,984 customers get the same Top-12 in both arms (§12.5).

## 15. The nine drills

**They are m4's** (the user's decision 1 of 2026-12-22, which also added drills 8 and 9). Every drill runs in a state of its own, `states/s6m4-drill-<n>`, and a drill made again takes `-r2`, then `-r3` (`configs/v2/tick.yaml`, `drills`). Its state is built by `v2-copy-state` (a copy, compared file by file) or from the bootstrap. The copies are made from m3's smoke states: a state of m2 cannot be continued by m3's code (§8.4). Only drill 5 copies m2's pipeline: it moves a pointer and runs no tick. Every alert line of a drill carries `HMREC_ALERT_NOTE` ("provoked on purpose - drill of v2-s6-m4 - not a real failure"), as v1's did.

| # | Drill | How it is provoked | What must happen | Cost (derived) |
|---|---|---|---|---|
| 1 | A failing step | A buyers-mode tick whose inputs' `metadata.json` holds another config hash: `c1-ingest`'s existing check fails | The run ends `FAILED`; one `step_failed` line; the failed try has its record in `.failed/`; the incident opens. After the inputs are fixed, a new run resumes without computing a finished task again | under 0.1 USD |
| 2 | A failed DCNv2 arm | A full-customer tick on the smoke's customers, copied after its close half, with a failure injected into `o4-dcn` before it trains, or into one shard's `o6-dcn` between its scores and its Top-12s | `o7-decide` returns `lightgbm`; a release `degraded` with `ranker: lightgbm`; one `release_degraded` line; the service of the drill answers with `ranker: lightgbm` | about 0.2 USD; m4's plan |
| 3 | A refused publish | A copy where one shard's Top-12 file holds 11 ids for one customer | `o8-publish` refuses; the pointer does not move; the attempt is closed; one `publish_refused` line | about 0.2 USD |
| 4 | A manifest whose parts do not belong together | A copy where one shard's record names another week's pre-ranker sha256 | consistency check 5 refuses; as drill 3 | about 0.2 USD |
| 5 | Rollback and roll forward between two full-customer releases | A copy of the pipeline's pointer, the two releases (T4, K) and their serving forms; a drill service on it | The pointer moves to T4 and back to K; the drill service serves each within its poll period; no request fails, and the drill reports the request rate it reached (§11); `pointer/current.json` ends byte-identical to the file `o8-publish` wrote. The tick that would come next is unchanged by the rollback (§9.2) | the copy's storage and a few small jobs, under 0.2 USD |
| 6 | A quality alert on a doctored history | A copy of the monitoring history in which one channel's recall of two earlier weeks is raised by half and its flag set, as v1's drill did; the monitoring of T4's close is run again | the flag is raised for the third consecutive week; one `quality_alert` line; the incident opens | under 0.1 USD |
| 7 | The chains' recovery (the user's addition, §9.4) | A copy of the smoke's state after K. K's release is withdrawn; the pipeline `tick-chains` (guard, ingest and the close half's two chain tasks, the same components as the tick's) runs at the K anchor as attempt 2 | Each chain's parent is the checkpoint after T3 (in T4's release); the remade checkpoints equal the originals by the rule of §9.4 (the comparison `remade-chains`); the withdrawn release's files are untouched | about 0.1 USD |
| 8 | A task killed at its time limit (added on 2026-12-22) | A buyers-mode tick on a drill state, one task of which gets a time limit of a few minutes (`--limit o3-lgb=3`; it runs for about 8) | The platform stops the task; the run ends `FAILED`; the policy on a failed run opens an incident; the tick resumes without computing a finished task again. **The drill reports which of three traces appeared**: the task's own alert line, its own failed record (§6.3), and the run's own ERROR entry | not estimated yet: m4's plan |
| 9a | R12 served from a wrong checkpoint (added on 2026-12-22), first form | R12's vectors come from another checkpoint than the release names | the check `trace` refuses the release (§8.4) and the pointer does not move; one `publish_refused` line | not estimated yet: m4's plan |
| 9b | The same, second form (the user's word of 2026-12-22) | **Every** record names the wrong checkpoint, consistently, so the trace passes | the update's signals or the PSI flag it, and the alert line `score_source_flag` tells (§12.4). This is the case the trace cannot see | not estimated yet: m4's plan |

**No drill reads a label set**: stage 6's door refuses m4 and every drill state. Drill 7 reads T4's purchases for the two chains' updates, recorded first (`CHAIN_ROWS_PURPOSE`).

**What m3 built for them**, so that m4 changes no code of the tick (`configs/v2/tick.yaml`, `drills` and `failure_injection`; `orchestration/drills.py`; `hmrec.tick_v2.pipelines`):

- **the drills' states**, with their modes, customers and whether their releases are served, and the note, which every task of a run on such a state gets in its environment;
- **where a failure can be injected**: at the start of every unit (`o4-dcn:start`) and between `o6-dcn`'s scores and its Top-12s (`o6-dcn:scores`), beside the points m1 and m2 had; allowed on the drills' states and on none of m3's;
- **two options of `infra/operate.sh v2-pipeline-submit`**, checked before anything is compiled and refused on any other state: `--limit <task>=<minutes>` (always below the task's own limit) and `--inputs <folder>/<name>` (a doctored copy of the inputs, named after the drill's state);
- **the pipeline `tick-chains`** and **the comparison `remade-chains`** (§9.4).

**What m4's plan has to know** (found while building these):

- m4 runs m3's final images: an attempt copied while it is open continues only with the commit and the images that opened it.
- Drills 2, 3, 4, 6 and 9 start from a K tick copied after its close half, because the door refuses m4: `c2-evaluate` and `c3-samples` must be finished in the copy. Such a copy needs the open attempt's work state and the bootstrap under the drill's own name (the bootstrap alone is about 7.7 GiB, derived: m2's 7.4 and T3's vectors).
- Drill 1 as written gives `step_failed` only. To see `input_check_failed` too, its inputs need the real `metadata.json` and a transactions file whose new week is cut: `c1-ingest` reads that file from the folder it is given and compares no sha256.
- Drills 3 and 4 need the real files' types and a record that is consistent but for the one thing doctored. Otherwise `o8-publish` fails while it reads (`step_failed`), before a check can refuse the release (`publish_refused`).
- Drill 6 needs earlier weeks of the same mode in the doctored history, the last two of them flagged, and reads no label because `c2-evaluate` finds the closed week's values committed.
- Drill 9b's checkpoint must differ from last week's. A stale one gives a cosine of 1 and an overlap of 1, which one-sided limits do not flag; then the loss and the PSI are what can tell.
- On a copy of the smoke's state `psi:icf_pair_score` is flagged in every K tick, whatever R12 does (§12.4). So drill 9b is judged by R12's own signals (`item_cosine:r12`, `neighbour_overlap:r12`, `update_loss:r12`, `psi:seq_dot`), not by the mere presence of a `score_source_flag` line. With its policy in place, every such K tick opens an incident.
- The service's account can read every state whose name begins with `s6` (both of its bindings), so also the drills' (`infra/setup.sh`, section 11; checked on paper on 2026-12-22, as the user asked).

## 16. What is designed and not built

### 16.1 Built in later milestones of stage 6 (designed here)

- **m1**: the tick's tasks (`hmrec.tick_v2`), stage 6's label door (§4.2), the inputs view (§4.5), the pipeline definition (`orchestration/tick.py`), the operate commands for pipeline runs (§17.4). **Built in phase 1 (2026-12-18)**: also the probe for m2's loop (`orchestration/probe.py`, `configs/v2/quota_probe.yaml`); o3-lgb and o4-dcn train and commit the models, o5-shard and o6-dcn score the shards (point 3 of the decisions entry); o5 writes the LightGBM order a degraded release serves into a folder of its own (point 4); a close-only tick has no o8-publish (point 5). Not built in phase 1: the comparisons of §14.1, built first in phase 2 and committed before the T4 tick was submitted (`hmrec.tick_v2.compare`, `compare_chains`; `scripts/v2_tick.py --compare t4|close|chains`, three jobs; `docs/decisions.md`, 2026-12-18, "the comparisons of §14.1"), and full-customer mode (m2).
- **m1's phase 2 ran on 2026-12-18** (`docs/final_report.md` §10.2): the probe, the bootstrap, the T4 tick with a failure injected inside `o5-shard` and its resume, the close-only tick at K, and the comparisons of §14.1 (`hmrec.tick_v2.compare`, `compare_chains`); also the supersede command (§6.3) and the check of rule 8 (§6.6). What m2 needs that m1 showed is listed there.
- **m2**: releases, the pointer, rollback and withdrawal (`scripts/v2_release.py`), the chains' recovery (§9.4), the service (§11), the retention command (§13.1; it deletes nothing by default, and its first real deletion waits for the user's word), and v2's ticks and releases in the MLflow view. The view gets an experiment of its own for v2's cloud ticks and a registered model whose versions point to release manifests by key and sha256, as `hmrec.tracking.cloud` does for v1's cloud replay.
- **m2's phase 1 (2026-12-19)** built: full-customer mode (`hmrec.tick_v2.shards`, `shards_torch`, `buyers_view`, `serving_form`, `publish_full`), the releases' commands (`pointer`, `scripts/v2_release.py`), the service (`hmrec.serving_v2`, `hmrec.serving_release`, `Dockerfile.serving-v2`), retention (`retention`), one run per state in `infra/operate.sh`, the comparisons of §14.2 (`compare_full`, `check7`), the service's check (`service_check`, `scripts/v2_service_check.py`) and the MLflow view of v2's ticks and releases (`hmrec.tracking.v2_ticks`, `v2_releases`). Not built: the signals of point 12 of `docs/decisions.md`, 2026-12-19, "v2-s6-m2: phase 1 built".
- **m3's phase 1 (2026-12-22)** built: the closed week's files read once (§7), every table in one write (§6.6), the history rules (§12.3), killed tries (§6.3), log lines for every task, R12's loss and setting and the measurement of its repeats (§12.5; `hmrec.kept_weeks`), the score sources' monitoring (§12.4), the trace (§8.4), the timing of the move (`hmrec.tick_v2.move_timing`), the service's check (§11), and `infra/operate.sh v2-pipeline-lines`, which counts each task's lines in Cloud Logging. **After the approval, before the first job**: the alert line `score_source_flag` (§12.4), the list of the alert kinds (§12.6), the reading of m2's releases (§8.4, §14.3), the traces of a stopped task (§6.3), the degraded path's three gaps (§10), and what the drills need (§15).
- **What a task's log holds** (m3's part A; `docs/decisions.md`, 2026-12-22): a task's lines arrive as `ml_job` entries, a JSON line as `jsonPayload`, so a policy can match `jsonPayload.hmrec_alert` (an injected failure of m2 arrived with severity ERROR). m2 had found no lines because most tasks wrote none. A task killed at its limit wrote nothing itself in m2; the run's own entry (resource type `aiplatform.googleapis.com/PipelineJob`, severity ERROR) exists without it. From m3 on a unit asked to stop tries to write its line and its record first (§6.3).
- **m4**: the alert policies for the four new kinds (`release_degraded`, `publish_refused`, `tick_cost`, `score_source_flag`) and for a failed pipeline run, as a second proposal of `infra/setup.sh`, read by the advisor and run by the user (§21, answer 5). Then the nine drills, the lists of old states and images, and the close of stage 6. It changes no code of the tick (§12.6, §15).

### 16.2 Designed, not built in stage 6

- **Catching up more than one missed week** (§9.4).
- **A weekly schedule in production.** The replay has two ticks and the data end on 2020-09-22, so the schedule is deleted after the replay. A production schedule would run weekly, and `guard` would refuse a week whose data are not complete.
- **Policies on the service's error rate and latency**, as in v1 (`docs/v1/mlops.md` §10.1).
- **Load**: one connection, one instance, as in v1's measurements.
- **An online experiment, online metrics, a rule for re-selecting hyperparameters**: v1's designs (`docs/v1/mlops.md` §17) hold for v2 as designs.
- **Re-ranking at request time, an online feature store**: no, for v1's reasons (`docs/v1/mlops.md` §9).

## 17. The trial of the orchestrator

### 17.1 What it is

A toy pipeline, `v2-s6-m0-trial`, on the project's images, run **once by hand, once more by hand to resume, and once by a schedule**. It computes nothing of the system: each task writes a marker into the trial's state and one JSON line, and then does the one thing it tests. The trial's states are below `scratch/` (`scratch/s6m0-trial-hand`, `scratch/s6m0-trial-schedule`). **They are deleted only on the user's word, after their records are in `results/v2_s6_m0/`** (§21, answer 8), with the existing `v2-delete-scratch`. The trial's config is `configs/v2/orchestrator_trial.yaml`.

| Task | Machine | What it does | What it shows |
|---|---|---|---|
| `cpu` | `c4-highcpu-16`, the pipeline image (about 2 minutes) | writes a marker (write-once; "skipped" if it exists), records the runtime fields (machine type, logical CPUs, threads, the image digest from the environment), writes one JSON line | a named C4 machine, the runtime account, the `/gcs/` mount, our state written by a task, a JSON line arriving as `jsonPayload` |
| `gpu` | `n1-standard-8` with a T4, the GPU image | as `cpu`, and torch's CUDA device and the driver's `nvidia-smi` line | the GPU profile through the pipeline, with the driver's environment |
| `items` | `c4-highcpu-16` | outputs the list of loop items whose marker is missing | a task's output parameter from a custom-job task; a dynamic list |
| `item` (loop, parallelism 3, four items on the first run) | `c4-highcpu-16` | as `cpu`, holding its slot for about 90 seconds | the loop's limit: never more than 3 at once (from the tasks' times); 3 C4 jobs fit the quota. Whether an empty list works (second run) |
| `decide` | `c4-highcpu-16` | reads the state and outputs `a` or `b` | a condition (`dsl.If`) on a task's output: only branch `a` runs |
| `branch-a`, `branch-b` | `c4-highcpu-16` | as `cpu` | which branch ran |
| `fail` | `c4-highcpu-16`, after `decide` | exits with an error on the first run (the run's parameter `fail=true`); succeeds when `fail=false` | how a failure looks: the run's state, the task's state, its log, our state's `.failed/` folder, the failure policy "slow" letting the other branches finish |
| `after-failure` | `c4-highcpu-16` | `ignore_upstream_failure()`; reads the state and records what failed | the degraded release's pattern (§10) |

### 17.2 The runs

1. **By hand, `fail=true`**, on `scratch/s6m0-trial-hand`. The run must end `FAILED` with every task except `fail` finished (the failure policy "slow"), and `after-failure` run.
2. **By hand again, `fail=false`**, on the same state, caching off. Every finished task starts, finds its marker and records "skipped". `items` outputs an empty list. `fail` succeeds, and the run ends `SUCCEEDED`. This is how a rerun resumes (§6.3).
3. **By a schedule**: one schedule created with a cron a few minutes ahead, the most concurrent runs 1, the most runs 1 (if the API takes `maxRunCount`; otherwise the schedule is deleted after its first run). The run is `fail=false` on `scratch/s6m0-trial-schedule`. Afterwards the schedule is deleted and its absence checked.

### 17.3 What the trial must show (the report of phase 2 answers each)

1. **Every task is a custom job** with the named machine type and accelerator, the image digest, the runtime account of v2 jobs, the time limit, `restartJobOnWorkerRestart: false` and the labels. It is read back from the custom job's description. Whether `disableRetries` can be set, and what is set when it cannot.
2. **The GPU** is visible to torch in the GPU task, with the driver's environment of `v2-submit`.
3. **A task's output parameter** reaches the next task and a loop. An empty list works.
4. **The loop's limit** holds (at most 3 at once). It is read from the tasks' start and end times.
5. **The condition** runs one branch only.
6. **A failure**: how it looks in the run's state, the task's state and the logs; the failure policy "slow" letting independent tasks finish; `ignore_upstream_failure()` running `after-failure`.
7. **Resuming**: a second run skips every finished task by our state, with caching off, and the run succeeds.
8. **The schedule** starts a run at its cron time, as the pipeline account, and starts no second run.
9. **Logs**: where a task's lines appear (the Cloud Logging resource type and labels), where the run's own lines appear, and whether a JSON line arrives as `jsonPayload`. This is what the alert policies need (m4's since 2026-12-22).
10. **Costs**: **every custom job that exists for a run, whether or not a task of ours created it**, with its machine type and times (`infra/operate.sh v2-pipeline-jobs <run>`: every custom job of the region created while the run lasted, no label filter; ours carry the labels `pipeline` and `task`), so that a launcher machine shows up if there is one; the computed cost (each job's wall time × its machine type's price, plus 0.03 USD a run); the billing label `vertex-ai-pipelines-run-billing-id`, looked for in a later billing export. A launcher that does not run as a custom job is not in that list; only the bill would show it.
11. **Quotas**: three C4 tasks at once fit the region's custom-training quota; the GPU task runs. The documentation's quotas for pipelines (concurrent runs, tasks per run, a task's longest run time) are recorded as read. The page's figures were read through a summary, not verbatim, so they are confirmed against the console's quota page before they are cited.
12. **IAM**: the run works with the proposed least-privilege roles (§18). A refusal names the missing permission. The trial stops there, and the permission is added to the custom role that lacks it as a new proposal of `infra/setup.sh`, which the user runs (§21, answer 6). After three such rounds, the agent stops and asks the user whether the pipeline account gets the predefined role instead.

**It stops** at the first of these that fails in a way the design needs (1–8, 12), and reports with the evidence. The fallback, a driver of the project's own in a Cloud Run job, is decided then (the user's decision 1).

### 17.4 What phase 2 builds for the trial

Built on 2026-12-17, before the user's run of `infra/setup.sh`; nothing of it has run in the cloud yet.

- `src/hmrec/pipeline_trial/` and `scripts/v2_pipeline_trial.py`: the trial's task code. A marker is committed through a staging file and a rename, so a marker that exists is complete; every attempt has a record of its own (done, skipped, failed); a failed attempt's staging record is moved to `.failed/`; one JSON line per attempt. The work runs once per pipeline task (`hmrec.job_once`, keyed by the task's id, which the orchestrator puts into the task's arguments). It loads no package of the system's computation, and only the GPU task imports torch. It goes into the images through a tag `image-v2-s6-m0-1` after the branch's ci passed (the rule of 2026-12-02).
- `orchestration/` (a uv project of its own, §19): `trial.py` (the pipeline definition, from the trial's config) and `compile_request.py` (the body of a REST request: a pipeline run, or a schedule of one run). It is not in the images and imports nothing of `hmrec`. **Found while building it**: `kfp` 2.18.3's `ignore_upstream_failure()` fails on a custom-job task whose optional inputs are left at their defaults. The definition gives `after-failure` every input explicitly; the custom-job component drops empty values before it creates the job.
- **Found by the first runs** (`docs/decisions.md`, 2026-12-17): the custom-job component always writes a disk spec, `pd-ssd` by default, and a C4 machine refuses any boot disk but `hyperdisk-balanced`. So the trial config names the boot disk per machine. Every task's component is also named after its task, because Vertex AI names a run's task by its component.
- **The boot disk is the one v2-submit's jobs got** (the user's instruction of 2026-12-17, so that a task's times and costs compare with stage 5's like for like). `v2-submit` writes no disk spec, and Vertex AI picks one. Read back on 2026-12-17 (`infra/operate.sh v2-describe <job> json`, the job's `diskSpec`):

  | Machine | Stage-5 job read back | Boot disk Vertex AI gave it | The trial's tasks |
  |---|---|---|---|
  | `c4-highcpu-16` | `7708637754178928640` (v2-s5-m3, `eval-T`) | `hyperdisk-balanced`, 100 GB | `hyperdisk-balanced`, 100 GB |
  | `n1-standard-8` + T4 | `4232343726476754944` (v2-s5-m2, `dcn-K18`) | `pd-ssd`, 100 GB | `pd-ssd`, 100 GB |

  The trial config names both the type and the size per machine (`boot_disk`, `boot_disk_gb`), and the compile test checks them against these values. The size had been the component's default of 100 GB, which is the same. `v2-pipeline-jobs` shows the boot disk Vertex AI gave each job, so every run's tasks are read back too. The boot disk is billed on a SKU of its own (stage 5: `boot disks of the jobs`, outside the computed cost, `results/v2_s5_m4/billing_compare.csv`). With the same disk, a task's disk cost per hour is a stage-5 job's.
- **A task's id is a signed 64-bit integer**: Vertex AI resolves `{{$.pipeline_task_uuid}}` to it for every task, and about half are negative. A negative id gives the key `{unit}-n{digits}` of `hmrec.job_once` (`docs/decisions.md`, 2026-12-17); the first version gave such a task a random key. `{{$.pipeline_job_uuid}}` resolves to the run's number.
- **A change to the draft**: `fail` runs after `decide`, not after `cpu`. So at most 3 C4 tasks run at once (the loop's 3, then `decide`, then `branch-a` and `fail`), which is the region's quota of 3 jobs of `c4-highcpu-16`.
- `infra/operate.sh`:
  - `v2-pipeline-submit` builds the request in a temporary folder outside the repository and compiles it in `orchestration/`'s environment, from committed code. Then it calls the REST API through `v2_rest`, which hands the operator's token to curl on its standard input. It refuses while a run of the same state or any v2 custom job has not ended;
  - `v2-pipeline-describe`, `v2-pipeline-wait`, `v2-pipeline-list`, `v2-pipeline-cancel` and `v2-pipeline-logs` (the run's own log lines). Their answers are shown with the project's names masked: the project id, the v2 bucket, and the project's number itself wherever it stands as a number of its own (read once per command from the resource name of an enabled service, because the Resource Manager API is not enabled in the project; never printed; the user's instruction of 2026-12-17). A run's or a job's id is another number and stays. A read (a GET) is tried again up to 3 times after an error, because one broken transfer stopped a wait; a write is never repeated;
  - `v2-pipeline-jobs`: every custom job of the region created while a run lasted, ours or not, with its machine type, boot disk and times (point 10);
  - `v2-schedule-create` (one run at a given UTC minute: at most 1 run, at most 1 at once, a window of 30 minutes either side), `v2-schedule-list` and `v2-schedule-delete`. **The cron is the minute of every hour, with no time-zone prefix** (`33 * * * *`): Vertex AI refused `TZ=UTC` in two forms, and a cron without a prefix fires in UTC. An hourly cron fires exactly once in the window, whatever the zone;
  - `v2-pipeline-entries run|task` (whole log entries, masked: point 9) and `v2-pipeline-quotas` (Vertex AI's quotas from Service Usage: point 11), both read-only.
- `scripts/v2_record_job.py` and `hmrec.cloud_costs` record two new kinds in `jobs.csv`:
  - kind `pipeline-task`: a pipeline's tasks, by their custom job ids;
  - kind `pipeline-run`: one row per run for its fee, from `configs/v2/cloud.yaml`'s new `pipeline_run_fee`.
- CI's job "orchestration" (the advisor's condition, built in m0): `orchestration/`'s environment from its lock, the compile test, ruff and pyright.
- Tests:
  - the trial's task code (`tests/unit/test_pipeline_trial_*.py`) and its import rules;
  - the compile test (`orchestration/tests/`, the standard library's `unittest`);
  - the fee's rows (`tests/unit/test_cloud_costs.py`);
  - the pipeline commands' rules (`tests/unit/test_infra_rules.py`).

### 17.5 The job plan of the trial

Recorded before the first job in `results/v2_s6_m0/job_plan.csv`. The prices are those of `configs/v2/cloud.yaml` (C4 0.7824784 USD an hour; `n1-standard-8` with a T4 0.8394977), and the fee is the pricing page's 0.03 USD a run (read on 2026-12-17).

| Run | Tasks | CPU minutes | GPU minutes | Realistic | Worst |
|---|---|---|---|---|---|
| By hand, `fail=true` | 11 (cpu, gpu, items, 4 items, decide, one branch, fail, after-failure) | 13 | 3 | 0.2415 USD | 0.4530 USD |
| By hand, `fail=false` (resume) | 7 (the loop is empty) | 6 | 1 | 0.1222 USD | 0.2145 USD |
| By the schedule, `fail=false`, a fresh state | 11 | 13 | 3 | 0.2415 USD | 0.4530 USD |
| **Total** | 29 tasks, 3 runs | 32 | 7 | **0.6052 USD** | **1.1205 USD** |

**Basis**:

- a small task is about 1 minute of a running machine (the stage-5 jobs that only read and wrote records took 0.5–1.0 minute, `results/v2_s5_m0/jobs.csv` and `results/v2_s5_m2/jobs.csv`);
- a loop item holds its slot for about 1.5 minutes;
- the GPU task is 3 minutes;
- the worst case doubles the minutes, but not the run's fee.

m0's cap is 1.5 USD.

**Not in the plan: a launcher machine.** Whether a pipeline step adds a billed machine of its own beyond its custom job is not known before the first run (§17.3, item 10). So after each run, the computed cost of every custom job the run created is recorded, any launcher included. The next run starts only if the spent cost plus the next run's worst case, with the launchers the first run showed, stays within the cap; otherwise the agent stops and asks (`configs/v2/orchestrator_trial.yaml`).

### 17.6 The trial's result (2026-12-17)

The report is `docs/final_report.md` §10.1, with the answer to each point of §17.3 and the plan against actual; the findings and the fixes are in `docs/decisions.md` (the entries of 2026-12-17).
- **Every point held**, and none of 1–8 and 12 failed in a way the design needs: the fallback (a driver of the project's own in a Cloud Run job) is not needed.
- **Run 1** (`fail=true`) ended `FAILED` as designed after its two first submissions stopped on the project's set-up: Vertex AI's service agent needed the token-creator role on the pipeline account (§18), and a C4 machine takes only the boot disk `hyperdisk-balanced`. **Run 2** (`fail=false`, the same state) skipped every finished task by its marker and succeeded. **Run 3**, started by a schedule at 14:55:00 UTC on a fresh state, succeeded; the schedule completed after one run and was deleted.
- **Not in the plan, and found**: a custom job's provisioning took 12–665 s (median 94 s); no launcher machine appeared as a custom job; the operator cannot read the project's number through the Resource Manager API (not enabled), so `infra/operate.sh` reads it from an enabled service's name.
- **Not tested**: whether a fourth C4 job waits for the quota or fails (§4.3's parallelism of 4). The trial's graph never had four at once.
- **The cost**: 30 custom jobs in 5 runs, 0.3336 USD computed (start to end, plus 0.03 USD a run), 1.1496 USD counting each job from its creation, of m0's cap of 1.5 USD.
- **The trial's states** are kept until the user's word; their records are copied into `results/v2_s6_m0/trial_records/` (§21, answer 8).

## 18. The proposed change of `infra/setup.sh`

**A proposal: the advisor reads it, and the user runs it** (rule 6). It adds section 11 to `infra/setup.sh`, the matching removals to `infra/teardown.sh`, and four names to `infra/env.example`. **No new API**: Vertex AI (`aiplatform.googleapis.com`), Cloud Run, Logging and Monitoring are enabled already. The Vertex AI schedule needs no Cloud Scheduler job.

| # | New | What it may do | Why | Used from |
|---|---|---|---|---|
| 1 | **Service account** `V2_PIPELINE_SERVICE_ACCOUNT_NAME`: the pipeline account | — | A pipeline run runs as an account. The steps run as the runtime account of v2 jobs, which keeps exactly its two grants. Only the pipeline account may start custom jobs, so no task's code can | m0 |
| 2 | **Custom role** `V2_PIPELINE_RUNNER_ROLE`, on the project, to the pipeline account | create, get and cancel custom jobs; read and create the region's metadata store; create, read and update the run's metadata (artifacts, contexts, executions, their links) | A task is a custom job the run creates and watches. Vertex AI Pipelines records every run in the region's metadata store. The predefined role the documentation names (`roles/aiplatform.user`) reaches every Vertex AI resource (models, endpoints, notebooks) | m0 |
| 3 | `roles/iam.serviceAccountUser` **on the runtime account of v2 jobs**, to the pipeline account | attach that one account to a custom job | The tasks run as the runtime account of v2 jobs, which the run's custom jobs name | m0 |
| 4 | `roles/storage.objectUser` on the v2 bucket, to the pipeline account, **with an IAM condition**: objects below `pipelines/` only (and the bucket itself, for listing) | read and write the pipeline root | Vertex AI writes the run's task outputs there. The account reaches no state, no input | m0 |
| 5 | **Custom role** `V2_PIPELINE_OPERATOR_ROLE`, on the project, to the operator | create, get, list and cancel pipeline jobs; create, get, list, update (pause, resume) and delete schedules; get the metadata store | `infra/operate.sh` submits, watches and cancels runs and creates the trial's and the replay's schedule. The existing custom role `V2_JOB_OPERATOR_ROLE` is left as it is | m0 |
| 6 | `roles/iam.serviceAccountUser` **on the pipeline account**, to the operator | attach the pipeline account to a run or a schedule | A run that runs as an account may be created only by someone who may act as it (the documentation: the submitter gets this role on the account) | m0 |
| 7 | **Service account** `V2_SERVICE_RUNTIME_SERVICE_ACCOUNT_NAME`: the runtime account of v2's service | — | The service of v2 runs as an account of its own (the user's decision 3) | m2 |
| 8 | `roles/storage.objectViewer` on the v2 bucket, to the service's account, **with an IAM condition**: objects below `states/s6` only (and the bucket itself, for listing) | read the stage-6 states | The service mounts the pipeline's state read-only. It cannot read the inputs, the frozen states or any other state | m2 |
| 9 | `roles/logging.logWriter` on the project, to the service's account | write log entries | Its request lines and alert lines | m2 |
| 10 | `roles/iam.serviceAccountUser` on the service's account, to the operator | attach that account to the service | The operator creates the service (`create-service`'s pattern) | m2 |

**Added by m2** (proposed on 2026-12-22, read by the advisor against Google's documentation and run by the user the same day; `docs/decisions.md`). With it the service's mount succeeded:

| # | New | What it may do | Why | Used from |
|---|---|---|---|---|
| 11 | `roles/storage.objectViewer` on the v2 bucket, to the service's account, **with a second IAM condition**: the folder names below `states/s6` only (`projects/_/buckets/<v2 bucket>/folders/states/s6…`) | list the stage-6 state folders | The service mounts one folder of the bucket. Cloud Storage FUSE then asks for that folder's storage layout, and Cloud Storage checks `storage.objects.list` on the FOLDER, a resource the condition of item 8 does not name. The refusal in the service's log names the permission and the resource | m2 |

Item 8 stays as it is, and `infra/teardown.sh` already removes every binding of the role to the account, whatever its condition. The grant opens no object: an object's resource name has the form `…/objects/<name>`, never `…/folders/<name>`. **m4's drills deploy a drill service on a drill state** (`states/s6m4-drill-<n>`): both bindings cover its name, because both cover the names that begin with `states/s6`; before m4's phase 2 this is checked again on paper.

**What was not proposed in m0:**

- the alert policies of stage 6 (m4, after the trial and m3 showed what a failed run logs);
- any grant to a Google-managed service agent. If the schedule or the run needs one, the trial shows the refusal and the user decides.

**The permissions of role 2 are the trial's first test.** The list is Vertex AI's metadata and custom-job permissions as the documentation of a custom service account names them (`aiplatform.metadataStores.get`, `storage.objects.create`, `storage.objects.get`, and `aiplatform.metadataStores.create` on the first run), plus what the run's metadata writes need. If `gcloud iam roles create` refuses a permission name, the script stops before it grants anything.

**The trial's first run was refused before any task** (2026-12-17, `docs/decisions.md`): Vertex AI's service agent needs `roles/iam.serviceAccountTokenCreator` to get a token for the pipeline account. The grant was proposed on the pipeline account only, approved and run by the user, and the two older comments of `infra/setup.sh` that said no service agent gets a grant were corrected. **If a refusal again asks for a grant to a Google-managed service agent on one of our accounts**, it is proposed the same way, on that one account, and the trial stops for the review.

**If a run is refused for a permission** (the advisor's answer 6): the error names it, and the trial stops. The permission is added to the custom role that lacks it, as a new proposal of `infra/setup.sh` that the user runs; then the trial goes on. **After three such rounds, the agent stops and asks the user** whether the pipeline account gets the predefined role `roles/aiplatform.user` instead.

`tests/unit/test_infra_rules.py` is brought up to date with the proposal:

- the count of grants goes from 27 to 35 (the eight grants above);
- the runtime account of v2 jobs keeps its two roles;
- the two custom roles hold exactly their listed permissions;
- every new grant has its `# GRANT: ... WHY:` comment.

## 19. The packages to approve

**Approved by the user on 2026-12-17, as proposed** (rule 7; `docs/decisions.md`, "v2-s6-m0: phase 1 approved"):

| Package | Version | Why | Environment |
|---|---|---|---|
| `kfp` | 2.18.3 | Define and compile the pipelines (Kubeflow Pipelines SDK v2): components, the loop, conditions, `ignore_upstream_failure()` | **`orchestration/`, a uv project of its own** with its own `pyproject.toml` and `uv.lock`, on the laptop only |
| `google-cloud-pipeline-components` | 2.23.1 | `create_custom_training_job_from_component`: every task as a custom job with a named machine type, a service account and a time limit (§3) | the same |
| their dependencies | as locked, among them `google-cloud-aiplatform` 1.165.1, `kfp-pipeline-spec` 2.18.3, `kfp-server-api` 2.18.3, `kubernetes` 30.1.0, `protobuf` 6.33.6 | pulled by the two | the same |

- **Why a project of its own.** Adding the two to `pyproject.toml` as a dependency group would change the project's one lock for everyone. Measured on a copy of the lock outside the repository, on 2026-12-17: `uv lock` replaced `protobuf` 7.36.2 by 6.33.6 and added 19 packages. `protobuf` 7.36.2 is what MLflow and DVC (the tools environment) and the Google libraries of the lock use today.
- **Nothing changes in `.venv`, `.venv-tools` or any image.** The images need neither package: a task runs the project's own command in the project's image, and Vertex AI adds what it runs around it.
- **Python 3.12**: `kfp` requires 3.9 or later and the pipeline components 3.8 or later (PyPI, 2026-12-17).
- **Lint and tests.** `make lint` runs ruff on `orchestration/` too (ruff needs no import). pyright and the compile test run in `orchestration/`'s environment (`make orchestration-check`). The folder is not in any image, so the image's CI job does not see it. **A CI job of its own** (the advisor's condition, by m1) installs `orchestration/`'s environment from its lock and runs the same check: the pipeline definition is production code.

## 20. The cost plan of stage 6

Derived from the records named. Each milestone writes its own `job_plan.csv` before its first job.

| Milestone | What runs | Realistic | Worst | Basis |
|---|---|---|---|---|
| m0 | the trial (§17.5) | 0.61 USD | 1.12 USD | the trial's plan; cap 1.5 USD (the user's decision 6) |
| m1 | the T4 tick in buyers mode, the close-only tick, the comparisons, one rerun after an injected failure | about 1.0 USD | about 2.0 USD | stage 5 m0's T4 week (§4.4) and its chains' jobs, 2 minutes each |
| m2 | the two full-customer ticks, §7's check task, the comparisons | about 8.6 USD | about 13 USD | 2 × 4.15 USD (§4.4), §7's check task about 0.16 USD (12 CPU minutes), the comparisons about 0.1; the worst case is 1.5 times |
| m3 | R12's repeats, the signals' history, the move at full size, the smoke again, the K tick trained twice, the reading of m2's releases | 4.25 USD | 6.66 USD | `results/v2_s6_m3/job_plan.csv` (2026-12-22): 88 jobs, 4 of them added with the approval; cap 9 USD (the user's decision 2 of 2026-12-22) |
| m4 | the nine drills | about 1.2 USD for the first seven | about 2.5 USD for the first seven | §15; drills 8 and 9 are not estimated yet; cap 4 USD |

The rows of m0 to m2 are the plan of 2026-12-17. **Measured**: m0 0.3336, m1 1.1176, m2 11.7094 and m3 3.8829 USD, 17.0435 in all (`docs/final_report.md` §9, §10.3, §10.4). **The cap of stage 6 is 26 USD** (it was 20; the user's decision 2 of 2026-12-22): with m4's cap it would reach 21.04 USD (derived).

**Storage at rest**: about 170 GiB for the pipeline's state while both weeks are kept whole (derived: 2 × 82 GiB plus the bootstrap), about 3.4 USD a month at 0.020 USD per GiB-month. With m2's retention (§13.1), about 1.7 USD a month less.

## 21. Questions for the advisor, and the answers

**Answered by the advisor's review of 2026-12-17** (`docs/decisions.md`, "v2-s6-m0: phase 1 approved"). Each question is kept as it was asked; its answer follows it.

1. **The chain rule for a week without labels** (§9.4, drill 7 and m2's K tick). R6's part of v2-s5-m0's rule needs the labels of the week the checkpoint predicts, and the Kaggle week has none. Proposal: R6 takes R12's label-free form on `tt_dot` (correlation at least 0.999, mean absolute difference at most 1.0e-3 of the mean absolute value), and bit equality is reported. **Answer: agreed. Also reported: bit equality, and the share of customers whose R6 list is identical** (§9.4).
2. **Two reads of T4's labels inside the pipeline**: m1's close-only tick (buyers mode) and m2's K tick (full-customer). Both close T4 inside the pipeline, through stage 6's door, recorded first. Is m1's close wanted? Without it, the close half is first run in m2, at full cost. **Answer: yes. Both reads are a verification of the pipeline, through stage 6's door, recorded first, and their numbers must equal the records** (§14.1).
3. **Deleting under `states/`** is forbidden today. Retention in m2 (§13.1) and the proposal for old states (§13.3) each need a command limited to named folders, and the user's rule changed for it. **Answer: m2 builds a command limited to the named folders of a closed week of a stage-6 state, which lists what it would delete and deletes nothing by default. Before its first real deletion, the agent stops and asks the user, with the sizes. `AGENTS.md`'s rule is changed only for this command. The 12 old states and the images stay for m3** (§13.1). Since 2026-12-22 nothing is deleted before the end of the project (rule 11 of §2).
4. **The same-week monitoring in the replay** raises nothing (two full-customer weeks, §12.3). The proposal is to accept it as v1 did, rather than seed full-customer history from buyers-mode weeks, which are another population. **Answer: agreed: the same-week rules record and raise nothing in the replay, as in v1** (§12.3).
5. **The alert policies of stage 6** need a second proposal of `infra/setup.sh` in m3, once the trial has shown what a failed run logs. That is outside "setup.sh changes only in m0". **Answer: agreed: a second proposal in m3, read by the advisor and run by the user.** (It is m4's since 2026-12-22.)
6. **The least privilege of the pipeline account** (§18, role 2) is a list the trial tests. If a permission is missing, the choice is to add that permission or to use `roles/aiplatform.user`. **Answer: add the permission the refusal names to the custom role, as a new proposal the user runs. After three such rounds, stop and ask the user whether the pipeline account gets the predefined role instead** (§18).
7. **Submitting through the REST API** with the operator's token from `g` (§3). No `gcloud` command creates a pipeline job. **Answer: agreed. The operator's token is never printed, logged or written to a file, and the compiled pipeline stays outside the repository** (§3).
8. **The trial's states are under `scratch/`**, so the existing `v2-delete-scratch` can remove them after their records are copied. **Answer: agreed. They are deleted only on the user's word, after their records are in `results/`** (§17.1).

## 22. The configs this design names

| File | What it holds | Status |
|---|---|---|
| `configs/v2/tick.yaml` | the states, the bootstrap's sources, the replay's anchors, the two modes, the tasks with machines, time limits and dependencies, the loop's parallelism, the release's fields and checks, the acceptance rules of m1 and m2, the per-tick plan | **final** since m1 (2026-12-18). m2 and m3 added what they need, each before its first job; m3 adds one task, `o4-ready` (§10), and changes two values of a tick, the time limit and the planned minutes of `c3-samples` (§7) |
| `configs/v2/tick_monitoring.yaml` | the monitoring rules and the publish checks of §12 | **final** since m1's first tick; never changed after a result (rule 4) |
| `configs/v2/score_sources.yaml` | the score sources' signals, the formula of their limits, where their history lies (§12.4) | **final** (m3, before any history was read) |
| `configs/v2/score_source_limits.yaml` | the limits the formula gives, PSI's bin edges and reference counts, the strengths of F1–V4 | written once in m3's phase 2, before the smoke |
| `configs/v2/r12_repeats.yaml` | the measurement of R12's repeats on V4 (§12.5) | **final** (m3, before its first job) |
| `configs/v2/orchestrator_trial.yaml` | the trial (§17): its tasks, runs, states, pipeline root, prices, cap | **final** (phase 2, 2026-12-17); read by the trial's code; never extended after a result |
| `results/v2_s6_m0/job_plan.csv` | the trial's job plan | written before the first job |
