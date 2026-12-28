# MLOps for v2 (stage 6): the design

**Status**: v2-s6-m0, 2026-12-17. **Phase 1 was approved by the advisor's review on 2026-12-17**; the answers to the eight questions are in §21 and in `docs/decisions.md` ("v2-s6-m0: phase 1 approved"). **Phase 2, the trial of the orchestrator, ran on 2026-12-17** (§17.6; `docs/final_report.md` §10.1): every point of §17.3 held, and the design needs no change. **v2-s6-m1's phase 1 built the tick** (2026-12-18, `docs/decisions.md`, "v2-s6-m1: phase 1 built"), with five points where building it showed the design wrong or missing. **The advisor's review of 2026-12-18 agreed all five as built** (`docs/decisions.md`, "v2-s6-m1: phase 1 approved"), and this document states each of them as built: the work state of an attempt (§6.1), the bootstrap's wide tables (§6.2), training and scoring as separate tasks (§4.2), the LightGBM-alone order's folder (§10), no publish in a close-only tick (§4.2), and o7-decide's plan default (§10). **v2-s6-m1's phase 2 ran on 2026-12-18** (`docs/final_report.md` §10.2): every rule of §14.1 held. It added, by the user's decisions of 2026-12-18, the supersede command (§6.3) and rule 8, one writer per object (§2, §6.6). **v2-s6-m2's phase 1 built full-customer mode, the releases' commands, the service, retention and the comparisons of §14.2** (2026-12-19, `docs/decisions.md`, 2026-12-19, "v2-s6-m2: phase 1 built"); its points that differ from this design were agreed as built and are stated where they apply. **v2-s6-m2's phase 2 ran both full-customer ticks** (2026-12-18 to 2026-12-22; `docs/final_report.md` §10.3): every comparison of §14.2 passed, two by rules corrected after a result, and v2's service answers from the published release. **v2-s6-m3 is finished** (2026-12-22): its phase 1 built the tick's fixes, the score sources' monitoring (§12.4) and the measurement of R12's repeats (§12.5) (`docs/decisions.md`, 2026-12-22, "v2-s6-m3: phase 1 built"). The advisor's review approved it on 2026-12-22 with four additions, built before its first job, so that m4 changes no code of the tick ("v2-s6-m3: phase 1 approved"): an alert line of its own for a score source (§12.4), every alert kind with the place that writes it (§12.6), what this code can do with a state of m2 (§8.4), a killed task's own traces (§6.3), the degraded path as it can run (§10), and what the drills need (§15). **v2-s6-m3's phase 2 ran on 2026-12-22** (`docs/final_report.md` §10.4): every rule of §14.3 held, R12's update runs under torch's deterministic algorithms from its final images on (§12.5), and the score sources' limits are in force (§12.4). **v2-s6-m4 started on 2026-12-23**: its phase 1 built the proposal of the alert policies (§12.6, §18), the runbook (§12.7) and the drills' plan and tooling (§15), without a cloud job (`docs/decisions.md`, 2026-12-23, "v2-s6-m4 starts"). It was approved the same day, with four corrections made before any drill ran ("v2-s6-m4: phase 1 approved"). **Its phase 2 ran on 2026-12-23** (§15.6; `docs/final_report.md` §10.5): ten alert policies exist, every drill passed every one of its committed rows, and the lists of §13.5 are made. **v2-s6-m5 built the two checks of a chain's checkpoint** that m4 had designed (the user's decision of 2026-12-24; §8.5). Its phase 1 was approved the same day as built (`docs/decisions.md`, 2026-12-24, the entries of v2-s6-m5). **Its phase 2 ran on 2026-12-24** (`docs/final_report.md` §10.7): every judged row of its smoke and of drill 10 passed, on the first try. **Stage 6 was closed on 2026-12-25**, with the bill of its days (`docs/final_report.md` §9, Table 7). The user's decisions and the rules of stage 6 are recorded in `docs/decisions.md` (2026-12-17, "v2-s6-m0 starts"). Where this document and `docs/proposal.md` differ, `docs/proposal.md` governs the system and this document governs how the system runs.

Every number here comes from a result table or a decisions entry. A derived number says how it was derived. A threshold without a formal source says so.

The documents got their present places on 2026-12-26 (v2-s7-m1). Older text here still writes the old paths; [`docs/README.md`](../README.md) says what each one means now.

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
14. The acceptance of m1, m2, m3 and m5
15. The nine drills, and drill 10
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
- **Several models.** A v2 tick trains or updates six models: R5's weekly fit, R6's and R12's chains, the pre-ranker, and two ranker arms. A **release manifest** binds the models of one week, so that a release is published, rolled back or withdrawn as a whole.
- **Two ranker arms.** The lock serves the blend of S2-f1 and C (`configs/v2/rank.lock.yaml`, `serve: blend`) and names the LightGBM arm alone as its alternative (`alternative: serve: lightgbm`). When the DCNv2 arm fails, the alternative is published and marked **degraded**.

**Nothing of the system changes.** No lock, feature or model setting is touched. Every value of the system comes from the functions of stages 2–5, called by import, as stage 5's full-customer run (v2-s5-m2, `hmrec.kaggle`) and its buyers path (v2-s5-m0, `hmrec.final_test`) already call them. New code moves files, checks them, records them and decides what to publish. It computes no candidate, feature, score or metric of its own.

**The milestones** (the user's task of 2026-12-17; the old m3 was split into m3 and m4 by the user's decision 1 of 2026-12-22):

| Milestone | What it does |
|---|---|
| m0 | This design, the rules fixed before any tick, the trial of the orchestrator (§17) |
| m1 | The tick as a pipeline, rehearsed in buyers mode on T4 (§14.1) |
| m2 | The two full-customer ticks of the replay (anchors 2020-09-16 and 2020-09-23, started by the scheduler), the releases, publishing, the service, the retention of the pipeline's own state (§14.2) |
| m3 | The tick's fixes (§4.4, §6.3, §6.6, §7), the monitoring of the score sources (§12.4), R12's reproducibility (§12.5), the smoke again (§14.3) |
| m4 | The alert policies (§12.6), the runbook (§12.7), the nine drills (§15), the lists of everything that costs or exists (§13.3 to §13.5), the close |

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
11. **From 2026-12-22 to the end of stage 6 nothing was deleted**: no state, no image, no retention deletion (the user's decision 3 of that day). m4 and m5 listed. The user decided everything once, on 2026-12-25: the clean-up `v2-s7-m0` (§13.6).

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

**Cost of the orchestrator itself**: "a run execution fee of $0.03 per Pipeline Run", and the machines of the components "at the same rate as for Managed Training" (Vertex AI pricing page, read on 2026-12-17). The bill of v2-s5-m4 charged the C4 machines under the SKU "Vertex AI: Training/Pipelines on C4 Instance Core/RAM in Iowa", so the pipeline's tasks are billed under the SKUs the computed cost already checked (`docs/final_report.md` §9, Table 5). **The bill of stage 6's days showed both** (`docs/final_report.md` §9, Table 7): a run's fee is 0.03 USD, under a SKU of its own, and a task is billed from its start to its end under the training SKUs. The wait for its machine is not billed, nor was a task that was cancelled by hand; a task stopped at its time limit is.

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
| `c4-chain-r6`, `c4-chain-r12` | close | GPU | the parent checkpoint (§9.4); the closed week's purchases (recorded first, `CHAIN_ROWS_PURPOSE`) | one locked update each: the checkpoint after the closed week, with its parent | the parent's sha256 differs from its record; the update's rows are not that week's; a non-finite loss; since m5 also a file that names another week than it should (the parent, the new file, and the file of a finished task before it is skipped), and an update that changed no tensor (§8.5) |
| `o1-base` | open | CPU | the customer map (full-customer) or the frozen buyers list (buyers); the tick's transactions | the query list, the shards table, R5's one fit at `a` with every customer's factors | the shards do not partition the query list |
| `o2-prerank` | open | CPU | the pre-ranker samples of the 4 weeks before `a` | the pre-ranker of `a` by `configs/v2/prerank.lock.yaml` | a window's samples differ from their record |
| `o3-lgb` | open | CPU | the ranker samples of the window | S2-f1 (1,000 trees, read at the lock's 600) | as above; the lock's checks of `hmrec.ranker.v2_entry` |
| `o4-dcn` | open | GPU | the same samples | C, seed 42 (3 epochs at the rate 0.0005) | a non-finite loss (stops the task; the tick goes on degraded, §10) |
| `o4-ready` (m3) | open | CPU | the state | `yes` if C of the week is there, else `no` (§10) | — (it runs even when `o4-dcn` failed) |
| `o5-shard` (one per shard) | open | CPU | the chains' new checkpoints; R5's fit; the three models | the shard's candidates (the six channels of `configs/v2/recall.lock.yaml` at their quotas), table at depth 800, panel, wide table, LightGBM scores at 600 trees | every existing check of stages 2–5's steps (schemas, the panel's 300 rows a query, the columns configs); since m5 also a chain's checkpoint that names another week, before the first step (§8.5) |
| `o6-dcn` (one per shard; only if `o4-ready` says `yes`) | open | GPU | the shard's panel and wide table; C | the shard's DCNv2 scores, the blend's and the LightGBM arm's Top-12 | as `o4-dcn` |
| `o7-decide` | open | CPU | the state | `blend`, `lightgbm` (degraded) or `stop` (§10) | — (it runs even when a DCNv2 task failed, §10) |
| `o8-publish` | open | CPU | everything of the attempt | the release manifest, the serving form, the same-week monitoring rows, the pointer | every publish check that stops (§12.2) |

**As built in v2-s6-m1, agreed on 2026-12-18** (`docs/decisions.md`, "v2-s6-m1: phase 1 built", points 3 and 5):

- **A model is trained by its own task, and a shard is scored by another.** `o3-lgb` trains S2-f1 with stage 5's training function and commits the model; `o5-shard`'s score step calls stage 5's `commit_target`, which finds the model committed and only scores. `o4-dcn` trains C and keeps its `model.pt`; `o6-dcn` scores its shard with that saved model, as v2-s5-m2 scored K's shards (stage 5's `commit_target` of DCNv2 would train C again when the shard's scores are missing).
- **`o5-shard` runs its steps kind by kind**, each step in its own process: the candidates (part C's steps), the pre-ranking week (stage 4's steps), the panel, the wide table, the LightGBM scores, the LightGBM-alone order. A step whose record exists is skipped by the step itself, so a rerun of a failed `o5-shard` skips its finished steps.
- **A close-only tick has no `o8-publish`.** `guard` runs its close tasks only (`opens: no`); the tick is done when every close task has its record. `c3-samples` is on the torch side (stage 3's week module, as v2-s5-m2's samples module was).

**Stage 6's door to T4's labels** (designed; built in m1): `hmrec.eval.s6_close_labels`. It refuses every week but T4, and every caller but the close tasks `c2-evaluate` and `c3-samples` of a stage-6 tick whose anchor is 2020-09-23. It records each read first, in `label_access_{task}.csv` of the tick's state, with a purpose of its own. It imports no metric. The open half of a buyers-mode tick reads no label: its buyers are a frozen list read as a file (§5). **Since 2026-12-22 the door is open for v2-s6-m3 only** (the user's decision 6 of that day): for the two close tasks and `c3-check`, on the states of m3's smoke and nowhere else, and for one read by `c3-check` on each check state. m1's and m2's jobs are refused. guard, too, refuses a job whose milestone is not its state's (`configs/v2/tick.yaml`, `states`). **Since 2026-12-24 the door is open for v2-s6-m5 only** (the user's decision 2 of that day): for `c2-evaluate` and `c3-samples` of the K tick of m5's smoke, `states/s6m5-smoke`, and for nothing else. `c3-check` is refused, and so are m3's jobs, m3's states and the state of m5's drill.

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
| Whether a task's work is done | **Not used.** Execution caching is on by default ("If the enable caching argument is not specified, execution caching is used"); every run is submitted with `enable_caching=False` | **Decides.** A task whose record `task.json` exists is finished; the task starts, sees it, records "skipped" and ends. Since m5 the two chain tasks first ask their checkpoint for its week, and fail if it is another one (§8.5) |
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

**After the close.** Once `c3-samples` of the next tick has finished and its record exists, week `w`'s full tables are no longer read by the pipeline. Its first group's vectors, fit and partner lists still are, by `o8-publish` of the same run (from v2-s6-m3 on, §12.4). Deleting them is retention's question (§13.1).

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
| `chains.r6`, `chains.r12` | the checkpoint and its sha256; **its parent**: the release that holds the parent checkpoint (or `bootstrap`), the parent's key and sha256; the update's week, new rows and replay rows; since m5 how many tensors the update changed (§8.5) |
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
3. **The chains**: each checkpoint's parent is the checkpoint of the latest release before this anchor that is not withdrawn (or the bootstrap's). Its update week is the week before the anchor, and the parent file's sha256 equals its record. **Since m5 the file is asked too**: each checkpoint names in its own metadata the week it was trained on, the check passes only if that is the expected week, and its row says both (§8.5).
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

**The trace ends at a file's sha256.** It says which checkpoint a feature was computed from, not what that checkpoint is. In drill 9b every record named the same wrong file, and the trace passed. What the file is, the file itself says: §8.5.

### 8.5 What a checkpoint says of itself (m5)

**The gap** (m4's finding, §15.6). The release checks compared records, and a record can be written for any file. In drill 9b an older checkpoint of R12 stood under the update's name, every record named it, and the release was published. A checkpoint one, two or three weekly updates behind raised no signal either.

**Two checks close it** (the user's decision of 2026-12-24; `hmrec.tick_v2.chain_weeks` and `hmrec.frozen_candidates.chains`). A checkpoint that fails one of them **stops the tick, and no release is made with it**. They add no task, no setting and no kind of alert line.

**1. The week the file names.** Every weekly update writes into the file it saves the week it was trained on (R12: `trained_week`; R6: `fold`). Every task that opens a chain's file asks it first:

| Where | The file | The week it must name |
|---|---|---|
| `c4-chain-r6`, `c4-chain-r12`, before the update | the parent | the week before the closed one |
| the same, on a state's first tick | the bootstrap's file, then its copy | the bootstrap's last week |
| the same, after the update | the new file, as committed | the closed week |
| the same, when the task was finished before and is skipped by its record | the file in the work state | as after the update, or as after the copy |
| `o5-shard`, before its first step, in both modes | both chains' files | the same |
| the two steps of `o5-shard` that load a checkpoint | the one file, again: a step is a process of its own | the same |
| `o8-publish`, the check `chains` (§8.3) | both files | the same |

A file that names another week, or none, is refused: "r12's checkpoint chains/r12/T4/T4.pt names the week T3, and the tick expects T4: nothing is computed from it". The try fails like any other (§6.3): its `step_failed` line, its failed record, its row. The record of a unit that was finished before stays as it is. In `o8-publish` the check refuses the release, as every check of §8.3 does.

**2. An update that trains nothing.** After a weekly update, before its checkpoint is committed, the chain's task compares every tensor of the new model with its parent's, bit for bit. If all are equal, it stops. Otherwise the update's record says how many differ (`changed_tensors`). The files' sha256 could not say it: a checkpoint's metadata hold the week and the measured seconds, so an update that trained nothing still writes another file.

**What a tick has spent when a wrong file stops it** (derived from the measured ticks of m2 and m3; `results/v2_s6_m5/stop_costs.csv`). kfp starts the open half only when the whole close half has succeeded (§4.3), so a file that a chain's task refuses stops the tick before any task of the open half starts. The two later places see only a file that changed after the chain's task had ended. Nothing in a tick writes it again, so that takes a hand, or a fault of the storage.

| Refused by | The smoke's 68,984 customers: the run's minutes, its cost | Every customer |
|---|---|---|
| `c4-chain-r6` or `c4-chain-r12` | 13 minutes, 0.19 USD | 18 minutes, 0.25 USD |
| `o5-shard` | 30 minutes, 0.44 USD | 50 minutes, 0.54 USD |
| `o8-publish` | 45 minutes, 0.81 USD | 148 minutes, 4.22 USD |

**Measured once**, in drill 10 (§15.7): a run whose close half was copied stopped at `c4-chain-r12` 7.1 minutes after its start, for 0.0385 USD.

**How `o8-publish` learns what a file says: it asks the file.** It may load no torch, but a checkpoint is a zip archive, and one small member of it holds the metadata, which are plain JSON values. `hmrec.checkpoint_metadata` reads that member alone, with a reader that builds plain values only and refuses every other name. So no record stands between the file and the check, and a forged record changes nothing here. The row `chains` of `release_checks.csv` says for each chain the week its file names and the expected one, also when it passes.

**Which files name no week**: the base models, R6's (`history_50` at epoch 2, and v1's) and R12's (`gru4rec_mm_h50` at epoch 5). No weekly update wrote them, and the check refuses them like a wrong week. No tick starts from one: the bootstrap hands a first tick the two checkpoints after T3, and the code that wrote them saves the week.

**The file's week and the tick's are one word.** An update saves the name that the week has in the view of the fold manifest it works on, and the expected week comes from the same view: the last week of the tick's training window, and for the parent the one before it. That holds in both modes and on every state. A shard is a week of its own for stage 5's code (`S01`), but no chain is ever updated on a shard.

**What the second check costs**: the parent's tensors come from the file the update started from, whose sha256 it had checked. Both files are read on the CPU, about 35 MB each. On the laptop, loading and comparing two files of that size took 13 ms. **In a tick it costs about a second at most**: in the smoke's K tick the time from the end of the training to the commit, which holds the comparison, was 3 s for each chain, and 2 to 3 s in m3's two K ticks, which had none (the tasks' log lines; `docs/final_report.md` §10.7, Table 27).

**The records that gained a field**: `chains/<chain>/<week>.json` holds `changed_tensors`, and so does the manifest's `chains.<chain>.update`. No comparison with an older record reads either: those of folders read a record's `files`, those of updates the rows of `chain_<chain>.csv`, whose columns are the same.

**What the two checks do not see.** They do not see an update trained on the wrong rows under the right name: its file names the right week, and its tensors are not the parent's. The counts of its rows (`n_new`, `n_replay`) and the signals of §12.4 are what is left for that. They do not see a file whose own metadata were changed: a file can be made to say anything of itself, as a record can. And neither says that an update was a good one.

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
   **Since m5 the parent is also asked for its week** (§8.5): an update never starts from a file that is not the update of the week before.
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

**Corrected on 2026-12-28 (v2-s7-m3): the slower way is not built either.** `guard` does send the next run to the earliest withdrawn week, but the check `next_week` (`hmrec.tick_v2.release`) counts every later release, withdrawn or not, and so refuses the week's new release at the end of its tick. The next run then begins with the same week again. The same holds when an older release alone is withdrawn. So **only the latest week can be made again**, as the runbook says (§12.7, D). This was read in the code and played with the run's own functions on made-up files; it never happened.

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

### 12.6 Every alert kind, its policy and its drill (m3, m4)

**m4 changes no code of the tick** (the user's addition b of 2026-12-22): with a change the smoke would have to run a third time. So before the final images every kind has its writer, and `tests/unit/test_tick_v2_alert_kinds.py` reads the source files and fails if a kind loses its writer, gets a second one or is added without one.

| Kind | When | Written by | Its policy (`infra/setup.sh`, section 9) | The drill that provokes it (§15) | An entry a v2 job wrote before m4 | Seen in m4's drills: lines, and the incidents they opened |
|---|---|---|---|---|---|---|
| `step_failed` | a unit raised, or the platform asked it to stop | `hmrec.tick_v2.task` (`write_ending`), every unit | "a tick stopped" (v1's; it matches the field, whichever pipeline wrote it) | 1, 2, 3, 4, 9a; 8 reports whether the killed task could write it | 2026-12-18T09:28:38Z, `o5-shard-t4` (m1's injected failure); its incident opened 13 s later | drill 3, 52 s; drill 1, 26 s; drill 2, second form, first try, 33 s; 5 more lines without an incident of their own |
| | `guard`, `o4-ready` or `o7-decide` failed, or a task failed before its unit began | `hmrec.tick_v2.job` (`alert_on_failure`) | the same | – | none | – |
| `input_check_failed` | `c1-ingest`'s check of the new week; a `step_failed` follows | `hmrec.tick_v2.job_tasks` | "the input data check stopped a tick" (v1's) | 1 | none (v1's drill wrote one, 2026-11-23T02:08:08Z) | drill 1, 26 s |
| `quality_alert` | a labelled flag raised in 3 consecutive weeks | `hmrec.tick_v2.rules`, in `c2-evaluate` | "a quality flag in 3 consecutive weeks" (v1's) | 6 | none (v1's drill, 2026-11-23T02:12:35Z) | drill 6, 13 s |
| `release_degraded` | a release that serves the LightGBM arm alone was published | `hmrec.tick_v2.publish` | "v2 published a release without DCNv2" (**m4**) | 2 | none | drill 2, 25 s; drill 2, second form, 27 s |
| `publish_refused` | a release failed a check; a `step_failed` follows | `hmrec.tick_v2.publish` | "v2 refused to publish a release" (**m4**) | 3, 4, 9a | none | drill 3, 52 s; drill 4, 10 s; drill 9a, 15 s |
| `tick_cost` | a full-customer tick costs more than its worst case | `hmrec.tick_v2.job_signals`, in `o8-publish` | "a tick of v2 cost more than its worst case" (**m4**) | the check of `tick_cost`, on made-up tries (§15.2) | none | the check of `tick_cost`, 22 s |
| `score_source_flag` | a score source's update or PSI is outside its limits | `hmrec.tick_v2.job_signals`, in `o8-publish` | "a score source of v2 is outside its limits" (**m4**) | 9b | 2026-12-22T11:48:39Z and 13:12:44Z, `psi:icf_pair_score` (m3's smoke) | drill 3, 19 s; drill 4, 34 s; drill 9a, 23 s; the check of `tick_cost`, 31 s; drill 2, 29 s; drill 9b, 22 s; drill 2, second form, 47 s; 2 more lines without an incident of their own |
| `prediction_set_load_failed` | the service could not load the release the pointer names | `hmrec.serving_v2.store` | "the service could not load a prediction set" (v1's) | 5, at its start | none (v1's drill, 2026-11-23T02:42:21Z) | drill 5, 20 s; drill 5, third try, 14 s; 1 more line without an incident of its own |
| a failed run (no kind: the run's own last entry) | a pipeline run ended as failed | Vertex AI Pipelines | "a pipeline run of v2 failed" (**m4**) | 1, 2, 8 | nine, one for each failed run of m0 to m2 (`results/v2_s6_m4/failed_run_entries.csv`); the last on 2026-12-19T06:57:35Z | drill 8, 13 s; drill 1, 19 s; drill 2, 20 s; drill 2, second form, first try, 29 s; drill 2, second form, 27 s |

**Every kind has now opened its policy's incident in the cloud**, 10 to 52 s after its line (`results/v2_s6_m4/alerts_<state>.csv`).

Two more signs need no line of the project: **the run's own ERROR entry** (resource type `aiplatform.googleapis.com/PipelineJob`), which is there for every failed run, also when a task was killed before it could write; and the billing budget's own email. **What m4 needs is therefore policies and drills**: a policy for each of the four kinds and one for a failed run. A person's job (a supersede, a rollback, a comparison) writes no alert line: who started it reads its outcome.

**m5 adds no kind and no policy.** A chain's checkpoint that one of its two checks refuses (§8.5) fails the task that opened it, so it writes `step_failed`, and its run ends as failed. Drill 10 provoked both (§15.7): their incidents opened 32 s and 30 s after the entries. The `score_source_flag` line of the smoke's K tick opened its own after 33 s (`results/v2_s6_m5/alerts_<state>.csv`).

**The five policies of m4** (§18; all ten policies exist since the user's second run of 2026-12-23, `results/v2_s6_m4/policies_2026-12-23.csv`) have the form of v1's: one policy on a log entry, the one email channel, at most one notification in 5 minutes, and an incident that closes itself 30 minutes after its last entry. What differs:

- **the run and the note are taken from the entry into the incident**, so the email names both. Cloud Monitoring keeps one incident for each combination of these values, so two runs open two incidents and the lines of one run open one. The four older policies take the note only: while one of their incidents is open (about 35 minutes, seen on 2026-12-18), a further line of the kind opens no second one. It sends another email, at most one in 5 minutes ([Google's page on the alerts of log policies](https://docs.cloud.google.com/monitoring/alerts/log-based-incidents), read on 2026-12-23), and the incident stays open for 30 minutes more;
- **the failed-run policy matches the state of the run's own last entry** (`jsonPayload.state="PIPELINE_STATE_FAILED"`), not its severity: until 2026-12-22 there were 40 ERROR entries for 9 failed runs, because every failed task and every group around it writes one too, and exactly one entry a run names the run's state (12 of the 21 runs succeeded);
- **its `run` is the name the run was submitted with** (`jsonPayload.pipelineJobDisplayName`). All nine entries hold it (read on 2026-12-23, `failed_run_entries.csv`). Two runs of one name within half an hour would share an incident, so every run of a drill has a name of its own (`s6m4-drill-<n>-run-<k>`);
- **a cancelled run tells nobody.** Drill 1 cancelled one: its last entry has the state `PIPELINE_STATE_CANCELLED` and the severity INFO, and no policy matches it. Who cancels a run knows it. A run that the platform itself cancelled would stay silent, and so would its missing week.

**A policy's name and its condition's name have at most 100 characters here.** Cloud Monitoring refused the failed run's policy on the first run, because its condition was named by its whole filter, 116 characters. [Google's reference](https://docs.cloud.google.com/monitoring/api/ref_v3/rest/v3/projects.alertPolicies) gives 512 for a policy's name and no limit for a condition's (read on 2026-12-23). The condition is now named "the last entry of a pipeline run that failed". The four policies that exist keep the names they were created with. The script compares both names of a policy with 100 before it calls the API, and a test measures those of all ten.

**A log policy opens at most 20 incidents a day**, and sends at most 20 notifications ([Google's quotas of Cloud Monitoring](https://docs.cloud.google.com/monitoring/quotas), "Limits for alerting", read on 2026-12-23); a further entry would then open none. m4's most on one policy is 7, on that of `score_source_flag` (§15.2).

What the entries do not say: none names its state. `input_check_failed` names no run either. **What an incident does not say is which line opened it**: the job it names is that of the latest line that joined it (seen in drill 10; §12.7). The runbook (§12.7) starts from the run or from the job that wrote the entry.

### 12.7 The runbook (m4)

What a person does when an alert arrives or a release has to be changed. **No alert changes a configuration, and no step here is automatic.** Every command goes through `infra/operate.sh`, as the operator. The placeholders:

- `<state>`: the pipeline state, `states/<name>`; `<milestone>`: the one its config entry names (`configs/v2/tick.yaml`, `states`), because `guard` refuses another;
- `<digest>`, `<gpu digest>`: the two images. **To continue an attempt, those that opened it** (`weeks/<anchor>/a<n>/attempt.json`): `guard` refuses others. `states/s6m2-pipeline` is a state of m2's images; m3's code cannot continue it (§8.4);
- `<job>`: a job of its own on the state, `bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 --threads all --timeout-minutes 30 --state <state> --milestone <milestone> --name <name> -- <the command>`. It is refused while a run of the state has not ended.

**First, always: what happened.**

```
bash infra/operate.sh v2-incidents
bash infra/operate.sh v2-pipeline-list <milestone>
bash infra/operate.sh v2-pipeline-describe <run>
bash infra/operate.sh v2-log-entries 'jsonPayload.hmrec_alert:*' 2d
bash infra/operate.sh v2-logs <custom job>
bash infra/operate.sh v2-download-records <state>
```

The first lists the incidents: the policy, the times, and what the policy took from the log entry (the note and, for the policies of m4, the run). With `json` it gives the API's whole answer. **The job that an incident names there is that of the latest line that joined it, not of the line that opened it** (seen in drill 10: the incident of a chain's task named a shard's job, which had failed five minutes later), so what stopped first is the oldest line of the fourth command. The third lists the run's tasks and which of them failed, the fourth every alert line of 2 days with all its fields, the fifth all lines of one task, whose last ones hold the error. The last copies the state's small records to `artifacts/v2_cloud/`: every try of every task is a file of `results/tasks/`, every release check a row of `results/release_checks.csv`, every signal a row of `results/monitoring.csv`. **An incident's times can be old**: a line that came 48 s after its incident had closed opened that incident again, with its old times, instead of a new one (seen in drill 5). Google's page describes this, within about a minute of the closing, for metric-based policies ([Alerts for metric-based alerting policies](https://docs.cloud.google.com/monitoring/alerts/incidents-events)); its page on log policies does not say. The line's own time says when it happened.

**The operations.**

| | Operation | Commands | What it does and does not do | Drill |
|---|---|---|---|---|
| A | **Resume a tick**: a task failed or was killed for a reason outside the code (a machine, a quota, a time limit, an input that is corrected now) | `bash infra/operate.sh v2-pipeline-submit --pipeline tick --state <state> --digest sha256:<digest> --gpu-digest sha256:<gpu digest> --milestone <milestone> --name <name>` | The same command that starts a tick. `guard` finds the open attempt and continues it: a finished unit is skipped by its record, and inside a shard the finished steps are too. A chain's finished task still asks its checkpoint for its week before it is skipped (§8.5). A try that was killed without a record gets one | 1, 8 |
| B | **Give an attempt up**: it failed on a bug, and the fix is committed and in new images | as a job: `python scripts/v2_tick.py --supersede <anchor> --attempt <n> --reason "<why>"`; then A with the new digests | A person's decision each time (§6.3). It closes an open attempt and never one that has published. The next run opens the next attempt from nothing | none of m4; used three times in m1 |
| C | **Roll back, roll forward** | as a job: `python scripts/v2_release.py rollback --to previous` (or `next`, or a release id); then `bash infra/operate.sh v2-call /v2/health` | Moves the pointer to another release as a whole, after checking its manifest, its files and that its serving form loads. The service follows within its poll period of 60 s and the time of one load. The next tick is the same as before (§9.2) | 5 |
| D | **Withdraw a release**, and make its week again | as a job: `python scripts/v2_release.py withdraw <release id> --reason "<why>"`; then A | For a release that should never have been published. The pointer goes back to the release before it, and the withdrawn files stay. The next run makes the week again as attempt `n + 1`: every chain starts from the checkpoint of the latest release that is not withdrawn (§9.4), so a wrong update is not carried on. Only the latest week can be made again this way (§9.4). **If the week after it has an open attempt, give that up first (B)**: its finished tasks have read the withdrawn release, a later run would continue it, and only the checks `trace` and `chains` would refuse the release, at the end of the tick (§8.3, §8.4) | 7 |

**One row per alert.**

| Alert | What it means | What to do | Drill |
|---|---|---|---|
| `step_failed` | A unit of a tick stopped. The line names the unit, the anchor and the run; the try's record holds the error. What was finished stays finished | Read the error (`v2-logs`). Outside the code: A. A bug: fix, commit, images, then B. If `publish_refused` or `input_check_failed` came just before it, that row holds | 1, 8 |
| `step_failed` of `o8-publish` | The release may exist already: the task writes the manifest first, then moves the pointer, then writes the monitoring's rows | **Compare `pointer/current.json` with the attempt's `releases/<id>/manifest.json` before anything else.** No manifest: as in the row above. The manifest exists and the pointer names an earlier release: **A does not help**, because `guard` finds the week published. Run C with this release's id: it checks the release and moves the pointer. The same-week rows of the monitoring stay missing | none: read in the code in v2-s7-m3 (§16.2) |
| `step_failed` of `c4-chain-…` or `o5-shard-…` whose error says that a checkpoint **names another week, or no week** (m5's images; §8.5) | The file in the attempt's work state, or the parent, is not the update it stands for. Nothing was computed from it, and the release before is still served | **Do not run A: the next run stops at the same check.** Find what wrote the file: the record beside it (`chains/<chain>/<week>.json`), its parent's, and the tries of the chain's task. **The attempt's own file**: B, with the same images if no code is at fault; the next run opens the next attempt and makes both updates again. **The parent**: the release that holds it was published with a wrong file. First B for this attempt, then D for that release, then A twice: its week is made again, then this one. **The bootstrap's file**: the state cannot start; its config names a wrong file, which is a change of its own | 10 |
| the same, with an error that an update **trained nothing** (m5's images; §8.5) | Every tensor of the updated model is its parent's. The checkpoint was not committed | Read the task's log and its try's record. An update is deterministic on the same rows, so A ends the same way if the cause is in the code or in its rows. A bug: B | none: tests only |
| `input_check_failed` | The new week's purchase lines do not look like a week: fewer than 50% or more than 200% of the mean of the 4 weeks before, or no purchase on the week's first or last day. Nothing was computed | The error names both rules and their values. Once the inputs hold the whole week, A: `c1-ingest` runs again. **The replay's inputs are one frozen file, and only a drill's tick can read another**: how a corrected week reaches the pipeline belongs to a production schedule (§16.2) | 1 |
| a pipeline run failed | A run ended as failed. **If no line of a kind came with it, a task was killed before it could write**, with its machine for example. A task killed at its time limit writes `step_failed` itself: in drill 8 its line came 2 min 20 s before this entry. A run that was cancelled raises nothing (§12.6) | `v2-pipeline-describe` names the task. A task that ran into its limit: compare its minutes with the plan before running A again. Never raise a limit in a run: the limits are the config's. **A run that published a degraded release also ends as failed**, because its DCNv2 task did: it is not resumed, `guard` finds the week published (next row) | 1, 2, 8 |
| `release_degraded` | DCNv2 could not be trained or scored, so the release serves the LightGBM arm alone, for every customer. It passed every check and is served. **The run that published it ended `FAILED`**, so the policy of a failed run opens an incident too | Nothing is urgent, and **the run is not resumed**: `guard` finds the week published and opens nothing. Read why DCNv2 failed (`v2-pipeline-describe`, `v2-logs`). Leave the release: the next tick closes it and trains DCNv2 again. If the week must have the blend: D, then A | 2 |
| `publish_refused` | A release failed a check. The pointer did not move and the service goes on with the release before. The attempt is closed | `weeks/<anchor>/a<n>/refused.json` and `results/release_checks.csv` name the check and what did not agree. Correct the cause; the next run (A) opens a new attempt from nothing. Never write into the refused attempt | 3, 4, 9a |
| `score_source_flag` | The update of R6 or R12, or the distribution of one of the four score columns, is outside its fixed limits. **It blocks nothing: the release was published if its checks passed** | Read the signal in `results/monitoring.csv` beside `configs/v2/score_source_limits.yaml`. An update's signal (`update_loss`, `item_cosine`, `neighbour_overlap`, `broken_vectors`, `item_norm`): read the chain's record and its parent; if the update is wrong, D, then A. `psi:` alone: compare the week's customers first. `psi:icf_pair_score` is known to be flagged when the customers were chosen by a week's purchases (§12.4) | 9b |
| `quality_alert` | A flag on last week's labels was raised in 3 weeks in a row. It is a week late by nature, and blocks nothing | Read the signal's row and its history. No configuration changes by itself: a person decides whether to go on, to roll back (C), or to open a new milestone that selects again | 6 |
| `tick_cost` | A full-customer tick cost more than the worst case of its plan, computed from run times and list prices | Which task took longer: `results/tasks/` beside the plan (`configs/v2/tick.yaml`, `plan`). The release is not touched. If it stays so, the plan or a time limit is corrected in a milestone of its own | the check of `tick_cost` (made-up tries) |
| `prediction_set_load_failed` | The service could not load the release the pointer names. It goes on with the release it holds, or answers 503 if it holds none | `bash infra/operate.sh v2-service-logs prediction_set_load_failed` names the reason; `bash infra/operate.sh v2-call /v2/health` the release it serves. Then C to the release before. If the release itself is wrong: D, then A | 5, at its start (a service that never held a release); v1's, `docs/v1/mlops.md` §10.1 |

**What no alert tells, in the code before m5** (the images of m2, whose releases are served, and of m3): a chain's checkpoint of R12 that is one, two or three weekly updates behind. One update behind is the parent's own file under the update's name: its cosine and its overlap with the week before are 1, and the limits of both have a lower side only. Two and three behind lie inside both limits. From four on the signals of the update see it (drill 9b's scan, §15.6). The release's checks compare what the records say (§8.3, §8.4), so they never see it. The file itself names the week it was trained on, and nothing read that. **From m5's images on every task that opens the file asks it, and the tick stops** (§8.5). **What the runbook cannot do**: make more than one week again. Catching up several weeks is designed, not built (§16.2).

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

**As built in m2** (`docs/decisions.md`, 2026-12-19, "v2-s6-m2: phase 1 built", point 9): `scripts/v2_tick.py --retention <anchor> [--delete]` (`hmrec.tick_v2.retention`), a job on the pipeline state. It lists the named folders of every shard of the closed week's work state with their sizes, one table per run, and deletes them, records included, only with `--delete`. The registry is listed read-only by `infra/operate.sh v2-images-list`. **As run in m2**: the smoke's closed week was listed (355 files). At full size, 3,852 files and 83.63 GiB, the command could not have ended within its hour, because it wrote its table row by row through the mount. With the table in one write it listed them in 31 s, every key and size as in the state's own listing, and deleted nothing (`docs/decisions.md`, 2026-12-22). T4's shard intermediates were kept: m3's part F read them (§14.3), and nothing was deleted before the end of stage 6 (rule 11 of §2). **Its first real deletions were the clean-up's** (v2-s7-m0, 2026-12-25 UTC, §13.6): the closed week of m5's smoke, and these 3,852 files.

**Run it only after the run that closed the week has published** (found by reading the code on 2026-12-28, v2-s7-m3; no code changed). From v2-s6-m3 on, `o8-publish` compares the new week's vectors, fit and partner lists with those of the closed week's first group (`hmrec.tick_v2.score_signals.week_before`). The command lists these folders too, and it accepts a week as soon as `c2-evaluate` and `c3-samples` have their records (`hmrec.tick_v2.retention.require_closed`). Beside a run that is going on, no job starts on its state. But between a run that stopped after its close and its resume, `--delete` would take folders that the resumed run still reads. It has deleted twice (§13.6), each time after the last run of its state had published.

### 13.2 The orchestrator's files

`pipelines/<state name>/` holds Vertex AI's task outputs and metadata. No record of the project points into it, and nothing of the project reads it. m0 proposed to delete it with its state. **The user decided on 2026-12-25 that it stays** (§13.6): the console's pages of the runs keep opening, and it is 266 objects and 7,333 bytes (**measured**, `results/v2_s7_m0/folders.csv`).

### 13.3 The 12 states that nothing reads any more

From `results/v2_s5_m4/bucket_states.csv` (measured on 2026-12-17). This is the proposal of that day. **The user decided with the images (§13.4) on 2026-12-25: §13.6.**

| State | GiB | What it holds | Proposal | What deleting it costs in reproducibility |
|---|---|---|---|---|
| `states/bench-c4h16-t16` | 5.449 | v2-s1-m0's benchmark state (16 threads) | delete | its timed outputs; the timings and checks are in `results/v2_s1_m0/`. A rerun gives new timings, not the same ones. One BigQuery table reads a file of it (`bench_v1_features`) |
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

**Proposal for the rule** (decided otherwise on 2026-12-25: 15 images stay, and images that a record names went too, §13.6):

- **Keep**:
  - every digest a record names as the image of a kept result (the `image_digest` of every `jobs.csv`, run record, lock and release manifest);
  - the digests v1's demo job and service run (v1's demo is not touched);
  - the current v2 images.
- **Delete**: digests no record names (builds that were superseded before any job ran).

What deleting an image costs in reproducibility: an image can be built again from its commit. The `Dockerfile` pins the base image and uv by digest and `libgomp1` by version, and the packages come from `uv.lock`. So a rebuild holds the same code tree, but its digest differs. Its results are reproduced within the calibration's tolerance, not proven bit-identical.

### 13.5 m4's lists, and the keep set it proposes

**m4 lists everything that costs or exists, once, after the drills**, so that the user can decide every deletion together (rule 11 of §2; decided on 2026-12-25: §13.6). m4 deleted nothing. The settings are `configs/v2/stage6_close.yaml`; the tables go to `results/v2_s6_m4/`:

- **every state** (`bucket_states.csv`): its objects and bytes, what it is, what reads it, and what is lost with it. The sizes come from `infra/operate.sh v2-bucket-listings`, one listing a folder. A folder that the config does not describe stops the script, so no state can be left out unseen;
- **the keep set** (`keep_set.csv`), part by part with its measured size, and in total, each object counted once. What is left out on purpose stands below the total on a row of its own, with its size;
- **what a rollback reads** (`rollback_files.csv`): every file that the manifests of the pipeline's two releases name, each found in the listing with its size and inside the keep set. A file that is not stops the script, so a keep set that would break a rollback is never written;
- **the images** (`registry_images.csv`): which committed record names each digest, whether a service or a job runs it, and what §13.4's rule proposes;
- **the services, jobs, schedules, alert policies and BigQuery tables** (`cloud_resources.csv`; `infra/operate.sh v2-cloud-resources`). The drill service stays, scaled to zero, and is on the list.

**The proposed keep set**, 12.84 GiB, 0.26 USD a month, on the listings of 2026-12-23 after the drills (`results/v2_s6_m4/keep_set.csv`; the bucket holds 676.42 GiB). On the listings of 2026-12-22, before the drills, it was 12.84 GiB of 628.96 (`lists_2026-12-22/`).

| Purpose | What is kept | GiB |
|---|---|---|
| What the live service reads | `states/s6m2-pipeline`, whole: the pointer, both releases with their serving forms, the pipeline's records | 0.291 |
| What a rollback's check reads | of the T4 attempt's work state: the 618 files that the T4 release's manifest names (its three models and the two served orders). A rollback reads each and compares its sha256 (`hmrec.tick_v2.pointer.changed_files`); without them a rollback to T4 is refused. The K release's 618 files lie in the next row | 0.062 |
| What a next tick would start from | of the K attempt's work state: the two chains, K's models, T4's samples and wide table, K's lists; of the bootstrap: the samples and wide tables of T2 and T3. (One small table that a tick also reads was overlooked here. It was deleted, and is back since 2026-12-28: §13.6) | 8.497 |
| The frozen predictions of T | `states/s5m0-test`: the five orders of T1–T4 and the tables that name them by sha256 | 0.042 |
| What the two Kaggle files were made from | `states/s5m2-kaggle`: the two files, the lists they were written from, and K's models | 1.025 |
| The inputs | `inputs/`, whole | 2.365 |
| **m4's additions**, not in the task's list: what closes a door to T's labels | `states/s5m1-eval` whole, and `results/` of `states/s5m3-depth` (§13.3) | less than 0.001 |
| **m4's additions**: the models the three locks name | the base and the start of both chains, the locked pre-ranker, S2-f1 and C | 0.559 |

**Outside the set, on a row of its own: K's 18 shards, 78.37 GiB, 1.57 USD a month**: their candidates, tables, panels and wide tables, from which the close of K would take its buyers' rows. The data end on 2020-09-22, so no tick can follow K (the user's answer 3 of 2026-12-23). The user decides at the end. The drills' states are outside it too: what they showed is in the repository. `results/v2_s6_m4/` holds each drill's tables, listings, lines and verdict, and its folder `state_records/<state>/` what the judges read of each state, unchanged: its tables, its task records and failed tries, its pointer, and each release's manifest or refusal.

**Every key of both manifests is in the keep set** (`rollback_files.csv`): 618 files of each release with the listed size, and each release's own folder (the manifest and the serving form).

**After m5** the same commands ran again (2026-12-24, after the last job; `results/v2_s6_m5/`). The bucket holds 707.08 GiB, about 14.14 USD a month; m5's seven folders are 30.66 GiB of it. The proposed keep set, the files that a rollback reads and the 29 other resources are unchanged. The registry holds 123 images, m5's three among the 90 that the list proposes to keep.

**These commands do not run any more after the clean-up** (§13.6): `v2_stage6_close.py bucket` and `images` stop, because `configs/v2/stage6_close.yaml` describes folders and names images that are gone. What the bucket and the registry hold now is counted by `scripts/v2_stage7_cleanup.py bucket-after` and `registry-after`, which only read.

### 13.6 The clean-up (v2-s7-m0)

The user's decisions of 2026-12-25 and 2026-12-26 (`docs/decisions.md`). `docs/proposal.md` §5.24 is the milestone, `configs/v2/stage7_cleanup.yaml` its rules, `results/v2_s7_m0/` its tables. **The user gave the word for these lists on 2026-12-26** (`configs/v2/stage7_word.yaml`). The objects, the drill service and the seven tables were deleted on 2026-12-25 (UTC), the images and a second small list of three objects on 2026-12-26. All eleven rows of the checks passed (`after.csv`; `docs/final_report.md` §11.1). **Nothing deletes after it**: every command below was for this milestone only.

**What stays and what goes** (**measured** on the listings of 2026-12-25):

| What | Stays | Goes |
|---|---|---|
| Objects of the v2 bucket | 5,789 objects, 14,264,884,958 bytes (13.29 GiB): the keep set of §13.5; the rest of the T4 release's models; and `pipelines/`, so that the console's pages of the runs keep opening | 54,596 objects, 744,956,522,668 bytes (693.79 GiB): everything else, K's 18 shards among it. By the second list, three records that phase 2 itself wrote into the smoke's state |
| Folders of the bucket | 4 untouched: `inputs`, `pipelines`, `states/s5m1-eval`, `states/s6m2-pipeline` | 91 whole, 10 in part, and the two loose markers `states/` and `scratch/` |
| Images | 15: v1's nine, the three of `image-v2-s6-m2-1` (the live service, and what made its two releases), the three of `image-v2-s6-m5-1` (the current code) | 108 |
| Services, jobs, schedules, policies, BigQuery tables | 21, v2's live service and v1's demo among them | 8: the drill service, and seven tables that read a deleted file |

- `objects_keep.csv` and `objects_delete.csv` hold one row per object (key, bytes, hash). Together they are the whole bucket, each object on exactly one of them. `images_keep.csv` and `images_delete.csv` do the same for the registry, and `resources.csv` says keep or delete, and why, for everything else.
- **One object of the delete list is back since 2026-12-28**, the small table below. The bucket holds that object and its 485 bytes more than the listing after the clean-up counted (`bucket_after.csv`).
- The two loose markers are zero-byte objects, of the kind that a mount writes for a folder. m5's listing went folder by folder and could not see them. Deleting them hides nothing: the live service mounts `states/s6m2-pipeline` alone, and `inputs/` has no such marker, although jobs of every stage read below it.

**A deletion is decided from a committed file, never from a pattern.** `infra/operate.sh v2-delete-listed` sends one request per whole key of the committed delete list. It refuses to delete

- without the user's word: `configs/v2/stage7_word.yaml` holds what the user wrote, and the sha256 of each list it names. A list with another sha256 is refused;
- a key of the keep list, a key outside `states/` and `scratch/`, a key with a pattern in it, and anything at all if the v2 bucket were v1's;
- from files that differ from their commit.

Without `--delete` it prints the objects and bytes per folder. A key that is gone already is counted and is no error, so a run that stopped is started again. Every deleting run leaves a row in `deletions.csv`, however it ended: when, what was asked for, deleted, already gone, failed. After every step a new listing is compared with what the two lists still promise (`steps.csv`).

**How an object comes back.** The bucket's soft delete keeps a deleted object for a time. It is on, for seven days (604,800 seconds): the owner read the setting on 2026-12-26 (`infra/README.md` §9), and all 18,319 soft-deleted versions that the bucket held on 2026-12-25 last exactly that long (`soft_deleted_before.csv`).

- `bash infra/operate.sh v2-object-state <key>` says whether an object is live and until when a deleted version can come back. `bash infra/operate.sh v2-restore-listed <key>` brings it back with the bytes and the hash of the lists.
- The operator may do both. It may not read or change the bucket's setting.
- A restored object is a new version of the same name. The deleted one stays, and is billed like a live object, until its own seventh day.
- **The days are these** (UTC): the objects of the list were deleted on 2026-12-25 between 15:20 and 15:56, so each can come back until the same minute of 2027-01-01; the three of the second list until 2027-01-02, 02:11. On 2026-12-26 every deleted object had a soft-deleted version with the bytes and the hash of its list (`soft_deleted_after.csv` counts them by day).
- **After that there is no way back.** A deleted image has none at all: Artifact Registry has no such window.

**The live service is not in the way.** It mounts only `states/s6m2-pipeline`, read-only, and reads the pointer and one serving form there. Nothing of that folder is on the delete list. That the keep list is enough for a rollback was shown before any deletion, on a mirror that held only its files: the release command moved the pointer to the T4 release and back to the K release (`mirror.csv`).

**A kept file needs no folder marker.** The delete list also takes 75 markers of folders that hold kept files, 48 of them in the T4 work state that a rollback reads (derived from the two lists). A folder on a laptop cannot show what the bucket's mount makes of that. Two things do:

- `inputs/` has no marker at any level, and jobs of every stage have read below it;
- the last state of drill 5 was a copy between buckets, which leaves markers out. None of its release folders had one. The release command ran there as a job in both directions, and the drill service gave no wrong list (`results/v2_s6_m4/acceptance_s6m4-drill-5-r3.csv`).

**The pipeline's own retention command** (§13.1) deleted for the first time here (the user's decision of 2026-12-26), after two proofs: all 3,852 files that m2 listed are on the delete list with the same sizes and none is on the keep list (`retention.csv`), and on a copy, empty files of the listed names and sizes, the command of m5's commit deleted exactly those and changed nothing else (`retention_on_a_copy.csv`). As jobs from m5's image it then deleted the closed week of `states/s6m5-smoke`, 355 files and 5,562,846,008 bytes in 31 s, and that of `states/s6m2-pipeline`, 3,852 files and 89,797,986,364 bytes in 271 s (`jobs.csv`). Each deleted exactly what its list says, and a listing after each found every other object unchanged (`steps.csv`). Each run writes three files of its own into the state. Those of the smoke's state were on no list, because they did not exist when the lists were made: they went by a second small list, on a word of its own (`objects_delete_second.csv`; copies are in `state_records/`). Those of the pipeline's state stay (`written.csv`).

**The T4 release keeps all six of its models, as the K release does** (the user's decision of 2026-12-26). Its manifest names 618 files that a rollback checks, and the keep set of §13.5 held those: three models among them. The other three are named beside that list: the checkpoints of R6 and R12, and R5's fit. `chains/` (9 objects) and `search/T4/` (8 objects) of `states/s6m2-pipeline-20200916-a1` hold them, 477,584,547 bytes, and are on the keep list now.

**The registry's stored size follows later than the deletion.** All 108 images were gone by 02:06 UTC on 2026-12-26, but at 02:22 UTC the registry still gave 185,799,472,980 bytes stored, against 185,799,884,111 the day before (`storage_after.csv`, `storage_plan.csv`). Read again at 03:49 UTC, 1 h 43 min after the last image went, it was the same, 173.04 GiB. **Read at 06:21 UTC, 4.26 hours after it, it had fallen to 13,871,564,082 bytes, 12.92 GiB** (`registry_stored_size.csv`, one row per reading). Google's page on managing images says that deleting an image does not delete its layers at once, and that unreferenced layers are deleted daily (read on 2026-12-26; it names no time for the stored size or for the bill). The 15 images that stay add up to 11.67 GiB. `bash infra/operate.sh v2-idle-resources` prints the stored bytes.

**One small table that a tick reads went too, and came back.** `states/s4m1-lgb/results/search_parts_S2-f1.csv`, 485 bytes, is the record of S2-f1's search. The keep set of §13.5 took S2-f1's four models and overlooked it, and so did the lists of this milestone. It was deleted on 2026-12-25, found on 2026-12-28 by an independent reading of the design (v2-s7-m3), and brought back the same day by the user's decision (v2-s7-m4), within the seven days of the soft delete.

- **What reads it**: `hmrec.final_test.lgb.s2f1_config` takes the LightGBM ranker's learning rate, leaves, rows in a leaf and negatives from it. `configs/v2/rank.lock.yaml` holds the same values, but the code neither reads them there nor compares the two. **This stays as it is**: no code was changed for it.
- **What was at stake**: without it `o3-lgb` and every `o5-shard` of a further tick stop, with `KeyError: 'S2-f1'`. That was tried on made-up folders with the run's own function. Neither the service nor a rollback reads it.
- **How it came back**: by one run of `bash infra/operate.sh v2-restore-listed states/s4m1-lgb/results/search_parts_S2-f1.csv`, at 09:05 UTC. Before it the object was not live. After it, it was, with the 485 bytes and the crc32c `r9ODjg==` of its row in `objects_delete.csv` and of the committed copy, `results/v2_s4_m1/search_parts_S2-f1.csv` (`results/v2_s7_m4/restore.csv`, `object_state.csv`).
- Its deleted version stays beside it until its own seventh day, 2027-01-01, 15:50 UTC.

**What a tick after K would read outside its own state.** v2-s7-m3 searched the code of a tick for the calls that name another state, and set what it found against the two lists of this milestone. It was read, not run. `results/v2_s7_m4/what_a_run_reads.csv` is that comparison, with the objects and bytes of each row:

| What | Read by | Now |
|---|---|---|
| The inputs | every task but `guard` and `o4-ready` | kept |
| The record that the bootstrap is complete | `guard` | kept |
| The training rows of T2 and T3, in the bootstrap, and of T4, in the K attempt's work state | `o2-prerank` (the pre-ranker's); `o3-lgb` and `o4-dcn` (the rankers', with the wide tables) | kept |
| Both chains' checkpoints after T4, from which the next updates start | `c4-chain-r6` and `c4-chain-r12`; `o8-publish` for its check `trace` | kept |
| The small table | `o3-lgb` and every `o5-shard` | **restored on 2026-12-28** |
| Of K's 18 shards: the Top-12 of every order | `c3-samples` | kept |
| Of K's 18 shards: the candidates, the table, the panel and the wide table, 73.4 GiB (derived) | `c3-samples`, to close K | **deleted by the user's decision** of 2026-12-25 |
| Of K's first shard: the vectors of R6 and R12, R5's factors, R4's lists | `o8-publish`, for the signals of an update (since v2-s6-m3) | **deleted by the same decision** |

- **No task reads** the base and the start of both chains that the recall lock names (`states/s2m0-recall`), because an update starts from the checkpoint of the release before. None reads K's own four models either; a rollback to K reads three of them, the pre-ranker and the two rankers. Both groups are kept, and are on the table.
- **What was kept is not enough for a tick after K.** It would need data of a later week, K's shards computed again, and new code (`docs/v2/proposal_v2.md` §8, "The clock"). A part of that code: `week_states` looks for a training week in the bootstrap and in the tick's own state only, and T4's rows lie in the K attempt's. And the state was made by m2's code, which later code does not continue (§8.4).

**What can no longer be done:**

| What | Afterwards | What it would take |
|---|---|---|
| A rollback of the live service, and back | still possible: both releases stay whole, each with its six models | nothing (shown on the mirror) |
| A tick after K | not possible, as before: the data end on 2020-09-22. The training rows, the checkpoints and the small table that it would read are there (above) | data of a later week, and new code. K itself could not be closed: the close takes its buyers' rows from K's shards, which go. K's shards would have to be computed again from its models |
| Making K again after its release was withdrawn (§9.3) | gone. The service can still fall back to the T4 release | K's update starts from the T4 release's two chain checkpoints, which stay. K's close reads the T4 week's shards, which go. They would have to be computed again first, from `inputs/` and the T4 release's six models. **This is what the 17 objects change**: without them R12's checkpoint, whose chain ran before the update was deterministic (v2-s6-m3), would have been another one, and so would every score that reads its vectors |
| Reading a past week's candidates, tables, panels or scores, or a candidate model that no lock names | gone with its state. The result tables stay in `results/` | computing it again from `inputs/`, with the code at its commit, at about the stage's recorded cost: 2.62, 19.15, 11.67, 19.28, 12.43 and 21.02 USD computed for the stages 1 to 6 (the `jobs.csv` tables). A model trained on a GPU does not come out bit for bit |
| Repeating a drill, or reading its state | gone. Each drill's tables, lines and verdict are in `results/v2_s6_m4/` and `results/v2_s6_m5/` | the drill's plan again, on a new state |
| Running the image of an older milestone | gone | a build from its commit: the same code tree, another digest (§13.4). It fails if Debian has replaced the pinned `libgomp1` by then; the pin is then changed in a commit of its own |
| A query on one of the seven tables | gone | the file it read, computed again |

## 14. The acceptance of m1, m2, m3 and m5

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

### 14.4 m5: the smoke from m5's images

m5 changes what the images run for a tick: it adds the two checks of §8.5. **The smoke shows that nothing else changed.** It is m3's smoke again, on a state of its own, `states/s6m5-smoke`, with a bootstrap of its own: the same 68,984 customers in 5 shards, the T4 tick and then the K tick, each started by hand, and one comparison job (`--compare repeat-smoke`, `hmrec.tick_v2.compare_smoke`).

**The control is m3's smoke** (`states/s6m3-smoke`): the same locks, inputs and customers, other images. m3 compared that smoke with stage 5 and made the check of §7 on it (§14.3), so neither is made again.

The rows are `configs/v2/drills_m5.yaml` (`smoke`), committed before the first job, and `hmrec.drills.judge_smoke` reads them from the downloaded records. **A judged row that fails stops m5**:

| Row | Rule |
|---|---|
| `runs` | both runs `SUCCEEDED`, and none of their tasks failed |
| `releases` | both releases are published as rehearsals with every check of m3's passed, and the pointer names K's; the row of `chains` names each file's own week: T3 and T3 for T4's release, T4 and T4 for K's |
| `own_weeks` | read again with torch, the four checkpoint files name the same weeks |
| `tensors` | R12's and R6's updates of T4 start from m3's parents on m3's rows, and every tensor of both updated models equals m3's |
| `label_reads` | T4's labels are read as m3's smoke K tick read them, each read recorded inside its task's try and before the task (for a chain: the update) ended, and no other state of the smoke holds a table of reads |

**A reported row selects nothing and stops nothing.** Beside each stands what m3's repeat of the K week saw (`states/s6m3-smoke2`, §12.5): two ticks of one week by the same code, with 122 of 133 committed folders equal in every file. A row that differs where that repeat was equal is explained in the report, with its cause. The rows: the files of the pre-ranker and of S2-f1; the LightGBM arm's Top-12; every other folder that a CPU computes, by the sha256 of its record's files; C's tensors, DCNv2's scores and the blend's Top-12; how many tensors each update changed; and three that were added to the task: each tick's transactions file, `c2-evaluate`'s values, and the alert lines with their incidents. R5's fit is not promised to be equal bit for bit, so no row makes it a rule.

**As run on 2026-12-24** (`docs/final_report.md` §10.7, Tables 25 to 27): **every judged row passed**. The T4 tick took 38 minutes and the K tick 44. Both releases passed their 14 checks, the row of `chains` named each file's own week, and every tensor of both updates on T4 equals m3's. The label reads were exactly the allowed ones. Every folder that a CPU makes equals m3's by sha256 (98 of 98 in the T4 tick, 113 of 113 in the K tick), R5's fit included. DCNv2 differs, as it does between m3's own two K ticks. **One reported row differs where m3's repeat was equal**: the blend's Top-12 of the K week, the 12th article of one customer of 68,984. Two articles lay closer in the blended score (3.3e-7) than two trainings of DCNv2 move it (up to 3.1e-6).

**A cheaper form was looked at and not taken.** One K tick on a copy of m3's smoke after its T4 tick would save about 0.75 USD (derived: m3's bootstrap and T4 tick). It would not show a state's first tick, where the chains copy the bootstrap's files, nor the row `chains` of a first release.

## 15. The nine drills, and drill 10

**The nine are m4's** (the user's decision 1 of 2026-12-22, which also added drills 8 and 9; the task and the seven decisions of 2026-12-23). A drill makes one thing go wrong on purpose, in a state of its own, and is judged by what m3's final images do about it. **The plan is `configs/v2/drills.yaml`**: for each drill what its copy takes, what its tooling writes, its runs, and its acceptance rows with their rules. It is committed before the first drill runs, and a rule is not changed after its drill. This section says it in words; §15.6 says what was seen. The results are in `results/v2_s6_m4/`. **Drill 10 is m5's**, with a config, a prefix and a note of its own (§15.7).

### 15.1 The rules every drill keeps

- **A state of its own**: `states/s6m4-drill-<n>`, and a drill made again takes `-r2`, then `-r3` (`configs/v2/tick.yaml`, `drills`), at most twice, each time recorded with the reason (the user's decision 5). A third stops m4. **The three names of a drill go in this order** (the user's answer 5 of 2026-12-23): its own remake first, a fallback second, an added form or check last. If the names run out, what is last is listed as not run.
- **The tooling replaces and deletes nothing.** The drill commands of `infra/operate.sh` write only below `states/s6m4-drill-`, never into a copy target that holds an object, and never over an object. A doctored object is written once, to a key its copy left out. The copy's record (`results/v2_s6_m4/drill_copy_<state>.csv`) names every object that was left out and every object that was written, each with its sha256. A bucket's listing holds no sha256, so that of a left-out object comes from the source's own records. **Nothing is copied before every copy of the drill passed a check**: gcloud's own dry run lists exactly what the rule takes, and every object left out has its sha256. The word `check` makes the check alone. **A copy or an upload that a network error ends early goes on** with what is missing: an object that is there is left as it is, every object is compared at the end, and only then is it recorded.
- **One thing differs from an undisturbed run**, and the config names it. The control is the undisturbed run of the same images, m3's smoke.
- **A comparison with the control costs nothing.** m3 trained the same K week twice in two ticks: 122 of the 133 committed folders have the same sha256 for every file, and the 11 others hold what a GPU trained (the two chains' checkpoint files, C, its scores and three shards' DCNv2 lists). So what a CPU computed is compared exactly, from the records, on the laptop; what a GPU trained is reported, or compared by rule 9 of §2.
- **m3's final images run everything of the tick** (tag `image-v2-s6-m3-2`, commit `44fdb3e`): every pipeline run, and every job of the tick's own commands (a publish, an evaluation, a rollback, a withdrawal, a bootstrap, `remade-chains`); the drill service runs its image of v2's service. An attempt copied while it is open continues only with the commit and the images that opened it, so nothing else could. **An image of m4's own runs two jobs**, the scan and the agreement of drill 9b: they are no task of a run and use the tick's functions without changing one.
- **What a drill needs of the tick was built in m3** (`configs/v2/tick.yaml`, `drills` and `failure_injection`; `orchestration/drills.py`; `hmrec.tick_v2.pipelines`): the drills' states with their modes and customers, and the note that every task on such a state gets in its environment; a failure injected at the start of any unit, or between `o6-dcn`'s scores and its Top-12s; a time limit set short (`--limit`) and doctored inputs (`--inputs`), both checked before anything is compiled and refused on any other state; the pipeline `tick-chains` and the comparison `remade-chains` (§9.4).
- **The spec of a run is the smoke's.** m4 adds files and changes none that `orchestration/` or the images' code reads for a tick. The spec compiled from m4's code for the smoke's own K tick equals the one Vertex AI holds of that run in all 1,881 values. Before each run the drill's spec is compared with it again (`results/v2_s6_m4/spec_differences.csv`): it may differ in the state's names, in the note and in the one option the drill uses.
- **guard's answer comes first.** Before the first paid run on a copied attempt, `scripts/v2_drill.py preview` runs `guard`'s own function on the drill's downloaded records and shows the attempt it continues, the finished units and the shards that run (`drill_preview.csv`).
- **The evidence of an alert** is its line (kind, state, note, time) and its incident, read from the Monitoring API as the operator, with the seconds between the two. A line names no state, so its job does; a line of the drill service stands under "(the drill service)", because its name is private. The user confirms the emails at the end.
- **No drill reads a label set**: stage 6's door refuses m4 and every drill state. Drill 7 reads T4's purchases for the two chains' updates, recorded first (`CHAIN_ROWS_PURPOSE`). The copies carry what m3's smoke made of T4's labels, and drill 9b's open half trains on T4's samples as every K tick does (the user's decision 4).
- **A drill that shows a fault of the tick's own code stops m4** (the user's decision 3): it is reported, and nothing is changed.
- **A question that never left the laptop is not the service's failure** (found in drill 5's first try, 2026-12-23). `infra/operate.sh v2-ask` asks a question again, up to 3 times, if its connection failed before a byte of it was sent, and says so each time. A question that was sent and got no answer is still shown as one without an answer. Beside drill 5's rows, which stay as they were committed, `reached_<state>.csv` counts what the platform's own request log and the service's own lines hold in the time of the series; the laptop writes neither.

### 15.2 The drills

Sizes from `results/v2_s6_m4/copy_plan.csv`, costs (USD, realistic / worst) from `job_plan.csv` of the same folder.

| # | Drill | Its state | What is provoked, and how | What must happen | Cost |
|---|---|---|---|---|---|
| 1 | A failing step | Buyers mode; it opens its own attempt. 13 files of drill 8's bootstrap (0.118 GiB), and a folder of inputs: the real `metadata.json`, and the real purchase lines up to 2020-09-10, the second day of the new week | Run 1 reads the doctored inputs (`--inputs`): the new week's lines fail both rules of `c1-ingest`'s check. Run 2 reads the real inputs and is cancelled once `c1-ingest` is done | One `input_check_failed` line, then one `step_failed` line; run 1 ends `FAILED` with only `guard` and `c1-ingest` run, and nothing of the failed try is kept; run 2 continues attempt 1, and `c1-ingest` ends with the smoke's T4 file. What a cancelled run writes is reported | 0.13 / 0.16 |
| 2 | A failed DCNv2 arm, before its training | The smoke's K attempt after its close half (7.53 GiB) | `o4-dcn` fails at its start (`fail_task=o4-dcn:start`) | `o7-decide` says `lightgbm`; every check passes; the release is `degraded`, published, and every shard's served list is the smoke's LightGBM arm, file by file; the `step_failed` line of the injected failure and one `release_degraded` line; the drill service answers `ranker: lightgbm`. The run ends `FAILED` all the same (§10) | 0.51 / 0.75 |
| 2, second form | The same, in one shard after its scores | The smoke's K attempt with only shard S03's `o6-dcn` and the publish missing (2.00 GiB) | S03's `o6-dcn` fails between its scores and its Top-12s (`o6-dcn-s03:scores`): gap 2 of §10 | The same rows. **It runs last of all**, on drill 2's next free name, and only if the measured total plus its worst case stays within the cap | 0.10 / 0.13 |
| 3 | A refused publish | The smoke's K attempt before its publish (0.49 GiB) | One customer of shard S03 has 11 articles: one row is taken out of the served file, and its record holds the new sha256. `o8-publish` runs alone, as a job | The check `rows` refuses, and only that one; the pointer stays, byte for byte; no manifest; the attempt is closed, and `guard`'s next answer is attempt 2; one `publish_refused` line, then one `step_failed` line | 0.03 / 0.04 |
| 3, an added check | **The rule, the line and the policy of `tick_cost`, on made-up tries.** Not a try of drill 3; it runs once drill 3 has passed | Drill 3's next free name; the smoke's K attempt before its publish, with what a publish that passes opens besides (1.27 GiB) | The smoke's own tries of the tick, and two made-up rows of tries that were killed (`o3-lgb`, `o4-dcn`): a killed try is counted with its task's whole time limit. `o8-publish` runs alone, as a job | The cost signal is above the worst case (1.99 against 1.45 USD, derived from the smoke's rows); one `tick_cost` line with the note; its policy's incident; the release is published with every check passed | 0.03 / 0.04 |
| 4 | A release whose parts do not belong together | As drill 3 | S03's panel record names T4's pre-ranker (its real sha256) instead of K's | As drill 3, by the check `models` | 0.03 / 0.04 |
| 5 | Rollback and roll forward between two full-customer releases | `states/s6m2-pipeline` without its jobs' records and its pointer (0.29 GiB), and the drill service on it, one instance | **The start**: the drill service is created before the pointer is written, and both its routes are asked until both answer. **Then** `rollback --to previous` and `--to next`, two jobs, while one series of questions asks 40 customers in turn whose two lists differ. That series begins after the start's first HTTP 200 | **The start**: the service writes `prediction_set_load_failed`, every such line with the note and none after the pointer's write; v1's policy opens its incident; every answer before the pointer is written is 503 in the service's own words, and both routes answer 200 once the release is loaded; the seconds between the pointer's write and the first 200 are reported. If the service cannot be created without a pointer, the pointer is written first and the kind is listed as not provoked: no remake is spent on it. **The moves**: two moves; the pointer ends at the release, state and manifest sha256 it began with (its file is a new one: it holds the time, the job and "rollback"); after each move every answer names the new release within 120 s (planned: 79.6 s, the poll period of 60 s and one load of 19.6 s; the limit is 60 + 3 × 19.6 rounded up, by the factor of the tick's own time limits, and has no other source; both are reported); no question fails; every answer is the right list of the release it names; `guard`'s answer is the same before, between and after. Reported: the rate of the questions and the service's memory at the switches. **The live service is outside it**: its pointer's sha256 and its health answer are equal before and after m4 | 0.07 / 0.10 |
| 6 | A quality alert on a doctored history | As drill 3, before `c2-evaluate` too | `monitoring.csv` holds four made-up weeks of one channel's recall (R3's: T4's own value, twice as it is and twice raised by half, the last two flagged), because a rule needs 4 weeks and the state has none. `c2-evaluate` runs alone, as a job: it finds the week's values committed and reads no label | The channel's flag is raised for the third week in a row; one `quality_alert` line, and no other labelled signal raised; every value is the smoke's | 0.03 / 0.04 |
| 7 | The chains' recovery (the user's addition, §9.4) | The smoke's pipeline state after K (0.02 GiB) | K's release is withdrawn; the pipeline `tick-chains` runs at the K anchor; `remade-chains` compares | The pointer names T4's release; `guard` opens attempt 2; each chain's parent is the checkpoint after T3, T4's release's; every rule of `remade-chains` holds; the withdrawn files are untouched; no alert line | 0.14 / 0.20 |
| 8 | A task killed at its time limit | Buyers mode, from a bootstrap of its own | The T4 tick with a limit of 3 minutes on `o3-lgb` (it ran for 526 s in m1's tick of the same week), then the same tick without it | Run 1 ends `FAILED` and its policy opens an incident. **Reported: which of three traces appeared**, the task's own alert line, its own failed record, the run's ERROR entry. Run 2 skips every finished unit, does every other once, and publishes the rehearsal release; every output a CPU computed equals stage 5 m0's T4, file by file. DCNv2 and the blend are reported | 0.68 / 0.99 |
| 9a | R12 served from another checkpoint than the release names | As drill 3 | S03's vectors, table and wide table name the checkpoint after T3 in their records, consistently | As drill 3, by the check `trace` | 0.03 / 0.04 |
| 9b | **Every** record names the wrong checkpoint | The smoke's K attempt after its close half (7.50 GiB) | R12's update of T4 is a stale checkpoint, and its record, its table and its task record name that file. The scan's rule chooses it (§15.4). The open half of the K tick runs | `trace` passes and the release is published, as a rehearsal; at least one of R12's four signals is flagged and has its `score_source_flag` line; every signal that the scan put a deviation or more beyond its limit is flagged by the tick; the tick's `item_cosine:r12` is the scan's by rule 9; the pre-ranker and S2-f1 are the smoke's files. Reported: the two values of `neighbour_overlap:r12` with their difference (§15.4), and the share of the 68,984 customers whose Top-12 differs, per arm | 0.73 / 1.16 |

In all 106 jobs and 8 runs, 2.49 USD realistic and 3.68 worst, against m4's cap of 6 USD (the user's decision 1 of 2026-12-23); 44.84 GiB more in the bucket (`storage_plan.csv`); 320 minutes one after another (`time_plan.csv`).

**The order**: 3, 4 and 9a, at least 6 minutes apart, because the policy of `publish_refused` sends at most one email in 5 minutes; then the check of `tick_cost`, 6, 7, 5, 1 and 8; then 2 and 9b; the second form of 2 last. The check of `tick_cost` waits until drill 1 is done if drill 3 has used two names, because drill 1's fallback may need the third. An incident closes about 35 minutes after its last line, and the older policies open no second one meanwhile. So `step_failed` has its own incident in drill 3 and again in drill 1, which runs at least 36 minutes after the last such line; the lines between are shown by their entries.

**Drills 1 and 8 are buyers-mode ticks, and m3's images have not run that mode in the cloud** (m3's smoke is full-customer; m1 ran buyers mode with its own images). Such a tick meets for the first time: the start records and the killed tries (§6.3), the stop signal, `o4-ready` (§10), the table of a shard's counts at the end of `o5-shard`, the generation tables' signals, the score sources' signals and the gain on a state's first tick (§12.4), and the check `trace` without a closed week (§8.4). Unit tests ran them in this mode; no machine has. **The fallback**: if the tick's code fails there, m4 stops (the user's decision 3). If a machine or a quota is the reason, the run is resumed once. If the mode cannot carry the drill for any other reason, drill 1 is made on a full-customer first tick (a spare name of drill 3) and drill 8's kill on a copy of the smoke's K attempt (drill 2's next free name), where it takes the place of drill 2's second form.

**The incidents to expect**: 20, or 24 with drill 2's second form, and one more if drill 8's killed task can write its line. Each sends an email. A further line while an incident is open sends one more if the policy's last email is 5 minutes old (§12.6), so more emails than incidents can arrive. Every drill that publishes, or tries to, on a copy of the smoke also writes the `score_source_flag` line of `psi:icf_pair_score` (§15.4):

| Policy | Opened by |
|---|---|
| a tick stopped (`step_failed`) | 3; the lines of 4 and 9a fall into the same open incident; 1 again; 2, and 2's second form; 8 only if the killed task could write its line |
| v2 refused to publish a release | 3, 4 and 9a, one each: the policy tells the runs apart |
| a score source of v2 is outside its limits | 3, 4, 9a, the check of `tick_cost`, 2, 9b, and 2's second form, one each: 7, the most on one policy (§12.6: at most 20 a day) |
| a tick of v2 cost more than its worst case | the check of `tick_cost` |
| the service could not load a prediction set | 5, at its start |
| a quality flag in 3 consecutive weeks | 6 |
| the input data check stopped a tick | 1 |
| a pipeline run of v2 failed | 1, 8, 2, and 2's second form |
| v2 published a release without DCNv2 | 2, and 2's second form |

### 15.3 What a copied attempt still points at

The K attempt's record is copied as it is, so its field `work_state` names the smoke's work state, not the drill's. What reads that field:

- **No task of the attempt that continues.** `guard` makes the name of the work state from the drill's own state, the anchor and the attempt, and every task takes it from `guard`'s plan. So the drill's tasks read and write the drill's copy.
- **The week before**: the T4 release's record names the smoke's T4 work state, which is not copied. `o8-publish` reads its vectors, neighbour lists and counts there, never writing, as the smoke's K tick did. In drill 9b that is the point: the stale checkpoint is compared with T4's true vectors.
- **`remade-chains` (drill 7)** finds the withdrawn release's checkpoints by that field, in the smoke's K work state. They are the originals it has to compare with; attempt 2's lie in the drill's own.
- **The tick's own comparisons** (`--compare full-…`) would read the smoke's files on a copied attempt and find the smoke equal to itself. No drill uses them; the drills' judge (`hmrec.drills.judge`) reads the drill's own names.

### 15.4 Drill 9b: the scan, its rule, and what R12's four signals read

**The scan** (`scripts/v2_drill_scan.py --part scan`; one job, no tick, no label) takes the 16 kept R12 checkpoints that are older than the update of T4, from the one after T3 back to the base. For each it computes `item_cosine:r12` and `neighbour_overlap:r12` as the K tick would record them if that checkpoint stood in the update's place: by the tick's own functions, from the item vectors that checkpoint made in its own week (the article side of a vector depends on the checkpoint alone), against the T4 release's vectors, over the 1,000 probe articles of K's anchor. R6's two signals come from the same weeks and cost nothing more. The first row is a control, the smoke's own update of T4: its four values must be what the smoke's K tick recorded, or the scan chooses nothing. It selects nothing of the system.

**The rule**, recorded here before the scan runs: the least stale checkpoint with at least one of R12's two signals outside its limit by one standard deviation of the history or more; if there is none, the oldest. That is `item_cosine:r12` at most 0.9791 or `neighbour_overlap:r12` at most 0.8662 (derived from `configs/v2/score_source_limits.yaml`: the lower limit less one deviation). The one deviation has no source: it keeps the drill's own value off the limit itself. **If the rule falls back to the oldest checkpoint and the tick then flags no signal of R12, that is a finding on the reach of the monitoring**, reported as such: it is no fault of the tick's code and does not stop m4.

**How the scan is compared with the tick** (the advisor's correction of 2026-12-23, before any run). The cosine is held to rule 9. The overlap is a mean of counts: one neighbour of the probe's 20,000 moves it by 5.0e-5, fifty times rule 9's tolerance, so two encodings of one checkpoint that differ in a float's last bit could fail the row with nothing wrong. So its two values are reported with their difference, and the row asks for what the drill needs: a signal that the scan put a deviation or more beyond its limit is flagged by the tick.

**Were the scan's kept vectors and the tick's made by the same code on the same kind of machine?** By the same encoding code for all 16: between the oldest and the newest only the update's code changed (`src/hmrec/recall_v2/sequential/`), and the packages' versions and the `Dockerfile` are the same. By the same kind of machine for 12 of them, the checkpoints that predict F1 to T4: `c4-highcpu-16` with 13 threads, like the tick's own `o5-shard`. The 4 that predict D1 to D4 were encoded by stage 2's jobs on the T4 GPU. The records show what the CPU does: wherever one checkpoint was encoded there more than once, its item vectors have one sha256, for the one after T3 in 35 encodings of 10 states. The control row compares the smoke's own update and is held to rule 9 on all four signals, because it reads the very files that the smoke's K tick read, by the same functions.

**What the four signals read in the drill's state:**

| Signal | What it reads there | So it can say |
|---|---|---|
| `update_loss:r12` | the chain's record of the update of T4. Its loss (6.1522) stays the true update's: the drill's case is a right job whose wrong file was kept | nothing: it is not flagged |
| `item_cosine:r12` | the vectors of shard S01, which the drill's own `o5-shard` makes from the stale file, against the T4 release's vectors of S01 | how far the file is from the week before |
| `neighbour_overlap:r12` | the same two files | the same, for the neighbours |
| `psi:seq_dot` | the counts of `seq_dot` over the drill's five shards, against the smoke's T4 week | whether the column's distribution moved |

`psi:icf_pair_score` is flagged in every K tick on the smoke's customers, whatever R12 does (§12.4). So the drill is judged by R12's own signals, not by the mere presence of a line.

**What nothing sees.** The checkpoint that is exactly one week old is the file that made the week before's vectors: both signals read 1.0, and their limits have a lower side only. The check `chains` compares what the record says of its parent, not whether the file is the parent's own. `psi:seq_dot` may move or not; the strength of `seq_dot` (§12.1) comes a week late and alerts after three. **The check that would see it was designed in m4 and not built**, because m4 changes no code of the tick; m5 built it (§8.5).

### 15.5 What the drills do not show

- **The scale.** Drills 2, 3, 4, 6, 7 and 9 run on the smoke's 68,984 customers, drills 1 and 8 in buyers mode; only drill 5 moves between releases of all 1,371,980 customers.
- **1**: a week that arrives late or twice; the correction of an input outside a drill (§12.7). Its resume is cancelled after `c1-ingest`; drill 8 finishes such a tick.
- **2**: a DCNv2 that fails by itself, and **gap 3 of §10, the close of a degraded week by the next tick**: that needs T4's labels, which m4 does not read. It stays shown by a test only (`tests/unit/test_tick_v2_degraded.py`).
- **3, 4, 9a**: a refusal inside a pipeline run. One task runs as a job, so there is no run and no run's entry; drills 1, 2 and 8 show those. In drill 9a the vectors themselves are right and only the records are wrong: the trace compares records.
- **The check of `tick_cost`**: a tick that was really dear. The two tries are made up; the rule, the line and the policy are what is shown.
- **5**: a service that loses a release it already serves (its start shows one that never had any); load, and two instances that see the pointer at different moments. The questions go one after another over one connection, to one instance.
- **6**: a real loss of quality. The history is made up; the rule, the line and the policy are what is shown.
- **7**: more than one withdrawn week, and the rest of the week made again: only the two chains are.
- **8**: a machine that is lost. The platform stops the task because of its limit.
- **9b**: the strength of `seq_dot` a week later, which needs K's purchases.

### 15.6 What was seen (2026-12-23)

Phase 2 ran the drills in this order: 3, 6, 4, 9a, the check of `tick_cost`, 7, 5 (three tries), 8, 1, 2, 9b, and 2's second form (two tries). The rows are `results/v2_s6_m4/acceptance_<state>.csv`, and the report is `docs/final_report.md` §10.5. **Every committed row passed, drill 5's on its third try and those of drill 2's second form on its second, and no drill showed a fault of the tick's own code.** What was not as this section had foreseen:

- **Drill 5 needed its two remakes**, both for its own set-up. In the first try 2 of 452 questions never left the laptop. In the second the service's line came 48 s after the first try's incident had closed, and Cloud Monitoring opened that incident again instead of a new one. The tool and the waiting time were corrected, the committed rows were not.
- **Drill 8's killed task left all three traces**, its own line first. Its line fell into an incident that was already open.
- **A run that is cancelled leaves no error entry.** Drill 1's second run ended with one entry of the state `PIPELINE_STATE_CANCELLED` and severity INFO, and no policy reacts to it. Its two chain tasks were stopped before their programs had started, so they wrote nothing either.
- **The rule of drill 9b's scan chose the checkpoint that predicts T1**, four weekly updates behind the one a K release should hold. The checkpoints one, two and three updates behind are inside both limits (§12.7). **What would see all of them is in the file already**: its own metadata names the week it was trained on, and nothing in m3's images reads it (built in m5, §8.5).
- **Drill 2's run ended as failed 17 s after its release had been published**, as §10 says, so one degraded release opened two incidents, its own and the failed run's.
- **Drill 9b's tick read exactly the scan's values**, flagged `item_cosine:r12` and `neighbour_overlap:r12`, passed its 14 checks and published. The loss stayed quiet, as §15.4 says, and so did `psi:seq_dot`: 0.0539, inside its limit of 0.1, while 99.7% of the served lists were other ones. A quiet distribution does not mean unchanged lists.
- **Drill 2's second form ran, on its second try.** The first copy had left out S03's LightGBM order, because its rule named every `top12-*` folder of the shard, and one of them is `o5-shard`'s. `o7-decide` answered `stop` and nothing was published, which is its rule for a shard without a LightGBM list (§10). The rule of the third name lists the five orders that `o6-dcn` writes, and the release was published as degraded, for all five shards.
- **The incidents**: 33 lines, 25 incidents, each 10 to 52 s after its line. §15.2 had expected 20, 24 with drill 2's second form, and one more for the line of the killed task. The tries that were made again opened three of the 25. Eight lines opened none: seven came while an incident of their policy was open, one within a minute of its closing (§12.6).

### 15.7 Drill 10: the parent's file under the update's name (m5)

**What is provoked.** Drill 9b's set-up, with the one file that m4's scan showed nothing could see: the checkpoint that predicts T4, which is the parent that R12's update of T4 starts from. Both signals of the update read exactly 1 for it (`results/v2_s6_m4/stale_scan.csv`, position 1). On a copy of m5's own smoke after the K tick's close half, that file stands under the update's name, and every record names it: the chain's record, its table, and the task's record. Then the rest of the K tick runs from m5's images.

**Where it stops.** `c4-chain-r12` was finished before, so it is skipped by its record; but it asks its file first (§8.5), and the file says T3. The task fails, and with it the close half, so **no task of the open half starts** (§4.3). The check at a shard's start is therefore shown by one more job: a single `o5-shard` task, run alone on the same state. It is an addition to the task.

**The rows** (`configs/v2/drills_m5.yaml`, "10"; `hmrec.drills.judge_check`):

| Row | Rule |
|---|---|
| `stopped` | the run ended `FAILED`; `c4-chain-r12` is its one failed task, and `o8-publish` has no job; the record of the failed try names r12, the file's week (T3) and the expected week (T4) |
| `nothing_published` | no object below `releases/2020-09-23-a1/`, so no manifest and no serving form; the pointer is the copy's object, byte for byte, and names T4's release |
| `nothing_computed` | no task of the open half has a job; the work state and the bootstrap hold no new object; every new object of the pipeline state is the record of a try or of a job |
| `shard_alone` | the lone `o5-shard` fails before its first step, and its record names r12, T3 and T4 |
| `untouched` | every copied object is unchanged; only guard's row is appended to `ticks.csv` |
| `lines` | one `step_failed` line of `c4-chain-r12` and one of the lone shard, each with the note, and no other line |
| `incidents` | "a tick stopped" opens an incident for the run's line, and the failed run's policy opens one for the run; the job's line may join the open one |
| `guard_after`, `cost` | reported: what `guard` answers afterwards and what the runbook tells the operator to do; the minutes and USD of the run up to its stop |

**The incidents can be met.** m4 saw that an older policy opens no second incident while one with the same note is open, and that a line within about a minute of its closing opens the old one again (§15.6). The policy of `step_failed` tells lines apart by the note alone, and the note of m5's drill is its own. So no incident of m4 can hold this line, and a second try of the drill starts only when the first one's incident has been closed for 10 minutes.

**Afterwards** `guard` answers that it continues attempt 1, and a resumed run would stop at the same check. The runbook's row (§12.7) says what to do: find what wrote the file, supersede the attempt, and run the tick again.

**The rules of §15.1 hold**, with these differences: the prefix is `states/s6m5-drill-` (`more_drills` of `configs/v2/tick.yaml`); the images are m5's, and so is the control, m5's smoke; the spec of the run is compared with that of the smoke's own K tick, as Vertex AI holds it. **What the drill does not show**: a wrong file of R6, a wrong parent, a wrong file of the bootstrap, and an update that trained nothing. Those refusals are shown by tests (`tests/unit/test_tick_v2_chain_weeks.py`, `tests/unit/test_frozen_candidates_run.py`).

**As run on 2026-12-24** (`docs/final_report.md` §10.7, Table 28): **every row passed on the first try**. `c4-chain-r12`, finished by its record, asked the file and refused it 0.3 s after its start. The run ended `FAILED` 7.1 minutes after its own start, for 0.0385 USD, with no task of the open half started and nothing published. An `o5-shard` job alone on the same state refused the file before its first step. "A tick stopped" opened its incident 32 s after the line, the failed run's policy 30 s after the run's entry, and the job's line joined the open incident.

## 16. What is designed and not built

### 16.1 Built in later milestones of stage 6 (designed here)

- **m1**: the tick's tasks (`hmrec.tick_v2`), stage 6's label door (§4.2), the inputs view (§4.5), the pipeline definition (`orchestration/tick.py`), the operate commands for pipeline runs (§17.4). **Built in phase 1 (2026-12-18)**: also the probe for m2's loop (`orchestration/probe.py`, `configs/v2/quota_probe.yaml`); o3-lgb and o4-dcn train and commit the models, o5-shard and o6-dcn score the shards (point 3 of the decisions entry); o5 writes the LightGBM order a degraded release serves into a folder of its own (point 4); a close-only tick has no o8-publish (point 5). Not built in phase 1: the comparisons of §14.1, built first in phase 2 and committed before the T4 tick was submitted (`hmrec.tick_v2.compare`, `compare_chains`; `scripts/v2_tick.py --compare t4|close|chains`, three jobs; `docs/decisions.md`, 2026-12-18, "the comparisons of §14.1"), and full-customer mode (m2).
- **m1's phase 2 ran on 2026-12-18** (`docs/final_report.md` §10.2): the probe, the bootstrap, the T4 tick with a failure injected inside `o5-shard` and its resume, the close-only tick at K, and the comparisons of §14.1 (`hmrec.tick_v2.compare`, `compare_chains`); also the supersede command (§6.3) and the check of rule 8 (§6.6). What m2 needs that m1 showed is listed there.
- **m2**: releases, the pointer, rollback and withdrawal (`scripts/v2_release.py`), the chains' recovery (§9.4), the service (§11), the retention command (§13.1; it deletes nothing by default, and its first real deletion waits for the user's word), and v2's ticks and releases in the MLflow view. The view gets an experiment of its own for v2's cloud ticks and a registered model whose versions point to release manifests by key and sha256, as `hmrec.tracking.cloud` does for v1's cloud replay.
- **m2's phase 1 (2026-12-19)** built: full-customer mode (`hmrec.tick_v2.shards`, `shards_torch`, `buyers_view`, `serving_form`, `publish_full`), the releases' commands (`pointer`, `scripts/v2_release.py`), the service (`hmrec.serving_v2`, `hmrec.serving_release`, `Dockerfile.serving-v2`), retention (`retention`), one run per state in `infra/operate.sh`, the comparisons of §14.2 (`compare_full`, `check7`), the service's check (`service_check`, `scripts/v2_service_check.py`) and the MLflow view of v2's ticks and releases (`hmrec.tracking.v2_ticks`, `v2_releases`). Not built: the signals of point 12 of `docs/decisions.md`, 2026-12-19, "v2-s6-m2: phase 1 built".
- **m3's phase 1 (2026-12-22)** built: the closed week's files read once (§7), every table in one write (§6.6), the history rules (§12.3), killed tries (§6.3), log lines for every task, R12's loss and setting and the measurement of its repeats (§12.5; `hmrec.kept_weeks`), the score sources' monitoring (§12.4), the trace (§8.4), the timing of the move (`hmrec.tick_v2.move_timing`), the service's check (§11), and `infra/operate.sh v2-pipeline-lines`, which counts each task's lines in Cloud Logging. **After the approval, before the first job**: the alert line `score_source_flag` (§12.4), the list of the alert kinds (§12.6), the reading of m2's releases (§8.4, §14.3), the traces of a stopped task (§6.3), the degraded path's three gaps (§10), and what the drills need (§15).
- **What a task's log holds** (m3's part A; `docs/decisions.md`, 2026-12-22): a task's lines arrive as `ml_job` entries, a JSON line as `jsonPayload`, so a policy can match `jsonPayload.hmrec_alert` (an injected failure of m2 arrived with severity ERROR). m2 had found no lines because most tasks wrote none. A task killed at its limit wrote nothing itself in m2; the run's own entry (resource type `aiplatform.googleapis.com/PipelineJob`, severity ERROR) exists without it. From m3 on a unit asked to stop tries to write its line and its record first (§6.3).
- **m4**: the alert policies for the four new kinds (`release_degraded`, `publish_refused`, `tick_cost`, `score_source_flag`) and for a failed pipeline run, as a second proposal of `infra/setup.sh`, read by the advisor and run by the user (§21, answer 5). Then the nine drills, the lists of old states and images, and the close of stage 6. It changes no code of the tick (§12.6, §15).
- **m4's phase 1 (2026-12-23)** built, without a cloud job: the proposal of the five policies (§12.6, §18); the runbook (§12.7); the drills' plan, copies, doctored files, previews, evidence and judge (`configs/v2/drills.yaml`, `hmrec.drills`, `scripts/v2_drill.py`, `v2_drill_results.py`, the drill commands of `infra/operate.sh`); the scan (`hmrec.drills.cloud`, `scripts/v2_drill_scan.py`); and the lists and the bill's tooling (`configs/v2/stage6_close.yaml`, `hmrec.stage6_close`, `scripts/v2_stage6_close.py`). **The MLflow view leaves the drills out**: it reads the pipeline states that `configs/v2/tick.yaml` names under `states`, and the drills' states are not among them. A drill's attempts and releases are records of a drill, not of the pipeline. **After the approval, before the first job** (the user's answers and the advisor's four corrections; `docs/decisions.md`, 2026-12-23, "v2-s6-m4: phase 1 approved"): the check of `tick_cost`, drill 5's start without a pointer, two corrected rules (drill 9b's overlap, drill 5's limit), and the rollback's files in the keep set with their check.
- **m4's phase 2 ran on 2026-12-23** (`docs/final_report.md` §10.5): every drill of §15, the check of `tick_cost` and drill 2's second form; the live service's check; the lists of §13.5. No code of the tick was changed. The bill of stage 6's days is read once, after m5 (the user's decision of 2026-12-24).
- **m5's phase 1 (2026-12-24)** built, without a cloud job: the two checks of a chain's checkpoint (§8.5; `hmrec.checkpoint_metadata`, `hmrec.tick_v2.chain_weeks`, `hmrec.frozen_candidates.chains`), which are the one change of what a tick runs; stage 6's door for the smoke's K tick (§4.2); the states of the smoke and of drill 10 (`configs/v2/tick.yaml`); their rows, copies and judges (`configs/v2/drills_m5.yaml`; `hmrec.drills`, which now reads one config a milestone); and the comparison with m3's smoke (`hmrec.tick_v2.compare_smoke`).
- **m5's phase 2 ran on 2026-12-24** (`docs/final_report.md` §10.7): the smoke from m5's images and its comparison (§14.4), drill 10 with the lone shard's job (§15.7), the live service's check, and the lists of §13.5 again. The bill of stage 6's days was read on 2026-12-25 (`docs/final_report.md` §9, Table 7).

### 16.2 Designed, not built in stage 6

- **Catching up more than one missed week** (§9.4).
- **An update on the wrong rows under the right name.** The two checks of a chain's checkpoint that this section designed in m4 are built since m5 (§8.5): the week the file names itself, and the tensors against the parent's. Neither sees an update that trained on other rows than the closed week's and saved the right week. A check would compare the update's row counts with the week's purchases as `c1-ingest` committed them. It is not built.
- **An open attempt that read a release withdrawn since** (found in m5, while the runbook's row of a stopped check was written). If a release is withdrawn while the attempt of the week after it is open, `guard` first makes the withdrawn week again, as it should, and then **continues the open attempt**, whose finished tasks had read the withdrawn release: the parent of each chain, and the closed week's tables. Nothing says so at that point. Two checks refuse the release at the end: `trace`, because the closed week's samples name the R5 fit of the withdrawn release, and a fit made again has another record (it holds the time of its run); and `chains`, because an update made again is another file, even with equal tensors (its metadata hold the training's measured seconds). So no wrong release is published, but the mistake costs a whole tick (read from the code; no drill showed it). The runbook orders the two steps (§12.7): the open attempt is superseded first, then the release is withdrawn. **A refusal by `guard` is not built**: the attempt's record would have to name the release it started from, and `guard` would compare it with the latest one that is not withdrawn.
- **A stop between the release and its pointer** (found in v2-s7-m3, by the independent reading of `docs/v2/proposal_v2.md`). `o8-publish` writes the manifest, then moves the pointer, then writes the monitoring's rows. `guard` asks for the manifest only. If the task ends in between, the week counts as made: no later run makes it again or moves the pointer to it, the service keeps the older release until the next week is published, and the week's same-week signals are missing. The time between the two writes is short, and no record shows such a stop. It was played with `guard`'s own functions on made-up files. The runbook says what a person does (§12.7). A check would compare the pointer with the latest release that is not withdrawn, unless a rollback moved it last. It is not built.
- **A weekly schedule in production.** The replay has two ticks and the data end on 2020-09-22, so the schedule is deleted after the replay. A production schedule would run weekly, and `guard` would refuse a week whose data are not complete. **It needs new code, not only a longer list of weeks** (read in v2-s7-m3): the calendar of a tick adds one week after T4 (`hmrec.tick_v2.view.tick_manifest`), and stage 6's door opens for T4 alone (§7).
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

**Added by m4** (proposed on 2026-12-23, and agreed as written by the advisor the same day; the user's first run stopped at policy 16, the second created it, below). It adds to section 9 of `infra/setup.sh` five alert policies, in the form of the older ones and to the same email channel, and nothing else: **no role, no account, no API and no name in `infra/.env`**. The kinds, the filters and the entries behind them are in §12.6.

| # | New | Its filter | Read by |
|---|---|---|---|
| 12–15 | one policy each for `release_degraded`, `publish_refused`, `tick_cost` and `score_source_flag` | `jsonPayload.hmrec_alert="<kind>"` | the email's text names the run, the note and the runbook (§12.7) |
| 16 | one policy for a failed pipeline run | the run's own last entry: `resource.type="aiplatform.googleapis.com/PipelineJob"` and `jsonPayload.state="PIPELINE_STATE_FAILED"` | the same |

- **The first run, on 2026-12-23, created policies 12 to 15 and was refused policy 16**: the name of its condition had 116 characters, and the API takes 100 (§12.6). The change that follows is a second small proposal, for the advisor to read and the user to run: `v2_alert_policy` takes the condition's name as an argument, so the failed run's has a short one and the JSON of the four that exist does not change by a byte; and `alert_policy`, through which all ten pass, checks both names before its first call. **The second run, the same day, created policy 16** and ended with "10 alert policies exist (10 expected)".
- `infra/teardown.sh` removes the policies already (by the prefix of their names) and gets v2's service and the drill service. `infra/env.example` needs no new name.
- **The service's account and the drill states, checked again on paper on 2026-12-23**: both bindings (items 8 and 11) hold for names that begin with `states/s6`, so for `states/s6m4-drill-<n>`: the first for its objects, the second for its folder.
- **What the operator needs for the drills, and has**: to create and call a service (`roles/run.developer`, `roles/run.invoker`), to attach the service's account to it (item 10), to read its logs, the incidents and its memory (`roles/logging.viewer`, `roles/monitoring.viewer`), to write below the drill prefix (its role on the v2 bucket) and to cancel a run (role 5). Each reading was tried in phase 1; creating the drill service and cancelling a run are first used by drills 5 and 1.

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
| m4 | the nine drills, the second form of drill 2, the check of `tick_cost`, the scan | 2.49 USD | 3.68 USD | `results/v2_s6_m4/job_plan.csv` (2026-12-23): 106 jobs and 8 runs; cap 6 USD (the user's decision 1 of 2026-12-23; it was 4) |
| m5 | the smoke again from m5's images, its comparison, drill 10 | 1.64 USD | 2.42 USD | `results/v2_s6_m5/job_plan.csv` (2026-12-24): 55 jobs and 3 runs; cap 4 USD (the user's decision 1 of 2026-12-24) |

The rows of m0 to m2 are the plan of 2026-12-17. **Measured**: m0 0.3336, m1 1.1176, m2 11.7094, m3 3.8829, m4 2.4005 and m5 1.5755 USD, 21.0196 in all (`docs/final_report.md` §9, §10.3 to §10.7). **The cap of stage 6 is 26 USD** (it was 20; the user's decision 2 of 2026-12-22).

**Storage at rest**: about 170 GiB for the pipeline's state while both weeks are kept whole (derived: 2 × 82 GiB plus the bootstrap), about 3.4 USD a month at 0.020 USD per GiB-month. With m2's retention (§13.1), about 1.7 USD a month less. The drills add 44.84 GiB, about 0.90 USD a month (`results/v2_s6_m4/storage_plan.csv`). m5 was planned to add 30.66 GiB (`results/v2_s6_m5/storage_plan.csv`) and added exactly that, about 0.61 USD a month; the bucket holds 707.08 GiB, about 14.14 USD a month (`bucket_states.csv`).

## 21. Questions for the advisor, and the answers

**Answered by the advisor's review of 2026-12-17** (`docs/decisions.md`, "v2-s6-m0: phase 1 approved"). Each question is kept as it was asked; its answer follows it.

1. **The chain rule for a week without labels** (§9.4, drill 7 and m2's K tick). R6's part of v2-s5-m0's rule needs the labels of the week the checkpoint predicts, and the Kaggle week has none. Proposal: R6 takes R12's label-free form on `tt_dot` (correlation at least 0.999, mean absolute difference at most 1.0e-3 of the mean absolute value), and bit equality is reported. **Answer: agreed. Also reported: bit equality, and the share of customers whose R6 list is identical** (§9.4).
2. **Two reads of T4's labels inside the pipeline**: m1's close-only tick (buyers mode) and m2's K tick (full-customer). Both close T4 inside the pipeline, through stage 6's door, recorded first. Is m1's close wanted? Without it, the close half is first run in m2, at full cost. **Answer: yes. Both reads are a verification of the pipeline, through stage 6's door, recorded first, and their numbers must equal the records** (§14.1).
3. **Deleting under `states/`** is forbidden today. Retention in m2 (§13.1) and the proposal for old states (§13.3) each need a command limited to named folders, and the user's rule changed for it. **Answer: m2 builds a command limited to the named folders of a closed week of a stage-6 state, which lists what it would delete and deletes nothing by default. Before its first real deletion, the agent stops and asks the user, with the sizes. `AGENTS.md`'s rule is changed only for this command. The 12 old states and the images stay for m3** (§13.1). From 2026-12-22 to the end of stage 6 nothing was deleted (rule 11 of §2); the user decided on 2026-12-25 (§13.6).
4. **The same-week monitoring in the replay** raises nothing (two full-customer weeks, §12.3). The proposal is to accept it as v1 did, rather than seed full-customer history from buyers-mode weeks, which are another population. **Answer: agreed: the same-week rules record and raise nothing in the replay, as in v1** (§12.3).
5. **The alert policies of stage 6** need a second proposal of `infra/setup.sh` in m3, once the trial has shown what a failed run logs. That is outside "setup.sh changes only in m0". **Answer: agreed: a second proposal in m3, read by the advisor and run by the user.** (It is m4's since 2026-12-22.)
6. **The least privilege of the pipeline account** (§18, role 2) is a list the trial tests. If a permission is missing, the choice is to add that permission or to use `roles/aiplatform.user`. **Answer: add the permission the refusal names to the custom role, as a new proposal the user runs. After three such rounds, stop and ask the user whether the pipeline account gets the predefined role instead** (§18).
7. **Submitting through the REST API** with the operator's token from `g` (§3). No `gcloud` command creates a pipeline job. **Answer: agreed. The operator's token is never printed, logged or written to a file, and the compiled pipeline stays outside the repository** (§3).
8. **The trial's states are under `scratch/`**, so the existing `v2-delete-scratch` can remove them after their records are copied. **Answer: agreed. They are deleted only on the user's word, after their records are in `results/`** (§17.1).

## 22. The configs this design names

| File | What it holds | Status |
|---|---|---|
| `configs/v2/tick.yaml` | the states, the bootstrap's sources, the replay's anchors, the two modes, the tasks with machines, time limits and dependencies, the loop's parallelism, the release's fields and checks, the acceptance rules of m1 and m2, the per-tick plan | **final** since m1 (2026-12-18). m2 and m3 added what they need, each before its first job; m3 adds one task, `o4-ready` (§10), and changes two values of a tick, the time limit and the planned minutes of `c3-samples` (§7); m5 adds the states of its smoke and of its drill (`more_drills`) and changes no setting |
| `configs/v2/tick_monitoring.yaml` | the monitoring rules and the publish checks of §12 | **final** since m1's first tick; never changed after a result (rule 4) |
| `configs/v2/score_sources.yaml` | the score sources' signals, the formula of their limits, where their history lies (§12.4) | **final** (m3, before any history was read) |
| `configs/v2/score_source_limits.yaml` | the limits the formula gives, PSI's bin edges and reference counts, the strengths of F1–V4 | written once in m3's phase 2, before the smoke |
| `configs/v2/r12_repeats.yaml` | the measurement of R12's repeats on V4 (§12.5) | **final** (m3, before its first job) |
| `configs/v2/drills.yaml` | the drills (§15): the images, what each copy takes and leaves out, what is written, the runs, the acceptance rows, the scan and its rule, drill 5's series, the policies' names | **final before the first drill** (m4); a rule is never changed after its drill ran |
| `configs/v2/drills_m5.yaml` | m5's smoke and drill 10 (§14.4, §15.7): their controls, copies, runs and acceptance rows; what m4's config already says (the copy rules, the scan's checkpoints, the policies) is read from there | **final before m5's first job**; m5's images are named in it by a commit of their own, before that job |
| `configs/v2/stage6_close.yaml` | what each state is and what is lost with it, the proposed keep set, the images needed, the days of the bill (§13.5) | m4; it describes and decides nothing |
| `configs/v2/orchestrator_trial.yaml` | the trial (§17): its tasks, runs, states, pipeline root, prices, cap | **final** (phase 2, 2026-12-17); read by the trial's code; never extended after a result |
| `results/v2_s6_m0/job_plan.csv` | the trial's job plan | written before the first job |
