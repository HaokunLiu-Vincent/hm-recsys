# infra/: the cloud project of stage 3 and of v2

Scripts of plain `gcloud` commands that set up, operate and remove what the weekly pipeline
needs on Google Cloud (`docs/v1/mlops.md` §5, §11, §12; decision D7). There is no Terraform and
no state file: every script can be read from top to bottom and run again. From v2-s1-m0 the
same scripts also set up and operate the environment of v2 (section 8; `docs/proposal.md` §7).

| File | Who runs it | What it does |
|---|---|---|
| `env.example` | — | The names the scripts need, with placeholders. Copy it to `infra/.env` |
| `setup.sh` | **The owner of the project**, once (and again after M14, v2-s1-m0 and each later proposal, the last in v2-s6-m4) | Enables APIs, creates the image repository, four service accounts, one custom role and Workload Identity Federation, gives the operator and the deployer their roles, and creates the email notification channel and ten alert policies (five of M14, five of v2-s6-m4). From v2-s1-m0 also the v2 bucket, the dataset, the runtime account of v2 jobs and the operator's v2 roles (section 8) |
| `operate.sh` | The operator (a person or a coding agent, by impersonation) | Uploads the inputs, creates and updates the job, starts and watches executions, creates the paused scheduler job; creates, updates and calls the recommendation service; moves the `current` pointer. From v2-s1-m0 the `v2-*` commands (section 8) |
| `delete_images.sh` | **The owner of the project**, once, in v2-s7-m0 (section 9; ran on 2026-12-26, not used again) | Deletes the images of the committed delete list, by digest; without `--delete` it only says which |
| `teardown.sh` | **The owner of the project**, at the end | Removes everything `setup.sh` and `operate.sh` created; keeps the bucket, the DVC data and the v2 bucket with its objects |

**The repository is public.** The project id, the bucket names (of stage 3 and of v2) and
the service-account addresses are written only in `infra/.env`, which git ignores. They are in no tracked
file, no commit message, no workflow file and no published log
(`tests/unit/test_infra_rules.py` checks the tracked files on a machine that has an
`infra/.env`).

## The demo state (from 2026-11-23)

Stage 3 was closed on 2026-11-23 **without tearing the cloud down** (the user's decision,
`docs/v1/decisions.md`): what was built is kept as a small live demo and is torn down later with
`teardown.sh` (section 7). Nothing bills by the hour: no execution runs, the service scales
to zero, the scheduler job is paused, and the billing budget with its alerts stays.

**What exists** (listed on 2026-11-23, after the calibration state and the drill states were
deleted):

| Resource | State | Cost per month at rest |
|---|---|---|
| Cloud Run job of the weekly pipeline (16 executions) | no execution running | nothing |
| Cloud Run service of the recommendation API, minimum instances 0 | no instance without a request | nothing |
| Cloud Scheduler job, weekly | **paused** | nothing |
| Bucket: `inputs/` 2.27 GiB, `pipeline/` 27.31 GiB, `dvc/` 5.59 GiB (35.17 GiB) | kept | about 0.70 USD (0.020 USD per GiB-month) |
| Images: five of the pipeline (635 to 640 MB each) and two of the service (70 MB each), 3.33 GB as the sum | kept | at most 0.28 USD (0.10 USD per GB-month above the first 0.5 GB, if no layer were shared) |
| One email notification channel, five alert policies, the billing budget | enabled | nothing |
| Five service accounts, one custom role, a workload identity pool and provider | kept | nothing |

(v2-s6-m4 adds five alert policies of v2 to the five above, on the same channel.)

**At most about 1 USD a month**, computed from these sizes and the list prices read on
2026-11-22; the bill was not read. A request to the service starts an instance for some
minutes (a fraction of a cent); an execution of the job costs about 0.25 USD per `eval`
tick. Do not start a tick or resume the scheduler job for a demo: the state is the record of
the replay.

**How to show it** (as the operator; every command only reads, except the call, which starts
an instance of the service):

```bash
bash infra/operate.sh call "/v1/recommendations/$(uv run python -c "import polars as pl; print(pl.read_parquet('data/processed/customer_id_map.parquet')['customer_id'][0])")"
bash infra/operate.sh call /v1/recommendations/nobody     # an unknown customer: "source": "fallback"
bash infra/operate.sh call /v1/health                     # the served set, its size, the image's commit
bash infra/operate.sh status                              # the job and its 16 executions, the service, the paused scheduler job, the images
bash infra/operate.sh pointer                             # state/current.json: the prediction set of 2020-09-23
bash infra/operate.sh state-size                          # the prefixes of the bucket
bash infra/operate.sh alert-lines 30d                     # the alert lines of the drills, while Cloud Logging keeps them
bash infra/operate.sh incidents                           # the incidents the alert policies opened
make mlflow-ui                                            # the local MLflow view: the runs of both replays, the model registry mirror
```

The alert policies and the notification channel are under Monitoring → Alerting in the
console of the project; the workflow runs (CI, image, deploy) are on the repository's
Actions page. The layout of the bucket is in section 5; what each tick wrote is in
`docs/v1/mlops.md` §7.2.

**Images that are not deployed.** The job and the service run one image each; the other
five are kept only as history. `bash infra/operate.sh images-not-deployed` lists them
(read-only). The owner can delete them with:

```bash
( . infra/.env; bash infra/operate.sh images-not-deployed | while read -r image; do gcloud artifacts docker images delete "$image" --project "$PROJECT_ID" --delete-tags --quiet; done )
```

One of the five is the image that ran the replay on Cloud Run (commit `07220a7`): the run
manifests of the replay name its digest, and after this command that digest can no longer
be pulled. With only the two deployed images left, the images cost about 0.02 USD a month.
A new tag `deploy-*` or `v*` builds two new images and makes the two that are deployed now
"not deployed".

**How to tear it down later**: section 7 (`bash infra/teardown.sh`, and with
`--delete-objects` also the pipeline's prefixes of the bucket). The bucket itself, the DVC
data, the operator account and the budget are not removed by any script; delete the bucket
or the project by hand when nothing of it is needed any more.

## Before anything: the budget

A billing budget with alerts must exist on the project before the first job runs
(`docs/v1/mlops.md` §12, guardrail 1). No script here creates or changes a budget.

## 1. `infra/.env`

```bash
cp infra/env.example infra/.env
```

Fill in the first six values: the project id, the region, the bucket, the address of
the operator service account, the GitHub repository as `owner/name`, and the address
that receives the alert emails (`ALERT_EMAIL`, M14). The other values are names of
things the scripts create and can stay as they are.

## 2. `setup.sh` (owner)

```bash
gcloud auth login
bash infra/setup.sh
```

It prints every command before it runs it and ends with `setup finished` and the three
values of step 3. It can be run again at any time: a thing that exists is left alone.
The last lines say `1 email notification channel and 10 alert policies exist (10 expected)`:
the five of M14 and the five of v2-s6-m4.

**What exists afterwards, and who may do what:**

| Identity | Created by | May | May not |
|---|---|---|---|
| Runtime account of the job | `setup.sh` | Read, write and delete objects of the one bucket; write log entries | Anything else. The job mounts only the inputs and state prefixes, so it never sees `dvc/` |
| Scheduler account | `setup.sh` | Start a Cloud Run job of the project (a custom role with the single permission `run.jobs.run`) | Change a job, call a service, read anything |
| Runtime account of the service (M14) | `setup.sh` | Read objects of the one bucket; write log entries | Write or delete an object, anything else. The service mounts only the state prefix, read-only |
| Deployer account | `setup.sh` | Push and read images of the one repository; from M14 update the Cloud Run job and service (`roles/run.developer`) and attach their two runtime accounts. Only runs of this GitHub repository can act as it (Workload Identity Federation with a repository condition) | Read the bucket, change who may call a service, anything else |
| Operator account | before M13 | Create, update and run the job; create, pause and run the scheduler job; read logs and metrics; read images; read and write objects of the bucket; from M14 create and update the service and call it (`roles/run.invoker`) | Change IAM, billing or APIs; create service accounts, notification channels or alert policies |

Nothing has the Owner or Editor role, no key file exists, and nothing is public.

**Why a custom role for the scheduler account.** The job does not exist when `setup.sh`
runs, so the permission cannot be given on the job itself, and the predefined role that
contains it (`roles/run.invoker`) also allows calling Cloud Run services. The custom role
holds one permission. The project has one job.

## 3. Three GitHub repository secrets

The image workflow (`.github/workflows/image.yml`) reads the names of the project from
repository **secrets**. They are names, not credentials; they are secrets because the
workflow log of a public repository is public, and GitHub masks secrets in it (a
repository variable is printed in the head of every step).

`setup.sh` prints the three values at its end.

| Secret | Value |
|---|---|
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | `projects/<number>/locations/global/workloadIdentityPools/<pool>/providers/<provider>` |
| `GCP_DEPLOYER_SERVICE_ACCOUNT` | the address of the deployer account |
| `GCP_IMAGE_REPOSITORY` | `<region>-docker.pkg.dev/<project>/<repository>/<image>` |

In the browser: the repository's **Settings → Secrets and variables → Actions → Secrets →
New repository secret**. With the GitHub CLI: `gh secret set NAME` (it asks for the value).

## 4. The image

A tag `image-<anything>` on a commit, or a manual run of the workflow, builds the
linux/amd64 image from that commit as CI does, pushes it under the commit hash, and
publishes its digest as a notice on the run page. **The job is deployed from the digest.**

**First the branch** (the user's rule of 2026-12-02): push the branch, wait until its `ci`
run passes, and only then push an image tag on a commit of that run.

```bash
git tag image-<name> <commit>
git push origin image-<name>
```

## 5. `operate.sh` (operator)

Every command runs as the operator account (`--impersonate-service-account`).

```bash
bash infra/operate.sh upload-inputs                  # data/processed, data/bootstrap, category codes
bash infra/operate.sh create-job sha256:<digest>     # 6 vCPU, 24 GiB, no retries, 6 h time limit
bash infra/operate.sh execute scripts/m13_volume_check.py --megabytes 1024 --hash-inputs
bash infra/operate.sh execute scripts/weekly.py --anchor 2020-07-29 --mode eval
bash infra/operate.sh wait <execution>
bash infra/operate.sh create-scheduler               # weekly, and paused at once
bash infra/operate.sh run-scheduler                  # the job's own arguments: --next --mode eval
bash infra/operate.sh download-records               # manifests and small tables to artifacts/m13_cloud/
bash infra/operate.sh memory <start> <end>           # highest memory use of the instance (Cloud Monitoring)
bash infra/operate.sh state-size
bash infra/operate.sh status
```

`run-scheduler` resumes the scheduler job, runs it and pauses it again: Cloud Scheduler
refuses to run a paused job by hand. The job is enabled for a few seconds.

**The bucket** (`docs/v1/mlops.md` §7.2):

```
gs://<bucket>/
  dvc/                     the DVC remote of M11; never mounted, never touched
  inputs/                  data/processed/, data/bootstrap/, artifacts/features/category_codes.json
  pipeline/                the state: state/, weeks/, predictions/, runs/, and results/ (the tables)
  pipeline-calibration/    the same layout, written only by a calibration tick
```

**The job** mounts three prefixes with Cloud Storage FUSE (`only-dir`), so the container
sees nothing else of the bucket: `inputs/` read-only, `pipeline/` and
`pipeline-calibration/` writable. Two environment variables tell the pipeline where they
are (`HMREC_PIPELINE_INPUTS_ROOT`, `HMREC_PIPELINE_STATE_ROOT`); a third holds the image
digest, which every run manifest records (`HMREC_IMAGE_DIGEST`). The job's own arguments
are `scripts/weekly.py --next --mode eval`: the anchor comes from the state, so the
scheduler starts it with the same arguments every week. One execution at a time;
`operate.sh` refuses to start a second one.

## 6. The recommendation service, rollback and deployment (M14)

```bash
bash infra/operate.sh serving-set 2020-09-23        # once per prediction set published before M14
bash infra/operate.sh create-service                # private, min 0 / max 2 instances, state read-only
git tag deploy-<name> <commit> && git push origin deploy-<name>   # build both images, deploy job and service
bash infra/operate.sh call /v1/health
bash infra/operate.sh call /v1/recommendations/<customer id>
bash infra/operate.sh rollback previous             # point `current` at the previous prediction set
bash infra/operate.sh rollback next                 # and forward again
bash infra/operate.sh pointer                       # state/current.json as it is in the bucket
bash infra/operate.sh service-logs hmrec_alert      # the service's alert lines
```

- **The service** (`docs/v1/mlops.md` §9) is a Cloud Run service with authenticated calls
  only, minimum instances 0 and a small maximum, 1 vCPU, and ONE volume: the state
  prefix, read-only. It runs as an account that can only read objects and write logs. It
  loads the prediction set `state/current.json` names and follows the pointer without a
  restart.
- **`create-service` without a digest** starts the service from Google's placeholder
  image; the first run of the deploy workflow puts the real image in. With a digest
  (`create-service sha256:...`, `update-service sha256:...`) it runs that image of
  `<image>-serving`.
- **Deployment on a tag** (`.github/workflows/deploy.yml`): a tag `deploy-*` or `v*`, or a
  manual run, builds and pushes the pipeline image and the service image and points the
  job and the service at the two digests. It needs **no new secret**: the three of
  step 3 are enough. It changes images only; the job and the service must exist.
- **Rollback** is one execution of the job (it has the state mounted and checks the
  target's checksums there): `scripts/m14_rollback.py`. A target that does not exist or
  fails a check is refused and the pointer stays. The service switches at its next look
  at the pointer (every 60 seconds while it has CPU).
- **Health**: call `/v1/health` through Cloud Run. Google's front end answers `/healthz`
  on a `run.app` address itself (a 404 page); the service's `/healthz` is reachable only
  where the server is reached directly.
- **Measured in M14** (`docs/v1/mlops.md` §9.1): cold start 6.0 and 6.3 s, warm p95 0.77 ms
  inside the service and 236 ms from a laptop on another continent, 0.19 GiB of the 1 GiB;
  a pointer move reached the service in 41 s and in under 60 s.
- **Alerting** (`docs/v1/mlops.md` §10): `setup.sh` creates one email channel
  (`ALERT_EMAIL`) and five policies: four match the alert lines of the pipeline and the
  service (`jsonPayload.hmrec_alert` = `step_failed`, `input_check_failed`,
  `quality_alert`, `prediction_set_load_failed`), one a failed execution of a job. The
  operator creates no channel and no policy. The tick and the service of v2 write the same
  four kinds, so the same policies match them; five more policies are v2's own (section 8,
  "Stage 6").

**Alert drills** (`docs/v1/mlops.md` §10.1). A drill never runs in the replay's state: it
has a job, a service and a prefix of the bucket of their own (`<job>-drill`,
`<service>-drill`, `<state prefix>-drill/`), and every alert line of a drill carries a
note. The commands that prepare a drill state can write only below the drill prefix.

```bash
bash infra/operate.sh create-drill-job sha256:<digest of the pipeline image>
bash infra/operate.sh drill-copy weeks/2020-08-19 quality/weeks/2020-08-19      # inside the bucket
bash infra/operate.sh drill-upload <local file> <key below the drill prefix>
bash infra/operate.sh execute-drill <case> inputs scripts/weekly.py --anchor 2020-08-19 --mode eval
bash infra/operate.sh create-drill-service sha256:<digest of the service image> <case>
bash infra/operate.sh alert-lines && bash infra/operate.sh incidents
bash infra/operate.sh delete-drill                                              # the drill job and service
```

## 7. `teardown.sh` (owner)

```bash
bash infra/teardown.sh                    # asks for the project id before it removes anything
bash infra/teardown.sh --delete-objects   # also inputs/, pipeline/ and pipeline-calibration/
```

It never deletes the bucket, the `dvc/` prefix, the operator account or the budget, and it
leaves the APIs enabled. From M14 it also removes the service, the alert policies and the
notification channel.

## 8. v2: the environment (v2-s1-m0)

v2 (`docs/proposal.md` §7) runs every full-data computation as a **Vertex AI custom job**
(Google's documentation also calls this "serverless training"): one job is the pipeline
image, from a digest, on a named machine type, with a time limit. The container is the
one of stage 3: it reads and writes files and takes its roots from the environment; no
module under `src/` imports a cloud SDK. v2 shares the project, the image repository, the
image workflow and the operator account with stage 3, and has everything else of its own.

**What `setup.sh` adds (section 10 of the script):**

| Thing | What it is |
|---|---|
| APIs | Vertex AI, BigQuery, Dataform, Compute Engine (only those not enabled yet) |
| The v2 bucket | `EXPERIMENT_BUCKET` of `infra/.env`: private, in `REGION`, uniform bucket-level access, public access prevention enforced |
| One BigQuery dataset | `BQ_DATASET`, in `REGION`, private. Its tables are external tables over parquet files of the v2 bucket |
| Runtime account of v2 jobs | `V2_RUNTIME_SERVICE_ACCOUNT_NAME`: objects of the v2 bucket (read, create, delete) and log entries, **nothing on the stage-3 bucket** |
| A custom role of the operator | `V2_JOB_OPERATOR_ROLE`: the four permissions `aiplatform.customJobs.create`, `.get`, `.list`, `.cancel` |
| The Compute Engine default service account | Created by Google when the Compute Engine API is enabled, and usually given the **Editor** role on the project at the same time. `setup.sh` **removes that binding** when it exists (and says so when it does not): the scripts give no Owner or Editor role, and nothing of v1 or v2 runs as that account. The account itself stays |

**Who may do what in v2:**

| Identity | May | May not |
|---|---|---|
| Runtime account of v2 jobs | Read, create and delete objects of the v2 bucket; write log entries | Read or write the bucket of stage 3; anything else |
| Operator account | Create, get, list and cancel custom jobs (the custom role); attach the runtime account of v2 jobs to a job; read, create and delete objects of the v2 bucket; run BigQuery jobs in the project; create, replace and read the tables of the one dataset | Create a dataset, change IAM, APIs or budgets |

The operator's role on the dataset is given by a GRANT statement of BigQuery's data
control language (`GRANT \`roles/bigquery.dataEditor\` ON SCHEMA ...`), run as a query in
the dataset's location, and only when the dataset's access list does not hold it yet; the
command `bq add-iam-policy-binding --dataset` needs allowlisting by Google. The binding
belongs to the dataset, so `teardown.sh` removes it with the dataset.

No Google-managed service agent gets a grant: the image lies in this project's Artifact
Registry and the runtime account belongs to this project, and for both the documentation
of Vertex AI custom training says no further permission is needed.

**A known exposure.** A custom job submitted WITHOUT a service account runs as the
project's Vertex AI Custom Code Service Agent, whose default role reaches every bucket of
the project, the stage-3 bucket included. `operate.sh v2-submit` always names the runtime
account of v2 jobs (a test checks it), but the operator's permission to create custom jobs
does not by itself prevent a job without one.

**The owner, once** (after the image tag of the milestone was pushed and its image built):

1. Add the four v2 names of `env.example` to `infra/.env` (`EXPERIMENT_BUCKET` is private
   like `BUCKET`).
2. `bash infra/setup.sh` (it is idempotent: what exists is left alone).
3. Raise the billing budget for v2, and check the Vertex AI custom-training quota of the
   machine types in `REGION` (the console's quota page; c4 machine types for custom
   training are available in `us-central1`, `us-east1` and `us-west1` only).
4. Colab Enterprise is set up in the console. No notebook goes into the repository, and no
   notebook output is ever committed. **A runtime uses end-user credentials** (the option
   "Enable end-user credentials" of a runtime template, on by default; do not clear it):
   the notebook then acts as the signed-in user. A runtime without it would need a
   service account, and the Compute Engine default service account has no role in the
   project after `setup.sh`; no other account is created for notebooks.

**The v2 bucket:**

```
gs://<v2 bucket>/
  inputs/              a COPY of the inputs prefix of the stage-3 bucket (data/processed/,
                       data/bootstrap/, artifacts/features/category_codes.json), made once
                       bucket to bucket and checked against configs/data_manifest.json
  states/<name>/       a v2 state root that is kept: the layout of the pipeline's state
                       (docs/v1/mlops.md §7.2) and its tables under results/
  scratch/<name>/      a throw-away state root; the only folder operate.sh can delete below
```

After the copy, nothing of v2 reads or writes the stage-3 bucket. Its state prefix and its
`dvc/` prefix are not copied.

**A job.** Vertex AI mounts the buckets the job's account may read under `/gcs/<bucket>/`
(Cloud Storage FUSE). `v2-submit` sets the environment of a v2 process:

| Variable | Value |
|---|---|
| `HMREC_PIPELINE_INPUTS_ROOT` | `/gcs/<v2 bucket>/inputs` |
| `HMREC_PIPELINE_STATE_ROOT` | `/gcs/<v2 bucket>/<states or scratch>/<name>` |
| `HMREC_IMAGE_DIGEST` | the digest the job runs |
| `HMREC_V2_MACHINE_TYPE` | the machine type of the job (the process cannot ask for it) |
| `HMREC_V2_THREADS` | a number, or `all`: the floor of the container's CPU quota (the affinity count without one); a number overrides it |

and the job's scheduling: the time limit given (at most 8 hours), no retry after an
internal error (`disableRetries`), no restart of the job when a worker restarts, standard
(not Spot) machines. Its labels name the milestone, the state, the machine type and the
thread setting. One job at a time per state root, except part jobs (`--part`; `--week` is
the same option) that each write only their own part's files and tables: a week (v2-s2-m0,
v2-s2-m1) or an option of the search of R6 (v2-s2-m1). Part jobs of different parts may run
side by side on one state. Jobs of different states may run side by side.

```bash
bash infra/operate.sh v2-copy-inputs
bash infra/operate.sh v2-check-inputs
bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 --threads 16 --timeout-minutes 30 --state scratch/smoke --milestone v2-s1-m0 --name v2-s1-m0-smoke -- python scripts/m13_volume_check.py --megabytes 1024 --hash-inputs
bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 --threads 16 --timeout-minutes 120 --state states/bench-c4h16-t16 --milestone v2-s1-m0 --name v2-s1-m0-c4h16-t16-v1 -- python scripts/weekly.py --anchor 2020-07-29 --mode eval
bash infra/operate.sh v2-wait <job>
bash infra/operate.sh v2-describe <job> json | uv run python scripts/v2_record_job.py --records v2_s1_m0 --label "V1, c4-highcpu-16, 16 threads" --kind tick
bash infra/operate.sh v2-logs <job>
bash infra/operate.sh v2-list v2-s1-m0
bash infra/operate.sh v2-download-records states/bench-c4h16-t16
bash infra/operate.sh v2-bucket-size
bash infra/operate.sh v2-bq-external-table transactions inputs/data/processed/transactions.parquet
bash infra/operate.sh v2-bq-query "SELECT COUNT(*) AS n FROM transactions"
bash infra/operate.sh v2-delete-scratch smoke
```

The cost of a job is recorded from its own description: `scripts/v2_record_job.py`
appends one row to `results/<milestone>/jobs.csv`, computed as run time x the price per
hour of the machine type in `configs/v2/cloud.yaml` (an estimate, not the bill). The
prices were read on 2026-12-02. The training table of the pricing page lists no C4
machine type, so the config holds the page's C4 prices of its prediction table and says
so; the boot disk is not in the price. The row holds no project, bucket or project
number. The logs of a job are in Cloud Logging under the resource type `ml_job`, labelled
with the job's id.

**Analysis.** BigQuery tables of the dataset are EXTERNAL tables over parquet files of the
v2 bucket; a query reads the files with the operator's credentials. Aggregates of a query
may be recorded; rows of the competition data may not. Nothing is made public.

**At rest**: the v2 bucket costs its storage (0.020 USD per GiB-month, Standard, the price
read on 2026-11-22 for the stage-3 bucket). After v2-s1-m0 it holds 13.16 GiB (the sum of
`v2-bucket-size` on 2026-12-01: the inputs 2.27 GiB, the two benchmark states 5.45 GiB
each), about 0.26 USD a month. The dataset of external tables, the custom role and the
accounts cost nothing; a custom job costs nothing once it has ended. After the clean-up
(section 9) it holds 13.29 GiB, about 0.27 USD a month, and the registry 15 images of
11.67 GiB, at most 1.12 USD a month once the layers of the deleted ones are gone
(`docs/final_report.md` §9, Table 8).

**What phase 2 of v2-s1-m0 found about this set-up** (`results/v2_s1_m0/`, `docs/decisions.md`,
2026-12-02):

- **The CPU quota of the container is below the machine's vCPUs.** On `c4-highcpu-16` the
  process sees 16 logical CPUs, and all 16 are in its affinity mask (what
  `HMREC_V2_THREADS=all` read in phase 2), but its cgroup quota is 13 CPUs. Its memory
  limit is 27.98 GiB of the 31.34 GiB it sees. Since 2026-12-02 `all` gives the floor of
  the quota, 13 there (`docs/decisions.md`); the image of v2-s1-m1 is the first with it.
- **`/gcs` is writable for the image's user.** Vertex AI mounts it with `allow_other`, and
  uid 1000 passed every file operation of the pipeline. Renaming a folder is refused
  (`Errno 24`), as the pipeline expects of a mounted bucket.
- **The runtime account of v2 jobs reaches the v2 bucket only.** Through the mount the
  stage-3 bucket gives an input/output error, and the Storage permission test gives the
  job no permission on it.
- **The first job of the project waited 506 s for a machine**; the next ones waited 12 to
  14 s.
- **The quota of C4 training CPUs in the region decides which machine types can run.** A
  job above it is refused at creation with HTTP 429 and
  `custom_model_training_c4_cpus`, and no job is created. gcloud prints a hint about
  network connectivity after every such error: read the lines above it.
- **BigQuery and NaN.** A missing float feature of the pipeline is NaN in its parquet
  files, not NULL; filter with `IS_NAN`. A `COUNT(*)` over an external parquet table
  processes 0 bytes.

**v2-s1-m1: the inputs it adds, its jobs** (`docs/proposal.md` §5.1). Three model files are
ADDED to the inputs, in a folder of their own: v1's R6 chain models of the D weeks
(`D1.pt`, `D2.pt`, `D3.pt` of trial `835ef201ee4d`, 35,172,845 bytes each), described by
`configs/v2/r6_chain_manifest.json`. `v2-upload-r6-chain` checks every local file against
the manifest, writes only below `inputs/v1_r6_chain/`, never replaces an object
(`--no-clobber`), and then checks the listing (size and md5). Nothing that exists below
`inputs/` is changed; `v2-list-inputs` lists `inputs/data/` and `inputs/artifacts/` only.

```bash
bash infra/operate.sh v2-upload-r6-chain
bash infra/operate.sh v2-check-r6-chain
bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 --threads all --timeout-minutes 60 --state states/<part A> --milestone v2-s1-m1 --name s1m1-v1 -- python scripts/weekly.py --anchor 2020-07-29 --mode eval
bash infra/operate.sh v2-copy-state <part A> <copy> results/v2_s1_m1
bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 --threads all --timeout-minutes 30 --state states/<part A> --milestone v2-s1-m1 --name s1m1-close-v4 -- python scripts/weekly.py --anchor 2020-08-26 --mode eval --close-only
bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 --threads all --timeout-minutes 180 --state states/<parts B and C> --milestone v2-s1-m1 --name s1m1-generate -- python scripts/v2_recall_generate.py
bash infra/operate.sh v2-submit --digest sha256:<digest> --machine c4-highcpu-16 --threads all --timeout-minutes 180 --state states/<parts B and C> --milestone v2-s1-m1 --name s1m1-diagnosis -- python scripts/v2_recall_diagnosis.py
```

A close-only tick (`--close-only`, v2 `eval` ticks only) runs C1-C4 and stops: it closes
and evaluates the week before its anchor and does not open its own week, so it reads none
of that week's answers and publishes nothing; the state takes no later tick of that week.
The quota of C4 training CPUs in the region is 21, so the jobs of `c4-highcpu-16` run one
at a time.

**A copy of a state** (`v2-copy-state`, from v2-s1-m1): between tick V4 and the close-only
tick, the state of part A is copied as it is then into a state root of its own, for the
final test to continue from (`docs/proposal.md` §5.1). Run it while no job runs on the
source. The copy is bucket to bucket and only reads the source; a target that holds any
object is refused and no object is replaced (`--no-clobber`). The two listings are then
compared file by file (size, md5, crc32c; the empty objects gcsfuse keeps for folders are
not compared, and rsync does not copy them), and only if they are the same the copy's
listing is written to `results/v2_s1_m1/state_copy_<copy>.csv` and a row to
`results/v2_s1_m1/state_copies.csv`. Before a run continues the copy:

```bash
bash infra/operate.sh v2-verify-state states/<copy> results/v2_s1_m1/state_copy_<copy>.csv
```

**v2-s1-m2: the GPU profile** (`docs/proposal.md` §5.2, §7.8). A tag `image-*` now builds
two images from the same commit: the pipeline image (`<image>:<commit>`) and the GPU image
(`<image>-gpu:<commit>`, `TORCH_EXTRA=gpu`), each with its digest as a notice of the image
workflow. A job on a machine type with an accelerator (`n1-standard-8` with one T4,
`configs/v2/runtime.yaml`) gets the GPU image from its digest, `HMREC_V2_DEVICE=cuda` and
`CUBLAS_WORKSPACE_CONFIG`; `v2-submit` refuses the weekly pipeline there and refuses a job
above `max_parallel_jobs` of its machine type (3 of `c4-highcpu-16`, 2 GPU jobs at once).
No change of `setup.sh` is needed: both images live in the same image repository.

After the first smoke test (`docs/decisions.md`, 2026-12-03, "the first GPU smoke test
failed"), a GPU job also gets the NVIDIA driver's folders from its spec
(`LD_LIBRARY_PATH`, `NVIDIA_VISIBLE_DEVICES`, `NVIDIA_DRIVER_CAPABILITIES`; the folders are
`driver.library_folders` of `configs/v2/gpu_compute.yaml`), and the GPU image fails its
build if a library that torch's CUDA build, implicit's GPU extension or rmm links does not
resolve (`scripts/v2_gpu_image_check.py`; look for "shared libraries checked" in the log
of the GPU job of the image workflow).
Every v2 job gets a key of its own (`HMREC_V2_JOB_KEY`): when Vertex AI starts a failed
container again, the v2 batch entry points find `{state}/jobs/{key}.started.json` and exit
at once without writing anything (`hmrec.job_once`).

The first smoke test ran in `scratch/s1m2-gpu-smoke`, from the images of the tag
`image-v2-s1-m2`. The build of `image-v2-s1-m2-2` stopped at the library check (torch's
`libgfortran.so.5` needs `libquadmath.so.0`); the GPU image now installs `libquadmath0`.
The smoke test runs again from the images of the next tag of the series:

```bash
bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 --threads all --timeout-minutes 20 --state scratch/s1m2-gpu-smoke-2 --milestone v2-s1-m2 --name s1m2-gpu-smoke-2 -- python scripts/v2_gpu_smoke.py
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes 120 --state scratch/s1m2-cpu --milestone v2-s1-m2 --name s1m2-bench-cpu -- python scripts/v2_gpu_bench.py --plan cpu --measure-inputs
bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 --threads all --timeout-minutes 120 --state scratch/s1m2-gpu --milestone v2-s1-m2 --name s1m2-bench-gpu -- python scripts/v2_gpu_bench.py --plan gpu --vectors-state scratch/s1m2-cpu --without-gpu-fit
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes 60 --state scratch/s1m2-e2e-cpu --milestone v2-s1-m2 --name s1m2-e2e-cpu -- python scripts/v2_gpu_bench.py --plan e2e
bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 --threads all --timeout-minutes 60 --state scratch/s1m2-e2e-gpu --milestone v2-s1-m2 --name s1m2-e2e-gpu -- python scripts/v2_gpu_bench.py --plan e2e --without-gpu-fit
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes 60 --state scratch/s1m2-cpu --milestone v2-s1-m2 --name s1m2-equivalence -- python scripts/v2_gpu_bench.py --plan equivalence --state cpu=scratch/s1m2-cpu --state gpu=scratch/s1m2-gpu --state e2e-cpu=scratch/s1m2-e2e-cpu --state e2e-gpu=scratch/s1m2-e2e-gpu
```

The GPU jobs ran with `--without-gpu-fit`: implicit's GPU module does not load in the GPU
image (`docs/decisions.md`, 2026-12-03, "the results of phase 2"). After the jobs, the small
records of each state are downloaded (`v2-download-records`), copied into
`results/v2_s1_m2/` and checked for the project's private names; then the device rule is
applied on the laptop:

```bash
uv run python scripts/v2_gpu_devices.py --records v2_s1_m2 --state cpu=s1m2-cpu --state gpu=s1m2-gpu --state e2e-cpu=s1m2-e2e-cpu --state e2e-gpu=s1m2-e2e-gpu
```

With `rmm-cu13` pinned to 26.2 (the tag `image-v2-s1-m2-4`), implicit's GPU module loads, but
it has no kernel for the T4: the third smoke test (`scratch/s1m2-gpu-smoke-3`) ended the
attempts, and the R5 fit stays on the CPU. The plans `fit-gpu`, `fit-cpu` and `fit-score`
of `scripts/v2_gpu_bench.py` (a job that does only the R5 fit) exist and were not run. At
the close of the milestone, the records of its scratch states were copied into
`results/v2_s1_m2/` and the states were deleted, one by one:

```bash
bash infra/operate.sh v2-delete-scratch s1m2-cpu
```

Every v2 batch job now copies its inputs to the local disk at its start and checks them
(`hmrec.local_inputs`).

**v2-s2-m0: the recall search of stage 2** (`docs/proposal.md` §5.3). The kept state starts as
a copy of the frozen files of v2-s1-m1; the departments table is added to the inputs once;
one CPU job per D week generates every file (non-default configurations into a scratch
state); one job evaluates. No change of `setup.sh` is needed.

```bash
bash infra/operate.sh v2-copy-state s1m1-d-recall s2m0-recall results/v2_s2_m0
uv run python scripts/v2_departments.py write
bash infra/operate.sh v2-upload-departments
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s2m0-recall --milestone v2-s2-m0 --name s2m0-generate-d1 --week D1 -- python scripts/v2_search_generate.py --folds D1 --scratch-state scratch/s2m0-search
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s2m0-recall --milestone v2-s2-m0 --name s2m0-evaluate -- python scripts/v2_search_evaluate.py --scratch-state scratch/s2m0-search
bash infra/operate.sh v2-download-records states/s2m0-recall
bash infra/operate.sh v2-download-records scratch/s2m0-search
uv run python scripts/v2_search_selected.py
bash infra/operate.sh v2-delete-scratch s2m0-search
```

A channel the rule leaves to the user is kept after the user's choice, by one more job:
`python scripts/v2_search_evaluate.py --scratch-state scratch/s2m0-search --keep-only <configuration>`.
The scratch state is deleted only after its records are copied into `results/v2_s2_m0/`.

**v2-s2-m1: the search of R6 on the GPU profile** (`docs/proposal.md` §5.4). Every job runs on
the search's state `scratch/s2m1-r6` and reads the stage-2 state `states/s2m0-recall`. The
arrays are built once (CPU); each option is trained on the T4 (GPU, `--part <option>`); each
D week is measured on the CPU (`--part <week>`); small CPU jobs apply the rules; each update
option runs its chain on the T4. Part D runs on the stage-2 state, only if v2's R6 replaces
v1's. No change of `setup.sh` is needed.

```bash
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state scratch/s2m1-r6 --milestone v2-s2-m1 --name s2m1-arrays -- python scripts/v2_r6_arrays.py
bash infra/operate.sh v2-submit --digest sha256:<digest> --machine n1-standard-8 --threads all --timeout-minutes <limit> --state scratch/s2m1-r6 --milestone v2-s2-m1 --name s2m1-train-baseline --part baseline -- python scripts/v2_r6_train.py --option baseline
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state scratch/s2m1-r6 --milestone v2-s2-m1 --name s2m1-measure-d1 --part D1 -- python scripts/v2_r6_measure.py --folds D1
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes 20 --state scratch/s2m1-r6 --milestone v2-s2-m1 --name s2m1-select-qualify -- python scripts/v2_r6_select.py --stage qualify
bash infra/operate.sh v2-submit --digest sha256:<digest> --machine n1-standard-8 --threads all --timeout-minutes <limit> --state scratch/s2m1-r6 --milestone v2-s2-m1 --name s2m1-update-lr1e-4-e2 --part lr1e-4_e2 -- python scripts/v2_r6_update.py --option lr1e-4_e2
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s2m0-recall --milestone v2-s2-m1 --name s2m1-part-d-d1 --part D1 -- python scripts/v2_r6_part_d.py --stage generate --folds D1 --search-state scratch/s2m1-r6
```

**v2-s3-m0: the pre-ranking table, samples, baselines and unit times** (`docs/proposal.md`
§5.7). Every job runs on stage 3's state `states/s3m0-prerank` (created by its first job) and
reads the candidates' state `states/s2m3-candidates` and the stage-2 state without writing
them. Part jobs (`--part`) write only their own part: R12's chain (`r12`, the T4) and each week
(`D1` ... `F4`, the CPU) may run side by side; the F weeks start after R12's chain and the RRF
check of the D weeks on the laptop; the three timing jobs (`lightgbm`, `cold_mlp_gpu`,
`cold_mlp_cpu`) last. No change of `setup.sh` is needed.

```bash
bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 --threads all --timeout-minutes <limit> --state states/s3m0-prerank --milestone v2-s3-m0 --name s3m0-chain-r12 --part r12 -- python scripts/v2_prerank_chain.py --chain r12
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s3m0-prerank --milestone v2-s3-m0 --name s3m0-week-d1 --part D1 -- python scripts/v2_prerank_week.py --weeks D1
bash infra/operate.sh v2-download-records states/s3m0-prerank
uv run python scripts/v2_prerank_tables.py --stage check
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s3m0-prerank --milestone v2-s3-m0 --name s3m0-week-f1 --part F1 -- python scripts/v2_prerank_week.py --weeks F1
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s3m0-prerank --milestone v2-s3-m0 --name s3m0-timing-lightgbm --part lightgbm -- python scripts/v2_prerank_lgb_timing.py --arm lightgbm
bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 --threads all --timeout-minutes <limit> --state states/s3m0-prerank --milestone v2-s3-m0 --name s3m0-timing-cold-gpu --part cold_mlp_gpu -- python scripts/v2_prerank_cold_timing.py --arm cold_mlp_gpu
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s3m0-prerank --milestone v2-s3-m0 --name s3m0-timing-cold-cpu --part cold_mlp_cpu -- python scripts/v2_prerank_cold_timing.py --arm cold_mlp_cpu
uv run python scripts/v2_prerank_tables.py --stage all
```

**v2-s3-m1: the search of the pre-ranker** (`docs/proposal.md` §5.8,
`configs/v2/preranking_search.yaml`). Every job runs on m1's state `states/s3m1-search`
(created by its first job) and reads m0's state `states/s3m0-prerank` without writing it. A job
is one run, named by the search's plan; it is a part job (`--part <run>`) that writes only its
own run's folder and tables, so up to three CPU jobs and two GPU jobs run side by side. The plan
says which runs can start (`v2_prerank_search_status.py`, on the laptop, over the downloaded
records); a job refuses a run the plan does not name as runnable. LightGBM runs, new draws and
LightGBM's final scoring run on `c4-highcpu-16` with the CPU image; the COLD-MLP and the linear
model, and their final scoring, on `n1-standard-8` with the GPU image. Phase 1's time-only runs
are `time-lightgbm` and `time-cold_mlp`. No change of `setup.sh` is needed.

```bash
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s3m1-search --milestone v2-s3-m1 --name s3m1-time-lightgbm --part time-lightgbm -- python scripts/v2_prerank_search.py --run time-lightgbm
bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 --threads all --timeout-minutes <limit> --state states/s3m1-search --milestone v2-s3-m1 --name s3m1-time-cold-mlp --part time-cold_mlp -- python scripts/v2_prerank_search.py --run time-cold_mlp
bash infra/operate.sh v2-download-records states/s3m1-search
uv run python scripts/v2_prerank_search_status.py
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s3m1-search --milestone v2-s3-m1 --name s3m1-l1-lr0p1 --part L1-lr0p1 -- python scripts/v2_prerank_search.py --run L1-lr0p1
```

**v2-s3-m2: the lock of the pre-ranker and the panels** (`docs/proposal.md` §5.9,
`configs/v2/prerank_panels.yaml`). m2's jobs run on m1's state `states/s3m1-search`, under run
names of their own (`m2-…`), with the CPU image on `c4-highcpu-16`, one at a time; a job refuses
a run m2's plan does not name as runnable (`v2_prerank_lock.py status`, on the laptop, over the
downloaded records). The lock is written on the laptop from the committed copies of the tables
(`v2_prerank_lock.py write`), committed, and built into a new image before the panels' job, which
reads it. No change of `setup.sh` is needed.

```bash
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s3m1-search --milestone v2-s3-m2 --name s3m2-final-a --part m2-final-A -- python scripts/v2_prerank_panels.py --run m2-final-A
bash infra/operate.sh v2-download-records states/s3m1-search
uv run python scripts/v2_prerank_lock.py status
uv run python scripts/v2_prerank_lock.py write --decision "docs/decisions.md, <date>, <title>"
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s3m1-search --milestone v2-s3-m2 --name s3m2-panels --part m2-panels -- python scripts/v2_prerank_panels.py --run m2-panels
```

**v2-s4-m0: the V weeks' panels, the wide table and the samples** (`docs/proposal.md` §5.10,
`configs/v2/ranking.yaml`). m0's jobs run on stage 4's state `states/s4m0-ranking` (new; it is
made by the first job's writes) and read the candidates', stage 2's, stage 3's and the
pre-ranker's states without writing them. Every job is a part job named by `--part`, so up to
three CPU jobs run side by side, each writing only its own part. The order: R12's chain on the
T4 and the check of F4 (the wide tables of F1-F4 may run beside them); the V weeks; the
pre-ranker's models, then its panels; the wide tables of V1-V4; the labels job; the unit time.
No change of `setup.sh` is needed.

```bash
bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 --threads all --timeout-minutes <limit> --state states/s4m0-ranking --milestone v2-s4-m0 --name s4m0-chain-r12 --part chain-r12 -- python scripts/v2_rank_chain.py --part chain-r12
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s4m0-ranking --milestone v2-s4-m0 --name s4m0-check-f4 --part check-F4 -- python scripts/v2_rank_week.py --part check-F4
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s4m0-ranking --milestone v2-s4-m0 --name s4m0-week-v1 --part week-V1 -- python scripts/v2_rank_week.py --part week-V1
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s4m0-ranking --milestone v2-s4-m0 --name s4m0-prerank-models --part prerank-models -- python scripts/v2_rank_prerank.py --part prerank-models
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s4m0-ranking --milestone v2-s4-m0 --name s4m0-prerank-panels --part prerank-panels -- python scripts/v2_rank_prerank.py --part prerank-panels
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s4m0-ranking --milestone v2-s4-m0 --name s4m0-wide-f1 --part wide-F1 -- python scripts/v2_rank_wide.py --part wide-F1
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s4m0-ranking --milestone v2-s4-m0 --name s4m0-labels --part labels -- python scripts/v2_rank_labels.py --part labels
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s4m0-ranking --milestone v2-s4-m0 --name s4m0-timing --part timing -- python scripts/v2_rank_timing.py --part timing
```

**v2-s4-m1: the search of the LightGBM ranker** (`docs/proposal.md` §5.11,
`configs/v2/ranking_search.yaml`). Its jobs run on m1's state `states/s4m1-lgb` (new; made by the
first job's writes) and read m0's state `states/s4m0-ranking` without writing it. A job runs one
part, and only a part the search's plan names as runnable at that moment: S0's four targets
(`S0-V1` … `S0-V4`, the three seeds each), then one part per run, then `final`. Up to three CPU
jobs run side by side. The status script prints the walk and the runnable parts from the
downloaded records. No change of `setup.sh` is needed.

```bash
bash infra/operate.sh v2-download-records states/s4m1-lgb
uv run python scripts/v2_rank_search_status.py
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s4m1-lgb --milestone v2-s4-m1 --name s4m1-s0-v1 --part S0-V1 -- python scripts/v2_rank_search.py --run S0-V1
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s4m1-lgb --milestone v2-s4-m1 --name s4m1-s1-lr0p1 --part S1-lr0p1 -- python scripts/v2_rank_search.py --run S1-lr0p1
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s4m1-lgb --milestone v2-s4-m1 --name s4m1-final --part final -- python scripts/v2_rank_search.py --run final
```

**v2-s4-m2: phase A of DCNv2** (`docs/proposal.md` §5.12, `configs/v2/ranking_dcnv2.yaml`). Its
jobs run on m2's state `states/s4m2-dcn` (new) and read m0's state `states/s4m0-ranking` and m1's
state `states/s4m1-lgb` without writing them. A job runs one part, and only a part the walk names
as runnable at that moment: `unit-gpu` (the T4) and `unit-cpu` (the CPU) first; after the plan
is recomputed from their times, `lgb600` (the CPU) and `ref-V1` … `ref-V4` (the T4, up to four
side by side; two at a time if a quota stops the third); then `gate` (the CPU). A T4 job runs the
GPU image (`v2-submit` picks it for `n1-standard-8`). The status script prints the walk and the
gate report from the downloaded records. No change of `setup.sh` is needed.

```bash
bash infra/operate.sh v2-download-records states/s4m2-dcn
uv run python scripts/v2_rank_dcn_status.py
bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 --threads all --timeout-minutes <limit> --state states/s4m2-dcn --milestone v2-s4-m2 --name s4m2-unit-gpu --part unit-gpu -- python scripts/v2_rank_dcn.py --run unit-gpu
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s4m2-dcn --milestone v2-s4-m2 --name s4m2-unit-cpu --part unit-cpu -- python scripts/v2_rank_dcn.py --run unit-cpu
bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 --threads all --timeout-minutes <limit> --state states/s4m2-dcn --milestone v2-s4-m2 --name s4m2-ref-v1 --part ref-V1 -- python scripts/v2_rank_dcn.py --run ref-V1
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s4m2-dcn --milestone v2-s4-m2 --name s4m2-gate --part gate -- python scripts/v2_rank_dcn.py --run gate
```

**Phase B of m2, the search of DCNv2** (`configs/v2/ranking_dcnv2_search.yaml`) runs on the same
state, one part job each, only the part the walk names as runnable: `b1-V1` … `b1-V4`, then
`b2-a1-a2-V1` … `-V4`, then `a3-unit` (A3's unit time; the plan is recomputed after it), then
`a3-V1` … `a3-V4`, then `c-V1` … `c-V4` if rule D4 gives the combined run a value, then `blends`
(the CPU). The T4 parts run up to four side by side.

```bash
uv run python scripts/v2_rank_dcn_search_status.py
bash infra/operate.sh v2-submit --digest sha256:<gpu digest> --machine n1-standard-8 --threads all --timeout-minutes <limit> --state states/s4m2-dcn --milestone v2-s4-m2 --name s4m2-b1-v1 --part b1-V1 -- python scripts/v2_rank_dcn_search.py --run b1-V1
bash infra/operate.sh v2-submit --digest sha256:<cpu digest> --machine c4-highcpu-16 --threads all --timeout-minutes <limit> --state states/s4m2-dcn --milestone v2-s4-m2 --name s4m2-blends --part blends -- python scripts/v2_rank_dcn_search.py --run blends
```

**Stage 6: the weekly tick, its releases and its service** (`docs/mlops_v2.md`). The commands are
listed at the top of `operate.sh`. **What to do when an alert's email arrives, and how to resume,
supersede, roll back or withdraw, is the runbook: `docs/mlops_v2.md` §12.7.**

- **Runs**: `v2-pipeline-submit` (`tick`, `tick-chains`), `v2-pipeline-describe`, `-wait`, `-logs`,
  `-lines`, `-cancel`; `v2-schedule-create`, `-list`, `-delete`. Every run is compiled from
  committed code in a folder outside the repository.
- **The service of v2**: `v2-create-service`, `v2-ask pipeline`, `v2-download-serving`,
  `v2-service-logs`.
- **Alerts**: `v2-log-entries` and `v2-incidents` read the entries and the incidents. `setup.sh`
  (section 9 of the script) holds the five policies of v2-s6-m4: `release_degraded`,
  `publish_refused`, `tick_cost`, `score_source_flag`, and a failed pipeline run. They need no new
  name in `infra/.env`, no role and no API.
- **The drills of stage 6** (`docs/mlops_v2.md` §15; v2-s6-m4: `configs/v2/drills.yaml`, v2-s6-m5:
  `configs/v2/drills_m5.yaml`): `v2-drill-copy`, `v2-drill-put`, `v2-drill-object`,
  `v2-drill-fetch` and `v2-create-drill-service` write only below `states/s6m4-drill-` and
  `states/s6m5-drill-`, never replace an object and delete nothing. A drill's service is a
  service of its own (`<service>-v2-drill`), scaled to zero.
- **What exists** (read-only): `v2-bucket-listings` (every object of every state, to a folder
  outside the repository), `v2-images-list`, `v2-cloud-resources`.

```bash
bash infra/operate.sh v2-incidents
bash infra/operate.sh v2-log-entries 'jsonPayload.hmrec_alert:*' 2d
bash infra/operate.sh v2-pipeline-describe <run>
```

**`teardown.sh`** cancels every custom job that has not ended and removes the dataset, the
runtime account of v2 jobs, the custom role, the operator's v2 bindings, and the two services of
v2 (the pipeline's and the drills'). It keeps the
v2 bucket and all its objects; delete them by hand when nothing of them is needed any more.

## 9. The clean-up of v2-s7-m0

`docs/mlops_v2.md` §13.6 says what goes and what stays. Two committed lists name every object of
the v2 bucket (`results/v2_s7_m0/objects_keep.csv` and `objects_delete.csv`), two name every image
of the registry (`images_keep.csv`, `images_delete.csv`), and `resources.csv` says keep or delete
for everything else. **Nothing is deleted without `configs/v2/stage7_word.yaml`**: it holds the
user's own words and the sha256 of the lists they name. No command of this section is used after
the milestone. **It is done** (2026-12-26): everything below has run, except that an object may
still be brought back.

**Read-only, by the owner.** The operator may neither read a bucket's settings nor list buckets,
repositories, disks and addresses. The first command shows the soft delete of the v2 bucket:
`retentionDurationSeconds` is `604800` for seven days, and `0` if it is off. The second counts what
could cost while nothing runs; two buckets, one repository and nothing else are expected. The
owner ran both on 2026-12-26: soft delete is on for seven days, and there are two buckets, one
repository, and no disk, address, instance, snapshot or image of a machine.

```bash
bash -c '. infra/.env && gcloud storage buckets describe "gs://$EXPERIMENT_BUCKET" --format="default(soft_delete_policy)"'
```

```bash
bash -c '. infra/.env && for kind in "storage buckets list" "artifacts repositories list" "compute disks list" "compute addresses list" "compute instances list" "compute snapshots list" "compute images list --no-standard-images"; do if names="$(gcloud $kind --project "$PROJECT_ID" --quiet --format="value(name)" 2>/dev/null)"; then echo "$kind: $(printf "%s\n" "$names" | grep -c .)"; else echo "$kind: refused or failed"; fi; done'
```

**The objects, by the operator.** A run asks for whole keys of the committed list and for nothing
else; without `--delete` it prints the objects and the bytes per folder and sends nothing. Every
deleting run leaves a row in `results/v2_s7_m0/deletions.csv`, however it ended, and a run that
stopped is started again: what is gone already is counted.

```bash
bash infra/operate.sh v2-delete-listed
bash infra/operate.sh v2-delete-listed --folder scratch/s6m1-probe --delete
bash infra/operate.sh v2-delete-listed --delete
```

**One object back**, as long as its soft-deleted version is there: seven days, so until 2027-01-01
at 15:20 UTC for the first object that went, and until 2027-01-02 at 02:11 UTC for the last:

```bash
bash infra/operate.sh v2-object-state <key>
bash infra/operate.sh v2-restore-listed <key>
```

**The images, by the owner**: first without `--delete`. The script stops before it deletes anything
if a service or a job runs an image of the list, if a kept image is on it or is missing, or if the
user's word does not name the list. A deleted image has no way back but a build from its commit.

```bash
bash infra/delete_images.sh
```

```bash
bash infra/delete_images.sh --delete
```

## What costs money at rest

| Resource | At rest |
|---|---|
| Cloud Run job (no execution running) | nothing |
| Cloud Scheduler job, paused or not | nothing (the first three jobs of a billing account are free) |
| Cloud Run service with minimum instances 0 (M14) | nothing while no request arrives |
| Notification channel, alert policies (M14's five, v2-s6-m4's five) | nothing (Google will charge for alerting "no sooner than September 1, 2027": the Observability pricing page, read on 2026-12-23) |
| Service accounts, the custom role, Workload Identity Federation | nothing |
| Images in Artifact Registry | storage, about 0.10 USD per GB and month above the first 0.5 GB |
| Objects in the bucket | storage, about 0.02 USD per GB and month (Standard, `us-central1`) |

Prices as read from the pricing pages on 2026-11-22 (Cloud Storage Standard in the job's
region: 0.020 USD per GiB-month; Artifact Registry: the first 0.5 GiB of a billing account
free, then about 0.10 USD per GiB-month; Cloud Scheduler: three jobs of a billing account
free, and a paused job counts as a job).

**After M13** (`docs/v1/mlops.md` §12): the bucket holds 40.5 GiB (state 27.2, DVC remote 5.6,
calibration state 5.4, inputs 2.3), about 0.81 USD a month; the two images of 635 MB cost at
most 0.07 USD a month; the job, the paused scheduler job and the accounts cost nothing.

**After M15**: see "The demo state" at the top (35.17 GiB, about 0.70 USD a month, after the
calibration state and the drill states were deleted).

**After M14** (`docs/v1/mlops.md` §12): the bucket held 43.8 GiB (state 27.3, DVC remote 5.6,
calibration state 5.4, drill states 3.2, inputs 2.3), about 0.88 USD a month; five pipeline
images and two service images cost at most 0.3 USD a month; the job, the service without
an instance, the paused scheduler job, the channel, the policies and the accounts cost
nothing. M14 used about 0.11 USD of compute.

## What M13 found out about this set-up

- **The mounted bucket is enough**: the state lies directly on it, and no step needed an
  in-memory working copy. It refuses to rename a folder, so the pipeline commits a step file by
  file with the step's record last (`hmrec.weekly.storage.MountedStateStore`).
- The image's user is not root (uid 1000); the volumes are mounted with `uid=1000;gid=1000`.
- An execution takes between one and two minutes to start (image pull and three mounts).
- A paused scheduler job cannot be run by hand; see `run-scheduler` above.
- The memory metric of Cloud Monitoring is sampled once a minute and misses short peaks; the
  true peak of every step is in its step record and in the run manifest.
