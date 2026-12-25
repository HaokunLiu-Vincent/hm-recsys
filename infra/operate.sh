#!/usr/bin/env bash
# infra/operate.sh: what the OPERATOR does with the cloud project (docs/v1/mlops.md §6, §9, §12;
# M13, M14).
#
# WHO RUNS IT: someone who may impersonate the operator service account of infra/.env.
# EVERY gcloud command below runs as that account (--impersonate-service-account); the
# person's own account is never used for a cloud action. The operator can create, update
# and run the job and the scheduler job, create, update and call the recommendation
# service, read logs and metrics, and read and write objects of the bucket. It cannot
# change IAM, billing or APIs: that is infra/setup.sh, which only the owner of the
# project runs.
#
#     bash infra/operate.sh upload-inputs               copy the pipeline's inputs to the bucket
#     bash infra/operate.sh list-inputs                 name, size and md5 of every uploaded input
#     bash infra/operate.sh create-job sha256:<digest>  the Cloud Run job, from an image digest
#     bash infra/operate.sh update-job sha256:<digest>  the same job with another image
#     bash infra/operate.sh execute <arguments>         start one execution; prints its name
#     bash infra/operate.sh wait <execution>            wait until an execution ended
#     bash infra/operate.sh describe <execution>        start, end, state of an execution
#     bash infra/operate.sh logs <execution> [text]     its log lines (optionally those with a text)
#     bash infra/operate.sh create-scheduler            the weekly trigger, paused at once
#     bash infra/operate.sh run-scheduler               start the job through the scheduler now
#                                                       (resume, run, pause again)
#     bash infra/operate.sh pause-scheduler             pause the weekly trigger
#     bash infra/operate.sh memory <start> <end>        highest memory use of the job's instance
#                                                       between two UTC times, as a share of its limit
#     bash infra/operate.sh download-records [calibration]   the SMALL records of the state
#                                                       (manifests, step records, tables) to the laptop
#     bash infra/operate.sh state-size                  bytes under each prefix of the bucket
#     bash infra/operate.sh status                      every resource that exists
#
# The recommendation service (M14):
#     bash infra/operate.sh create-service [sha256:<digest>]   the Cloud Run service; without a
#                                                       digest it starts from Google's placeholder
#                                                       image and the deploy workflow puts the
#                                                       real image in (.github/workflows/deploy.yml)
#     bash infra/operate.sh update-service sha256:<digest>     the same service with another image
#     bash infra/operate.sh service-url                 the URL of the service
#     bash infra/operate.sh call <path>                 GET a path of the service with an identity
#                                                       token of the operator, e.g. /v1/health
#     bash infra/operate.sh identity-token              an identity token of the operator for the service
#     bash infra/operate.sh service-logs [text]         log lines of the service (optionally with a text)
#     bash infra/operate.sh pointer                     state/current.json as it is in the bucket
#     bash infra/operate.sh serving-set <anchor>        build the serving form of a prediction set
#                                                       that was published before M14 (one execution)
#     bash infra/operate.sh rollback <previous|next|YYYY-MM-DD>   move the `current` pointer
#                                                       (one execution; the service follows it)
#     bash infra/operate.sh service-request-logs <start> <end>   the service's request lines
#                                                       between two UTC times, as JSON
#     bash infra/operate.sh service-metric <metric> <aligner> <start> <end> [service]
#                                                       one Cloud Monitoring metric of the service,
#                                                       a value per minute (memory, instances)
#
# Alert drills (M14): a job, a service and a state prefix of their own ("-drill"), so that
# the replay's state is never touched. Every alert line of a drill carries a note.
#     bash infra/operate.sh create-drill-job sha256:<digest>
#     bash infra/operate.sh execute-drill <case> <inputs|drill-inputs> <arguments>
#                                                       one execution with the state
#                                                       <drill prefix>/<case>; "drill-inputs"
#                                                       reads <drill prefix>/<case>-inputs
#                                                       instead of the real inputs
#     bash infra/operate.sh create-drill-service sha256:<digest> <case>
#     bash infra/operate.sh call-drill <path>
#     bash infra/operate.sh delete-drill                the drill job and the drill service
# The state of a drill is prepared with four commands that can WRITE ONLY below the drill
# prefix (the replay's state is only read):
#     bash infra/operate.sh drill-copy <folder of the state prefix> <folder of the drill prefix> [records]
#                                                       copy a folder inside the bucket (no download);
#                                                       "records": only its small records (JSON, CSV)
#     bash infra/operate.sh drill-upload <local file> <key of the drill prefix>
#     bash infra/operate.sh drill-remove <key of the drill prefix>     one object of a drill state
#     bash infra/operate.sh drill-list [key of the drill prefix]
#     bash infra/operate.sh alert-lines [freshness]     the alert lines of jobs and services (default: 1d)
#     bash infra/operate.sh incidents                   the incidents the alert policies opened
#     bash infra/operate.sh images-not-deployed         the images neither the job nor the service runs
#                                                       (read-only; the owner may delete them)
#     bash infra/operate.sh list-prefix <calibration|drill>     objects and bytes below the calibration
#                                                       prefix or the drill prefix
#     bash infra/operate.sh delete-prefix <calibration|drill>   delete the objects below one of these two
#                                                       prefixes (no other prefix can be named)
#     bash infra/operate.sh download-check-files <anchor>      the prediction file and R1's score
#                                                       table of a tick (tens of MB at most), to
#                                                       artifacts/m14_cloud/<anchor>/, for checking
#                                                       the service's answers on the laptop
#
# v2 (v2-s1-m0, docs/proposal.md §7): Vertex AI custom jobs on the v2 bucket. Apart from
# reading the inputs prefix of the stage-3 bucket for the one copy, no v2 command touches
# the stage-3 bucket, and the only v2 command that deletes can name a state under
# scratch/ only.
#     bash infra/operate.sh v2-copy-inputs              copy the inputs prefix of the stage-3
#                                                       bucket into the v2 bucket (bucket to bucket)
#     bash infra/operate.sh v2-list-inputs              name, size and md5 of every copied input
#     bash infra/operate.sh v2-check-inputs             the copy against configs/data_manifest.json
#     bash infra/operate.sh v2-upload-r6-chain          upload the R6 chain models of the D weeks
#                                                       (v2-s1-m1) from this machine's artifacts/
#                                                       to inputs/v1_r6_chain/ only, never replacing
#                                                       an object, then check them
#     bash infra/operate.sh v2-list-r6-chain            name, size and md5 of those models
#     bash infra/operate.sh v2-check-r6-chain           them against configs/v2/r6_chain_manifest.json
#     bash infra/operate.sh v2-upload-departments       upload the departments table (v2-s2-m0)
#                                                       from this machine's artifacts/v2_inputs/
#                                                       to inputs/v2_article_departments/ only,
#                                                       never replacing an object, then check it
#     bash infra/operate.sh v2-list-departments         name, size and md5 of that table
#     bash infra/operate.sh v2-check-departments        it against
#                                                       configs/v2/article_departments_manifest.json
#     bash infra/operate.sh v2-copy-state <source> <target> results/v2_s<n>_m<n>
#                                                       copy states/<source> into a NEW state
#                                                       states/<target> (bucket to bucket, no
#                                                       object replaced), check it and record its
#                                                       listing (v2-s1-m1)
#     bash infra/operate.sh v2-check-state-copy <source> <target> results/v2_s<n>_m<n>
#                                                       the same check and record on their own
#     bash infra/operate.sh v2-verify-state states/<name> <listing record>
#                                                       a state now against its recorded listing
#     (a machine type with an accelerator, e.g. n1-standard-8 with one T4, runs the GPU image
#      <image>-gpu@<digest> with HMREC_V2_DEVICE=cuda; at most max_parallel_jobs of a machine
#      type run at once, configs/v2/runtime.yaml)
#     bash infra/operate.sh v2-submit --digest sha256:<digest> --machine <machine type>
#             --threads <n|all> --timeout-minutes <n> --state <states|scratch>/<name>
#             --milestone v2-s<n>-m<n> --name <display name> [--part <key>]
#             -- <command> [<argument> ...]             one v2 job (prints its resource name);
#                                                       --part: a job that writes only its own
#                                                       part's files and tables (a week of the
#                                                       recall search or of the search of R6, an
#                                                       option of the search of R6), which may
#                                                       run beside part jobs of OTHER parts on
#                                                       the same state; --week is the same option
#     bash infra/operate.sh v2-describe <job> [json]    state, times, machine, labels of a job
#     bash infra/operate.sh v2-wait <job>               wait until a job ended
#     bash infra/operate.sh v2-list [milestone]         the v2 jobs (of one milestone)
#     bash infra/operate.sh v2-cancel <job>             cancel a job
#     bash infra/operate.sh v2-logs <job> [text]        its log lines (optionally those with a text)
#     bash infra/operate.sh v2-bucket-size              bytes under each folder of the v2 bucket
#     bash infra/operate.sh v2-state-size <states|scratch>/<name>   objects and bytes of a state
#     bash infra/operate.sh v2-state-list <states|scratch>/<name>   every object of a state (CSV)
#     bash infra/operate.sh v2-state-times <states|scratch>/<name>  the same with the time each was written
#     bash infra/operate.sh v2-state-objects <states|scratch>/<name>   name, size, md5 and crc32c of
#                                                       every object (no header); nothing for a
#                                                       state without an object
#     bash infra/operate.sh v2-download-records <states|scratch>/<name>   its SMALL records to
#                                                       artifacts/v2_cloud/<states|scratch>/<name>/
#                                                       (of a drill state, its failed tries too)
#     bash infra/operate.sh v2-download-submission <blend|lightgbm> <folder>   one of v2-s5-m2's
#                                                       two Kaggle files, to an absolute folder
#                                                       OUTSIDE the repository (never replaced)
#     bash infra/operate.sh v2-delete-scratch <name>    delete the state scratch/<name>/ (no other)
#     bash infra/operate.sh v2-bq-external-table <table> <key below the v2 bucket> [<key> ...]
#                                                       an external table over parquet files
#     bash infra/operate.sh v2-bq-query <SQL>           run a query of the dataset; prints the
#                                                       bytes it processed and its result rows
#
# Stage 6 (v2-s6-m0, docs/mlops_v2.md §3, §17): Vertex AI pipeline runs, through the REST API
# (no gcloud command creates one). The operator's token goes to curl on its standard input and
# is never printed, logged or written; the compiled pipeline is built in a temporary folder
# outside the repository, from committed code, in orchestration/'s own environment.
#     bash infra/operate.sh v2-pipeline-submit --pipeline trial|tick|tick-chains|probe
#             --state <folder>/<name>
#             --digest sha256:<pipeline image> --gpu-digest sha256:<GPU image>
#             --milestone v2-s6-m<n> --name <run name> [--param key=value ...]
#             [--limit <task>=<minutes>] [--inputs <folder>/<name>]
#                                                       one pipeline run, as the pipeline account;
#                                                       refused while a run of the state or any v2
#                                                       custom job has not ended. Only on a drill
#                                                       state (configs/v2/tick.yaml, drills): the
#                                                       pipeline tick-chains, a task's time limit
#                                                       set short, and doctored inputs of the
#                                                       drill (<the state>-inputs) for inputs/
#     bash infra/operate.sh v2-pipeline-describe <run> [json]   its state, times and tasks
#     bash infra/operate.sh v2-pipeline-wait <run>      wait until a run ended
#     bash infra/operate.sh v2-pipeline-list [milestone]   the pipeline runs (of one milestone)
#     bash infra/operate.sh v2-pipeline-compile <the options of v2-pipeline-submit>
#                                                       the compiled spec of that run, masked;
#                                                       nothing is sent
#     bash infra/operate.sh v2-pipeline-spec <run>      the compiled spec a run was made from, masked
#     bash infra/operate.sh v2-pipeline-cancel <run>    cancel a run
#     bash infra/operate.sh v2-pipeline-jobs <run>      EVERY custom job created while the run
#                                                       lasted, ours or not, with machine and times
#     bash infra/operate.sh v2-pipeline-logs <run> [text]   the run's own log lines
#     bash infra/operate.sh v2-pipeline-lines <run>     how many log lines each task of a run
#                                                       wrote, with its first and last (one query)
#     bash infra/operate.sh v2-pipeline-entries run|task <run or custom job>
#                                                       whole log entries (resource, labels,
#                                                       jsonPayload) of a run or a task, masked
#     bash infra/operate.sh v2-log-entries <filter> [time span] [limit]
#                                                       whole log entries that one filter matches,
#                                                       oldest first: the newest 200 of the last 30d
#                                                       unless given; masked
#     bash infra/operate.sh v2-incidents [json] [n]     the incidents of the alert policies, newest
#                                                       first: a CSV row each, or the API's answer
#     bash infra/operate.sh v2-pipeline-quotas            Vertex AI's quotas that name pipelines,
#                                                       C4 or T4 training, as Service Usage holds them
#     bash infra/operate.sh v2-schedule-create <UTC time> <the options of v2-pipeline-submit>
#                                                       a schedule of ONE run at that minute
#     bash infra/operate.sh v2-schedule-list            the schedules
#     bash infra/operate.sh v2-schedule-delete <schedule>   delete a schedule
#
# The recommendation service of v2 (v2-s6-m2, docs/mlops_v2.md §11), private, scaled to zero:
#     bash infra/operate.sh v2-create-service sha256:<digest>   create or change it, from the
#                                                       digest of the image <image>-serving-v2
#     bash infra/operate.sh v2-service-url              its address
#     bash infra/operate.sh v2-call <path>              one GET with an identity token of the operator
#     bash infra/operate.sh v2-ask pipeline|drill       a series of questions: a path a line in, a
#                                                       line an answer out (status, seconds, body);
#                                                       the address and the token are read once
#     bash infra/operate.sh v2-service-logs [text] [pipeline|drill]   its log lines (optionally those
#                                                       with a text)
#     bash infra/operate.sh v2-images-list              the images of the four repositories (sizes)
#     bash infra/operate.sh v2-bucket-listings <folder>   every object (name, size) of the v2 bucket,
#                                                       a file per state or top folder, to a
#                                                       folder OUTSIDE the repository
#     bash infra/operate.sh v2-cloud-resources          the services, jobs, schedules, alert
#                                                       policies and BigQuery tables, a CSV row each
#     bash infra/operate.sh v2-download-serving <state> <release> <folder>   a release's serving
#                                                       form, to a folder OUTSIDE the repository
#
# The clean-up of the cloud (v2-s7-m0, docs/mlops_v2.md §13.6). Read-only:
#     bash infra/operate.sh v2-bucket-policy            the soft-delete policy of the v2 bucket (if the
#                                                       operator may read it), and which of the rights
#                                                       that the clean-up needs the operator holds
#     bash infra/operate.sh v2-bucket-loose             the objects of the v2 bucket that lie in no
#                                                       folder of v2-bucket-listings
#     bash infra/operate.sh v2-soft-deleted <folder or key>   the soft-deleted objects whose name begins
#                                                       with it: key, bytes, crc32c, generation, when
#                                                       deleted, until when it can be restored
#     bash infra/operate.sh v2-bq-table-sources         every BigQuery table with the keys it reads
#     bash infra/operate.sh v2-idle-resources           what else could cost while nothing runs: the
#                                                       services' revisions, the registry's size, and
#                                                       the kinds the operator may not list
#     bash infra/operate.sh v2-fetch-listed <file of keys> <folder>   objects of the two lists, to a
#                                                       folder OUTSIDE the repository; each is
#                                                       compared with its row of the list
#     bash infra/operate.sh v2-object-state <key>       one object: is it live, and how many
#                                                       soft-deleted versions of it are there
#     bash infra/operate.sh v2-service-instances <UTC time>   the instances of the live service since
#                                                       then: when each loaded its release, and how
#                                                       many questions it answered
#     bash infra/operate.sh v2-check-image-script       infra/delete_images.sh without --delete, run
#                                                       as the operator (a reader of the registry)
# Deleting or writing: for this milestone only, only what the committed lists name, and only with
# the user's word for their sha256 (configs/v2/stage7_word.yaml, which is not there before it):
#     bash infra/operate.sh v2-delete-listed [--list <file>] [--key <key> | --folder <folder>] [--delete]
#                                                       whole keys of the committed delete list; a
#                                                       dry run by folder unless --delete is given;
#                                                       every run leaves its record
#     bash infra/operate.sh v2-restore-listed <key>     bring one object of the lists back from its
#                                                       soft-deleted version
#     bash infra/operate.sh v2-delete-drill-service     the drills' service, nothing else
#     bash infra/operate.sh v2-delete-bq-table <table>  one table that resources.csv gives up
#
# The drills of stage 6 (docs/mlops_v2.md §15; v2-s6-m4: configs/v2/drills.yaml, v2-s6-m5:
# configs/v2/drills_m5.yaml). They can write ONLY into a drill state (<drill state>: below
# states/s6m4-drill- or states/s6m5-drill-), never into a state that holds an object, and replace
# and delete nothing. Every alert line of a drill carries its note.
#     bash infra/operate.sh v2-drill-copy <drill> <1|2|3> [check]   the drill's copies, by their
#                                                       rules, each compared with its rule and
#                                                       recorded; with "check" a dry run only
#     bash infra/operate.sh v2-drill-put <drill state> <folder>   the drill's own files
#                                                       (scripts/v2_drill.py make), each written once
#     bash infra/operate.sh v2-drill-object states/<state>/<key> <drill state> <key>
#                                                       one object of another state, once
#     bash infra/operate.sh v2-drill-fetch states/<state> <key> <folder>   one object to a folder
#                                                       OUTSIDE the repository
#     bash infra/operate.sh v2-create-drill-service sha256:<digest> <drill state>
#                                                       the drill service: one instance, the state
#                                                       mounted read-only (v2-ask drill)
#
# `execute` takes the arguments of the container, a script first, for example
#     bash infra/operate.sh execute scripts/m13_volume_check.py --megabytes 1024 --hash-inputs
#     bash infra/operate.sh execute scripts/weekly.py --anchor 2020-07-29 --mode eval
# The job's own arguments (what the scheduler starts) are: scripts/weekly.py --next --mode eval
#
# One execution at a time: `execute` and `run-scheduler` refuse while one is running.

set -euo pipefail

cd "$(dirname "$0")/.."
if [ ! -f infra/.env ]; then
  echo "infra/.env is missing. Create it:  cp infra/env.example infra/.env  and fill it in."
  exit 1
fi
set -a
# shellcheck disable=SC1091
. infra/.env
set +a
: "${PROJECT_ID:?}" "${REGION:?}" "${BUCKET:?}" "${OPERATOR_SERVICE_ACCOUNT:?}"
: "${ARTIFACT_REPOSITORY:?}" "${IMAGE_NAME:?}" "${RUNTIME_SERVICE_ACCOUNT_NAME:?}"
: "${SCHEDULER_SERVICE_ACCOUNT_NAME:?}" "${JOB_NAME:?}" "${SCHEDULER_JOB_NAME:?}"
: "${INPUTS_PREFIX:?}" "${STATE_PREFIX:?}"
: "${SERVICE_NAME:?}" "${SERVICE_RUNTIME_SERVICE_ACCOUNT_NAME:?}"

RUNTIME_SA="${RUNTIME_SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
SCHEDULER_SA="${SCHEDULER_SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
SERVICE_RUNTIME_SA="${SERVICE_RUNTIME_SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
IMAGE_REPOSITORY="${REGION}-docker.pkg.dev/${PROJECT_ID}/${ARTIFACT_REPOSITORY}/${IMAGE_NAME}"
# The service's image lies next to the pipeline's, under "<image>-serving" (the deploy
# workflow pushes it there).
SERVICE_IMAGE_REPOSITORY="${IMAGE_REPOSITORY}-serving"

# Where the three prefixes of the bucket appear inside the container. The pipeline is told
# the first two through its environment; the calibration state is the folder next to the
# state (hmrec.paths.calibration_state_dir).
MOUNT_ROOT=/mnt/hmrec
INPUTS_MOUNT="${MOUNT_ROOT}/${INPUTS_PREFIX}"
STATE_MOUNT="${MOUNT_ROOT}/${STATE_PREFIX}"
CALIBRATION_MOUNT="${MOUNT_ROOT}/${STATE_PREFIX}-calibration"
# The user of the image (Dockerfile: useradd --uid 1000). A mounted bucket belongs to
# root unless the mount says otherwise, and the image does not run as root.
IMAGE_UID=1000
# The shape of docs/v1/mlops.md decision D10, and a time limit long enough for a `serve` tick.
JOB_CPU=6
JOB_MEMORY=24Gi
JOB_TIMEOUT=6h
# The weekly trigger: Wednesday 06:00 UTC (an anchor is a Wednesday). It stays paused.
SCHEDULE="0 6 * * 3"

# The recommendation service (docs/v1/mlops.md §9). No always-on resource: it scales to zero
# and to at most SERVICE_MAX_INSTANCES. 1 vCPU; the memory holds the `serve` prediction
# set (about 160 MB in memory, twice that for the moment of a switch) with room to spare.
SERVICE_CPU=1
SERVICE_MEMORY=1Gi
SERVICE_MAX_INSTANCES=2
# Seconds between two looks of the service at the `current` pointer.
SERVICE_POLL_SECONDS=60
# The port of Dockerfile.serving.
SERVICE_PORT=8080
# The service of v2 (v2-s6-m2, docs/mlops_v2.md §11): its own name, image and runtime account; it
# mounts the pipeline state of m2 READ-ONLY and serves only what its pointer names. v1's demo
# service is not touched.
V2_SERVICE_NAME="${SERVICE_NAME}-v2"
V2_SERVICE_PIPELINE_STATE=states/s6m2-pipeline
# The drill service of v2-s6-m4 (docs/mlops_v2.md §15, drills 2 and 5): the same image and flags, a
# DRILL state mounted read-only, one instance, and the drills' note in its alert lines.
V2_DRILL_SERVICE_NAME="${V2_SERVICE_NAME}-drill"
V2_SERVICE_STATE_MOUNT=/mnt/v2-pipeline-state
# The check of the service's answers from this machine (v2-s6-m3, docs/mlops_v2.md §11, §14.2). One
# question may take this long (the service itself answered in 3.2 ms at most in v2-s6-m2, and a
# new instance starts within a minute); one try of the download of a serving form may take this
# long (154.7 MB on 2026-12-22: 0.5 MB a second is enough).
V2_ASK_LIMIT_SECONDS=90
# How often one question is asked again because its connection failed before anything was sent.
V2_UNSENT_LIMIT=3
V2_DOWNLOAD_LIMIT_SECONDS=300
# One try of the listing of a state (v2_state_listing) may take this long. On 2026-12-22 one hung
# at the end of a copy; the same check of both states, run again, took 16 s for 276 objects.
V2_LISTING_LIMIT_SECONDS=120
# One try of a drill's copy from one state into another may take this long (v2-s6-m4): 3 times the
# copy of 7.66 GiB of v2-s6-m3, which took at most 110 s. The next try goes on with what is missing.
V2_COPY_LIMIT_SECONDS=330
# One try of an upload into a drill state may take this long, and a second more for each 250,000
# bytes. On 2026-12-23 an upload of 775 bytes had written its object and stood still for 16 minutes.
V2_UPLOAD_LIMIT_SECONDS=60
V2_UPLOAD_BYTES_A_SECOND=250000
# What a service is created from before the first deployment: Google's sample container.
# It listens on the port and ignores the mounts; the deploy workflow replaces it.
PLACEHOLDER_IMAGE="us-docker.pkg.dev/cloudrun/container/hello"

# The alert drills of M14 (docs/v1/mlops.md §10): a job, a service and a prefix of the
# bucket of their own. The note is added to every alert line a drill writes
# (hmrec.structured_logs; no comma in it: gcloud separates variables with commas).
DRILL_JOB_NAME="${JOB_NAME}-drill"
DRILL_SERVICE_NAME="${SERVICE_NAME}-drill"
DRILL_PREFIX="${STATE_PREFIX}-drill"
DRILL_MOUNT="${MOUNT_ROOT}/${DRILL_PREFIX}"
DRILL_NOTE="provoked on purpose - alert drill of M14 - not a real failure"
DRILL_TIMEOUT=30m

# v2 (docs/proposal.md §7). The names come from infra/.env (require_v2). The folders of
# the v2 bucket: the copied inputs, the states that are kept, the throw-away states. The
# last two are state_folders of configs/v2/runtime.yaml (tests/unit/test_infra_rules.py
# compares them). Inside a job the bucket is mounted at /gcs/<bucket> by Vertex AI.
V2_INPUTS_FOLDER=inputs
# The folders below inputs/ that later milestones add, each with a manifest of its own:
# v2-s1-m1 the R6 chain models of the D weeks (hmrec.recall_diagnosis.r6_models), v2-s2-m0
# the departments table (hmrec.recall_v2.inputs). Nothing else below inputs/ is written.
V2_R6_CHAIN_FOLDER=v1_r6_chain
V2_DEPARTMENTS_FOLDER=v2_article_departments
V2_STATES_FOLDER=states
# Every state a drill may write lies below one of these prefixes, a milestone each
# (configs/v2/tick.yaml, drills and more_drills). The drill commands below copy INTO such a state
# and write into it, once; they replace and delete no object.
V2_DRILL_PREFIXES="${V2_STATES_FOLDER}/s6m4-drill- ${V2_STATES_FOLDER}/s6m5-drill-"
V2_SCRATCH_FOLDER=scratch
# v2-s6-m0: the pipeline root of Vertex AI Pipelines, gs://<v2 bucket>/pipelines/<state name>/
# (docs/mlops_v2.md §6.5). Only the pipeline account writes there (infra/setup.sh, section 11).
V2_PIPELINES_FOLDER=pipelines
# No v2 job may run longer than this; every job states its own limit below it.
V2_MAX_TIMEOUT_MINUTES=480
# The states of a v2 job that mean it ended.
V2_ENDED_STATES="JOB_STATE_SUCCEEDED JOB_STATE_FAILED JOB_STATE_CANCELLED JOB_STATE_EXPIRED"

# The clean-up of the cloud (v2-s7-m0, docs/mlops_v2.md §13.6): how many requests for single objects
# run side by side, and how long one may take. The largest object of the lists is under 1 GB.
V2_STORAGE_API=https://storage.googleapis.com
V2_OBJECT_REQUESTS=64
V2_OBJECT_LIMIT_SECONDS=300

# gcloud as the operator, in the project.
g() {
  gcloud --impersonate-service-account "$OPERATOR_SERVICE_ACCOUNT" --project "$PROJECT_ID" "$@"
}

require_digest() {
  if ! printf '%s' "${1:-}" | grep -Eq '^sha256:[0-9a-f]{64}$'; then
    echo "give the image digest: sha256:<64 hex characters>"
    exit 1
  fi
}

# Stop if an execution of the job is running: one execution at a time.
require_idle() {
  local job="${1:-$JOB_NAME}"
  local running
  running="$(g run jobs executions list --job "$job" --region "$REGION" \
    --filter '-status.completionTime:*' --format 'value(metadata.name)' 2>/dev/null || true)"
  if [ -n "$running" ]; then
    echo "an execution is still running: ${running}. One execution at a time."
    exit 1
  fi
}

# A mounted prefix of the bucket. only-dir: the container sees this prefix and nothing
# else of the bucket (never dvc/). uid, gid: the files belong to the image's user.
volume() {
  local name="$1" prefix="$2" readonly="$3"
  printf 'name=%s,type=cloud-storage,bucket=%s,readonly=%s,mount-options=only-dir=%s;uid=%s;gid=%s' \
    "$name" "$BUCKET" "$readonly" "$prefix" "$IMAGE_UID" "$IMAGE_UID"
}

# The flags that define the job; create and update use the same ones.
job_flags() {
  local digest="$1"
  JOB_FLAGS=(
    --region "$REGION"
    --image "${IMAGE_REPOSITORY}@${digest}"
    --service-account "$RUNTIME_SA"
    --cpu "$JOB_CPU" --memory "$JOB_MEMORY"
    --tasks 1 --parallelism 1
    # No automatic retry: a tick that stopped is looked at, then resumed by hand.
    --max-retries 0
    --task-timeout "$JOB_TIMEOUT"
    --add-volume "$(volume inputs "$INPUTS_PREFIX" true)"
    --add-volume-mount "volume=inputs,mount-path=${INPUTS_MOUNT}"
    --add-volume "$(volume state "$STATE_PREFIX" false)"
    --add-volume-mount "volume=state,mount-path=${STATE_MOUNT}"
    --add-volume "$(volume calibration "${STATE_PREFIX}-calibration" false)"
    --add-volume-mount "volume=calibration,mount-path=${CALIBRATION_MOUNT}"
    --set-env-vars "HMREC_PIPELINE_INPUTS_ROOT=${INPUTS_MOUNT},HMREC_PIPELINE_STATE_ROOT=${STATE_MOUNT},HMREC_IMAGE_DIGEST=${digest}"
    --command python
    # "--args=..." in one word: the list starts with a script, but holds words with "--".
    "--args=scripts/weekly.py,--next,--mode,eval"
  )
}

# The flags that define the service; create and update use the same ones.
service_flags() {
  local image="$1"
  SERVICE_FLAGS=(
    --region "$REGION"
    --image "$image"
    --service-account "$SERVICE_RUNTIME_SA"
    # Authenticated calls only: nothing is public (docs/v1/mlops.md §9).
    --no-allow-unauthenticated
    --cpu "$SERVICE_CPU" --memory "$SERVICE_MEMORY"
    --min-instances 0 --max-instances "$SERVICE_MAX_INSTANCES"
    --port "$SERVICE_PORT"
    # A mounted bucket needs the second-generation execution environment.
    --execution-environment gen2
    # More CPU while an instance starts: the prediction set is loaded then.
    --cpu-boost
    # The state prefix, READ-ONLY: the service can change nothing of the state.
    --add-volume "$(volume state "$STATE_PREFIX" true)"
    --add-volume-mount "volume=state,mount-path=${STATE_MOUNT}"
    --set-env-vars "HMREC_SERVING_STATE_ROOT=${STATE_MOUNT},HMREC_SERVING_POLL_SECONDS=${SERVICE_POLL_SECONDS}"
  )
}

# One run per state (docs/mlops_v2.md §6.6, v2-s6-m2): no job on a state while a pipeline run of
# it has not ended, or while a schedule of it can still start one (a scheduled run is created by
# Vertex AI at its time, without this script's checks).
require_no_v2_run_of_state() {
  local state_name="$1" folder="$2" running
  running="$(v2_rest GET pipelineJobs --get \
    --data-urlencode "filter=labels.state=\"${state_name}\" AND labels.folder=\"${folder}\"" |
    python3 -c 'import json, sys
ended = {"PIPELINE_STATE_SUCCEEDED", "PIPELINE_STATE_FAILED", "PIPELINE_STATE_CANCELLED"}
for job in json.load(sys.stdin).get("pipelineJobs", []):
    if job.get("state") not in ended:
        print(job["name"].rsplit("/", 1)[-1], job.get("state"))')"
  if [ -n "$running" ]; then
    echo "a pipeline run of the state has not ended: ${running}. One run per state: no job beside it."
    exit 1
  fi
  running="$(v2_rest GET schedules | python3 -c 'import json, sys
state, folder = sys.argv[1:3]
for schedule in json.load(sys.stdin).get("schedules", []):
    job = schedule.get("createPipelineJobRequest", {}).get("pipelineJob", {})
    labels = job.get("labels", {})
    if schedule.get("state") == "ACTIVE" and (labels.get("state"), labels.get("folder")) == (state, folder):
        print(schedule["name"].rsplit("/", 1)[-1])' "$state_name" "$folder")"
  if [ -n "$running" ]; then
    echo "a schedule of the state can still start a run: ${running}. No job while it can fire."
    exit 1
  fi
}

# The v2 names of infra/.env; a v2 command stops here if one is missing.
require_v2() {
  : "${EXPERIMENT_BUCKET:?}" "${V2_RUNTIME_SERVICE_ACCOUNT_NAME:?}" "${BQ_DATASET:?}"
  V2_RUNTIME_SA="${V2_RUNTIME_SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
  V2_MOUNT="/gcs/${EXPERIMENT_BUCKET}"
}

# Stop unless "$1" is <states|scratch>/<name>: a v2 state root below the v2 bucket.
require_v2_drill_state() {
  require_v2_state "${1:-}"
  if ! is_v2_drill_state "$1"; then
    echo "refused: a drill writes only below ${V2_DRILL_PREFIXES}, not to ${1}"
    exit 1
  fi
}
# True for a drill's state: its pipeline state, its work state, its bootstrap or its inputs.
is_v2_drill_state() {
  local prefix
  for prefix in $V2_DRILL_PREFIXES; do
    case "$1" in "$prefix"?*) return 0 ;; esac
  done
  return 1
}
# An absolute path of an existing folder OUTSIDE the repository, as the real path it is: what a
# drill fetches or uploads (parts of predictions, a transactions file) never enters the repository.
v2_outside_folder() {
  local folder repository
  if [ -z "${1:-}" ] || [ "${1#/}" = "$1" ] || [ ! -d "$1" ]; then
    echo "give the absolute path of an existing folder outside the repository" >&2
    return 1
  fi
  folder="$(cd "$1" && pwd -P)"
  repository="$(pwd -P)"
  case "${folder}/" in
    "${repository}/"*)
      echo "refused: ${folder} is inside the repository" >&2
      return 1
      ;;
  esac
  printf '%s\n' "$folder"
}
require_v2_state() {
  if ! printf '%s' "${1:-}" | grep -Eq "^(${V2_STATES_FOLDER}|${V2_SCRATCH_FOLDER})/[a-z0-9][a-z0-9-]{0,40}$"; then
    echo "give the state as ${V2_STATES_FOLDER}/<name> or ${V2_SCRATCH_FOLDER}/<name> (a-z, 0-9, -)"
    exit 1
  fi
}

# One try of the listing of a v2 state ($1), with a time limit. Its lines go to the file $2, which
# every try writes anew: a try ended at its limit leaves no half a listing behind. A state without
# objects is an answer, not an error; the messages of gcloud go to the file $3.
v2_list_state_once() {
  local status=0
  v2_limited "$V2_LISTING_LIMIT_SECONDS" \
    g storage objects list "gs://${EXPERIMENT_BUCKET}/${1}/**" \
    --format 'csv[no-heading](name,size,md5_hash,crc32c_hash)' >"$2" 2>"$3" || status=$?
  if [ "$status" -ne 0 ] && grep -Eqi "matched no|no urls matched" "$3"; then
    : >"$2"
    status=0
  fi
  return "$status"
}

# Name, size, md5 and crc32c of every object of a v2 state, one CSV line each; nothing
# for a state without objects. Any other error of the listing stops the command, after the
# tries of a read (v2_read_again).
v2_state_listing() {
  local folder status=0
  folder="$(mktemp -d)"
  v2_read_again v2_list_state_once "$1" "$folder/listing" "$folder/errors" || status=$?
  if [ "$status" -eq 0 ]; then
    cat "$folder/listing"
  else
    cat "$folder/errors" >&2
  fi
  rm -rf "$folder"
  return "$status"
}

# The id of a job: the number at the end of its resource name (either may be given).
v2_job_id() {
  printf '%s' "${1##*/}"
}

# Run one SQL statement of BigQuery as the operator (REST API, the operator's token on
# curl's standard input) and print the bytes it processed and its rows as JSON lines.
v2_bq_query() {
  local body
  body="$(python3 -c 'import json, sys
print(json.dumps({"query": sys.argv[1], "useLegacySql": False, "location": sys.argv[2],
                  "timeoutMs": 120000, "maxResults": 1000,
                  "defaultDataset": {"projectId": sys.argv[3], "datasetId": sys.argv[4]}}))' \
    "$1" "$REGION" "$PROJECT_ID" "$BQ_DATASET")"
  printf 'header = "Authorization: Bearer %s"\n' "$(g auth print-access-token 2>/dev/null)" |
    curl --silent --show-error --config - --request POST \
      --header "Content-Type: application/json" --data "$body" \
      "https://bigquery.googleapis.com/bigquery/v2/projects/${PROJECT_ID}/queries" |
    python3 -c 'import json, sys
answer = json.load(sys.stdin)
if "error" in answer:
    sys.exit("BigQuery answered: " + answer["error"].get("message", ""))
if not answer.get("jobComplete"):
    sys.exit("the query did not end within 120 s: job " + answer["jobReference"]["jobId"])
print("bytes processed:", answer.get("totalBytesProcessed", "0"))
names = [field["name"] for field in answer.get("schema", {}).get("fields", [])]
for row in answer.get("rows", []):
    print(json.dumps(dict(zip(names, [cell["v"] for cell in row["f"]]))))'
}

# ---------------------------------------------------------------- stage 6: pipeline runs (v2-s6-m0)
# docs/mlops_v2.md §3, §17. No gcloud command creates a pipeline run, so these commands call
# Vertex AI's REST API as the operator. The names of stage 6 come from infra/.env.
require_v2_pipeline() {
  require_v2
  : "${V2_PIPELINE_SERVICE_ACCOUNT_NAME:?}"
  V2_PIPELINE_SA="${V2_PIPELINE_SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
  V2_LOCATION_URL="https://${REGION}-aiplatform.googleapis.com/v1/projects/${PROJECT_ID}/locations/${REGION}"
  # The project's number, for the mask (v2_mask): read once per command from the resource name of
  # an enabled service (projects/<number>/services/<service>; the operator may list them as a
  # Service Usage Consumer, while the Resource Manager API is not enabled in the project), and
  # kept in this shell only, never printed. Its errors are not shown, because they name the
  # number; without it a command does not go on.
  V2_PROJECT_NUMBER="$(g services list --enabled --limit 1 --format 'value(name)' --quiet \
    2>/dev/null </dev/null | sed -n 's#^projects/\([0-9][0-9]*\)/services/.*#\1#p')" ||
    V2_PROJECT_NUMBER=""
  case "$V2_PROJECT_NUMBER" in
    "" | *[!0-9]*)
      echo "could not read the project's number for the mask; the command stops" >&2
      exit 1
      ;;
  esac
}

# One call of Vertex AI's REST API as the operator: $1 method, $2 path below the location (or a
# whole https:// URL of another Google API), then curl's own options (a body file, a query). The operator's token goes to curl on its
# STANDARD INPUT as a config line: it is never printed, logged, written to a file or put on a
# command line (the advisor's answer 7 of 2026-12-17).
v2_rest() {
  local method="$1" path="$2" answer status=0
  local retry=() url
  shift 2
  url="${V2_LOCATION_URL}/${path}"
  case "$path" in
    https://*) url="$path" ;;
  esac
  # A read is tried again after an error: one broken transfer (curl exit 18) stopped the wait of
  # the trial's run of 2026-12-17. A write (a run, a schedule, a cancel, a delete) is never
  # repeated, because it could act twice.
  if [ "$method" = "GET" ]; then
    retry=(--retry 3 --retry-all-errors --retry-delay 5)
  fi
  answer="$(printf 'header = "Authorization: Bearer %s"\n' "$(g auth print-access-token 2>/dev/null)" |
    curl --silent --show-error --fail-with-body ${retry[@]+"${retry[@]}"} \
      --config - --request "$method" "$@" "$url")" || status=$?
  if [ "$status" -ne 0 ]; then
    # A refusal names what is missing (a permission, a quota): shown masked, and the command stops.
    printf '%s\n' "$answer" | v2_mask >&2
    echo "Vertex AI answered ${method} ${path} with an error (curl exit ${status})" >&2
    return 1
  fi
  printf '%s\n' "$answer"
}

# Replace the project's names in an answer before it is shown: the project id, the v2 bucket, and
# the project's number itself wherever it stands as a number of its own, whatever its context (a
# resource name, a Google service agent's address, the text of a task's error). Another number
# stays, also a longer one that holds the same digits (a run's or a job's id). Nothing of an
# answer is ever written into the repository. The bucket comes first, here and in every other mask
# of this script: two names can share a part, and neither may be left half shown.
v2_mask() {
  local number="${V2_PROJECT_NUMBER:?the mask needs the project number (require_v2_pipeline)}"
  # Applied twice: one pass skips the second of two numbers that share the character between them.
  local number_rule="s/(^|[^0-9])${number}([^0-9]|\$)/\\1<project number>\\2/g"
  sed -E -e "s/${EXPERIMENT_BUCKET}/<v2 bucket>/g" -e "s/${PROJECT_ID}/<project>/g" \
    -e "$number_rule" -e "$number_rule"
}

# The pipelines of stage 6 that infra/operate.sh may compile, and their configs.
v2_pipeline_config() {
  case "$1" in
    trial) echo "configs/v2/orchestrator_trial.yaml" ;;
    tick | tick-chains) echo "configs/v2/tick.yaml" ;;
    probe) echo "configs/v2/quota_probe.yaml" ;;
    *) echo "unknown pipeline '$1'; known: trial, tick, tick-chains, probe" >&2; return 1 ;;
  esac
}

# Stop while a pipeline run of the state has not ended, or while any v2 custom job has not
# ended: a run needs the machine quotas for its own tasks (the trial: 3 C4 jobs at once).
require_no_v2_work() {
  local state_name="$1" folder="$2" running
  require_no_v2_run_of_state "$state_name" "$folder"
  running="$(g ai custom-jobs list --region "$REGION" \
    --filter "labels.milestone:* AND (state=JOB_STATE_QUEUED OR state=JOB_STATE_PENDING OR state=JOB_STATE_RUNNING)" \
    --format 'value(name.basename())' 2>/dev/null || true)"
  if [ -n "$running" ]; then
    echo "v2 custom jobs have not ended: ${running}. A pipeline run starts only when none runs."
    exit 1
  fi
}

# Build the body of a pipeline run (or, with a time in $2, of a schedule of one run) into the
# file $1, from the options that follow. Compiled in orchestration/'s own environment, from
# COMMITTED code and config, into a temporary folder outside the repository.
v2_pipeline_body() {
  local body="$1" schedule_at="$2"
  shift 2
  local pipeline="" state="" digest="" gpu_digest="" milestone="" name="" parameters="{}"
  local limits="{}" inputs=""
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --pipeline) pipeline="${2:-}" ;;
      --state) state="${2:-}" ;;
      --digest) digest="${2:-}" ;;
      --gpu-digest) gpu_digest="${2:-}" ;;
      --milestone) milestone="${2:-}" ;;
      --name) name="${2:-}" ;;
      --param)
        if ! printf '%s' "${2:-}" | grep -Eq '^[a-z_]+=[a-z0-9_:-]+$'; then
          echo "give --param as key=value (a-z, 0-9, _, - and :)"
          exit 1
        fi
        parameters="$(python3 -c 'import json, sys
values = json.loads(sys.argv[1]); key, value = sys.argv[2].split("=", 1); values[key] = value
print(json.dumps(values))' "$parameters" "$2")"
        ;;
      --limit)
        if ! printf '%s' "${2:-}" | grep -Eq '^[a-z0-9-]+=[0-9]{1,3}$'; then
          echo "give --limit as <task>=<minutes>"
          exit 1
        fi
        limits="$(python3 -c 'import json, sys
values = json.loads(sys.argv[1]); task, minutes = sys.argv[2].split("=", 1); values[task] = int(minutes)
print(json.dumps(values))' "$limits" "$2")"
        ;;
      --inputs)
        inputs="${2:-}"
        require_v2_state "$inputs"
        ;;
      *) echo "unknown option: $1"; exit 1 ;;
    esac
    shift 2
  done
  local config
  config="$(v2_pipeline_config "$pipeline")"
  require_digest "$digest"
  require_digest "$gpu_digest"
  require_v2_state "$state"
  if ! printf '%s' "$milestone" | grep -Eq '^v2-s6-m[0-9]+$'; then
    echo "give --milestone as v2-s6-m<n>: pipeline runs are stage 6's"
    exit 1
  fi
  if ! printf '%s' "$name" | grep -Eq '^[a-z0-9][a-z0-9-]{0,100}$'; then
    echo "give --name in a-z, 0-9 and -"
    exit 1
  fi
  if ! uv run python -c 'import sys
from hmrec.paths import get_paths
from hmrec.tick_v2.pipelines import allowed_states
sys.exit(0 if sys.argv[2] in allowed_states(get_paths(), sys.argv[1]) else 1)' "$pipeline" "$state"; then
    echo "the pipeline $pipeline runs only on the states of its config ($config)"
    exit 1
  fi
  # A task's time limit set short and other inputs are a drill's alone (docs/mlops_v2.md §15).
  if ! uv run python -c 'import json, sys
from hmrec.paths import get_paths
from hmrec.tick_v2.pipelines import check_run_options
check_run_options(get_paths(), (sys.argv[1], sys.argv[2]), json.loads(sys.argv[3]), sys.argv[4])' \
    "$pipeline" "$state" "$limits" "$inputs"; then
    echo "--limit and --inputs are refused here (the reason is above)"
    exit 1
  fi
  # The compiled spec must belong to one commit, as every image does.
  if [ -n "$(git status --porcelain -- orchestration configs src scripts)" ]; then
    echo "commit first: orchestration/, configs/, src/ or scripts/ differ from HEAD"
    exit 1
  fi
  local folder="${state%%/*}" state_name="${state#*/}" driver_library_path
  require_no_v2_work "$state_name" "$folder"
  driver_library_path="$(uv run python -c 'from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import get_paths
driver = load_gpu_compute_settings(get_paths().gpu_compute_config_file).driver
print(":".join(str(folder) for folder in driver.library_folders))')"
  python3 -c 'import json, sys
(region, state, mount, inputs, image, gpu_image, digest, gpu_digest, runtime_sa, driver,
 milestone, name, root, pipeline_sa, parameters, project, schedule_at, commit,
 limits) = sys.argv[1:20]
request = {
    "deployment": {
        "region": region,
        "state": state,
        "state_root": f"{mount}/{state}",
        "inputs_root": inputs,
        "images": {"pipeline": image, "gpu": gpu_image},
        "digests": {"pipeline": digest, "gpu": gpu_digest},
        "runtime_service_account": runtime_sa,
        "driver_library_path": driver,
        "milestone": milestone,
    },
    "run": {
        "name": name,
        "pipeline_root": root,
        "pipeline_service_account": pipeline_sa,
        "parameters": json.loads(parameters),
        "project": project,
        "schedule_at": schedule_at,
        "commit": commit,
        "limits": json.loads(limits),
    },
}
json.dump(request, open(sys.argv[20], "x"))' \
    "$REGION" "$state" "$V2_MOUNT" "${V2_MOUNT}/${inputs:-$V2_INPUTS_FOLDER}" \
    "${IMAGE_REPOSITORY}@${digest}" "${IMAGE_REPOSITORY}-gpu@${gpu_digest}" "$digest" "$gpu_digest" \
    "$V2_RUNTIME_SA" "$driver_library_path" "$milestone" "$name" \
    "gs://${EXPERIMENT_BUCKET}/${V2_PIPELINES_FOLDER}/${state_name}" "$V2_PIPELINE_SA" \
    "$parameters" "$PROJECT_ID" "$schedule_at" "$(git rev-parse --short=12 HEAD)" "$limits" \
    "$(dirname "$body")/request.json"
  uv run --project orchestration --locked python orchestration/compile_request.py "$pipeline" \
    --config "$config" --request "$(dirname "$body")/request.json" --out "$body"
}

# The fields of a pipeline run that the trial reads: its state and times, and every task's
# state, times and custom job (by its id only).
v2_pipeline_summary() {
  python3 -c 'import json, sys
job = json.loads(sys.stdin.read(), strict=False)
print("run", job["name"].rsplit("/", 1)[-1], job.get("displayName"), job.get("state"))
print("  created", job.get("createTime"), "started", job.get("startTime"), "ended", job.get("endTime"))
print("  labels", json.dumps(job.get("labels", {}), sort_keys=True))
if "error" in job:
    print("  error", json.dumps(job["error"]))
for task in job.get("jobDetail", {}).get("taskDetails", []):
    custom = task.get("executorDetail", {}).get("customJobDetail", {}).get("job", "")
    print("  task", task.get("taskName"), task.get("state"), task.get("startTime"), task.get("endTime"),
          "custom job", custom.rsplit("/", 1)[-1] if custom else "none")
    if "error" in task:
        print("    error", json.dumps(task["error"]))'
}

service_url() {
  g run services describe "$SERVICE_NAME" --region "$REGION" --format 'value(status.url)'
}

# The flags that define the service of v2; create and update use the same ones (§11).
# $1 the image, $2 the state it serves, $3 its most instances, $4 the note of its alert lines
# (a drill's; "" for the service itself, whose environment then has no such variable).
v2_service_flags() {
  local image="$1" state="$2" instances="$3" note="${4:-}"
  : "${V2_SERVICE_RUNTIME_SERVICE_ACCOUNT_NAME:?}"
  V2_SERVICE_FLAGS=(
    --region "$REGION"
    --image "$image"
    --service-account "${V2_SERVICE_RUNTIME_SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
    # Authenticated calls only: nothing is public (docs/v1/mlops.md §9, docs/mlops_v2.md §11).
    --no-allow-unauthenticated
    --cpu "$SERVICE_CPU" --memory "$SERVICE_MEMORY"
    --min-instances 0 --max-instances "$instances"
    --port "$SERVICE_PORT"
    --execution-environment gen2
    --cpu-boost
    # The pipeline state it serves, READ-ONLY: the service can change nothing of it.
    --add-volume "$(printf 'name=state,type=cloud-storage,bucket=%s,readonly=true,mount-options=only-dir=%s;uid=%s;gid=%s' \
      "$EXPERIMENT_BUCKET" "$state" "$IMAGE_UID" "$IMAGE_UID")"
    --add-volume-mount "volume=state,mount-path=${V2_SERVICE_STATE_MOUNT}"
    --set-env-vars "HMREC_V2_SERVICE_STATE_ROOT=${V2_SERVICE_STATE_MOUNT},HMREC_V2_SERVICE_POLL_SECONDS=${SERVICE_POLL_SECONDS}${note:+,HMREC_ALERT_NOTE=${note}}"
  )
}

# The address of a service of v2: the pipeline's, or the one whose name is given.
v2_service_address() {
  g run services describe "${1:-$V2_SERVICE_NAME}" --region "$REGION" --format 'value(status.url)'
}

# The name of the service a check asks: the pipeline's, or the drills' (v2-s6-m4).
v2_named_service() {
  case "${1:-}" in
    pipeline) printf '%s\n' "$V2_SERVICE_NAME" ;;
    drill) printf '%s\n' "$V2_DRILL_SERVICE_NAME" ;;
    *)
      echo "name the service: pipeline (the service of ${V2_SERVICE_PIPELINE_STATE}) or drill" >&2
      return 1
      ;;
  esac
}

# Ask a service of v2 a series of questions (v2-s6-m3; the user's decision of 2026-12-22): one
# path a line on standard input, one line an answer on standard output: the HTTP status (000: no
# answer), curl's seconds and the body, separated by tabs.
# The address and the identity token are read ONCE and kept in this shell's memory only. The token
# goes to curl on its STANDARD INPUT, with the question's URL, as config lines: neither the token
# nor a customer id is on a command line, and the token is never printed, logged or written.
# A 401 means that the token is no longer good: ONE new token is read and the question is asked
# again; a second 401 stops the series. A 403 (the account may not call the service) stops it too.
# A question that was NOT SENT, because its connection failed on the way from this machine (curl sent
# no byte of it), is asked again up to V2_UNSENT_LIMIT times, and each time is said on standard error
# (v2-s6-m4: 2 of the 452 questions of drill 5's first series; the service's log held neither).
# Nothing else is asked again: a caller that counts failed answers sees every one of them.
v2_ask_service() {
  local service="$1" url="" token="" path="" answer="" line="" body="" new_tokens=0
  local status="" spent="" before="" sent="" ended=0 unsent=0
  url="$(v2_service_address "$service")" || return 1
  token="$(v2_identity_token "$url")" || return 1
  while IFS= read -r path; do
    if ! [[ "$path" =~ ^/v2/[A-Za-z0-9/_-]+$ ]]; then
      echo "a question is a path below /v2/ (letters, digits, /, _ and -)" >&2
      return 1
    fi
    unsent=0
    while true; do
      ended=0
      answer="$(printf 'header = "Authorization: Bearer %s"\nurl = "%s%s"\n' "$token" "$url" "$path" |
        curl --silent --max-time "$V2_ASK_LIMIT_SECONDS" --config - \
          --write-out '\n%{http_code}\t%{time_total}\t%{time_pretransfer}\t%{size_request}')" || ended=$?
      line="${answer##*$'\n'}"
      IFS=$'\t' read -r status spent before sent <<<"$line"
      case "$status" in
        401)
          if [ "$new_tokens" -ge 1 ]; then
            echo "the service answered 401 to a new token too: the check stops" >&2
            return 1
          fi
          new_tokens=$((new_tokens + 1))
          token="$(v2_identity_token "$url")" || return 1
          echo "the service answered 401: one new token was read" >&2
          ;;
        403)
          echo "the service answered 403: this account may not call it; the check stops" >&2
          return 1
          ;;
        000)
          # No byte of the question was sent and no transfer had begun: its connection failed on
          # this machine's side of the way, and the service never saw it. It is asked again, and
          # that is said. A question that WAS sent and got no answer is shown as it is.
          if [ "$sent" = 0 ] && [ "$before" = 0.000000 ] && [ "$unsent" -lt "$V2_UNSENT_LIMIT" ]; then
            unsent=$((unsent + 1))
            echo "a question was not sent (curl ended with ${ended}); asked again, ${unsent} of ${V2_UNSENT_LIMIT}" >&2
            continue
          fi
          break
          ;;
        *) break ;;
      esac
    done
    body="${answer%$'\n'*}"
    body="${body//$'\n'/ }"
    printf '%s\t%s\t%s\n' "${status:-000}" "${spent:-0}" "${body//$'\t'/ }"
  done
}

# An identity token of the operator for one service (its address is the token's audience).
v2_identity_token() {
  g auth print-identity-token --audiences "$1" 2>/dev/null </dev/null || {
    echo "could not read an identity token of the operator" >&2
    return 1
  }
}

# Run a command with a time limit of $1 seconds, in a process group of its own; at the limit the
# WHOLE group is ended: gcloud, what it started and the pipe around it. (On 2026-12-22 a download
# had all its bytes and did not end, and the same day a listing did not end either: seen twice, not
# explained. Ending gcloud alone left the pipe around the download idle for 49 minutes.) The status
# is the command's, or 124 at the limit.
v2_limited() {
  # One second more, because the shell counts whole seconds: the limit is never cut short.
  local ends=$((SECONDS + $1 + 1)) group="" stopped="" status=0 waited=0
  shift
  # A stop that comes before the group is known is only noted here, and acted on right below.
  trap 'stopped=yes' INT TERM HUP
  set -m # job control on: a background job gets a process group of its own
  "$@" </dev/null &
  group=$!
  set +m
  # A stop of this script ends the group too: it no longer belongs to the script's own group.
  trap 'kill -TERM -- "-'"$group"'" 2>/dev/null || true; exit 130' INT TERM HUP
  if [ -n "$stopped" ]; then
    kill -TERM -- "-${group}" 2>/dev/null || true
    exit 130
  fi
  while kill -0 "$group" 2>/dev/null; do
    if [ "$SECONDS" -ge "$ends" ]; then
      kill -TERM -- "-${group}" 2>/dev/null || true
      while kill -0 -- "-${group}" 2>/dev/null && [ "$waited" -lt 25 ]; do
        sleep 0.2
        waited=$((waited + 1))
      done
      kill -KILL -- "-${group}" 2>/dev/null || true
      wait "$group" 2>/dev/null || true
      trap - INT TERM HUP
      return 124
    fi
    sleep 0.2
  done
  wait "$group" || status=$?
  trap - INT TERM HUP
  return "$status"
}

# The rule for a read that is not v2_rest's (which hands it to curl), and for a copy that never
# replaces an object: after an error, or at its time limit, it is tried again up to 3 times, 5
# seconds later.
v2_read_again() {
  local again=0 status=0
  while true; do
    status=0
    "$@" || status=$?
    if [ "$status" -eq 0 ] || [ "$again" -ge 3 ]; then
      return "$status"
    fi
    again=$((again + 1))
    echo "the read or copy did not end well (status ${status}; 124: its time limit); again ${again} of 3" >&2
    sleep 5
  done
}

# Write one object ONCE: $1 seconds a try, $2 the source, $3 the target (v2-s6-m4). A try that fails
# or hangs is made again, up to 3 times. A refusal because the object exists (412) is not: the
# comparison that follows says whether that object is the right one. gcloud's lines are shown masked.
# One process and one thread: gcloud then works without worker processes. Twice on 2026-12-23 such a
# worker and its parent waited for each other, with no transfer open.
# No composite upload (gcloud's default from 150 MiB): it writes parts outside the drill state for a
# while, and the object it makes has no md5 to compare.
v2_write_once() {
  local again=0 status lines
  lines="$(mktemp)"
  export CLOUDSDK_STORAGE_PROCESS_COUNT=1 CLOUDSDK_STORAGE_THREAD_COUNT=1
  export CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False
  while true; do
    status=0
    v2_limited "$1" g storage cp --if-generation-match=0 "$2" "$3" >"$lines" 2>&1 || status=$?
    sed -E -e "s/${EXPERIMENT_BUCKET}/<v2 bucket>/g" -e "s/${PROJECT_ID}/<project>/g" "$lines"
    if [ "$status" -eq 0 ] || [ "$again" -ge 3 ] || grep -q "HTTPError 412" "$lines"; then
      rm -f "$lines"
      return "$status"
    fi
    again=$((again + 1))
    echo "the write did not end well (status ${status}; 124: its time limit); again ${again} of 3" >&2
    sleep 5
  done
}

# gcloud's dry run of a copy, one try, with its lines in the file $1 (v2-drill-copy).
v2_dry_run_once() {
  local lines="$1"
  shift
  v2_limited "$V2_LISTING_LIMIT_SECONDS" g storage rsync "$@" --dry-run >"$lines" 2>&1
}

# Copy the files of a release's serving form ($1, a gs:// folder) into a folder of this machine.
# A file that is already there whole is not copied again; gcloud's own lines are shown masked.
v2_copy_serving_form() {
  g storage cp --no-clobber "${1}/*" "${2}/" 2>&1 |
    sed -E -e "s/${EXPERIMENT_BUCKET}/<v2 bucket>/g" -e "s/${PROJECT_ID}/<project>/g"
}

# ---------------------------------------------------------------- the clean-up of the cloud (v2-s7-m0)
# docs/mlops_v2.md §13.6. What a run asks for is decided on this machine from the committed lists
# (scripts/v2_stage7_cleanup.py); these functions send it.

# The permission that a refusal names, read from its text on standard input; nothing else of the text
# is printed.
v2_missing_permission() {
  grep -Eo "[a-zA-Z]+\.[a-zA-Z]+\.(get|list|describe)" | sort -u | tr '\n' ' ' | grep . ||
    echo "without naming a permission"
}

# One request for each address of the file $2, by the method $1; $3 gets a line an answer: the
# position of the address in the file, and the HTTP status (000: none came). The addresses are whole
# object names, so curl may not read a pattern into one (--globoff). The bucket's name is put in
# here, in a file that lives as long as the requests. The token goes to curl on its standard input.
# A request is tried again after a fault of the transfer or of the service, a deletion too: it names
# one object by its whole key and nothing writes there, so the second one can only find it gone.
v2_object_requests() {
  local method="$1" requests="$2" answers="$3" status=0
  sed "s#@OBJECTS@#${V2_STORAGE_API}/storage/v1/b/${EXPERIMENT_BUCKET}/o/#" "$requests" \
    >"${requests}.addressed"
  printf 'header = "Authorization: Bearer %s"\n' "$(g auth print-access-token 2>/dev/null)" |
    curl --silent --fail --globoff --create-dirs --request "$method" --config - \
      --config "${requests}.addressed" --parallel --parallel-max "$V2_OBJECT_REQUESTS" \
      --connect-timeout 20 --max-time "$V2_OBJECT_LIMIT_SECONDS" --retry 3 \
      --write-out '%{urlnum} %{http_code}\n' >"$answers" || status=$?
  rm -f "${requests}.addressed"
  return "$status"
}

# Refuse to go on if the two buckets of infra/.env are one: v1's bucket is never touched here.
v2_require_own_bucket() {
  if [ -z "$EXPERIMENT_BUCKET" ] || [ "$EXPERIMENT_BUCKET" = "$BUCKET" ]; then
    echo "refused: the v2 bucket is not a bucket of its own" >&2
    return 1
  fi
}

# The files that a deletion is decided from must be the committed ones: the commit of the run's
# record then says what was asked for.
v2_require_committed() {
  local file
  for file in "$@"; do
    if ! git ls-files --error-unmatch "$file" >/dev/null 2>&1 || ! git diff --quiet HEAD -- "$file"; then
      echo "refused: ${file} is not committed as it stands" >&2
      return 1
    fi
  done
}

# Delete whole keys of the committed delete list: one key, one folder of the list, or all of it.
# Without --delete it says what it would delete, folder by folder, and sends nothing. The plan
# refuses a list whose sha256 the user's word does not name, a key of the keep list, a key outside
# states/ and scratch/, and a pattern. The first request file with an answer other than "deleted"
# or "already gone" is the last one that is sent. However the run ends, it leaves its record.
v2_delete_listed() {
  local requests answers status=0
  v2_require_own_bucket || return 1
  case " $* " in
    *" --delete "*)
      v2_require_committed configs/v2/stage7_word.yaml results/v2_s7_m0/objects_keep.csv \
        results/v2_s7_m0/objects_delete*.csv || return 1
      ;;
  esac
  V2_DELETION="$(mktemp -d)"
  uv run --quiet python scripts/v2_stage7_cleanup.py plan-deletion --out "$V2_DELETION" \
    --run "$(date -u +%Y%m%dt%H%M%Sz)" "$@" || status=$?
  if [ "$status" -ne 0 ] || [ ! -e "${V2_DELETION}/plan.json" ]; then
    # A refusal, or a dry run, which writes no plan: nothing is sent.
    rm -rf "$V2_DELETION"
    return "$status"
  fi
  trap v2_end_deletion EXIT
  trap 'exit 130' INT TERM HUP
  for requests in "$V2_DELETION"/requests-???; do
    answers="${requests/requests-/answers-}"
    v2_object_requests DELETE "$requests" "$answers" || true
    if [ "$(awk '$2 == 204 || $2 == 404' "$answers" | wc -l)" -ne "$(grep -c '^url' "$requests")" ]; then
      echo "stopped: not every object of this part is answered as gone" >&2
      return 1
    fi
    echo "part ${requests##*-}: $(awk '$2 == 204' "$answers" | wc -l | tr -d ' ') deleted," \
      "$(awk '$2 == 404' "$answers" | wc -l | tr -d ' ') already gone"
  done
}

# The end of a deleting run, however it came: its record, then its folder (which held addresses).
v2_end_deletion() {
  local status=$?
  trap - EXIT INT TERM HUP
  uv run --quiet python scripts/v2_stage7_cleanup.py record-deletion --out "$V2_DELETION" ||
    [ "$status" -ne 0 ] || status=1
  rm -rf "$V2_DELETION"
  exit "$status"
}

# The live version and the soft-deleted versions of ONE object, as two JSON answers in the folder
# $2. The first name with a prefix is the prefix itself if an object has it, so one row is enough.
v2_read_object() {
  local fields="items(name,size,crc32c,generation,softDeleteTime,hardDeleteTime)"
  local objects="${V2_STORAGE_API}/storage/v1/b/${EXPERIMENT_BUCKET}/o"
  v2_rest GET "$objects" --get --data-urlencode "prefix=${1}" --data-urlencode "maxResults=1" \
    --data-urlencode "fields=${fields}" >"${2}/live"
  v2_rest GET "$objects" --get --data-urlencode "prefix=${1}" --data-urlencode "maxResults=100" \
    --data-urlencode "softDeleted=true" --data-urlencode "fields=${fields}" >"${2}/deleted"
}

# Bring one object back from its soft-deleted versions, with the bytes and the crc32c that the
# committed lists name for it. An object that is there is replaced only if the keep list names the
# key and the object is not the listed one: then exactly the version that was read is replaced.
v2_restore_listed() {
  local key="$1" folder plan generation live encoded
  v2_require_own_bucket || return 1
  folder="$(mktemp -d)"
  v2_read_object "$key" "$folder"
  plan="$(uv run --quiet python scripts/v2_stage7_cleanup.py plan-restore --key "$key" \
    --answers "$folder")" || { rm -rf "$folder"; return 1; }
  rm -rf "$folder"
  read -r encoded generation live <<<"$plan"
  v2_rest POST "${V2_STORAGE_API}/storage/v1/b/${EXPERIMENT_BUCKET}/o/${encoded}/restore?generation=${generation}&ifGenerationMatch=${live}&fields=name,size,crc32c,generation" \
    --data "" | v2_mask
}

command="${1:-}"
shift || true

case "$command" in
  upload-inputs)
    # rsync copies only what is missing or different, so an interrupted upload is simply
    # started again. Composite uploads are off: an object uploaded in one piece has an md5,
    # which `list-inputs` shows and configs/data_manifest.json records.
    export CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False
    # --exclude: the Finder's .DS_Store files are not inputs.
    g storage rsync --recursive --exclude '.*\.DS_Store$' \
      data/processed "gs://${BUCKET}/${INPUTS_PREFIX}/data/processed"
    g storage rsync --recursive --exclude '.*\.DS_Store$' \
      data/bootstrap "gs://${BUCKET}/${INPUTS_PREFIX}/data/bootstrap"
    g storage cp --no-clobber artifacts/features/category_codes.json \
      "gs://${BUCKET}/${INPUTS_PREFIX}/artifacts/features/category_codes.json"
    ;;
  list-inputs)
    g storage objects list "gs://${BUCKET}/${INPUTS_PREFIX}/**" \
      --format 'csv[no-heading](name,size,md5_hash)'
    ;;
  create-job)
    require_digest "${1:-}"
    job_flags "$1"
    g run jobs create "$JOB_NAME" "${JOB_FLAGS[@]}"
    ;;
  update-job)
    require_digest "${1:-}"
    job_flags "$1"
    g run jobs update "$JOB_NAME" "${JOB_FLAGS[@]}"
    ;;
  execute)
    if [ "$#" -eq 0 ]; then
      echo "give the container's arguments, a script first (see the head of this file)"
      exit 1
    fi
    require_idle
    # The arguments replace the job's own for this one execution only.
    arguments="$(IFS=,; printf '%s' "$*")"
    g run jobs execute "$JOB_NAME" --region "$REGION" "--args=${arguments}" --async \
      --format 'value(metadata.name)'
    ;;
  wait)
    execution="${1:?give the name of the execution}"
    while true; do
      finished="$(g run jobs executions describe "$execution" --region "$REGION" \
        --format 'value(status.completionTime)')"
      if [ -n "$finished" ]; then
        break
      fi
      sleep 60
    done
    g run jobs executions describe "$execution" --region "$REGION" \
      --format 'value(metadata.name,status.startTime,status.completionTime,status.succeededCount,status.failedCount)'
    ;;
  describe)
    execution="${1:?give the name of the execution}"
    g run jobs executions describe "$execution" --region "$REGION" \
      --format 'yaml(metadata.name,status.startTime,status.completionTime,status.succeededCount,status.failedCount,status.conditions)'
    ;;
  logs)
    execution="${1:?give the name of the execution}"
    filter="resource.type=\"cloud_run_job\" AND labels.\"run.googleapis.com/execution_name\"=\"${execution}\""
    if [ -n "${2:-}" ]; then
      filter="${filter} AND textPayload:\"${2}\""
    fi
    # --freshness: without it only the last day is searched.
    g logging read "$filter" --freshness 60d --order asc --limit 5000 \
      --format 'value(textPayload)'
    ;;
  create-scheduler)
    # The scheduler calls the Cloud Run API "run this job" as the scheduler account, which
    # holds the single permission to do that. An empty request ("{}"): the job runs with
    # its own arguments (scripts/weekly.py --next --mode eval), the same every week.
    g scheduler jobs create http "$SCHEDULER_JOB_NAME" --location "$REGION" \
      --schedule "$SCHEDULE" --time-zone "Etc/UTC" \
      --uri "https://run.googleapis.com/v2/projects/${PROJECT_ID}/locations/${REGION}/jobs/${JOB_NAME}:run" \
      --http-method POST \
      --headers "Content-Type=application/json" --message-body "{}" \
      --oauth-service-account-email "$SCHEDULER_SA" \
      --max-retry-attempts 0 \
      --description "Weekly tick of the pipeline: the job's own arguments, the anchor from the state"
    # Paused at once: the replay is driven by hand, one tick at a time.
    g scheduler jobs pause "$SCHEDULER_JOB_NAME" --location "$REGION"
    ;;
  run-scheduler)
    require_idle
    # Cloud Scheduler runs a job by hand only while it is ENABLED (a paused job answers
    # "Job.state must be ENABLED for RunJob"). So: resume, send the request now, pause
    # again. The job is enabled for a few seconds; its weekly time is days away.
    g scheduler jobs resume "$SCHEDULER_JOB_NAME" --location "$REGION" --format none
    status=0
    g scheduler jobs run "$SCHEDULER_JOB_NAME" --location "$REGION" || status=$?
    g scheduler jobs pause "$SCHEDULER_JOB_NAME" --location "$REGION" --format 'value(state)'
    exit "$status"
    ;;
  pause-scheduler)
    g scheduler jobs pause "$SCHEDULER_JOB_NAME" --location "$REGION"
    ;;
  memory)
    start="${1:?give the start, e.g. 2026-11-22T09:00:00Z}"
    end="${2:?give the end, e.g. 2026-11-22T09:20:00Z}"
    # Cloud Monitoring: the memory use of the job's container as a share of its limit, the
    # 99th percentile of every minute; the highest of those minutes is printed. The request
    # goes to the Monitoring API of the project with a token of the operator, which curl reads
    # on its standard input as a config line: it is on no command line (v2-s6-m0).
    printf 'header = "Authorization: Bearer %s"\n' "$(g auth print-access-token 2>/dev/null)" |
      curl --silent --fail --get --config - \
      --data-urlencode "filter=metric.type=\"run.googleapis.com/container/memory/utilizations\" AND resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"${JOB_NAME}\"" \
      --data-urlencode "interval.startTime=${start}" \
      --data-urlencode "interval.endTime=${end}" \
      --data-urlencode "aggregation.alignmentPeriod=60s" \
      --data-urlencode "aggregation.perSeriesAligner=ALIGN_PERCENTILE_99" \
      "https://monitoring.googleapis.com/v3/projects/${PROJECT_ID}/timeSeries" |
      python3 -c 'import json, sys
series = json.load(sys.stdin).get("timeSeries", [])
values = [point["value"]["doubleValue"] for one in series for point in one["points"]]
print(max(values) if values else "no data")'
    ;;
  download-records)
    # Only what is small: JSON records and CSV tables. Candidates, features, samples,
    # models, vectors and logs stay in the bucket (docs/v1/mlops.md 12, guardrail 5).
    prefix="$STATE_PREFIX"
    if [ "${1:-}" = "calibration" ]; then
      prefix="${STATE_PREFIX}-calibration"
    fi
    target="artifacts/m13_cloud/${prefix}"
    mkdir -p "$target"
    g storage rsync --recursive \
      --exclude '.*\.parquet$|.*\.npy$|.*\.pt$|.*\.bin$|.*\.txt$|.*\.log$|.*/\.staging/.*|.*/\.failed/.*|^\.volume-check/.*' \
      "gs://${BUCKET}/${prefix}" "$target"
    echo "records of ${prefix} are in ${target}"
    ;;
  state-size)
    for prefix in "$INPUTS_PREFIX" "$STATE_PREFIX" "${STATE_PREFIX}-calibration" "$DRILL_PREFIX" dvc; do
      g storage du --summarize "gs://${BUCKET}/${prefix}" || true
    done
    ;;
  create-service)
    # `run deploy` creates the service, or changes it if it exists. With a digest the
    # service runs that image of the service's repository; without one it starts from
    # the placeholder, and the first run of the deploy workflow puts the real image in.
    if [ -n "${1:-}" ]; then
      require_digest "$1"
      service_flags "${SERVICE_IMAGE_REPOSITORY}@${1}"
    else
      service_flags "$PLACEHOLDER_IMAGE"
    fi
    g run deploy "$SERVICE_NAME" "${SERVICE_FLAGS[@]}"
    ;;
  update-service)
    require_digest "${1:-}"
    service_flags "${SERVICE_IMAGE_REPOSITORY}@${1}"
    g run deploy "$SERVICE_NAME" "${SERVICE_FLAGS[@]}"
    ;;
  service-url)
    service_url
    ;;
  call)
    path="${1:?give a path of the service, e.g. /v1/health}"
    url="$(service_url)"
    # An identity token of the operator for this one service. It is given to curl on its
    # standard input, so it is not in a command line.
    printf 'header = "Authorization: Bearer %s"\n' "$(g auth print-identity-token --audiences "$url" 2>/dev/null)" |
      curl --silent --show-error --config - "${url}${path}"
    echo
    ;;
  identity-token)
    # An identity token of the operator for the service (for a client that sends its own
    # requests, e.g. scripts/m14_probe_service.py). Printed to the standard output only.
    g auth print-identity-token --audiences "$(service_url)" 2>/dev/null
    ;;
  service-logs)
    filter="resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"${SERVICE_NAME}\""
    if [ -n "${1:-}" ]; then
      filter="${filter} AND \"${1}\""
    fi
    g logging read "$filter" --freshness 7d --order asc --limit 2000 \
      --format 'value(timestamp,jsonPayload,textPayload)'
    ;;
  pointer)
    g storage cat "gs://${BUCKET}/${STATE_PREFIX}/state/current.json"
    ;;
  serving-set)
    anchor="${1:?give the anchor of the prediction set, e.g. 2020-09-23}"
    exec bash "$0" execute scripts/m14_serving_set.py --anchor "$anchor"
    ;;
  rollback)
    target="${1:?give the target: previous, next or an anchor YYYY-MM-DD}"
    # One execution of the job, which has the state mounted: it checks the target's
    # checksums there and replaces state/current.json. The service follows the pointer.
    exec bash "$0" execute scripts/m14_rollback.py --to "$target"
    ;;
  service-request-logs)
    start="${1:?give the start, e.g. 2026-11-23T09:00:00Z}"
    end="${2:?give the end, e.g. 2026-11-23T09:20:00Z}"
    service="${3:-$SERVICE_NAME}"
    filter="resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"${service}\""
    filter="${filter} AND jsonPayload.hmrec_log=\"request\""
    filter="${filter} AND timestamp>=\"${start}\" AND timestamp<=\"${end}\""
    g logging read "$filter" --order asc --limit 20000 --format json 2>/dev/null
    ;;
  service-metric)
    metric="${1:?give the metric, e.g. run.googleapis.com/container/memory/utilizations}"
    aligner="${2:?give the aligner, e.g. ALIGN_PERCENTILE_99 or ALIGN_MAX}"
    start="${3:?give the start, e.g. 2026-11-23T09:00:00Z}"
    end="${4:?give the end, e.g. 2026-11-23T09:20:00Z}"
    case "${5:-}" in
      pipeline | drill) service="$(v2_named_service "$5")" ;; # a service of v2 (v2-s6-m4)
      *) service="${5:-$SERVICE_NAME}" ;;
    esac
    # One value per minute and time series of the metric, with the series' labels.
    printf 'header = "Authorization: Bearer %s"\n' "$(g auth print-access-token 2>/dev/null)" |
      curl --silent --fail --get --config - \
        --data-urlencode "filter=metric.type=\"${metric}\" AND resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"${service}\"" \
        --data-urlencode "interval.startTime=${start}" \
        --data-urlencode "interval.endTime=${end}" \
        --data-urlencode "aggregation.alignmentPeriod=60s" \
        --data-urlencode "aggregation.perSeriesAligner=${aligner}" \
        "https://monitoring.googleapis.com/v3/projects/${PROJECT_ID}/timeSeries" |
      python3 -c 'import json, sys
for series in json.load(sys.stdin).get("timeSeries", []):
    labels = {**series.get("metric", {}).get("labels", {})}
    labels["revision"] = series["resource"]["labels"].get("revision_name", "")
    for point in reversed(series["points"]):
        value = point["value"]
        number = value.get("doubleValue", value.get("int64Value"))
        print(point["interval"]["endTime"], number, json.dumps(labels, sort_keys=True))'
    ;;
  create-drill-job)
    require_digest "${1:-}"
    # The real inputs read-only and the drill prefix writable; NOT the state of the
    # replay. The state root is given per execution (execute-drill).
    g run jobs deploy "$DRILL_JOB_NAME" \
      --region "$REGION" \
      --image "${IMAGE_REPOSITORY}@${1}" \
      --service-account "$RUNTIME_SA" \
      --cpu "$JOB_CPU" --memory "$JOB_MEMORY" \
      --tasks 1 --parallelism 1 --max-retries 0 \
      --task-timeout "$DRILL_TIMEOUT" \
      --add-volume "$(volume inputs "$INPUTS_PREFIX" true)" \
      --add-volume-mount "volume=inputs,mount-path=${INPUTS_MOUNT}" \
      --add-volume "$(volume drill "$DRILL_PREFIX" false)" \
      --add-volume-mount "volume=drill,mount-path=${DRILL_MOUNT}" \
      --set-env-vars "HMREC_PIPELINE_INPUTS_ROOT=${INPUTS_MOUNT},HMREC_PIPELINE_STATE_ROOT=${DRILL_MOUNT}/unset,HMREC_IMAGE_DIGEST=${1},HMREC_ALERT_NOTE=${DRILL_NOTE}" \
      --command python \
      "--args=scripts/weekly.py,--next,--mode,eval"
    ;;
  execute-drill)
    case_name="${1:?give the name of the drill case (a folder of the drill prefix)}"
    inputs="${2:?give inputs (the real inputs) or drill-inputs (<case>-inputs of the drill prefix)}"
    shift 2
    if [ "$#" -eq 0 ]; then
      echo "give the container's arguments, a script first"
      exit 1
    fi
    require_idle "$DRILL_JOB_NAME"
    variables="HMREC_PIPELINE_STATE_ROOT=${DRILL_MOUNT}/${case_name}"
    if [ "$inputs" = "drill-inputs" ]; then
      variables="${variables},HMREC_PIPELINE_INPUTS_ROOT=${DRILL_MOUNT}/${case_name}-inputs"
    elif [ "$inputs" != "inputs" ]; then
      echo "the second argument is inputs or drill-inputs"
      exit 1
    fi
    arguments="$(IFS=,; printf '%s' "$*")"
    g run jobs execute "$DRILL_JOB_NAME" --region "$REGION" "--args=${arguments}" \
      --update-env-vars "$variables" --async --format 'value(metadata.name)'
    ;;
  create-drill-service)
    require_digest "${1:-}"
    case_name="${2:?give the name of the drill case (a folder of the drill prefix)}"
    # The service's own flags, but the DRILL prefix mounted (read-only) and a state root
    # inside it: this service never sees the replay's state.
    g run deploy "$DRILL_SERVICE_NAME" \
      --region "$REGION" \
      --image "${SERVICE_IMAGE_REPOSITORY}@${1}" \
      --service-account "$SERVICE_RUNTIME_SA" \
      --no-allow-unauthenticated \
      --cpu "$SERVICE_CPU" --memory "$SERVICE_MEMORY" \
      --min-instances 0 --max-instances 1 \
      --port "$SERVICE_PORT" \
      --execution-environment gen2 \
      --add-volume "$(volume drill "$DRILL_PREFIX" true)" \
      --add-volume-mount "volume=drill,mount-path=${DRILL_MOUNT}" \
      --set-env-vars "HMREC_SERVING_STATE_ROOT=${DRILL_MOUNT}/${case_name},HMREC_SERVING_POLL_SECONDS=${SERVICE_POLL_SECONDS},HMREC_ALERT_NOTE=${DRILL_NOTE}"
    ;;
  call-drill)
    path="${1:?give a path of the drill service, e.g. /v1/health}"
    url="$(g run services describe "$DRILL_SERVICE_NAME" --region "$REGION" --format 'value(status.url)')"
    printf 'header = "Authorization: Bearer %s"\n' "$(g auth print-identity-token --audiences "$url" 2>/dev/null)" |
      curl --silent --show-error --config - "${url}${path}"
    echo
    ;;
  alert-lines)
    # Every alert line (hmrec.structured_logs) of the last day, of jobs and services:
    # time, where it came from, and the line's fields.
    g logging read 'jsonPayload.hmrec_alert:*' --freshness "${1:-1d}" --order asc --limit 200 \
      --format json 2>/dev/null | python3 -c 'import json, sys
for entry in json.load(sys.stdin):
    labels = entry["resource"]["labels"]
    where = labels.get("job_name") or labels.get("service_name")
    print(entry["timestamp"], entry["resource"]["type"], where, json.dumps(entry["jsonPayload"], sort_keys=True))'
    ;;
  incidents)
    # The incidents (alerts) the alert policies opened, newest first: when each opened,
    # its state and its policy. Read with the operator's token (it may read metrics).
    printf 'header = "Authorization: Bearer %s"\n' "$(g auth print-access-token 2>/dev/null)" |
      curl --silent --show-error --get --config - \
        --data-urlencode "orderBy=open_time desc" --data-urlencode "pageSize=50" \
        "https://monitoring.googleapis.com/v3/projects/${PROJECT_ID}/alerts" |
      python3 -c 'import json, sys
answer = json.load(sys.stdin)
if "error" in answer:
    print("the Monitoring API answered:", answer["error"].get("status"), answer["error"].get("message"))
for alert in answer.get("alerts", []):
    policy = alert.get("policy", {})
    print(alert.get("openTime"), alert.get("state"), "|", policy.get("displayName"), "| closed:", alert.get("closeTime", "-"))'
    ;;
  drill-copy)
    source="${1:?give the key of a folder below the state prefix, e.g. weeks/2020-08-19}"
    target="${2:?give the key of the folder below the drill prefix, e.g. quality/weeks/2020-08-19}"
    # Inside the bucket: nothing is downloaded, and the source is only read. With
    # "records" only the small records (JSON, CSV) are copied, and no step record: a
    # folder then does not look like a finished step.
    exclude='.*/\.staging/.*|.*/\.failed/.*'
    if [ "${3:-}" = "records" ]; then
      exclude='.*\.parquet$|.*\.npy$|.*\.pt$|.*\.bin$|.*\.txt$|.*\.log$|.*/\.staging/.*|.*/\.failed/.*|(^|.*/)step\.json$'
    elif [ -n "${3:-}" ]; then
      echo "the third argument, if given, is: records"
      exit 1
    fi
    g storage rsync --recursive --exclude "$exclude" \
      "gs://${BUCKET}/${STATE_PREFIX}/${source}" "gs://${BUCKET}/${DRILL_PREFIX}/${target}"
    ;;
  drill-upload)
    file="${1:?give the local file}"
    target="${2:?give the key below the drill prefix}"
    g storage cp "$file" "gs://${BUCKET}/${DRILL_PREFIX}/${target}"
    ;;
  drill-remove)
    target="${1:?give the key below the drill prefix}"
    g storage rm "gs://${BUCKET}/${DRILL_PREFIX}/${target}"
    ;;
  drill-list)
    g storage ls --recursive "gs://${BUCKET}/${DRILL_PREFIX}/${1:-}" | sed "s#gs://${BUCKET}/##"
    ;;
  download-check-files)
    anchor="${1:?give the anchor, e.g. 2020-09-23}"
    target="artifacts/m14_cloud/${anchor}"
    mkdir -p "$target"
    g storage cp "gs://${BUCKET}/${STATE_PREFIX}/predictions/${anchor}/top.parquet" "$target/top.parquet"
    g storage cp "gs://${BUCKET}/${STATE_PREFIX}/weeks/${anchor}/recall_r1_popularity/r1_bucket_scores.parquet" \
      "$target/r1_bucket_scores.parquet"
    echo "check files of ${anchor} are in ${target}"
    ;;
  images-not-deployed)
    # Read-only: every image of the two repositories that neither the job nor the
    # service runs, one "<image>@<digest>" per line. The owner may delete these
    # (infra/README.md); this script deletes no image.
    job_image="$(g run jobs describe "$JOB_NAME" --region "$REGION" \
      --format 'value(spec.template.spec.template.spec.containers[0].image)' 2>/dev/null)"
    service_image="$(g run services describe "$SERVICE_NAME" --region "$REGION" \
      --format 'value(spec.template.spec.containers[0].image)' 2>/dev/null)"
    for image in "$IMAGE_REPOSITORY" "$SERVICE_IMAGE_REPOSITORY"; do
      for digest in $(g artifacts docker images list "$image" --format 'value(version)' 2>/dev/null); do
        if [ "${image}@${digest}" != "$job_image" ] && [ "${image}@${digest}" != "$service_image" ]; then
          echo "${image}@${digest}"
        fi
      done
    done
    ;;
  list-prefix)
    which="${1:?give calibration or drill}"
    case "$which" in
      calibration) prefix="${STATE_PREFIX}-calibration" ;;
      drill) prefix="$DRILL_PREFIX" ;;
      *) echo "give calibration or drill"; exit 1 ;;
    esac
    # Number of objects and bytes below the prefix ("0 objects" if there is none).
    g storage ls --recursive --long "gs://${BUCKET}/${prefix}/**" 2>/dev/null |
      awk '$1 ~ /^[0-9]+$/ {n += 1; bytes += $1} END {printf "%d objects, %d bytes\n", n, bytes}'
    ;;
  delete-prefix)
    # Removes the objects of ONE of two prefixes that hold no record of the replay: the
    # calibration state of M13 and the drill states of M14. No other prefix can be named:
    # the state, the inputs and the DVC data are never deleted from here.
    which="${1:?give calibration or drill}"
    case "$which" in
      calibration) prefix="${STATE_PREFIX}-calibration" ;;
      drill) prefix="$DRILL_PREFIX" ;;
      *) echo "give calibration or drill"; exit 1 ;;
    esac
    g storage rm --recursive "gs://${BUCKET}/${prefix}/"
    ;;
  delete-drill)
    g run services delete "$DRILL_SERVICE_NAME" --region "$REGION" --quiet || true
    g run jobs delete "$DRILL_JOB_NAME" --region "$REGION" --quiet || true
    ;;
  v2-copy-inputs)
    require_v2
    # Bucket to bucket, inside Cloud Storage: nothing is downloaded. Only the inputs prefix
    # of the stage-3 bucket is READ; nothing in it is changed. rsync copies what is missing
    # or different and deletes nothing, so the command can be run again.
    g storage rsync --recursive "gs://${BUCKET}/${INPUTS_PREFIX}" \
      "gs://${EXPERIMENT_BUCKET}/${V2_INPUTS_FOLDER}"
    ;;
  v2-list-inputs)
    require_v2
    # The copy of v2-s1-m0 only (data/ and artifacts/): the folder v2-s1-m1 adds has a
    # manifest of its own (v2-list-r6-chain).
    for folder in data artifacts; do
      g storage objects list "gs://${EXPERIMENT_BUCKET}/${V2_INPUTS_FOLDER}/${folder}/**" \
        --format 'csv[no-heading](name,size,md5_hash)'
    done
    ;;
  v2-check-inputs)
    require_v2
    bash "$0" v2-list-inputs |
      uv run python scripts/v2_check_inputs_copy.py --prefix "$V2_INPUTS_FOLDER"
    ;;
  v2-upload-r6-chain)
    require_v2
    # Every local file is first checked against configs/v2/r6_chain_manifest.json (the
    # script stops on a difference). Each goes to inputs/v1_r6_chain/<key> only, and
    # --no-clobber never replaces an object that exists.
    sources="$(uv run python scripts/v2_r6_chain.py sources)"
    printf '%s\n' "$sources" | while read -r file key; do
      case "$key" in
        "${V2_R6_CHAIN_FOLDER}"/*.pt) ;;
        *) echo "refusing a key outside ${V2_R6_CHAIN_FOLDER}/: '${key}'"; exit 1 ;;
      esac
      g storage cp --no-clobber "$file" "gs://${EXPERIMENT_BUCKET}/${V2_INPUTS_FOLDER}/${key}"
    done
    bash "$0" v2-check-r6-chain
    ;;
  v2-list-r6-chain)
    require_v2
    g storage objects list "gs://${EXPERIMENT_BUCKET}/${V2_INPUTS_FOLDER}/${V2_R6_CHAIN_FOLDER}/**" \
      --format 'csv[no-heading](name,size,md5_hash)'
    ;;
  v2-check-r6-chain)
    require_v2
    bash "$0" v2-list-r6-chain |
      uv run python scripts/v2_r6_chain.py check --prefix "$V2_INPUTS_FOLDER"
    ;;
  v2-upload-departments)
    require_v2
    # The local table is first checked against configs/v2/article_departments_manifest.json
    # (the script stops on a difference). It goes to inputs/v2_article_departments/ only, and
    # --no-clobber never replaces an object that exists.
    sources="$(uv run python scripts/v2_departments.py sources)"
    printf '%s\n' "$sources" | while read -r file key; do
      case "$key" in
        "${V2_DEPARTMENTS_FOLDER}"/*.parquet) ;;
        *) echo "refusing a key outside ${V2_DEPARTMENTS_FOLDER}/: '${key}'"; exit 1 ;;
      esac
      g storage cp --no-clobber "$file" "gs://${EXPERIMENT_BUCKET}/${V2_INPUTS_FOLDER}/${key}"
    done
    bash "$0" v2-check-departments
    ;;
  v2-list-departments)
    require_v2
    g storage objects list "gs://${EXPERIMENT_BUCKET}/${V2_INPUTS_FOLDER}/${V2_DEPARTMENTS_FOLDER}/**" \
      --format 'csv[no-heading](name,size,md5_hash)'
    ;;
  v2-check-departments)
    require_v2
    bash "$0" v2-list-departments |
      uv run python scripts/v2_departments.py check --prefix "$V2_INPUTS_FOLDER"
    ;;
  v2-copy-state)
    require_v2
    source_name="${1:?give the name of the state to copy (below states/)}"
    target_name="${2:?give the name of the copy (below states/)}"
    records="${3:?give the folder of the records, results/v2_s<n>_m<n>}"
    require_v2_state "${V2_STATES_FOLDER}/${source_name}"
    require_v2_state "${V2_STATES_FOLDER}/${target_name}"
    if [ "$source_name" = "$target_name" ]; then
      echo "the copy needs a name of its own"
      exit 1
    fi
    # Run it only while no job runs on the source (one job at a time per state root).
    # The copy goes into a NEW state root: a target that holds any object is refused,
    # and --no-clobber never replaces an object. Bucket to bucket: nothing is downloaded,
    # and the source is only read.
    source_objects="$(v2_state_listing "${V2_STATES_FOLDER}/${source_name}")"
    target_objects="$(v2_state_listing "${V2_STATES_FOLDER}/${target_name}")"
    if [ -z "$source_objects" ]; then
      echo "${V2_STATES_FOLDER}/${source_name} holds no object"
      exit 1
    fi
    if [ -n "$target_objects" ]; then
      echo "${V2_STATES_FOLDER}/${target_name} exists; a copy never goes into an existing state"
      exit 1
    fi
    g storage rsync --recursive --no-clobber \
      "gs://${EXPERIMENT_BUCKET}/${V2_STATES_FOLDER}/${source_name}" \
      "gs://${EXPERIMENT_BUCKET}/${V2_STATES_FOLDER}/${target_name}"
    bash "$0" v2-check-state-copy "$source_name" "$target_name" "$records"
    ;;
  v2-check-state-copy)
    require_v2
    source_name="${1:?give the name of the source (below states/)}"
    target_name="${2:?give the name of the copy (below states/)}"
    records="${3:?give the folder of the records, results/v2_s<n>_m<n>}"
    require_v2_state "${V2_STATES_FOLDER}/${source_name}"
    require_v2_state "${V2_STATES_FOLDER}/${target_name}"
    # Both listings on one stream; the script splits them by folder, compares them, and
    # only if they are the same records the copy (scripts/v2_state_copy.py).
    listing="$(v2_state_listing "${V2_STATES_FOLDER}/${source_name}")"
    listing="${listing}"$'\n'"$(v2_state_listing "${V2_STATES_FOLDER}/${target_name}")"
    printf '%s\n' "$listing" | grep -v '^$' |
      uv run python scripts/v2_state_copy.py check \
        --source "${V2_STATES_FOLDER}/${source_name}" \
        --target "${V2_STATES_FOLDER}/${target_name}" --records "$records"
    ;;
  v2-verify-state)
    require_v2
    require_v2_state "${1:-}"
    record="${2:?give the listing record of the state (results/v2_s<n>_m<n>/state_copy_<name>.csv)}"
    listing="$(v2_state_listing "$1")"
    printf '%s\n' "$listing" | grep -v '^$' |
      uv run python scripts/v2_state_copy.py verify --state "$1" --listing "$record"
    ;;
  v2-submit)
    require_v2
    digest="" machine="" threads="" minutes="" state="" milestone="" name="" part=""
    while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
      case "$1" in
        --part|--week) part="${2:-}" ;;
        --digest) digest="${2:-}" ;;
        --machine) machine="${2:-}" ;;
        --threads) threads="${2:-}" ;;
        --timeout-minutes) minutes="${2:-}" ;;
        --state) state="${2:-}" ;;
        --milestone) milestone="${2:-}" ;;
        --name) name="${2:-}" ;;
        *) echo "unknown option of v2-submit: $1"; exit 1 ;;
      esac
      shift 2
    done
    if [ "${1:-}" != "--" ] || [ "$#" -lt 2 ]; then
      echo "end the options with -- and give the container's command, e.g. -- python scripts/weekly.py ..."
      exit 1
    fi
    shift
    require_digest "$digest"
    require_v2_state "$state"
    if ! uv run python -c 'import sys
from hmrec.v2_runtime import load_v2_runtime_config
sys.exit(0 if sys.argv[1] in load_v2_runtime_config().machine_types else 1)' "$machine"; then
      echo "the machine type must be one of configs/v2/runtime.yaml, got '${machine}'"
      exit 1
    fi
    # What configs/v2/runtime.yaml says of the machine type (v2-s1-m2): how many of its jobs
    # may run at once, and its accelerator ("none 0" for a CPU machine type).
    read -r max_jobs accelerator_type accelerator_count <<< "$(uv run python -c 'import sys
from hmrec.v2_runtime import load_v2_runtime_config
machine = load_v2_runtime_config().machine_types[sys.argv[1]]
accelerator = machine.accelerator
print(machine.max_parallel_jobs, "none" if accelerator is None else accelerator.type, 0 if accelerator is None else accelerator.count)' "$machine")"
    image="${IMAGE_REPOSITORY}@${digest}"
    driver_library_path="none"
    if [ "$accelerator_type" != "none" ]; then
      # Where the host's NVIDIA driver is inside the container (configs/v2/gpu_compute.yaml,
      # driver.library_folders). The image is a plain Python image, which does not name
      # these folders as CUDA base images do; the first smoke test of v2-s1-m2 found no
      # device without them. They belong to the host, so the job spec sets them.
      driver_library_path="$(uv run python -c 'from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import get_paths
driver = load_gpu_compute_settings(get_paths().gpu_compute_config_file).driver
print(":".join(str(folder) for folder in driver.library_folders))')"
      # A GPU job ALWAYS runs the GPU image of the same commit, pushed by the image workflow
      # as <image>-gpu: a digest of the pipeline image is not found there.
      image="${IMAGE_REPOSITORY}-gpu@${digest}"
      # The weekly pipeline of the v1 configuration is the comparison of v2 and stays on
      # the CPU machine types (the user's decision 3 of 2026-12-02, v2-s1-m2).
      case " $* " in
        *" scripts/weekly.py "*) echo "the weekly pipeline runs on a CPU machine type only"; exit 1 ;;
      esac
    fi
    if ! printf '%s' "$threads" | grep -Eq '^(all|[1-9][0-9]*)$'; then
      echo "give --threads as a positive number or all"
      exit 1
    fi
    if ! printf '%s' "$minutes" | grep -Eq '^[1-9][0-9]*$' || [ "$minutes" -gt "$V2_MAX_TIMEOUT_MINUTES" ]; then
      echo "give --timeout-minutes between 1 and ${V2_MAX_TIMEOUT_MINUTES}: every v2 job has a time limit"
      exit 1
    fi
    if ! printf '%s' "$milestone" | grep -Eq '^v2-s[0-9]+-m[0-9]+$'; then
      echo "give --milestone as v2-s<n>-m<n>"
      exit 1
    fi
    if ! printf '%s' "$name" | grep -Eq '^[a-z0-9][a-z0-9-]{0,100}$'; then
      echo "give --name in a-z, 0-9 and -"
      exit 1
    fi
    folder="${state%%/*}"
    state_name="${state#*/}"
    # A part job writes only its own part's files and tables (docs/proposal.md §7.7), so part
    # jobs of OTHER parts may run beside it on the same state root. --part is accepted only for
    # these commands, each naming its part exactly once:
    #   a week of the recall search (v2-s2-m0)     scripts/v2_search_generate.py --folds <week> --scratch-state ...
    #   a week of the search of R6 (v2-s2-m1)      scripts/v2_r6_measure.py --folds <week>
    #   an option of the search of R6 (v2-s2-m1)   scripts/v2_r6_train.py --option <option>
    #                                              scripts/v2_r6_update.py --option <option>
    #   a week of part D (v2-s2-m1)                scripts/v2_r6_part_d.py --stage generate --folds <week> --search-state ...
    #   a week of the search of R12 (v2-s2-m2)     scripts/v2_r12_measure.py --folds <week>
    #   an option of the search of R12 (v2-s2-m2)  scripts/v2_r12_train.py --option <option>
    #                                              scripts/v2_r12_update.py --option <option>
    #   a week of R12's part D (v2-s2-m2)          scripts/v2_r12_part_d.py --folds <week> --search-state ...
    #   the speed of R12 on one device (v2-s2-m2)  scripts/v2_r12_timing.py --key <key>
    #   a chain of part C (v2-s2-m3)               scripts/v2_frozen_chain.py --chain <chain>
    #   a week of part C (v2-s2-m3)                scripts/v2_frozen_week.py --folds <week>
    #   a week of part A at the ceiling (v2-s2-m3) scripts/v2_ceiling_week.py --folds <week>
    #   R12's chain of stage 3 (v2-s3-m0)          scripts/v2_prerank_chain.py --chain <chain>
    #   a week of stage 3 (v2-s3-m0)               scripts/v2_prerank_week.py --weeks <week>
    #   a timed arm of stage 3 (v2-s3-m0)          scripts/v2_prerank_lgb_timing.py --arm <arm>
    #                                              scripts/v2_prerank_cold_timing.py --arm <arm>
    #   a run of the search of stage 3 (v2-s3-m1)  scripts/v2_prerank_search.py --run <run>
    #   a run of the lock of stage 3 (v2-s3-m2)    scripts/v2_prerank_panels.py --run <run>
    #   a part of the search of stage 4 (v2-s4-m1) scripts/v2_rank_search.py --run <part>
    #   a part of phase A of DCNv2 (v2-s4-m2)      scripts/v2_rank_dcn.py --run <part>
    #   a part of phase B of DCNv2 (v2-s4-m2)      scripts/v2_rank_dcn_search.py --run <part>
    #   a part of the lock of stage 4 (v2-s4-m3)   scripts/v2_rank_final.py --run <part>
    #   a part of stage 5's path (v2-s5-m0)        scripts/v2_final_test.py --run <part>
    #   the one evaluation of T1-T4 (v2-s5-m1)     scripts/v2_final_eval.py --run <part>
    #   a part of the Kaggle week (v2-s5-m2)       scripts/v2_kaggle.py --run <part>
    #   a part of the depth follow-up (v2-s5-m3)   scripts/v2_depth.py --run <part>
    #   a part of R12's repeats on V4 (v2-s6-m3)   scripts/v2_r12_repeats.py --run <part>
    part_label=""
    if [ -n "$part" ]; then
      if ! printf '%s' "$part" | grep -Eq '^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$'; then
        echo "give --part as a week (D1) or an option name (a-z, 0-9, _ and -)"
        exit 1
      fi
      case " $* " in
        *" scripts/v2_search_generate.py --folds ${part} --scratch-state "*) ;;
        *" scripts/v2_r6_measure.py --folds ${part} ") ;;
        *" scripts/v2_r6_train.py --option ${part} ") ;;
        *" scripts/v2_r6_update.py --option ${part} ") ;;
        *" scripts/v2_r6_part_d.py --stage generate --folds ${part} --search-state "*) ;;
        *" scripts/v2_r12_measure.py --folds ${part} ") ;;
        *" scripts/v2_r12_train.py --option ${part} ") ;;
        *" scripts/v2_r12_update.py --option ${part} ") ;;
        *" scripts/v2_r12_part_d.py --folds ${part} --search-state "*) ;;
        *" scripts/v2_r12_timing.py --key ${part} ") ;;
        *" scripts/v2_frozen_chain.py --chain ${part} ") ;;
        *" scripts/v2_frozen_week.py --folds ${part} ") ;;
        *" scripts/v2_ceiling_week.py --folds ${part} ") ;;
        *" scripts/v2_prerank_chain.py --chain ${part} ") ;;
        *" scripts/v2_prerank_week.py --weeks ${part} ") ;;
        *" scripts/v2_prerank_lgb_timing.py --arm ${part} ") ;;
        *" scripts/v2_prerank_cold_timing.py --arm ${part} ") ;;
        *" scripts/v2_prerank_search.py --run ${part} ") ;;
        *" scripts/v2_prerank_panels.py --run ${part} ") ;;
        *" scripts/v2_rank_chain.py --part ${part} ") ;;
        *" scripts/v2_rank_week.py --part ${part} ") ;;
        *" scripts/v2_rank_prerank.py --part ${part} ") ;;
        *" scripts/v2_rank_wide.py --part ${part} ") ;;
        *" scripts/v2_rank_labels.py --part ${part} ") ;;
        *" scripts/v2_rank_timing.py --part ${part} ") ;;
        *" scripts/v2_rank_search.py --run ${part} ") ;;
        *" scripts/v2_rank_dcn.py --run ${part} ") ;;
        *" scripts/v2_rank_dcn_search.py --run ${part} ") ;;
        *" scripts/v2_rank_final.py --run ${part} ") ;;
        *" scripts/v2_final_test.py --run ${part} ") ;;
        *" scripts/v2_final_eval.py --run ${part} ") ;;
        *" scripts/v2_kaggle.py --run ${part} ") ;;
        *" scripts/v2_depth.py --run ${part} ") ;;
        *" scripts/v2_r12_repeats.py --run ${part} ") ;;
        *) echo "--part is for a part job whose command names the part once: v2_search_generate.py --folds ${part} --scratch-state ..., v2_r6_measure.py or v2_r12_measure.py --folds ${part}, v2_r6_train.py, v2_r6_update.py, v2_r12_train.py or v2_r12_update.py --option ${part}, v2_r6_part_d.py --stage generate --folds ${part} --search-state ..., v2_r12_part_d.py --folds ${part} --search-state ..., v2_r12_timing.py --key ${part}, v2_frozen_chain.py --chain ${part}, v2_frozen_week.py --folds ${part}, v2_ceiling_week.py --folds ${part}, v2_prerank_chain.py --chain ${part}, v2_prerank_week.py --weeks ${part}, v2_prerank_lgb_timing.py or v2_prerank_cold_timing.py --arm ${part}, v2_prerank_search.py or v2_prerank_panels.py --run ${part}, v2_rank_{chain,week,prerank,wide,labels,timing}.py --part ${part}, v2_rank_search.py, v2_rank_dcn.py, v2_rank_dcn_search.py, v2_rank_final.py, v2_final_test.py, v2_final_eval.py, v2_kaggle.py, v2_depth.py or v2_r12_repeats.py --run ${part}"; exit 1 ;;
      esac
      part_label="$(printf '%s' "$part" | tr 'A-Z' 'a-z')"
    fi
    # The job's own key (v2-s1-m2): the v2 batch entry points run their work once per key,
    # so a container that Vertex AI starts again after the work ended exits at once
    # (hmrec.job_once; the first smoke test ran five times).
    job_key="${name}-$(date -u +%Y%m%dt%H%M%Sz)-$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')"
    # One job at a time per state root, so that the ticks of one state run in order;
    # except part jobs (--part) of different parts, which write only their own part's files
    # and tables (docs/proposal.md §7.7). A week job of v2-s2-m0 carries the label "week".
    running="$(g ai custom-jobs list --region "$REGION" \
      --filter "labels.state=${state_name} AND labels.folder=${folder} AND (state=JOB_STATE_QUEUED OR state=JOB_STATE_PENDING OR state=JOB_STATE_RUNNING)" \
      --format 'value(name.basename(),labels.part,labels.week)' 2>/dev/null || true)"
    if [ -n "$running" ]; then
      if [ -z "$part_label" ]; then
        echo "a job of the state ${state} has not ended: ${running}. One job at a time per state."
        exit 1
      fi
      while read -r running_job running_part running_week; do
        running_part="${running_part:-$running_week}"
        if [ -z "$running_part" ] || [ "$running_part" = "$part_label" ]; then
          echo "a job of the state ${state} has not ended: ${running_job}. Only part jobs of other parts run beside a part job."
          exit 1
        fi
      done <<< "$running"
    fi
    # One run per state (v2-s6-m2): no job on a state while a pipeline run of it has not ended
    # or a schedule of it can still fire (docs/mlops_v2.md §6.6).
    require_v2_pipeline
    require_no_v2_run_of_state "$state_name" "$folder"
    # Jobs of different states may run side by side up to the region's quota of the machine
    # type (max_parallel_jobs of configs/v2/runtime.yaml; the user's decision 2, v2-s1-m2).
    running_of_type="$(g ai custom-jobs list --region "$REGION" \
      --filter "labels.machine=${machine} AND (state=JOB_STATE_QUEUED OR state=JOB_STATE_PENDING OR state=JOB_STATE_RUNNING)" \
      --format 'value(name)' 2>/dev/null | grep -c . || true)"
    if [ "$running_of_type" -ge "$max_jobs" ]; then
      echo "${running_of_type} jobs of ${machine} have not ended; at most ${max_jobs} run at once (configs/v2/runtime.yaml)"
      exit 1
    fi
    # An alert line of a job on a DRILL state says that it is a drill's (v2-s6-m4). A run's tasks
    # get the same note from their spec (orchestration/drills.py).
    alert_note=""
    if is_v2_drill_state "$state"; then
      alert_note="$(uv run python scripts/v2_drill.py note "$state")"
    fi
    config_file="$(mktemp)"
    # The job: ONE machine of the named type, the pipeline image from its digest, the
    # container's command, and the environment of a v2 process (docs/proposal.md §7):
    # the roots below the v2 bucket, the image digest, the machine type, the threads.
    # scheduling: the time limit; no retry and no restart, so a job that stopped is
    # looked at before anything runs again; STANDARD machines, never Spot (decision D8).
    # serviceAccount: the runtime account of v2 jobs, ALWAYS (without it a job would run
    # as the Vertex AI Custom Code Service Agent, which reaches every bucket).
    # HMREC_V2_JOB_KEY: the job's own key (hmrec.job_once).
    # HMREC_V2_MILESTONE: the job's milestone (v2-s5-m0): the gate of stage 5's evaluation
    # opens a T week only in a job of the milestone that may (hmrec.final_test.gate).
    # A GPU job (v2-s1-m2): its accelerator in machineSpec, HMREC_V2_DEVICE=cuda,
    # CUBLAS_WORKSPACE_CONFIG, which torch requires for its deterministic algorithms on
    # CUDA (the R6 fine-tune switches them on, hmrec.recall.twotower.fine_tune_runtime),
    # and the host driver: its library folders on LD_LIBRARY_PATH, and the two variables
    # by which the NVIDIA container runtime gives a container the GPUs and the driver's
    # compute and utility (nvidia-smi) libraries.
    python3 -c 'import json, sys
image, machine, threads, seconds, account, inputs, state, digest, accelerator, count, job_key, driver_library_path, milestone, note = sys.argv[1:15]
command = sys.argv[15:]
environment = {
    "HMREC_PIPELINE_INPUTS_ROOT": inputs,
    "HMREC_PIPELINE_STATE_ROOT": state,
    "HMREC_IMAGE_DIGEST": digest,
    "HMREC_V2_MACHINE_TYPE": machine,
    "HMREC_V2_THREADS": threads,
    "HMREC_V2_JOB_KEY": job_key,
    "HMREC_V2_MILESTONE": milestone,
}
if note:
    environment["HMREC_ALERT_NOTE"] = note
machine_spec = {"machineType": machine}
if accelerator != "none":
    machine_spec.update({"acceleratorType": accelerator, "acceleratorCount": int(count)})
    environment.update({
        "HMREC_V2_DEVICE": "cuda",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "LD_LIBRARY_PATH": driver_library_path,
        "NVIDIA_VISIBLE_DEVICES": "all",
        "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
    })
spec = {
    "workerPoolSpecs": [{
        "machineSpec": machine_spec,
        "replicaCount": 1,
        "containerSpec": {
            "imageUri": image,
            "command": command[:1],
            "args": command[1:],
            "env": [{"name": key, "value": value} for key, value in environment.items()],
        },
    }],
    "scheduling": {
        "timeout": seconds + "s",
        "restartJobOnWorkerRestart": False,
        "disableRetries": True,
        "strategy": "STANDARD",
    },
    "serviceAccount": account,
}
print(json.dumps(spec, indent=2))' \
      "$image" "$machine" "$threads" "$((minutes * 60))" \
      "$V2_RUNTIME_SA" "${V2_MOUNT}/${V2_INPUTS_FOLDER}" "${V2_MOUNT}/${state}" "$digest" \
      "$accelerator_type" "$accelerator_count" "$job_key" "$driver_library_path" "$milestone" "$alert_note" "$@" > "$config_file"
    g ai custom-jobs create --region "$REGION" --display-name "$name" \
      --config "$config_file" --service-account "$V2_RUNTIME_SA" \
      --labels "milestone=${milestone},state=${state_name},folder=${folder},machine=${machine},threads=${threads}${part_label:+,part=${part_label}}" \
      --format 'value(name)'
    rm "$config_file"
    ;;
  v2-describe)
    require_v2
    job="${1:?give the job (its id or resource name)}"
    if [ "${2:-}" = "json" ]; then
      g ai custom-jobs describe "$(v2_job_id "$job")" --region "$REGION" --format json
    else
      g ai custom-jobs describe "$(v2_job_id "$job")" --region "$REGION" \
        --format 'yaml(name.basename(),displayName,state,createTime,startTime,endTime,labels,jobSpec.workerPoolSpecs[0].machineSpec.machineType,jobSpec.scheduling,error)'
    fi
    ;;
  v2-wait)
    require_v2
    job="$(v2_job_id "${1:?give the job (its id or resource name)}")"
    while true; do
      job_state="$(g ai custom-jobs describe "$job" --region "$REGION" --format 'value(state)')"
      case " ${V2_ENDED_STATES} " in
        *" ${job_state} "*) break ;;
      esac
      sleep 60
    done
    g ai custom-jobs describe "$job" --region "$REGION" \
      --format 'value(name.basename(),state,createTime,startTime,endTime)'
    ;;
  v2-list)
    require_v2
    filter="labels.milestone:*"
    if [ -n "${1:-}" ]; then
      filter="labels.milestone=${1}"
    fi
    g ai custom-jobs list --region "$REGION" --filter "$filter" \
      --format 'table(name.basename():label=JOB,displayName,state,labels.machine,labels.threads,labels.state,createTime,startTime,endTime)'
    ;;
  v2-cancel)
    require_v2
    g ai custom-jobs cancel "$(v2_job_id "${1:?give the job (its id or resource name)}")" --region "$REGION"
    ;;
  v2-logs)
    # require_v2_pipeline reads the project's number for the mask (v2-s6-m1: a task's log
    # named the number, and gcloud's own lines on standard error name the project).
    require_v2_pipeline
    job="$(v2_job_id "${1:?give the job (its id or resource name)}")"
    # A custom job logs to the resource type ml_job, labelled with the job's id.
    filter="resource.type=\"ml_job\" AND resource.labels.job_id=\"${job}\""
    if [ -n "${2:-}" ]; then
      filter="${filter} AND \"${2}\""
    fi
    # Both streams through the mask, like the pipeline commands' answers.
    g logging read "$filter" --freshness 30d --order asc --limit 5000 \
      --format 'value(timestamp,textPayload,jsonPayload.message)' 2>&1 | v2_mask
    ;;
  v2-bucket-size)
    require_v2
    for folder in "$V2_INPUTS_FOLDER" "$V2_STATES_FOLDER" "$V2_SCRATCH_FOLDER"; do
      g storage du --summarize "gs://${EXPERIMENT_BUCKET}/${folder}" || true
    done
    ;;
  v2-state-list)
    require_v2
    require_v2_state "${1:-}"
    # Every object of a state, as CSV: its path relative to the state and its size in bytes.
    # Read-only; what a deletion of a scratch state lists before it runs (v2-s6-m1, the trial's
    # states). The bucket's name is cut from every line.
    echo "object,bytes"
    g storage ls --recursive --long "gs://${EXPERIMENT_BUCKET}/${1}/**" 2>/dev/null |
      awk -v prefix="gs://${EXPERIMENT_BUCKET}/${1}/" '$1 ~ /^[0-9]+$/ {
        name = $NF; sub(prefix, "", name); printf "%s,%d\n", name, $1 }' | sort
    ;;
  v2-state-objects)
    # name, size, md5 and crc32c of every object of a state: what a comparison of two states reads.
    require_v2
    require_v2_state "${1:-}"
    v2_state_listing "$1"
    ;;
  v2-drill-copy)
    # v2-s6-m4: the copied states of one drill (its milestone's config, copies), bucket to bucket.
    # A source is only read. A target must be empty, is a drill state, and gets no object that its
    # rule leaves out; no object is replaced. Each copy is then compared with what its rule says,
    # file by file, and recorded (drill_copy_<state>.csv in the milestone's folder of results/).
    # Nothing is copied before every copy of the drill passed its check: gcloud's own dry run is
    # compared with the rule (does gcloud read the pattern as this repository does?), and every
    # object left out must have its sha256 in the source's downloaded records. The word "check"
    # makes the check alone: it writes nothing.
    require_v2
    drill="${1:?give the drill, e.g. 3}"
    number="${2:?give which of the three names of the drill it takes: 1, 2 or 3}"
    mode="${3:-copy}"
    case "$mode" in copy | check) ;; *) echo "the third word is check, or nothing"; exit 1 ;; esac
    copies="$(uv run python scripts/v2_drill.py copies "$drill" "$number")"
    if [ -z "$copies" ]; then
      echo "drill ${drill} copies no state"
      exit 0
    fi
    while IFS=$'\t' read -r source target pattern <&3; do
      require_v2_state "$source"
      require_v2_drill_state "$target"
      if [ -n "$(v2_state_listing "$target")" ]; then
        echo "${target} exists; a copy never goes into an existing state"
        exit 1
      fi
    done 3<<< "$copies"
    workdir="$(mktemp -d)"
    trap 'rm -rf "$workdir"' EXIT
    # gcloud names the temporary listing of an rsync after its SOURCE alone, so two copies of one
    # source at the same time would use one file and could copy the wrong objects. A folder of its
    # own for each command keeps them apart.
    mkdir "${workdir}/rsync"
    export CLOUDSDK_STORAGE_RSYNC_FILES_DIRECTORY="${workdir}/rsync"
    # Every copy of the drill is checked before the first object is copied; "check" ends there.
    for pass in check copy; do
      [ "$pass" = "check" ] || [ "$mode" = "copy" ] || continue
      while IFS=$'\t' read -r source target pattern <&3; do
        v2_state_listing "$source" > "${workdir}/source.csv"
        if [ ! -s "${workdir}/source.csv" ]; then
          echo "${source} holds no object yet"
          [ "$mode" = "check" ] && continue
          exit 1
        fi
        flags=(--recursive --no-clobber)
        if [ -n "$pattern" ]; then
          flags+=(--exclude "$pattern")
        fi
        from="gs://${EXPERIMENT_BUCKET}/${source}" to="gs://${EXPERIMENT_BUCKET}/${target}"
        if [ "$pass" = "check" ]; then
          if ! v2_read_again v2_dry_run_once "${workdir}/dry_run.txt" "${flags[@]}" "$from" "$to"; then
            echo "the dry run of ${target} failed; its last lines:"
            tail -5 "${workdir}/dry_run.txt" |
              sed -E -e "s/${EXPERIMENT_BUCKET}/<v2 bucket>/g" -e "s/${PROJECT_ID}/<project>/g"
            exit 1
          fi
          # "Would copy <source url>#<generation> to <target url>": the key without the generation.
          sed -n "s|^Would copy ${from}/\\(.*\\) to ${to}/.*|\\1|p" "${workdir}/dry_run.txt" |
            sed -E 's/#[0-9]+$//' > "${workdir}/keys.txt"
          uv run python scripts/v2_drill.py rule-check "$drill" "$target" \
            --source-listing "${workdir}/source.csv" --keys "${workdir}/keys.txt"
          continue
        fi
        # A copy that a network error ends early is made again: --no-clobber leaves every object
        # that is there as it is, so it goes on with the missing ones. Then all are compared.
        v2_read_again v2_limited "$V2_COPY_LIMIT_SECONDS" g storage rsync "${flags[@]}" "$from" "$to"
        v2_state_listing "$target" > "${workdir}/target.csv"
        uv run python scripts/v2_drill.py check-copy "$drill" "$target" \
          --source-listing "${workdir}/source.csv" --target-listing "${workdir}/target.csv"
      done 3<<< "$copies"
    done
    ;;
  v2-drill-put)
    # v2-s6-m4: write the files below a folder of this machine into a drill state, each to the same
    # key, each ONCE (--if-generation-match=0: refused if the object exists). The folder is
    # outside the repository. Then every written object is compared with its file and recorded.
    # A refusal or a network error does not end the command: the comparison decides. So after an
    # interruption it is simply run again; what is there and the same stays, and nothing is replaced.
    require_v2
    require_v2_drill_state "${1:-}"
    folder="$(v2_outside_folder "${2:-}")"
    files="$(cd "$folder" && find . -type f | sed 's|^\./||' | sort)"
    if [ -z "$files" ]; then
      echo "the folder holds no file"
      exit 1
    fi
    while IFS= read -r key <&3; do
      bytes="$(wc -c <"${folder}/${key}")"
      v2_write_once $((V2_UPLOAD_LIMIT_SECONDS + bytes / V2_UPLOAD_BYTES_A_SECOND)) \
        "${folder}/${key}" "gs://${EXPERIMENT_BUCKET}/${1}/${key}" ||
        echo "not written by this call: ${key}"
    done 3<<< "$files"
    v2_state_listing "$1" | uv run python scripts/v2_drill.py written "$1" --folder "$folder"
    ;;
  v2-drill-object)
    # v2-s6-m4, drill 9b; v2-s6-m5, drill 10: one object of a frozen state copied to one key of a
    # drill state, ONCE. A kept checkpoint stands where the week's update should be (9b: the one the
    # scan's rule chose; 10: the update's parent). It can be run again after a network error, like
    # v2-drill-put.
    require_v2
    object="${1:?give the object to copy, states/<state>/<key>}"
    require_v2_drill_state "${2:-}"
    key="${3:?give the key inside the drill state}"
    source_state="$(printf '%s' "$object" | cut -d/ -f1-2)"
    require_v2_state "$source_state"
    v2_write_once "$V2_LISTING_LIMIT_SECONDS" "gs://${EXPERIMENT_BUCKET}/${object}" \
      "gs://${EXPERIMENT_BUCKET}/${2}/${key}" || echo "not written by this call: ${key}"
    workdir="$(mktemp -d)"
    trap 'rm -rf "$workdir"' EXIT
    v2_state_listing "$source_state" > "${workdir}/source.csv"
    v2_state_listing "$2" > "${workdir}/target.csv"
    uv run python scripts/v2_drill.py object "$2" --key "$key" --object "$object" \
      --source-listing "${workdir}/source.csv" --target-listing "${workdir}/target.csv"
    ;;
  v2-drill-fetch)
    # v2-s6-m4: one object of a stage-6 state to <folder>/<state name>/<key>, outside the
    # repository (drill 3 doctors one Top-12 part). A file that exists is never replaced.
    require_v2
    require_v2_state "${1:-}"
    key="${2:?give the key inside the state}"
    folder="$(v2_outside_folder "${3:-}")"
    target="${folder}/${1#*/}/${key}"
    if [ -e "$target" ]; then
      echo "the file exists; nothing is replaced"
      exit 1
    fi
    mkdir -p "$(dirname "$target")"
    g storage cp "gs://${EXPERIMENT_BUCKET}/${1}/${key}" "$target" 2>&1 |
      sed -E -e "s/${EXPERIMENT_BUCKET}/<v2 bucket>/g"
    ;;
  v2-state-times)
    require_v2
    require_v2_state "${1:-}"
    # Like v2-state-list, with the time each object was written (UTC): a step's rate at full size
    # is derived from it after a run (v2-s6-m3: the folders c3-samples moved in m2). Read-only.
    echo "object,bytes,written_at_utc"
    g storage ls --recursive --long "gs://${EXPERIMENT_BUCKET}/${1}/**" 2>/dev/null |
      awk -v prefix="gs://${EXPERIMENT_BUCKET}/${1}/" '$1 ~ /^[0-9]+$/ {
        name = $NF; sub(prefix, "", name); printf "%s,%d,%s\n", name, $1, $2 }' | sort
    ;;
  v2-state-size)
    require_v2
    require_v2_state "${1:-}"
    g storage ls --recursive --long "gs://${EXPERIMENT_BUCKET}/${1}/**" 2>/dev/null |
      awk '$1 ~ /^[0-9]+$/ {n += 1; bytes += $1} END {printf "%d objects, %d bytes\n", n, bytes}'
    ;;
  v2-download-records)
    require_v2
    require_v2_state "${1:-}"
    # Only what is small: JSON records and CSV tables, as for the state of stage 3.
    # The folder submission/ (v2-s5-m2's two Kaggle files, CSVs of 1,371,980 rows) is never
    # downloaded: the user's rule is that the two files never enter the repository, and this
    # command writes into its artifacts/. Their records are the tables of results/.
    # A drill's failed tries are its evidence, so they are downloaded for a drill state only.
    failed='|.*/\.failed/.*'
    if is_v2_drill_state "$1"; then failed=""; fi
    target="artifacts/v2_cloud/${1}"
    mkdir -p "$target"
    g storage rsync --recursive \
      --exclude '.*\.parquet$|.*\.npy$|.*\.pt$|.*\.bin$|.*\.txt$|.*\.log$|.*/\.staging/.*|^\.volume-check/.*|^submission/.*'"$failed" \
      "gs://${EXPERIMENT_BUCKET}/${1}" "$target"
    echo "records of ${1} are in ${target}"
    ;;
  v2-create-service)
    # The service of v2 from its image's digest (docs/mlops_v2.md §11); `run deploy` creates
    # it, or changes it if it exists. The image is the image workflow's <image>-serving-v2.
    require_v2
    require_digest "${1:-}"
    v2_service_flags "${IMAGE_REPOSITORY}-serving-v2@${1}" "$V2_SERVICE_PIPELINE_STATE" \
      "$SERVICE_MAX_INSTANCES"
    g run deploy "$V2_SERVICE_NAME" "${V2_SERVICE_FLAGS[@]}" 2>&1 | sed -E \
      -e "s/${EXPERIMENT_BUCKET}/<v2 bucket>/g" -e "s/${PROJECT_ID}/<project>/g"
    ;;
  v2-create-drill-service)
    # v2-s6-m4: the drill service, or the same service on another drill state (a new revision).
    # ONE instance, so that a series of questions sees one pointer at a time (drill 5).
    require_v2
    require_digest "${1:-}"
    require_v2_drill_state "${2:-}"
    note="$(uv run python scripts/v2_drill.py note "$2")"
    v2_service_flags "${IMAGE_REPOSITORY}-serving-v2@${1}" "$2" 1 "$note"
    g run deploy "$V2_DRILL_SERVICE_NAME" "${V2_SERVICE_FLAGS[@]}" 2>&1 | sed -E \
      -e "s/${EXPERIMENT_BUCKET}/<v2 bucket>/g" -e "s/${PROJECT_ID}/<project>/g"
    ;;
  v2-service-url)
    v2_service_address | sed -E -e "s/${PROJECT_ID}/<project>/g"
    ;;
  v2-call)
    path="${1:?give a path of the service of v2, e.g. /v2/health}"
    url="$(v2_service_address)"
    # An identity token of the operator for this one service, on curl's standard input.
    printf 'header = "Authorization: Bearer %s"\n' "$(g auth print-identity-token --audiences "$url" 2>/dev/null)" |
      curl --silent --show-error --config - "${url}${path}"
    echo
    ;;
  v2-ask)
    # A series of questions to one service (v2_ask_service): the check of its answers
    # (scripts/v2_service_check.py) starts this command once and writes a path a line.
    service="$(v2_named_service "${1:-}")"
    v2_ask_service "$service"
    ;;
  v2-service-logs)
    service="$(v2_named_service "${2:-pipeline}")"
    filter="resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"${service}\""
    if [ -n "${1:-}" ]; then
      filter="${filter} AND \"${1}\""
    fi
    require_v2_pipeline
    g logging read "$filter" --freshness 7d --order asc --limit 2000 \
      --format 'value(timestamp,jsonPayload,textPayload)' 2>&1 | v2_mask
    ;;
  v2-bucket-listings)
    # Read-only (v2-s6-m4, the list of the bucket's states): the objects of every state below
    # states/ and scratch/ and of every other top folder, one file each, ten listings at a time
    # (`v2-bucket-size` sums whole folders and took over 6 minutes on 2026-12-23). folders.txt holds
    # every folder the bucket has, so a state that nobody described shows. A listing that failed
    # leaves no file, and the command says so.
    require_v2
    folder="$(v2_outside_folder "${1:-}")"
    # scratch/ may be empty, which gcloud answers with an error; the other two never are.
    for parent in "" "${V2_STATES_FOLDER}/" "${V2_SCRATCH_FOLDER}/"; do
      g storage ls "gs://${EXPERIMENT_BUCKET}/${parent}" 2>/dev/null ||
        [ "$parent" = "${V2_SCRATCH_FOLDER}/" ]
    done | sed -nE 's#^gs://[^/]+/(.+)/$#\1#p' |
      grep -Evx "${V2_STATES_FOLDER}|${V2_SCRATCH_FOLDER}" | sort -u >"${folder}/folders.txt"
    [ -s "${folder}/folders.txt" ] || { echo "the bucket's folders could not be read"; exit 1; }
    while IFS= read -r name; do
      while [ "$(jobs -rp | wc -l)" -ge 10 ]; do sleep 0.2; done
      listing="${folder}/${name//\//_}.csv"
      (v2_state_listing "$name" >"${listing}.part" && mv "${listing}.part" "$listing") &
    done <"${folder}/folders.txt"
    wait
    missing="$(while IFS= read -r name; do
      [ -e "${folder}/${name//\//_}.csv" ] || echo "$name"
    done <"${folder}/folders.txt")"
    if [ -n "$missing" ]; then
      echo "not listed: $(echo $missing)"
      exit 1
    fi
    echo "$(wc -l <"${folder}/folders.txt" | tr -d ' ') folders listed"
    ;;
  v2-cloud-resources)
    # Read-only (v2-s6-m4): what exists beside the bucket and the images, a CSV row each: the
    # services and jobs of Cloud Run by their role, v1's scheduler job, the alert policies, the
    # schedules of the pipelines, the BigQuery tables. Masked; nothing is changed.
    require_v2_pipeline
    workdir="$(mktemp -d)"
    trap 'rm -rf "$workdir"' EXIT
    g run services list --region "$REGION" --format json >"${workdir}/services" 2>/dev/null
    g run jobs list --region "$REGION" --format json >"${workdir}/jobs" 2>/dev/null
    g scheduler jobs list --location "$REGION" --format json >"${workdir}/scheduler" 2>/dev/null
    v2_rest GET "https://monitoring.googleapis.com/v3/projects/${PROJECT_ID}/alertPolicies?pageSize=100" >"${workdir}/policies"
    v2_rest GET schedules >"${workdir}/schedules"
    v2_rest GET "https://bigquery.googleapis.com/bigquery/v2/projects/${PROJECT_ID}/datasets/${BQ_DATASET}/tables?maxResults=200" >"${workdir}/tables"
    V1_SERVICE="$SERVICE_NAME" V2_SERVICE="$V2_SERVICE_NAME" \
      V2_DRILL_SERVICE="$V2_DRILL_SERVICE_NAME" V1_JOB="$JOB_NAME" \
      uv run --quiet python scripts/v2_stage6_close.py resource-rows "$workdir" | v2_mask
    ;;
  v2-bucket-policy)
    # Read-only (v2-s7-m0): the soft delete of the v2 bucket is the clean-up's way back. Which rights
    # the operator holds on the bucket is a question that Cloud Storage answers to everybody about
    # themselves (testIamPermissions). Reading the bucket's own settings needs storage.buckets.get,
    # which the operator's role does not hold: then it says where the owner's command is, and nothing
    # is asked that would be refused.
    require_v2_pipeline
    storage_url="https://storage.googleapis.com/storage/v1/b/${EXPERIMENT_BUCKET}"
    held="$(v2_rest GET "${storage_url}/iam/testPermissions?permissions=storage.buckets.get&permissions=storage.objects.list&permissions=storage.objects.get&permissions=storage.objects.delete&permissions=storage.objects.create&permissions=storage.objects.restore" |
      python3 -c 'import json, sys
print(" ".join(sorted(json.load(sys.stdin).get("permissions", []))))')"
    echo "of the six rights that the clean-up asks about, the operator holds: ${held}"
    case " ${held} " in
      *" storage.buckets.get "*)
        v2_rest GET "${storage_url}?fields=softDeletePolicy,versioning" | v2_mask
        ;;
      *)
        echo "it may not read the bucket's settings (storage.buckets.get)."
        echo "The owner's read-only command for them is in infra/README.md, \"The clean-up of v2-s7-m0\"."
        ;;
    esac
    ;;
  v2-bucket-loose)
    # Read-only (v2-s7-m0): v2-bucket-listings names folders. This asks for what lies beside them: the
    # objects directly at the bucket's root, in states/ or in scratch/, also a folder's own marker
    # (an object whose name is the folder's). One CSV line each: name, size, md5, crc32c.
    require_v2_pipeline
    for parent in "" "${V2_STATES_FOLDER}/" "${V2_SCRATCH_FOLDER}/"; do
      v2_rest GET "https://storage.googleapis.com/storage/v1/b/${EXPERIMENT_BUCKET}/o?delimiter=/&maxResults=1000&prefix=${parent}&fields=items(name,size,md5Hash,crc32c),nextPageToken" |
        python3 -c 'import csv, json, sys
answer = json.load(sys.stdin)
if "nextPageToken" in answer:
    sys.exit("more than one page of loose objects: this command reads one")
writer = csv.writer(sys.stdout, lineterminator="\n")
for item in answer.get("items", []):
    writer.writerow([item["name"], item["size"], item.get("md5Hash", ""), item["crc32c"]])'
    done
    ;;
  v2-soft-deleted)
    # Read-only (v2-s7-m0): the soft-deleted versions below a folder, or of one key, oldest
    # generation first within a name: an object that was deleted, and each version that a later write
    # replaced. The two times are Cloud Storage's own: when it was deleted, and when it goes for good.
    require_v2_pipeline
    prefix="${1:?give a folder or a key below the v2 bucket}"
    if ! printf '%s' "$prefix" | grep -Eq '^[A-Za-z0-9_][A-Za-z0-9_./=-]*$'; then
      echo "a folder or a key below the v2 bucket (letters, digits, _ . / = -)"
      exit 1
    fi
    echo "key,bytes,crc32c,generation,deleted_at_utc,restorable_until_utc"
    page_token=""
    while true; do
      page="$(v2_rest GET "https://storage.googleapis.com/storage/v1/b/${EXPERIMENT_BUCKET}/o" --get \
        --data-urlencode "softDeleted=true" --data-urlencode "maxResults=1000" \
        --data-urlencode "prefix=${prefix}" ${page_token:+--data-urlencode "pageToken=${page_token}"} \
        --data-urlencode "fields=items(name,size,crc32c,generation,softDeleteTime,hardDeleteTime),nextPageToken")"
      printf '%s\n' "$page" | python3 -c 'import csv, json, sys
writer = csv.writer(sys.stdout, lineterminator="\n")
for item in json.load(sys.stdin).get("items", []):
    writer.writerow([item["name"], item["size"], item["crc32c"], item["generation"],
                     item["softDeleteTime"], item["hardDeleteTime"]])' | v2_mask
      page_token="$(printf '%s\n' "$page" | python3 -c 'import json, sys; print(json.load(sys.stdin).get("nextPageToken", ""))')"
      [ -n "$page_token" ] || break
    done
    ;;
  v2-bq-table-sources)
    # Read-only (v2-s7-m0): the keys below the v2 bucket that each external table reads. A table
    # whose file is deleted answers with an error only, so it goes with the file.
    require_v2_pipeline
    tables_url="https://bigquery.googleapis.com/bigquery/v2/projects/${PROJECT_ID}/datasets/${BQ_DATASET}/tables"
    echo "table,key"
    v2_rest GET "${tables_url}?maxResults=200" | python3 -c 'import json, sys
for table in json.load(sys.stdin).get("tables", []):
    print(table["tableReference"]["tableId"])' | while IFS= read -r table; do
      v2_rest GET "${tables_url}/${table}" </dev/null | V2_BUCKET="$EXPERIMENT_BUCKET" python3 -c 'import json, os, sys
table = json.load(sys.stdin)
root = "gs:" + "//" + os.environ["V2_BUCKET"] + "/"
for uri in table.get("externalDataConfiguration", {}).get("sourceUris", ["not an external table"]):
    # A key of another bucket would keep its address, which the mask hides: it shows as "outside".
    print(table["tableReference"]["tableId"] + "," + (uri[len(root):] if uri.startswith(root) else "outside the v2 bucket"))'
    done
    ;;
  v2-idle-resources)
    # Read-only (v2-s7-m0): what could cost while nothing runs and is on no other list. The images
    # that every revision of a service names (an old revision keeps its image's address), the size
    # the registry bills, and one line for each kind of resource: how many there are, or the
    # permission that the operator lacks. A refusal's own text is never printed: it holds the
    # account's address, and the project's name in a form that no mask knows.
    require_v2_pipeline
    workdir="$(mktemp -d)"
    trap 'rm -rf "$workdir"' EXIT
    echo "== the revisions of the Cloud Run services: service, revision, created, image digest"
    g run revisions list --region "$REGION" --format json 2>/dev/null | V1_SERVICE="$SERVICE_NAME" \
      V2_SERVICE="$V2_SERVICE_NAME" V2_DRILL_SERVICE="$V2_DRILL_SERVICE_NAME" python3 -c 'import json, os, sys
roles = {os.environ["V1_SERVICE"]: "v1 service", os.environ["V2_SERVICE"]: "v2 service",
         os.environ["V2_DRILL_SERVICE"]: "v2 drill service"}
for one in json.load(sys.stdin):
    labels, image = one["metadata"]["labels"], one["spec"]["containers"][0]["image"]
    service = labels.get("serving.knative.dev/service", "")
    print(roles.get(service, "another service"), one["metadata"]["name"].replace(service, "").lstrip("-"),
          one["metadata"]["creationTimestamp"], image.split("@", 1)[-1] if "@" in image else "no digest")' | v2_mask
    echo "== the registry's repository: bytes stored (the images share layers)"
    v2_rest GET "https://artifactregistry.googleapis.com/v1/projects/${PROJECT_ID}/locations/${REGION}/repositories/${ARTIFACT_REPOSITORY}" |
      python3 -c 'import json, sys
print(json.load(sys.stdin).get("sizeBytes", "not named"))'
    echo "== the APIs of the project that are switched on"
    g services list --enabled --format 'value(config.name)' 2>/dev/null | sort | tr '\n' ' '
    echo
    echo "== the other kinds of resource"
    # Asked side by side, a folder each for the answer, what gcloud said and how it ended. gcloud
    # also ends without an error when some region refused: what it said counts then.
    kinds=("storage buckets list" "artifacts repositories list" "compute disks list"
      "compute addresses list" "compute instances list" "compute snapshots list"
      "compute images list --no-standard-images")
    for number in "${!kinds[@]}"; do
      mkdir "${workdir}/${number}"
      (
        # shellcheck disable=SC2086
        g ${kinds[$number]} --format 'value(name)' >"${workdir}/${number}/names" \
          2>"${workdir}/${number}/said" </dev/null && touch "${workdir}/${number}/answered"
      ) &
    done
    wait
    for number in "${!kinds[@]}"; do
      if [ ! -e "${workdir}/${number}/answered" ] || grep -Eq "ermission|PERMISSION" "${workdir}/${number}/said"; then
        echo "${kinds[$number]}: refused, $(v2_missing_permission <"${workdir}/${number}/said")"
      else
        echo "${kinds[$number]}: $(grep -c . "${workdir}/${number}/names" || true)"
      fi
    done
    ;;
  v2-fetch-listed)
    # Read-only in the bucket (v2-s7-m0): the objects of a file of keys, one a line, to a folder
    # outside the repository, laid out like the bucket. Only keys of the two committed lists; a file
    # that is there is not fetched again. Every file is then compared with its object.
    require_v2_pipeline
    keys="${1:?give a file of keys, one a line}"
    folder="$(v2_outside_folder "${2:-}")"
    workdir="$(mktemp -d)"
    trap 'rm -rf "$workdir"' EXIT
    uv run --quiet python scripts/v2_stage7_cleanup.py plan-fetch --keys "$keys" --target "$folder" \
      --out "$workdir"
    if [ -e "${workdir}/requests-000" ]; then
      v2_object_requests GET "${workdir}/requests-000" "${workdir}/answers" || true
      echo "answers by status: $(awk '{print $2}' "${workdir}/answers" | sort | uniq -c | tr -s ' \n' ' ')"
    fi
    uv run --quiet python scripts/v2_stage7_cleanup.py check-fetch --keys "$keys" --target "$folder"
    ;;
  v2-object-state)
    # Read-only (v2-s7-m0): one look at one object, as a CSV line: is it live, with which bytes and
    # hash, and how many soft-deleted versions can be restored until when.
    require_v2_pipeline
    workdir="$(mktemp -d)"
    trap 'rm -rf "$workdir"' EXIT
    v2_read_object "${1:?give a whole key of the v2 bucket}" "$workdir"
    uv run --quiet python scripts/v2_stage7_cleanup.py object-state --key "$1" --answers "$workdir"
    ;;
  v2-service-instances)
    # Read-only (v2-s7-m0): the instances of the live service that wrote a line since a UTC time: when
    # each loaded its release, and how many questions it answered. The service's own lines hold the
    # route's template, never a customer id.
    require_v2_pipeline
    since="${1:?give a UTC time, for example 2026-12-25T12:00:00Z}"
    g logging read "resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"${V2_SERVICE_NAME}\" AND timestamp>=\"${since}\" AND (jsonPayload.hmrec_log=\"release_loaded\" OR jsonPayload.hmrec_log=\"request\")" \
      --order desc --limit 1000 --format 'json(timestamp,labels.instanceId,jsonPayload)' 2>/dev/null |
      uv run --quiet python scripts/v2_stage7_cleanup.py instances
    ;;
  v2-delete-listed)
    # DELETES (v2-s7-m0 only):
    # v2-delete-listed [--list <file>] [--key <key> | --folder <folder>] [--delete]
    require_v2_pipeline
    v2_delete_listed "$@"
    ;;
  v2-restore-listed)
    # WRITES one object of the lists back (v2-s7-m0 only).
    require_v2_pipeline
    v2_restore_listed "${1:?give a whole key of the lists}"
    ;;
  v2-check-image-script)
    # Read-only (v2-s7-m0): the dry run of infra/delete_images.sh as the OPERATOR, whose role on the
    # registry is a reader's: it shows that the owner's script reads what gcloud really answers.
    require_v2_pipeline
    CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT="$OPERATOR_SERVICE_ACCOUNT" \
      bash infra/delete_images.sh 2>&1 | v2_mask
    ;;
  v2-delete-drill-service)
    # DELETES one Cloud Run service, the drills' (v2-s7-m0 only; it takes no name).
    require_v2_pipeline
    uv run --quiet python scripts/v2_stage7_cleanup.py goes --kind "Cloud Run service" \
      --name "v2's drill service"
    g run services delete "$V2_DRILL_SERVICE_NAME" --region "$REGION" --quiet 2>&1 | v2_mask
    ;;
  v2-delete-bq-table)
    # DELETES the definition of one BigQuery table that the committed table of resources gives up
    # (v2-s7-m0 only). It holds no data: it read files of the v2 bucket.
    require_v2_pipeline
    table="${1:?give the name of one table}"
    uv run --quiet python scripts/v2_stage7_cleanup.py goes --kind "BigQuery table" --name "$table"
    v2_rest DELETE "https://bigquery.googleapis.com/bigquery/v2/projects/${PROJECT_ID}/datasets/${BQ_DATASET}/tables/${table}"
    echo "deleted: ${table}"
    ;;
  v2-images-list)
    # Read-only (docs/mlops_v2.md §13.4): every image of the four repositories, one line each:
    # repository, digest, tags, upload time in UTC (gcloud gives this machine's local time unless it
    # is told), size in bytes. Nothing is deleted here.
    require_v2_pipeline
    for image in "$IMAGE_REPOSITORY" "${IMAGE_REPOSITORY}-gpu" "$SERVICE_IMAGE_REPOSITORY" \
      "${IMAGE_REPOSITORY}-serving-v2"; do
      g artifacts docker images list "$image" --include-tags \
        --format 'csv[no-heading](package.basename(),version,tags,createTime.date("%Y-%m-%dT%H:%M:%SZ", tz=UTC),metadata.imageSizeBytes)' \
        2>&1 | v2_mask
    done
    ;;
  v2-download-serving)
    require_v2
    # v2-s6-m2: the serving form of one release of a stage-6 state, to a folder OUTSIDE the
    # repository, for the check of the service's answers (scripts/v2_service_check.py,
    # docs/mlops_v2.md §14.2). The form holds the dataset's customer ids: it never enters the
    # repository. A file that exists is never replaced.
    if ! printf '%s' "${1:-}" | grep -Eq '^states/s6[a-z0-9-]*$'; then
      echo "give a stage-6 state as states/s6<...>, then a release id and an absolute folder"
      exit 1
    fi
    if ! printf '%s' "${2:-}" | grep -Eq '^[0-9]{4}-[0-9]{2}-[0-9]{2}-a[1-9][0-9]*$'; then
      echo "give the release as <yyyy-mm-dd>-a<n>"
      exit 1
    fi
    if [ -z "${3:-}" ] || [ "${3#/}" = "$3" ] || [ ! -d "$3" ]; then
      echo "give the absolute path of an existing folder outside the repository"
      exit 1
    fi
    folder="$(cd "$3" && pwd -P)"
    repository="$(pwd -P)"
    case "${folder}/" in
      "${repository}/"*)
        echo "refused: ${folder} is inside the repository"
        exit 1
        ;;
    esac
    # Each try has a time limit that ends its whole process group, and the read is tried again up
    # to 3 times (v2-s6-m3). Every file's sha256 is checked by the script that loads the form.
    v2_read_again v2_limited "$V2_DOWNLOAD_LIMIT_SECONDS" v2_copy_serving_form \
      "gs://${EXPERIMENT_BUCKET}/${1}/releases/${2}/serving" "$folder"
    echo "the serving form of ${2} is in the folder, ${SECONDS} s after the command started"
    ;;
  v2-download-submission)
    require_v2
    # v2-s5-m2: one of the two Kaggle files of m2's state, to a folder OUTSIDE the repository.
    # The user's rule is that the two files never enter the repository; the user's decision of
    # 2026-12-15 lets the agent download and submit them (docs/decisions.md). Only these two
    # files are named, and a file that exists is never replaced.
    case "${1:-}" in
      blend | lightgbm) ;;
      *)
        echo "give the file as blend or lightgbm, then an absolute folder outside the repository"
        exit 1
        ;;
    esac
    if [ -z "${2:-}" ] || [ "${2#/}" = "$2" ] || [ ! -d "$2" ]; then
      echo "give the absolute path of an existing folder outside the repository"
      exit 1
    fi
    # Both paths with their links resolved (/tmp is a link on macOS), so that a folder inside
    # the repository is recognised however it is written. The script runs from the repository.
    folder="$(cd "$2" && pwd -P)"
    repository="$(pwd -P)"
    case "${folder}/" in
      "${repository}/"*)
        echo "refused: ${folder} is inside the repository"
        exit 1
        ;;
    esac
    file="submission_v2_${1}.csv"
    if [ -e "${folder}/${file}" ]; then
      echo "refused: ${folder}/${file} exists, and a file is never replaced"
      exit 1
    fi
    g storage cp --no-clobber "gs://${EXPERIMENT_BUCKET}/${V2_STATES_FOLDER}/s5m2-kaggle/submission/${file}" "${folder}/${file}"
    echo "${file} is in ${folder}"
    ;;
  v2-delete-scratch)
    require_v2
    name="${1:?give the name of a state under scratch/}"
    require_v2_state "${V2_SCRATCH_FOLDER}/${name}"
    # The ONLY deletion of the v2 commands: one throw-away state under scratch/. The
    # inputs and the states under states/ cannot be named here.
    g storage rm --recursive "gs://${EXPERIMENT_BUCKET}/${V2_SCRATCH_FOLDER}/${name}/"
    ;;
  v2-bq-external-table)
    require_v2
    table="${1:?give the table name (a-z, 0-9, _)}"
    shift
    if ! printf '%s' "$table" | grep -Eq '^[a-z][a-z0-9_]{0,62}$'; then
      echo "the table name is a-z, 0-9 and _, starting with a letter"
      exit 1
    fi
    if [ "$#" -eq 0 ]; then
      echo "give at least one key below the v2 bucket, e.g. inputs/data/processed/articles.parquet"
      exit 1
    fi
    uris=""
    for key in "$@"; do
      if ! printf '%s' "$key" | grep -Eq '^[A-Za-z0-9_][A-Za-z0-9_./*=-]*$' || printf '%s' "$key" | grep -q '\.\.'; then
        echo "a key below the v2 bucket, without gs:// and without .., got '${key}'"
        exit 1
      fi
      uris="${uris}${uris:+, }'gs://${EXPERIMENT_BUCKET}/${key}'"
    done
    v2_bq_query "CREATE OR REPLACE EXTERNAL TABLE \`${PROJECT_ID}.${BQ_DATASET}.${table}\` OPTIONS (format = 'PARQUET', uris = [${uris}])"
    ;;
  v2-bq-query)
    require_v2
    v2_bq_query "${1:?give the SQL statement}"
    ;;
  v2-pipeline-submit)
    require_v2_pipeline
    workdir="$(mktemp -d)"
    trap 'rm -rf "$workdir"' EXIT
    v2_pipeline_body "${workdir}/body.json" "" "$@"
    v2_rest POST pipelineJobs --header "Content-Type: application/json" \
      --data-binary "@${workdir}/body.json" | v2_pipeline_summary | v2_mask
    ;;
  v2-pipeline-describe)
    require_v2_pipeline
    run="$(v2_job_id "${1:?give the pipeline run (its id or resource name)}")"
    if [ "${2:-}" = "json" ]; then
      v2_rest GET "pipelineJobs/${run}" | v2_mask
    else
      v2_rest GET "pipelineJobs/${run}" | v2_pipeline_summary | v2_mask
    fi
    ;;
  v2-pipeline-spec)
    # The compiled spec a run was made from, for a comparison with a spec compiled here.
    require_v2_pipeline
    run="$(v2_job_id "${1:?give the pipeline run (its id or resource name)}")"
    v2_rest GET "pipelineJobs/${run}" | python3 -c 'import json, sys
print(json.dumps(json.loads(sys.stdin.read(), strict=False)["pipelineSpec"], indent=1, sort_keys=True))' |
      v2_mask
    ;;
  v2-pipeline-compile)
    # v2-s6-m4: the spec v2-pipeline-submit would send with the same options, masked. Nothing is
    # sent. A drill compares it with the spec of m3's smoke before its run is paid for.
    require_v2_pipeline
    workdir="$(mktemp -d)"
    trap 'rm -rf "$workdir"' EXIT
    v2_pipeline_body "${workdir}/body.json" "" "$@" >&2
    python3 -c 'import json, sys
print(json.dumps(json.load(open(sys.argv[1]))["pipelineSpec"], indent=1, sort_keys=True))' \
      "${workdir}/body.json" | v2_mask
    ;;
  v2-pipeline-wait)
    require_v2_pipeline
    run="$(v2_job_id "${1:?give the pipeline run (its id or resource name)}")"
    failed_reads=0
    while true; do
      # A run's description can hold a raw control character in a passing status text
      # (seen once during m2's T4 tick); strict=False reads it instead of ending the wait.
      # A read that fails (a transfer cut off after part of the answer was written, which
      # curl cannot try again: m2's K tick) does not end the wait: it is read again a minute
      # later, and only ten failed reads in a row stop it.
      if run_state="$(v2_rest GET "pipelineJobs/${run}" | python3 -c 'import json, sys; print(json.loads(sys.stdin.read(), strict=False).get("state"))')"; then
        failed_reads=0
      else
        failed_reads=$((failed_reads + 1))
        echo "the run's state could not be read (${failed_reads} in a row); reading it again" >&2
        if [ "$failed_reads" -ge 10 ]; then
          exit 1
        fi
        run_state=""
      fi
      case "$run_state" in
        PIPELINE_STATE_SUCCEEDED | PIPELINE_STATE_FAILED | PIPELINE_STATE_CANCELLED) break ;;
      esac
      sleep 60
    done
    until v2_rest GET "pipelineJobs/${run}" | v2_pipeline_summary | v2_mask; do
      sleep 10
    done
    ;;
  v2-pipeline-list)
    require_v2_pipeline
    v2_rest GET pipelineJobs --get --data-urlencode "filter=labels.milestone=\"${1:-v2-s6-m0}\"" |
      python3 -c 'import json, sys
for job in json.load(sys.stdin).get("pipelineJobs", []):
    labels = job.get("labels", {})
    print(job["name"].rsplit("/", 1)[-1], job.get("displayName"), job.get("state"),
          labels.get("folder", "") + "/" + labels.get("state", ""), job.get("createTime"), job.get("endTime"))' |
      v2_mask
    ;;
  v2-pipeline-jobs)
    require_v2_pipeline
    run="$(v2_job_id "${1:?give the pipeline run (its id or resource name)}")"
    # EVERY custom job of the region created while the run lasted, whether or not a task of
    # ours created it (no label filter), with its machine type and times: a launcher machine
    # shows up here if a pipeline step adds one (the trial's point 10, the advisor's addition
    # of 2026-12-17). Our tasks carry the labels pipeline and task; any other row is not ours.
    # The boot disk Vertex AI gave each job is shown too: a task's should equal a v2-submit
    # job's on the same machine type (docs/mlops_v2.md §17.4).
    read -r run_created run_ended <<< "$(v2_rest GET "pipelineJobs/${run}" | python3 -c 'import json, sys
job = json.load(sys.stdin)
print(job["createTime"], job.get("endTime") or "none")')"
    filter="createTime>=\"${run_created}\""
    if [ "$run_ended" != "none" ]; then
      filter="${filter} AND createTime<=\"${run_ended}\""
    fi
    g ai custom-jobs list --region "$REGION" --filter "$filter" \
      --format 'table(name.basename():label=JOB,displayName,state,jobSpec.workerPoolSpecs[0].machineSpec.machineType:label=MACHINE,jobSpec.workerPoolSpecs[0].machineSpec.acceleratorType:label=ACCELERATOR,jobSpec.workerPoolSpecs[0].diskSpec.bootDiskType:label=DISK,jobSpec.workerPoolSpecs[0].diskSpec.bootDiskSizeGb:label=DISK_GB,labels.pipeline,labels.task,createTime,startTime,endTime)' |
      v2_mask
    ;;
  v2-pipeline-cancel)
    require_v2_pipeline
    run="$(v2_job_id "${1:?give the pipeline run (its id or resource name)}")"
    v2_rest POST "pipelineJobs/${run}:cancel" --header "Content-Type: application/json" --data '{}' |
      v2_mask
    ;;
  v2-pipeline-logs)
    require_v2_pipeline
    run="$(v2_job_id "${1:?give the pipeline run (its id or resource name)}")"
    # The run's own lines (not its tasks'; a task is a custom job: v2-logs <custom job id>).
    filter="resource.type=\"aiplatform.googleapis.com/PipelineJob\" AND resource.labels.pipeline_job_id=\"${run}\""
    if [ -n "${2:-}" ]; then
      filter="${filter} AND \"${2}\""
    fi
    g logging read "$filter" --freshness 30d --order asc --limit 5000 \
      --format 'value(timestamp,severity,textPayload,jsonPayload.message)' | v2_mask
    ;;
  v2-pipeline-lines)
    require_v2_pipeline
    run="$(v2_job_id "${1:?give the pipeline run (its id or resource name)}")"
    # What each task's container wrote into Cloud Logging while the run lasted (v2-s6-m3): one
    # CSV row a task with its number of lines, the errors among them, the first and the last. The
    # lines of all tasks are read by ONE query over the run's time span: a read a task passes the
    # quota of 60 reads a minute (seen on 2026-12-22). A task without a custom job has no lines.
    run_json="$(v2_rest GET "pipelineJobs/${run}")"
    read -r run_created run_ended <<< "$(printf '%s\n' "$run_json" | python3 -c 'import datetime, json, sys
job = json.loads(sys.stdin.read(), strict=False)
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
print(job["createTime"], job.get("endTime") or now)')"
    lines_file="$(mktemp)"
    trap 'rm -f "$lines_file"' EXIT
    g logging read "resource.type=\"ml_job\" AND logName:\"workerpool0-0\" AND timestamp>=\"${run_created}\" AND timestamp<=\"${run_ended}\"" \
      --order asc --limit 200000 \
      --format 'csv[no-heading](resource.labels.job_id,severity,timestamp)' > "$lines_file"
    printf '%s\n' "$run_json" | python3 -c 'import csv, json, sys
job = json.loads(sys.stdin.read(), strict=False)
found = {}
for custom, severity, time in csv.reader(open(sys.argv[1])):
    entry = found.setdefault(custom, [0, 0, time, time])
    entry[0] += 1
    entry[1] += severity in ("ERROR", "CRITICAL", "ALERT", "EMERGENCY")
    entry[3] = time
print("task,state,custom_job,lines,errors,first_line_utc,last_line_utc")
for task in job.get("jobDetail", {}).get("taskDetails", []):
    custom = task.get("executorDetail", {}).get("customJobDetail", {}).get("job", "").rsplit("/", 1)[-1]
    if custom:
        lines = found.get(custom, [0, 0, "", ""])
        print(",".join([task.get("taskName", ""), task.get("state", ""), custom, *map(str, lines)]))' \
      "$lines_file" | v2_mask
    ;;
  v2-pipeline-entries)
    require_v2_pipeline
    kind="${1:?give run or task}"
    entry_id="$(v2_job_id "${2:?give the pipeline run or the custom job of a task}")"
    # Whole log entries as Cloud Logging stores them: the resource type and its labels, the
    # entry's labels and its jsonPayload, which is what an alert policy of m3 matches (the
    # trial's point 9). A run's own entries, or a task's JSON lines. Masked; at most 20.
    case "$kind" in
      run)
        filter="resource.type=\"aiplatform.googleapis.com/PipelineJob\" AND resource.labels.pipeline_job_id=\"${entry_id}\""
        ;;
      task)
        filter="resource.type=\"ml_job\" AND resource.labels.job_id=\"${entry_id}\" AND jsonPayload.message:*"
        ;;
      *)
        echo "give run or task, not '${kind}'" >&2
        exit 1
        ;;
    esac
    g logging read "$filter" --freshness 30d --order asc --limit 20 \
      --format 'json(logName,resource,severity,labels,jsonPayload)' | v2_mask
    ;;
  v2-log-entries)
    require_v2_pipeline
    log_filter="${1:?give a Cloud Logging filter, for example: jsonPayload.hmrec_alert:*}"
    limit="${3:-200}"
    # Whole entries that ONE filter matches, oldest first (v2-s6-m4): what a log policy of
    # infra/setup.sh with this filter would have matched. Read-only and masked. Of an HTTP request
    # only the status is read, never its address: that of a service holds a customer id.
    # They are READ newest first and turned round here: gcloud's --freshness "works only with
    # DESC ordering", so read oldest first the time span had no effect, and the limit kept the
    # oldest entries of the whole log.
    g logging read "$log_filter" --freshness "${2:-30d}" --order desc --limit "$limit" \
      --format 'json(timestamp,logName,resource,severity,labels,jsonPayload,httpRequest.status)' |
      python3 -c 'import json, sys
entries, limit = json.loads(sys.stdin.read() or "[]"), int(sys.argv[1])
if len(entries) >= limit:
    print(f"the limit of {limit} entries is reached: older ones may be missing", file=sys.stderr)
print(json.dumps(entries[::-1], indent=2, ensure_ascii=False))' "$limit" | v2_mask
    ;;
  v2-incidents)
    require_v2_pipeline
    # The incidents the alert policies opened, newest first (v2-s6-m4), read from the Monitoring
    # API as the operator (roles/monitoring.viewer): a CSV row each, with the note and the run the
    # policy took from the log line. With "json" the API's whole answer. Read-only and masked.
    v2_rest GET "https://monitoring.googleapis.com/v3/projects/${PROJECT_ID}/alerts?orderBy=open_time%20desc&pageSize=${2:-50}" |
      if [ "${1:-}" = "json" ]; then cat; else
        python3 -c 'import csv, json, sys
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["policy", "opened_at_utc", "closed_at_utc", "state", "resource", "note", "run"])
for alert in json.load(sys.stdin, strict=False).get("alerts", []):
    labels = alert.get("log", {}).get("extractedLabels", {})
    writer.writerow([alert.get("policy", {}).get("displayName", ""), alert.get("openTime", ""),
                     alert.get("closeTime", ""), alert.get("state", ""),
                     alert.get("resource", {}).get("type", ""), labels.get("note", ""),
                     labels.get("run", "")])'
      fi | v2_mask
    ;;
  v2-pipeline-quotas)
    require_v2_pipeline
    # The trial's point 11: Vertex AI's quotas that name pipelines, or the custom training of C4
    # or T4 machines, as Service Usage holds them (what the console's quota page shows), with
    # the limit in force for the region and globally. Read-only; masked; 500 metrics a page.
    quota_url="https://serviceusage.googleapis.com/v1beta1/projects/${PROJECT_ID}/services/aiplatform.googleapis.com/consumerQuotaMetrics?view=BASIC&pageSize=500"
    page_token=""
    while true; do
      page="$(v2_rest GET "${quota_url}${page_token:+&pageToken=${page_token}}")"
      printf '%s\n' "$page" | REGION="$REGION" python3 -c 'import json, os, sys
region = os.environ["REGION"]
words = ("pipeline", "c4", "t4")
for metric in json.load(sys.stdin).get("metrics", []):
    name = (metric.get("metric", "") + " " + metric.get("displayName", "")).lower()
    if not any(word in name for word in words):
        continue
    for limit in metric.get("consumerQuotaLimits", []):
        for bucket in limit.get("quotaBuckets", []):
            where = bucket.get("dimensions", {}).get("region", "global")
            if where in (region, "global"):
                print(metric.get("displayName"), "|", limit.get("unit"), "|", where, "|",
                      bucket.get("effectiveLimit"), "(default", str(bucket.get("defaultLimit")) + ")")' |
        v2_mask
      page_token="$(printf '%s\n' "$page" | python3 -c 'import json, sys; print(json.load(sys.stdin).get("nextPageToken", ""))')"
      [ -n "$page_token" ] || break
    done
    ;;
  v2-schedule-create)
    require_v2_pipeline
    at="${1:?give the UTC time of the one run, e.g. 2026-12-18T10:05:00Z}"
    shift
    workdir="$(mktemp -d)"
    trap 'rm -rf "$workdir"' EXIT
    v2_pipeline_body "${workdir}/body.json" "$at" "$@"
    v2_rest POST schedules --header "Content-Type: application/json" \
      --data-binary "@${workdir}/body.json" |
      python3 -c 'import json, sys
schedule = json.load(sys.stdin)
print("schedule", schedule["name"].rsplit("/", 1)[-1], schedule.get("state"), schedule.get("cron"),
      "max runs", schedule.get("maxRunCount"), "at once", schedule.get("maxConcurrentRunCount"))' |
      v2_mask
    ;;
  v2-schedule-list)
    require_v2_pipeline
    v2_rest GET schedules | python3 -c 'import json, sys
for schedule in json.load(sys.stdin).get("schedules", []):
    last = schedule.get("lastScheduledRunResponse", {}).get("runResponse", "")
    print(schedule["name"].rsplit("/", 1)[-1], schedule.get("displayName"), schedule.get("state"),
          schedule.get("cron"), "started runs", schedule.get("startedRunCount", "0"),
          "last run", last.rsplit("/", 1)[-1] if last else "none")' | v2_mask
    ;;
  v2-schedule-delete)
    require_v2_pipeline
    schedule="$(v2_job_id "${1:?give the schedule (its id or resource name)}")"
    v2_rest DELETE "schedules/${schedule}" >/dev/null
    echo "schedule ${schedule}: deleted"
    ;;
  status)
    echo "== Cloud Run jobs"
    g run jobs list --region "$REGION" || true
    echo "== Cloud Run services"
    g run services list --region "$REGION" || true
    echo "== executions of ${JOB_NAME}"
    g run jobs executions list --job "$JOB_NAME" --region "$REGION" --limit 30 || true
    echo "== Cloud Scheduler jobs"
    g scheduler jobs list --location "$REGION" || true
    echo "== images"
    g artifacts docker images list "$IMAGE_REPOSITORY" --include-tags || true
    g artifacts docker images list "$SERVICE_IMAGE_REPOSITORY" --include-tags || true
    ;;
  *)
    # The head of this file, up to the line before `set -euo pipefail`.
    sed -n '2,/^set -euo pipefail/p' "$0" | sed '$d'
    exit 1
    ;;
esac
