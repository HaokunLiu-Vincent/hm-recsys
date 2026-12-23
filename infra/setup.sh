#!/usr/bin/env bash
# infra/setup.sh: everything the weekly pipeline needs in the cloud project, except the
# job itself (docs/v1/mlops.md §11, §12; M13).
#
# WHO RUNS IT: the owner of the project, signed in with `gcloud auth login`. Nobody else:
# this script changes IAM and enables APIs, which the operator account may never do.
#
#     cp infra/env.example infra/.env      # then fill in the first six values
#     bash infra/setup.sh
#
# WHAT IT IS: plain `gcloud` commands, one after another, each printed before it runs.
# It can be run again at any time: a thing that exists is left alone, and adding a role
# binding that exists changes nothing.
#
# WHAT IT CREATES
#   1. the APIs the pipeline uses, enabled;
#   2. one Docker repository in Artifact Registry;
#   3. the RUNTIME service account of the job: objects of the bucket, and writing logs;
#   4. the SCHEDULER service account: it may start a Cloud Run job, nothing else;
#   5. Workload Identity Federation for GitHub Actions, for this one repository, and the
#      DEPLOYER service account: it may push images to the repository of 2, nothing else;
#   6. the roles the existing OPERATOR account needs to create, update and run the job
#      and the scheduler job, and to read logs and metrics;
#   7. (M14) the RUNTIME service account of the recommendation service: it may read
#      objects of the bucket and write logs, nothing else; and what the operator needs
#      to create the service and to call it;
#   8. (M14) what the DEPLOYER account needs to update the job and the service to a new
#      image when a tag is pushed (.github/workflows/deploy.yml);
#   9. (M14) alerting: ONE email notification channel (ALERT_EMAIL of infra/.env) and
#      five alert policies: one for each kind of alert line the pipeline and the service
#      write (hmrec.structured_logs), and one for a failed execution of the job.
#      (v2-s6-m4, docs/mlops_v2.md §12.6; A PROPOSAL the advisor reads and the user runs)
#      Five policies more, in the same form and to the same channel: one for each alert
#      kind that only v2's tick writes (hmrec.tick_v2.alerts), and one for a pipeline run
#      of v2 that ended as failed. No new role, account, API or name in infra/.env.
#  10. (v2-s1-m0, docs/proposal.md §7) v2: the APIs Vertex AI, BigQuery, Dataform and
#      Compute Engine (only those not enabled yet); the private bucket of v2; ONE
#      BigQuery dataset; the RUNTIME service account of v2 jobs (objects of the v2
#      bucket, writing logs; nothing on the bucket of stage 3); and what the OPERATOR
#      needs to run v2 jobs and to query the dataset. No Google-managed service agent
#      gets a grant in this section (see section 10); section 11 gives one, for pipeline
#      runs only (below). Enabling Compute Engine creates the Compute Engine
#      default service account, which Google usually gives the Editor role on the
#      project; that binding is REMOVED (nothing of v1 or v2 runs as that account).
#  11. (v2-s6-m0, docs/mlops_v2.md §18; A PROPOSAL the advisor reads and the user runs)
#      stage 6: the PIPELINE service account, as which Vertex AI pipeline runs run: it may
#      start and watch custom jobs that run as the runtime account of v2 jobs, record the
#      run's metadata, and write the pipeline root (pipelines/ of the v2 bucket) only; what
#      the OPERATOR needs to submit pipeline runs and schedules; and (for m2) the RUNTIME
#      service account of v2's service: it may read the stage-6 states of the v2 bucket
#      and write logs, nothing else. One grant to a Google-managed service agent: Vertex
#      AI's service agent may create tokens for the pipeline account, on that account only
#      (the trial's first run was refused without it, 2026-12-17). No new API.
#
# WHAT IT NEVER DOES: no Owner or Editor role, no key file, nothing public, no change to
# the bucket's contents, no change to billing or budgets. It creates no resource that
# costs money while it is idle (an empty Artifact Registry repository is free; a
# notification channel and alert policies are free; an empty bucket and an empty
# dataset are free).
#
# BEFORE THE FIRST BILLABLE RESOURCE a budget alert must exist on the project
# (docs/v1/mlops.md §12, guardrail 1). This script cannot see budgets; it reminds you.

set -euo pipefail

cd "$(dirname "$0")"
if [ ! -f .env ]; then
  echo "infra/.env is missing. Create it:  cp infra/env.example infra/.env  and fill it in."
  exit 1
fi
set -a
# shellcheck disable=SC1091
. ./.env
set +a

# Every name comes from infra/.env; a missing one stops the script here.
: "${PROJECT_ID:?}" "${REGION:?}" "${BUCKET:?}" "${OPERATOR_SERVICE_ACCOUNT:?}"
: "${GITHUB_REPOSITORY:?}" "${ARTIFACT_REPOSITORY:?}" "${IMAGE_NAME:?}"
: "${RUNTIME_SERVICE_ACCOUNT_NAME:?}" "${SCHEDULER_SERVICE_ACCOUNT_NAME:?}"
: "${DEPLOYER_SERVICE_ACCOUNT_NAME:?}" "${JOB_STARTER_ROLE:?}" "${WIF_POOL:?}" "${WIF_PROVIDER:?}"
: "${SERVICE_RUNTIME_SERVICE_ACCOUNT_NAME:?}" "${ALERT_CHANNEL_NAME:?}" "${ALERT_EMAIL:?}"
: "${EXPERIMENT_BUCKET:?}" "${V2_RUNTIME_SERVICE_ACCOUNT_NAME:?}" "${V2_JOB_OPERATOR_ROLE:?}"
: "${BQ_DATASET:?}" "${V2_PIPELINE_SERVICE_ACCOUNT_NAME:?}" "${V2_PIPELINE_RUNNER_ROLE:?}"
: "${V2_PIPELINE_OPERATOR_ROLE:?}" "${V2_SERVICE_RUNTIME_SERVICE_ACCOUNT_NAME:?}"

RUNTIME_SA="${RUNTIME_SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
SCHEDULER_SA="${SCHEDULER_SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
DEPLOYER_SA="${DEPLOYER_SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
SERVICE_RUNTIME_SA="${SERVICE_RUNTIME_SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
V2_RUNTIME_SA="${V2_RUNTIME_SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
V2_PIPELINE_SA="${V2_PIPELINE_SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
V2_SERVICE_RUNTIME_SA="${V2_SERVICE_RUNTIME_SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
# Stage 6 (docs/mlops_v2.md §3, §18): the folder of the v2 bucket that is the pipelines' root
# (Vertex AI writes its own task outputs and metadata there), and the prefix of the stage-6
# state roots, which v2's service may read.
V2_PIPELINES_FOLDER=pipelines
V2_STAGE6_STATES_PREFIX=states/s6
# Every alert policy this script creates has a display name that starts with this, so
# that it is found again (here and in teardown.sh).
ALERT_POLICY_PREFIX="hmrec: "
MONITORING_API="https://monitoring.googleapis.com/v3/projects/${PROJECT_ID}"

section() { printf '\n==== %s\n' "$*"; }
# Print a command, then run it. A new service account or role takes a few seconds to be
# known everywhere, so a command that fails is tried again (5 times, 10 seconds apart)
# before the script stops.
run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  local attempt
  for attempt in 1 2 3 4 5; do
    if "$@"; then
      return 0
    fi
    echo "  (attempt ${attempt} failed; trying again in 10 seconds)"
    sleep 10
  done
  echo "the command above failed 5 times; setup stops here. It can be run again."
  return 1
}
# Create a service account unless it exists.
service_account() {
  local name="$1" display="$2"
  if gcloud iam service-accounts describe "${name}@${PROJECT_ID}.iam.gserviceaccount.com" \
    --project "$PROJECT_ID" >/dev/null 2>&1; then
    echo "service account ${name}: exists"
  else
    run gcloud iam service-accounts create "$name" --project "$PROJECT_ID" \
      --display-name "$display"
  fi
}
# Add one role to one member on the project. --condition=None: the binding has no
# condition (gcloud asks otherwise as soon as any binding of the project has one).
project_role() {
  local member="$1" role="$2"
  run gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member "$member" --role "$role" --condition=None --format=none
}
# Print "yes" if the access list of the v2 dataset gives a predefined BigQuery role to a
# member ("serviceAccount:<email>"), "no" otherwise. BigQuery returns a predefined role
# of a dataset in its legacy form (READER, WRITER, OWNER); both forms are accepted.
dataset_holds() {
  local member="$1" role="$2"
  bq --project_id "$PROJECT_ID" show --format=json "${PROJECT_ID}:${BQ_DATASET}" | python3 -c '
import json, sys
member, role = sys.argv[1], sys.argv[2]
legacy = {"roles/bigquery.dataViewer": "READER", "roles/bigquery.dataEditor": "WRITER",
          "roles/bigquery.dataOwner": "OWNER"}
email = member.split(":", 1)[1].lower()
held = False
for entry in json.load(sys.stdin).get("access", []):
    same_role = entry.get("role") in (role, legacy.get(role))
    same_member = (entry.get("userByEmail", "").lower() == email
                   or entry.get("iamMember", "").lower() == member.lower())
    held = held or (same_role and same_member)
print("yes" if held else "no")' "$member" "$role"
}
# Add one predefined role to one member on the v2 dataset, unless the member holds it.
# The binding is made with a GRANT statement of BigQuery's data control language: the
# command `bq add-iam-policy-binding --dataset` needs allowlisting by Google. The
# statement runs as a query job in the dataset's location.
dataset_role() {
  local member="$1" role="$2"
  if [ "$(dataset_holds "$member" "$role")" = yes ]; then
    echo "dataset ${BQ_DATASET}: ${member} holds ${role}"
    return 0
  fi
  run bq --project_id "$PROJECT_ID" --location "$REGION" query --use_legacy_sql=false \
    "GRANT \`${role}\` ON SCHEMA \`${PROJECT_ID}\`.${BQ_DATASET} TO \"${member}\""
}

section "0. Who and where"
ACCOUNT="$(gcloud config get-value account 2>/dev/null)"
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
echo "signed in as: ${ACCOUNT}"
echo "project:      ${PROJECT_ID} (number ${PROJECT_NUMBER}), region ${REGION}"
# The bucket and the operator account were created before M13; this script does not create them.
run gcloud storage buckets describe "gs://${BUCKET}" --project "$PROJECT_ID" \
  --format='value(name,location,uniform_bucket_level_access)'
run gcloud iam service-accounts describe "$OPERATOR_SERVICE_ACCOUNT" --project "$PROJECT_ID" \
  --format='value(email)'
echo "REMINDER: a billing budget with alerts must exist on this project before the first"
echo "          job runs (docs/v1/mlops.md 12, guardrail 1). This script cannot check it."

section "1. APIs"
# run: Cloud Run jobs.   artifactregistry: the image registry.   cloudscheduler: the weekly
# trigger.   iam, iamcredentials, sts: service accounts, impersonation and Workload Identity
# Federation.   logging, monitoring: the job's logs and its memory and CPU metrics.
run gcloud services enable --project "$PROJECT_ID" \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  cloudscheduler.googleapis.com \
  iam.googleapis.com \
  iamcredentials.googleapis.com \
  sts.googleapis.com \
  logging.googleapis.com \
  monitoring.googleapis.com

section "2. Artifact Registry: one Docker repository"
if gcloud artifacts repositories describe "$ARTIFACT_REPOSITORY" --project "$PROJECT_ID" \
  --location "$REGION" >/dev/null 2>&1; then
  echo "repository ${ARTIFACT_REPOSITORY}: exists"
else
  run gcloud artifacts repositories create "$ARTIFACT_REPOSITORY" --project "$PROJECT_ID" \
    --location "$REGION" --repository-format docker \
    --description "Images of the weekly pipeline (pushed by GitHub Actions)"
fi

section "3. The runtime service account of the job"
service_account "$RUNTIME_SERVICE_ACCOUNT_NAME" "Weekly pipeline: the Cloud Run job runs as this"
# GRANT: read, list, create and delete OBJECTS of this one bucket (not the bucket itself,
# not its IAM policy). WHY: the job mounts two prefixes of the bucket as volumes: it reads
# its inputs and writes its state there. Delete is needed because a rename on a bucket is
# a copy and a delete. The job's mounts show it only the inputs and the state prefixes, so
# it never sees the DVC data under dvc/.
run gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" --project "$PROJECT_ID" \
  --member "serviceAccount:${RUNTIME_SA}" --role roles/storage.objectUser --condition=None --format=none
# GRANT: write log entries. WHY: the job's output goes to Cloud Logging. Nothing can be
# read with this role.
project_role "serviceAccount:${RUNTIME_SA}" roles/logging.logWriter

section "4. The service account of Cloud Scheduler"
service_account "$SCHEDULER_SERVICE_ACCOUNT_NAME" "Weekly pipeline: Cloud Scheduler starts the job as this"
# A custom role with ONE permission: run.jobs.run, "start an execution of a Cloud Run job
# with the arguments the job already has". WHY a custom role: the predefined role with this
# permission (roles/run.invoker) also allows calling Cloud Run services, and a role on the
# job itself cannot be given here because the job does not exist yet. The project has one
# job, so "start a job of this project" is "start the job".
if gcloud iam roles describe "$JOB_STARTER_ROLE" --project "$PROJECT_ID" >/dev/null 2>&1; then
  echo "role ${JOB_STARTER_ROLE}: exists"
else
  run gcloud iam roles create "$JOB_STARTER_ROLE" --project "$PROJECT_ID" \
    --title "Start a Cloud Run job" \
    --description "The single permission run.jobs.run, for the Cloud Scheduler account" \
    --permissions run.jobs.run --stage GA
fi
# GRANT: the custom role above. WHY: the scheduler's weekly request starts the job.
project_role "serviceAccount:${SCHEDULER_SA}" "projects/${PROJECT_ID}/roles/${JOB_STARTER_ROLE}"

section "5. GitHub Actions: Workload Identity Federation and the deployer account"
# A pool and a provider let a GitHub Actions run prove who it is with a short-lived token
# GitHub signs; no key is stored anywhere. A pool that was deleted is kept for 30 days and
# its name cannot be created again in that time: it is restored instead.
POOL_STATE="$(gcloud iam workload-identity-pools describe "$WIF_POOL" --project "$PROJECT_ID" \
  --location global --format='value(state)' 2>/dev/null || true)"
if [ "$POOL_STATE" = "ACTIVE" ]; then
  echo "workload identity pool ${WIF_POOL}: exists"
elif [ "$POOL_STATE" = "DELETED" ]; then
  run gcloud iam workload-identity-pools undelete "$WIF_POOL" --project "$PROJECT_ID" \
    --location global
else
  run gcloud iam workload-identity-pools create "$WIF_POOL" --project "$PROJECT_ID" \
    --location global --display-name "GitHub Actions"
fi
PROVIDER_STATE="$(gcloud iam workload-identity-pools providers describe "$WIF_PROVIDER" \
  --project "$PROJECT_ID" --location global --workload-identity-pool "$WIF_POOL" \
  --format='value(state)' 2>/dev/null || true)"
if [ "$PROVIDER_STATE" = "ACTIVE" ]; then
  echo "workload identity provider ${WIF_PROVIDER}: exists"
elif [ "$PROVIDER_STATE" = "DELETED" ]; then
  run gcloud iam workload-identity-pools providers undelete "$WIF_PROVIDER" \
    --project "$PROJECT_ID" --location global --workload-identity-pool "$WIF_POOL"
else
  # --attribute-condition: tokens of ANY other repository are refused by the provider
  # itself, before any role is looked at.
  run gcloud iam workload-identity-pools providers create-oidc "$WIF_PROVIDER" \
    --project "$PROJECT_ID" --location global --workload-identity-pool "$WIF_POOL" \
    --display-name "GitHub Actions" \
    --issuer-uri "https://token.actions.githubusercontent.com" \
    --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
    --attribute-condition "assertion.repository == '${GITHUB_REPOSITORY}'"
fi
service_account "$DEPLOYER_SERVICE_ACCOUNT_NAME" "Weekly pipeline: GitHub Actions pushes images as this"
# GRANT: write (push) and read images of THIS repository only. WHY: the image workflow
# pushes the image it built. The role is given on the repository, not on the project.
run gcloud artifacts repositories add-iam-policy-binding "$ARTIFACT_REPOSITORY" \
  --project "$PROJECT_ID" --location "$REGION" \
  --member "serviceAccount:${DEPLOYER_SA}" --role roles/artifactregistry.writer --format=none
# GRANT: runs of this one GitHub repository may act as the deployer account. WHY: this is
# the link between the provider above and the account; without it a token of the provider
# can do nothing.
run gcloud iam service-accounts add-iam-policy-binding "$DEPLOYER_SA" --project "$PROJECT_ID" \
  --role roles/iam.workloadIdentityUser --format=none \
  --member "principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${WIF_POOL}/attribute.repository/${GITHUB_REPOSITORY}"

section "6. The operator account (${OPERATOR_SERVICE_ACCOUNT})"
OPERATOR="serviceAccount:${OPERATOR_SERVICE_ACCOUNT}"
# GRANT: create, update, run and read Cloud Run jobs and their executions. WHY: the
# operator creates the job, changes its image, and starts and watches every tick. This is
# the smallest predefined role that can create a job; it also allows deleting a job and
# managing Cloud Run services (there are none). It cannot change who may call them.
project_role "$OPERATOR" roles/run.developer
# GRANT: attach the runtime account to a job. WHY: creating a job that runs as another
# account requires permission to act as that account. Given on that one account only.
run gcloud iam service-accounts add-iam-policy-binding "$RUNTIME_SA" --project "$PROJECT_ID" \
  --member "$OPERATOR" --role roles/iam.serviceAccountUser --format=none
# GRANT: create, update, pause, resume and run Cloud Scheduler jobs. WHY: the operator
# creates the weekly trigger, keeps it paused, and runs it by hand for one tick. There is
# no smaller predefined role that can create a scheduler job.
project_role "$OPERATOR" roles/cloudscheduler.admin
# GRANT: attach the scheduler account to a scheduler job. WHY: as for the runtime account.
run gcloud iam service-accounts add-iam-policy-binding "$SCHEDULER_SA" --project "$PROJECT_ID" \
  --member "$OPERATOR" --role roles/iam.serviceAccountUser --format=none
# GRANT: read log entries. WHY: the operator reads the job's logs to see why a tick stopped.
project_role "$OPERATOR" roles/logging.viewer
# GRANT: read metrics. WHY: the highest memory use of the job's instance is recorded for
# every tick (docs/v1/mlops.md 8.4).
project_role "$OPERATOR" roles/monitoring.viewer
# GRANT: use the project's enabled APIs for quota. WHY: some APIs (Cloud Scheduler,
# Monitoring) refuse a caller that may not "use" the project they are called for. It
# enables nothing and reads nothing.
project_role "$OPERATOR" roles/serviceusage.serviceUsageConsumer
# GRANT: read images of the repository. WHY: the operator reads the digest of an image and
# deploys the job from it. It cannot push.
run gcloud artifacts repositories add-iam-policy-binding "$ARTIFACT_REPOSITORY" \
  --project "$PROJECT_ID" --location "$REGION" \
  --member "$OPERATOR" --role roles/artifactregistry.reader --format=none
# The operator's access to the bucket's objects existed before M13 and is not changed here.

section "7. The recommendation service: its runtime account, and the operator (M14)"
service_account "$SERVICE_RUNTIME_SERVICE_ACCOUNT_NAME" "Recommendation service: the Cloud Run service runs as this"
# GRANT: read and list OBJECTS of this one bucket. It cannot write, delete or change one.
# WHY: the service mounts the state prefix of the bucket READ-ONLY and loads the current
# prediction set from it. The mount shows it only that prefix.
run gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" --project "$PROJECT_ID" \
  --member "serviceAccount:${SERVICE_RUNTIME_SA}" --role roles/storage.objectViewer \
  --condition=None --format=none
# GRANT: write log entries. WHY: the service's request lines and alert lines go to Cloud
# Logging. Nothing can be read with this role.
project_role "serviceAccount:${SERVICE_RUNTIME_SA}" roles/logging.logWriter
# GRANT: attach the service's runtime account to a service. WHY: the operator creates
# the Cloud Run service, which runs as that account. Given on that one account only.
run gcloud iam service-accounts add-iam-policy-binding "$SERVICE_RUNTIME_SA" --project "$PROJECT_ID" \
  --member "$OPERATOR" --role roles/iam.serviceAccountUser --format=none
# GRANT: call Cloud Run services of the project with an identity token. WHY: the service
# accepts authenticated calls only (nothing is public); the operator calls it to measure
# latency and to check its answers. Given on the project because the service does not
# exist yet when this script runs; the project has one service. The role also allows
# starting a job, which the operator may do already.
project_role "$OPERATOR" roles/run.invoker

section "8. Deployment on a tag: what the deployer account may do (M14)"
# GRANT: update Cloud Run jobs and services (and create or delete them; there is no
# smaller predefined role that can change the image of a job and of a service). It
# cannot change who may call a service and cannot read the bucket. WHY: the deploy
# workflow (.github/workflows/deploy.yml) points the job and the service at the images
# it has just pushed. Only runs of this one GitHub repository can act as this account.
project_role "serviceAccount:${DEPLOYER_SA}" roles/run.developer
# GRANT: deploy a job that runs as the job's runtime account. WHY: updating a job needs
# permission to act as the account the job runs as. Given on that one account only.
run gcloud iam service-accounts add-iam-policy-binding "$RUNTIME_SA" --project "$PROJECT_ID" \
  --member "serviceAccount:${DEPLOYER_SA}" --role roles/iam.serviceAccountUser --format=none
# GRANT: deploy a service that runs as the service's runtime account. WHY: as above.
run gcloud iam service-accounts add-iam-policy-binding "$SERVICE_RUNTIME_SA" --project "$PROJECT_ID" \
  --member "serviceAccount:${DEPLOYER_SA}" --role roles/iam.serviceAccountUser --format=none

section "9. Alerting: one email channel and ten alert policies (M14; five of them v2-s6-m4)"
# The Monitoring API is called with the owner's own token (curl): this version of gcloud
# has no released command for notification channels. The token is given to curl on its
# standard input, so it is not in a command line and not printed. The quota project
# header is needed for a person's credentials.
monitoring_api() {
  local method="$1" url="$2" body="${3:-}"
  local token
  token="$(gcloud auth print-access-token)"
  if [ -n "$body" ]; then
    printf 'header = "Authorization: Bearer %s"\n' "$token" | curl --silent --show-error --fail \
      --config - --request "$method" --header "x-goog-user-project: ${PROJECT_ID}" \
      --header "Content-Type: application/json" --data "$body" "$url"
  else
    printf 'header = "Authorization: Bearer %s"\n' "$token" | curl --silent --show-error --fail \
      --config - --request "$method" --header "x-goog-user-project: ${PROJECT_ID}" "$url"
  fi
}
# The resource name of the email channel with our display name ("" if there is none).
alert_channel() {
  monitoring_api GET "${MONITORING_API}/notificationChannels" | python3 -c '
import json, sys
wanted = sys.argv[1]
channels = json.load(sys.stdin).get("notificationChannels", [])
names = [c["name"] for c in channels if c.get("displayName") == wanted and c.get("type") == "email"]
print(names[0] if names else "")' "$ALERT_CHANNEL_NAME"
}
CHANNEL="$(alert_channel)"
if [ -n "$CHANNEL" ]; then
  echo "notification channel ${ALERT_CHANNEL_NAME}: exists"
else
  echo "+ create the email notification channel ${ALERT_CHANNEL_NAME} (address: ALERT_EMAIL of infra/.env)"
  CHANNEL_BODY="$(python3 -c '
import json, sys
print(json.dumps({"type": "email", "displayName": sys.argv[1], "enabled": True,
                  "labels": {"email_address": sys.argv[2]}}))' "$ALERT_CHANNEL_NAME" "$ALERT_EMAIL")"
  monitoring_api POST "${MONITORING_API}/notificationChannels" "$CHANNEL_BODY" >/dev/null
  CHANNEL="$(alert_channel)"
fi
if [ -z "$CHANNEL" ]; then
  echo "the notification channel was not found after it was created; setup stops here."
  exit 1
fi

# Cloud Monitoring takes at most 100 characters for the name of a policy's condition: it refused
# one of 116 on 2026-12-23 ("`display_name` must not be more than 100 characters"). Google's
# reference gives no limit for it, and 512 for a policy's own name. Both are held to 100 here.
ALERT_NAME_LIMIT=100
# Compare both names in a policy's file with the limit; say which one is too long.
alert_names_fit() {
  python3 - "$1" "$ALERT_NAME_LIMIT" <<'PY'
import json, sys
path, limit = sys.argv[1], int(sys.argv[2])
with open(path, encoding="utf-8") as file:
    policy = json.load(file)
names = [("policy", policy["displayName"])]
names += [("condition", condition["displayName"]) for condition in policy["conditions"]]
too_long = [(what, name) for what, name in names if len(name) > limit]
for what, name in too_long:
    print(f"the name of the {what} has {len(name)} characters, and at most {limit} are taken: {name}")
sys.exit(1 if too_long else 0)
PY
}
# Create one alert policy unless a policy with its display name exists. A policy that
# exists is left as it is: to change one, delete it in the console and run this again.
# Its names are checked before the first call: all ten policies pass through here.
alert_policy() {
  local name="$1" file="$2"
  local existing
  if ! alert_names_fit "$file"; then
    echo "alert policy ${name}: nothing was sent. Shorten the name in this script; setup stops here."
    exit 1
  fi
  existing="$(gcloud monitoring policies list --project "$PROJECT_ID" \
    --filter "displayName=\"${name}\"" --format 'value(name)')"
  if [ -n "$existing" ]; then
    echo "alert policy ${name}: exists"
  else
    run gcloud monitoring policies create --project "$PROJECT_ID" --policy-from-file "$file" \
      --format 'value(displayName)'
  fi
}
# A policy that opens an incident when a LOG LINE with the fixed field
# jsonPayload.hmrec_alert = <kind> appears (hmrec.structured_logs). At most one
# notification in 5 minutes for one policy; an incident closes itself after 30 minutes.
POLICY_DIR="$(mktemp -d)"
log_alert_policy() {
  local kind="$1" title="$2" meaning="$3"
  local name="${ALERT_POLICY_PREFIX}${title}"
  python3 - "$name" "$kind" "$meaning" "$CHANNEL" > "${POLICY_DIR}/${kind}.json" <<'PY'
import json, sys
name, kind, meaning, channel = sys.argv[1:5]
documentation = (
    meaning + "\n\n"
    "The log line that opened this incident holds the details (fields of jsonPayload). "
    "Note of the line, if it has one: ${log.extracted_label.note}\n\n"
    "Runbook: README of the repository, section on the weekly pipeline in the cloud. "
    "No alert changes a configuration."
)
policy = {
    "displayName": name,
    "documentation": {"content": documentation, "mimeType": "text/markdown"},
    "combiner": "OR",
    "conditions": [
        {
            "displayName": "a log line with hmrec_alert = " + kind,
            "conditionMatchedLog": {
                "filter": 'jsonPayload.hmrec_alert="' + kind + '"',
                "labelExtractors": {"note": "EXTRACT(jsonPayload.note)"},
            },
        }
    ],
    "alertStrategy": {"notificationRateLimit": {"period": "300s"}, "autoClose": "1800s"},
    "notificationChannels": [channel],
}
print(json.dumps(policy, indent=2))
PY
  alert_policy "$name" "${POLICY_DIR}/${kind}.json"
}
log_alert_policy step_failed "a tick stopped" \
  "A step of the weekly pipeline failed, or a check stopped a tick. The run manifest of the tick says which step and why; the tick is resumed with the same arguments once the cause is known."
log_alert_policy input_check_failed "the input data check stopped a tick" \
  "The purchase lines of the new week are outside the expected band (row count or date range), so the tick stopped after step C1 and published nothing."
log_alert_policy quality_alert "a quality flag in 3 consecutive weeks" \
  "A labelled quality rule (recall of a channel, union recall, MAP@12 against the RRF baseline) was flagged in 3 closed weeks in a row. The tick went on and published; a person decides what to do."
log_alert_policy prediction_set_load_failed "the service could not load a prediction set" \
  "The recommendation service could not load the prediction set the current pointer names. It keeps serving the set it had (or answers 503 if it had none)."
# A policy on a METRIC: executions of a Cloud Run job that ended as failed.
FAILED_EXECUTION_NAME="${ALERT_POLICY_PREFIX}an execution of the pipeline job failed"
python3 - "$FAILED_EXECUTION_NAME" "$CHANNEL" > "${POLICY_DIR}/failed_execution.json" <<'PY'
import json, sys
name, channel = sys.argv[1:3]
metric_filter = (
    'resource.type = "cloud_run_job" AND '
    'metric.type = "run.googleapis.com/job/completed_execution_count" AND '
    'metric.labels.result = "failed"'
)
policy = {
    "displayName": name,
    "documentation": {
        "content": "An execution of a Cloud Run job of the project ended as failed: a tick "
        "stopped, or the container could not start. The execution's log says why.",
        "mimeType": "text/markdown",
    },
    "combiner": "OR",
    "conditions": [
        {
            "displayName": "failed executions in a minute > 0",
            "conditionThreshold": {
                "filter": metric_filter,
                "aggregations": [{"alignmentPeriod": "60s", "perSeriesAligner": "ALIGN_DELTA"}],
                "comparison": "COMPARISON_GT",
                "thresholdValue": 0,
                "duration": "0s",
                "trigger": {"count": 1},
            },
        }
    ],
    "alertStrategy": {"autoClose": "1800s"},
    "notificationChannels": [channel],
}
print(json.dumps(policy, indent=2))
PY
alert_policy "$FAILED_EXECUTION_NAME" "${POLICY_DIR}/failed_execution.json"
# v2-s6-m4 (a proposal until the user runs it): five policies for the ticks of v2
# (docs/mlops_v2.md §12.6). The four log policies above already match v2's lines of their
# kinds (a v2 step_failed line opened an incident on 2026-12-18), so they are not repeated.
#
# One policy on a log entry: at most one notification in 5 minutes, and an incident closes
# itself after 30 minutes, as above. Two values are taken from the entry and shown in the
# email: `run` (which pipeline run) and `note` (a drill says so in it; empty otherwise).
# Cloud Monitoring keeps an incident for each combination of these values, so two runs are
# two incidents and the lines of one run are one.
v2_alert_policy() {
  local file="$1" title="$2" condition="$3" filter="$4" run_field="$5" meaning="$6"
  local name="${ALERT_POLICY_PREFIX}${title}"
  python3 - "$name" "$condition" "$filter" "$run_field" "$meaning" "$CHANNEL" \
    > "${POLICY_DIR}/${file}.json" <<'PY'
import json, sys
name, condition, log_filter, run_field, meaning, channel = sys.argv[1:7]
documentation = (
    meaning + "\n\n"
    "The log entry that opened this incident holds the details (fields of jsonPayload). "
    "Pipeline run: ${log.extracted_label.run}. "
    "Note of the entry, if it has one: ${log.extracted_label.note}\n\n"
    "Runbook: docs/mlops_v2.md of the repository, section 12.7. "
    "No alert changes a configuration."
)
policy = {
    "displayName": name,
    "documentation": {"content": documentation, "mimeType": "text/markdown"},
    "combiner": "OR",
    "conditions": [
        {
            "displayName": condition,
            "conditionMatchedLog": {
                "filter": log_filter,
                "labelExtractors": {
                    "run": "EXTRACT(jsonPayload." + run_field + ")",
                    "note": "EXTRACT(jsonPayload.note)",
                },
            },
        }
    ],
    "alertStrategy": {"notificationRateLimit": {"period": "300s"}, "autoClose": "1800s"},
    "notificationChannels": [channel],
}
print(json.dumps(policy, indent=2))
PY
  alert_policy "$name" "${POLICY_DIR}/${file}.json"
}
# The four kinds only v2's tick writes (hmrec.tick_v2.alerts), by the same fixed field. These
# four exist since the first run of 2026-12-23: what is built here stays what was sent then.
v2_line_policy() {
  local filter="jsonPayload.hmrec_alert=\"$1\""
  v2_alert_policy "$1" "$2" "a log entry with ${filter}" "$filter" run "$3"
}
v2_line_policy release_degraded "v2 published a release without DCNv2" \
  "A tick of v2 could not train or score DCNv2, so its release serves the LightGBM arm alone (state degraded). The service answers from it. The next tick trains DCNv2 again."
v2_line_policy publish_refused "v2 refused to publish a release" \
  "A release of v2 failed one of its checks, so it was not published: the pointer did not move and the service goes on with the release it has. The attempt is closed; release_checks.csv of the state names the check that failed."
v2_line_policy tick_cost "a tick of v2 cost more than its worst case" \
  "The computed cost of a full-customer tick of v2 is above the worst case of its plan (configs/v2/tick.yaml). It is computed from run times and list prices; it is not the bill. The tick went on."
v2_line_policy score_source_flag "a score source of v2 is outside its limits" \
  "The update of a score source (R6 or R12), or the distribution of a score column, is outside its fixed limits (configs/v2/score_source_limits.yaml). It blocks nothing: the release was published or refused by its checks alone. A person decides what to do."
# The run's OWN last entry, written by Vertex AI Pipelines and not by a task: it is there also
# when a task was killed before it could write a line. The state is matched, not the severity:
# every failed task and every group around it writes an ERROR entry too (40 entries for 9
# failed runs until 2026-12-22), and this one is written once a run. A run that a person
# cancelled ends in another state, so it does not match.
v2_alert_policy failed_run "a pipeline run of v2 failed" \
  "the last entry of a pipeline run that failed" \
  'resource.type="aiplatform.googleapis.com/PipelineJob" AND jsonPayload.state="PIPELINE_STATE_FAILED"' \
  pipelineJobDisplayName \
  "A pipeline run of v2 ended as failed: a task failed, a check stopped the tick, or the platform stopped a task at its time limit. What was finished stays finished: a new run of the same tick goes on from there once the cause is known."
rm -r "$POLICY_DIR"
N_POLICIES="$(gcloud monitoring policies list --project "$PROJECT_ID" \
  --filter "displayName:\"${ALERT_POLICY_PREFIX}\"" --format 'value(name)' | wc -l | tr -d ' ')"

section "10. v2: APIs, the bucket, the dataset, the runtime account of v2 jobs, the operator"
# v2 (docs/proposal.md §7) runs its training and analysis as Vertex AI custom jobs: one
# job is the pipeline image, from a digest, on a named machine type, with a time limit.
# It keeps everything in a bucket of its own and queries it from ONE BigQuery dataset.
# The runtime account of v2 jobs gets nothing on the bucket of stage 3.
#
# No Google-managed service agent gets a grant in this section: v2's custom jobs need none.
# The image lies in this project's Artifact Registry and the runtime account belongs to this
# project; for both, the documentation of Vertex AI custom training says that no further
# permission is needed ("Use a custom service account": a grant to the Vertex AI Service
# Agent is needed only for an account of ANOTHER project; "Create a custom container image":
# an image of the same project needs no further permission). Pipeline runs are different:
# section 11 lets Vertex AI's service agent create tokens for the pipeline account, on that
# account only (the trial's first run was refused without it, v2-s6-m0, 2026-12-17).

# aiplatform: Vertex AI custom jobs (and Colab Enterprise).   bigquery: the dataset
# and its queries.   dataform: Colab Enterprise keeps its notebooks in Dataform.
# compute: the machine types and quotas Vertex AI uses, and the runtimes of Colab
# Enterprise. An API that is enabled already is left as it is.
for api in aiplatform.googleapis.com bigquery.googleapis.com dataform.googleapis.com \
  compute.googleapis.com; do
  enabled="$(gcloud services list --enabled --project "$PROJECT_ID" \
    --filter "config.name=${api}" --format 'value(config.name)')"
  if [ "$enabled" = "$api" ]; then
    echo "API ${api}: enabled"
  else
    run gcloud services enable "$api" --project "$PROJECT_ID"
  fi
done

# Enabling the Compute Engine API creates the Compute Engine default service account,
# and Google usually gives it the basic role Editor on the project at the same time
# (unless an organization policy prevents automatic grants). This script gives no Owner
# or Editor role, and nothing of v1 or v2 runs as that account: the jobs of v2 run as
# their own runtime account, the Cloud Run job and service as theirs, and a Colab
# Enterprise runtime with end-user credentials (infra/README.md §8). So the binding is
# REMOVED when it exists. The account itself stays: it belongs to the Compute Engine API.
COMPUTE_DEFAULT_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
compute_editor="$(gcloud projects get-iam-policy "$PROJECT_ID" \
  --flatten 'bindings[].members' \
  --filter "bindings.role=\"roles/editor\" AND bindings.members=\"serviceAccount:${COMPUTE_DEFAULT_SA}\"" \
  --format 'value(bindings.role)')"
if [ -n "$compute_editor" ]; then
  run gcloud projects remove-iam-policy-binding "$PROJECT_ID" \
    --member "serviceAccount:${COMPUTE_DEFAULT_SA}" --role roles/editor \
    --condition=None --format=none
else
  echo "the Compute Engine default service account holds no Editor role: nothing to remove"
fi

if gcloud storage buckets describe "gs://${EXPERIMENT_BUCKET}" --project "$PROJECT_ID" \
  >/dev/null 2>&1; then
  echo "the bucket of v2: exists"
else
  # Private: uniform bucket-level access (IAM only, no object ACLs) and public access
  # prevention enforced. Standard storage in the one region of the project.
  run gcloud storage buckets create "gs://${EXPERIMENT_BUCKET}" --project "$PROJECT_ID" \
    --location "$REGION" --default-storage-class STANDARD \
    --uniform-bucket-level-access --public-access-prevention
fi
run gcloud storage buckets describe "gs://${EXPERIMENT_BUCKET}" --project "$PROJECT_ID" \
  --format='value(location,uniform_bucket_level_access,public_access_prevention)'

if bq --project_id "$PROJECT_ID" show --dataset "${PROJECT_ID}:${BQ_DATASET}" >/dev/null 2>&1; then
  echo "BigQuery dataset ${BQ_DATASET}: exists"
else
  # In the one region of the project. A new dataset is private: only the project's
  # owners, editors and viewers and the grants below reach it. Its tables are external
  # tables: their data stay as parquet files in the v2 bucket.
  run bq --project_id "$PROJECT_ID" --location "$REGION" mk --dataset \
    --description "v2: external tables over parquet files of the v2 bucket" \
    "${PROJECT_ID}:${BQ_DATASET}"
fi

service_account "$V2_RUNTIME_SERVICE_ACCOUNT_NAME" "v2: Vertex AI custom jobs run as this"
# GRANT: read, list, create and delete OBJECTS of the v2 bucket only (not the bucket
# itself, not its IAM policy). WHY: a v2 job reads the copied inputs and writes its
# state through the /gcs mount of the v2 bucket; delete is needed because Cloud Storage
# FUSE replaces or moves a file by a copy and a delete. The account gets nothing on the
# bucket of stage 3, so a v2 job can neither read nor write it. --condition=None, as on every
# unconditional bucket binding: once a bucket's policy holds a conditional binding (section 11
# adds two to this bucket), gcloud asks for a condition otherwise and the script stops.
run gcloud storage buckets add-iam-policy-binding "gs://${EXPERIMENT_BUCKET}" \
  --project "$PROJECT_ID" \
  --member "serviceAccount:${V2_RUNTIME_SA}" --role roles/storage.objectUser --condition=None --format=none
# GRANT: write log entries. WHY: the output of a v2 job goes to Cloud Logging. Nothing
# can be read with this role.
project_role "serviceAccount:${V2_RUNTIME_SA}" roles/logging.logWriter

# A custom role with FOUR permissions: create, get, list and cancel Vertex AI custom
# jobs. WHY a custom role: the predefined roles that hold them (roles/aiplatform.user,
# roles/aiplatform.editor, roles/aiplatform.admin) reach every resource of Vertex AI
# (models, endpoints, pipelines, notebooks, datasets); the operator needs custom jobs only.
if gcloud iam roles describe "$V2_JOB_OPERATOR_ROLE" --project "$PROJECT_ID" >/dev/null 2>&1; then
  echo "role ${V2_JOB_OPERATOR_ROLE}: exists"
else
  run gcloud iam roles create "$V2_JOB_OPERATOR_ROLE" --project "$PROJECT_ID" \
    --title "Run Vertex AI custom jobs" \
    --description "Create, get, list and cancel Vertex AI custom jobs (the v2 jobs of the operator)" \
    --permissions aiplatform.customJobs.create,aiplatform.customJobs.get,aiplatform.customJobs.list,aiplatform.customJobs.cancel \
    --stage GA
fi
# GRANT: the custom role above, on the project. WHY: the operator submits every v2 job,
# watches it and cancels it when needed (infra/operate.sh v2-submit, v2-wait, v2-cancel).
project_role "$OPERATOR" "projects/${PROJECT_ID}/roles/${V2_JOB_OPERATOR_ROLE}"
# GRANT: attach the runtime account of v2 jobs to a job. WHY: a job that runs as an
# account may be created only by someone who may act as that account. Given on that
# one account only.
run gcloud iam service-accounts add-iam-policy-binding "$V2_RUNTIME_SA" --project "$PROJECT_ID" \
  --member "$OPERATOR" --role roles/iam.serviceAccountUser --format=none
# GRANT: read, list, create and delete OBJECTS of the v2 bucket. WHY: the operator copies
# the inputs into it (bucket to bucket), lists and measures it, downloads the small
# records of a state and deletes throw-away states under scratch/. Its access to the
# bucket of stage 3 existed before and is not changed here.
run gcloud storage buckets add-iam-policy-binding "gs://${EXPERIMENT_BUCKET}" \
  --project "$PROJECT_ID" \
  --member "$OPERATOR" --role roles/storage.objectUser --condition=None --format=none
# GRANT: run BigQuery jobs in the project (roles/bigquery.jobUser). WHY: every query,
# also the statement that creates an external table, runs as a job of the project. The
# role reads no table and no dataset by itself.
project_role "$OPERATOR" roles/bigquery.jobUser
# GRANT: create, replace and read the tables of the ONE dataset of v2
# (roles/bigquery.dataEditor on that dataset, not on the project), by a GRANT statement
# (see dataset_role above). WHY: the operator creates the external tables over parquet
# files of the v2 bucket and queries them.
dataset_role "$OPERATOR" roles/bigquery.dataEditor

section "11. v2, stage 6: the pipeline account, the operator's pipelines, the service of v2"
# A PROPOSAL of v2-s6-m0 (docs/mlops_v2.md §18): the advisor reads it, and the user runs it.
# Vertex AI Pipelines (the user's decision 1 of 2026-12-17) runs a pipeline as an account and
# starts each of its tasks as a Vertex AI custom job. The tasks run as the runtime account of
# v2 jobs, whose two grants are not changed. Only the PIPELINE account may start custom jobs,
# so no task's own code can. No new API: Vertex AI, Cloud Run, Logging and Monitoring are
# enabled already, and a Vertex AI schedule needs no Cloud Scheduler job.
service_account "$V2_PIPELINE_SERVICE_ACCOUNT_NAME" "v2: Vertex AI pipeline runs run as this"

# A custom role for the pipeline account: create, get and cancel custom jobs (the pipeline's
# tasks); read and create the region's metadata store; create, read, list and update the run's
# metadata (artifacts, contexts, executions and their links), which Vertex AI Pipelines writes
# for every run. WHY a custom role: the predefined role the documentation names for a pipeline's
# account (roles/aiplatform.user) reaches every resource of Vertex AI (models, endpoints,
# notebooks). The list is the trial's first test: a refusal names the missing permission, and
# the user decides (docs/mlops_v2.md §21, question 6).
if gcloud iam roles describe "$V2_PIPELINE_RUNNER_ROLE" --project "$PROJECT_ID" >/dev/null 2>&1; then
  echo "role ${V2_PIPELINE_RUNNER_ROLE}: exists"
else
  run gcloud iam roles create "$V2_PIPELINE_RUNNER_ROLE" --project "$PROJECT_ID" \
    --title "Run the tasks of v2 pipelines" \
    --description "Start and watch custom jobs and record a pipeline run's metadata (the v2 pipeline account)" \
    --permissions aiplatform.customJobs.create,aiplatform.customJobs.get,aiplatform.customJobs.cancel,aiplatform.metadataStores.get,aiplatform.metadataStores.create,aiplatform.artifacts.create,aiplatform.artifacts.get,aiplatform.artifacts.list,aiplatform.artifacts.update,aiplatform.contexts.create,aiplatform.contexts.get,aiplatform.contexts.list,aiplatform.contexts.update,aiplatform.contexts.addContextArtifactsAndExecutions,aiplatform.contexts.addContextChildren,aiplatform.executions.create,aiplatform.executions.get,aiplatform.executions.list,aiplatform.executions.update,aiplatform.executions.addExecutionEvents \
    --stage GA
fi
# GRANT: the custom role above, on the project, to the pipeline account. WHY: a pipeline run
# starts every task as a custom job, watches it, cancels it when the run is cancelled, and
# records the run in the region's metadata store.
project_role "serviceAccount:${V2_PIPELINE_SA}" "projects/${PROJECT_ID}/roles/${V2_PIPELINE_RUNNER_ROLE}"
# GRANT: attach the runtime account of v2 jobs to a custom job, to the pipeline account. WHY:
# the tasks run as that account (the state, the inputs, the logs); a job that runs as an
# account may be created only by someone who may act as it. Given on that one account only.
run gcloud iam service-accounts add-iam-policy-binding "$V2_RUNTIME_SA" --project "$PROJECT_ID" \
  --member "serviceAccount:${V2_PIPELINE_SA}" --role roles/iam.serviceAccountUser --format=none
# The IAM condition of the next grant: the bucket itself (to list) and the objects below the
# pipeline root. A bucket with uniform bucket-level access takes conditions on its bindings.
PIPELINE_ROOT_CONDITION="$(mktemp)"
cat > "$PIPELINE_ROOT_CONDITION" <<EOF
expression: resource.name == "projects/_/buckets/${EXPERIMENT_BUCKET}" || resource.name.startsWith("projects/_/buckets/${EXPERIMENT_BUCKET}/objects/${V2_PIPELINES_FOLDER}/")
title: v2 pipeline root only
description: the v2 bucket itself (listing) and the objects below its pipeline root
EOF
# GRANT: read, list, create and delete OBJECTS below pipelines/ of the v2 bucket only, to the
# pipeline account (the condition above). WHY: Vertex AI writes a run's task outputs and
# metadata below the pipeline root. The account reaches no input and no state.
run gcloud storage buckets add-iam-policy-binding "gs://${EXPERIMENT_BUCKET}" \
  --project "$PROJECT_ID" --member "serviceAccount:${V2_PIPELINE_SA}" \
  --role roles/storage.objectUser --condition-from-file "$PIPELINE_ROOT_CONDITION" --format=none
rm "$PIPELINE_ROOT_CONDITION"

# A custom role for the operator: create, get, list and cancel pipeline runs; create, get, list,
# update (pause, resume) and delete schedules; get the metadata store. WHY a custom role: as for
# custom jobs (section 10), the predefined roles reach every resource of Vertex AI. The existing
# role V2_JOB_OPERATOR_ROLE is left as it is.
if gcloud iam roles describe "$V2_PIPELINE_OPERATOR_ROLE" --project "$PROJECT_ID" >/dev/null 2>&1; then
  echo "role ${V2_PIPELINE_OPERATOR_ROLE}: exists"
else
  run gcloud iam roles create "$V2_PIPELINE_OPERATOR_ROLE" --project "$PROJECT_ID" \
    --title "Run v2 pipelines" \
    --description "Create, get, list and cancel Vertex AI pipeline runs and manage their schedules (the operator)" \
    --permissions aiplatform.pipelineJobs.create,aiplatform.pipelineJobs.get,aiplatform.pipelineJobs.list,aiplatform.pipelineJobs.cancel,aiplatform.schedules.create,aiplatform.schedules.get,aiplatform.schedules.list,aiplatform.schedules.update,aiplatform.schedules.delete,aiplatform.metadataStores.get \
    --stage GA
fi
# GRANT: the custom role above, on the project, to the operator. WHY: the operator submits,
# watches and cancels every pipeline run, and creates and deletes the trial's and the replay's
# schedules (infra/operate.sh).
project_role "$OPERATOR" "projects/${PROJECT_ID}/roles/${V2_PIPELINE_OPERATOR_ROLE}"
# GRANT: attach the pipeline account to a pipeline run or a schedule, to the operator. WHY: a
# run that runs as an account may be created only by someone who may act as it (the
# documentation: the submitter gets this role on the account). Given on that one account only.
run gcloud iam service-accounts add-iam-policy-binding "$V2_PIPELINE_SA" --project "$PROJECT_ID" \
  --member "$OPERATOR" --role roles/iam.serviceAccountUser --format=none
# GRANT: create access tokens for the pipeline account (roles/iam.serviceAccountTokenCreator),
# ON THAT ONE ACCOUNT ONLY, to Vertex AI's service agent (the Google-managed account
# service-<project number>@gcp-sa-aiplatform.iam.gserviceaccount.com). WHY: Vertex AI runs a
# pipeline as the pipeline account by getting a token for it; the trial's first run was refused
# without this grant, which names this role (v2-s6-m0, 2026-12-17). The service agent gets
# nothing else here, and teardown.sh removes the grant with the account.
run gcloud iam service-accounts add-iam-policy-binding "$V2_PIPELINE_SA" --project "$PROJECT_ID" \
  --member "serviceAccount:service-${PROJECT_NUMBER}@gcp-sa-aiplatform.iam.gserviceaccount.com" \
  --role roles/iam.serviceAccountTokenCreator --format=none

# For m2: the runtime account of v2's service (the user's decision 3 of 2026-12-17). v1's
# service and its account are not changed.
service_account "$V2_SERVICE_RUNTIME_SERVICE_ACCOUNT_NAME" "v2: the recommendation service of v2 runs as this"
STAGE6_STATES_CONDITION="$(mktemp)"
cat > "$STAGE6_STATES_CONDITION" <<EOF
expression: resource.name == "projects/_/buckets/${EXPERIMENT_BUCKET}" || resource.name.startsWith("projects/_/buckets/${EXPERIMENT_BUCKET}/objects/${V2_STAGE6_STATES_PREFIX}")
title: v2 stage-6 states only
description: the v2 bucket itself (listing) and the objects of the stage-6 state roots
EOF
# GRANT: read and list OBJECTS of the stage-6 state roots of the v2 bucket only, to the
# service's account (the condition above). It cannot write or delete one. WHY: the service
# mounts the pipeline's state read-only and loads the current release's serving form from it.
# It reaches no input and no state of stages 1-5.
run gcloud storage buckets add-iam-policy-binding "gs://${EXPERIMENT_BUCKET}" \
  --project "$PROJECT_ID" --member "serviceAccount:${V2_SERVICE_RUNTIME_SA}" \
  --role roles/storage.objectViewer --condition-from-file "$STAGE6_STATES_CONDITION" --format=none
rm "$STAGE6_STATES_CONDITION"
# v2-s6-m2 (2026-12-22, a proposal until the user runs it): the service's first start was
# refused. Cloud Run mounts one folder of the bucket (only-dir), and Cloud Storage FUSE then
# asks for the storage layout of that folder: storage.objects.list on the resource
# projects/_/buckets/<bucket>/folders/states/s6..., which the condition above does not name (it
# names the bucket and the objects). A second binding, so the first one stays as it is.
STAGE6_FOLDERS_CONDITION="$(mktemp)"
cat > "$STAGE6_FOLDERS_CONDITION" <<EOF
expression: resource.name.startsWith("projects/_/buckets/${EXPERIMENT_BUCKET}/folders/${V2_STAGE6_STATES_PREFIX}")
title: v2 stage-6 state folders only
description: the folder names of the stage-6 state roots, which a folder mount asks for
EOF
# GRANT: read and list the FOLDERS of the stage-6 state roots of the v2 bucket only, to the
# service's account (the condition above). WHY: without it the read-only mount of the
# pipeline's state fails and the service cannot start. It adds no object to what the account
# reads: the objects it may read are those of the grant above.
run gcloud storage buckets add-iam-policy-binding "gs://${EXPERIMENT_BUCKET}" \
  --project "$PROJECT_ID" --member "serviceAccount:${V2_SERVICE_RUNTIME_SA}" \
  --role roles/storage.objectViewer --condition-from-file "$STAGE6_FOLDERS_CONDITION" --format=none
rm "$STAGE6_FOLDERS_CONDITION"
# GRANT: write log entries, to the service's account. WHY: the service's request lines and
# alert lines go to Cloud Logging. Nothing can be read with this role.
project_role "serviceAccount:${V2_SERVICE_RUNTIME_SA}" roles/logging.logWriter
# GRANT: attach the service's account to a Cloud Run service, to the operator. WHY: the
# operator creates v2's service, which runs as that account. Given on that one account only.
run gcloud iam service-accounts add-iam-policy-binding "$V2_SERVICE_RUNTIME_SA" --project "$PROJECT_ID" \
  --member "$OPERATOR" --role roles/iam.serviceAccountUser --format=none

section "Done"
cat <<EOF
setup finished: APIs enabled; repository, 7 service accounts and 4 custom roles in all
(stage 3: 4 accounts and 1 role; v2's jobs: 1 and 1; stage 6: 2 and 2),
workload identity pool and provider exist; the operator's and the deployer's roles are
in place; 1 email notification channel and ${N_POLICIES} alert policies exist (10 expected).
v2 (v2-s1-m0): the bucket of v2, the dataset ${BQ_DATASET}, the runtime account of v2 jobs
and the custom role ${V2_JOB_OPERATOR_ROLE} exist; the operator's v2 roles are in place.
stage 6 (v2-s6-m0): the pipeline account, the runtime account of v2's service and the custom
roles ${V2_PIPELINE_RUNNER_ROLE} and ${V2_PIPELINE_OPERATOR_ROLE} exist; their grants are in place.
REMINDER: raise the billing budget and check the Vertex AI quota of the machine types
in ${REGION} before the first v2 job; this script cannot see either.

Three GitHub repository SECRETS for the image workflow (.github/workflows/image.yml)
and the deploy workflow (.github/workflows/deploy.yml). M14 needs NO new secret.
Set them at  https://github.com/${GITHUB_REPOSITORY}/settings/secrets/actions
("New repository secret"), or with the gh CLI. They are names, not keys; they are stored
as secrets so that GitHub masks them in the public workflow log.

  GCP_WORKLOAD_IDENTITY_PROVIDER = projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${WIF_POOL}/providers/${WIF_PROVIDER}
  GCP_DEPLOYER_SERVICE_ACCOUNT   = ${DEPLOYER_SA}
  GCP_IMAGE_REPOSITORY           = ${REGION}-docker.pkg.dev/${PROJECT_ID}/${ARTIFACT_REPOSITORY}/${IMAGE_NAME}
EOF
