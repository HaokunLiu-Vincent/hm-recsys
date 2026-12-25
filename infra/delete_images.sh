#!/usr/bin/env bash
# infra/delete_images.sh: delete the container images that the clean-up gives up (v2-s7-m0,
# docs/mlops_v2.md §13.6). THIS MILESTONE ONLY.
#
# WHO RUNS IT: the owner of the project, signed in with `gcloud auth login`. The operator account
# reads the registry and cannot delete from it, and that stays so.
#
#     bash infra/delete_images.sh             # what it would delete; deletes nothing
#     bash infra/delete_images.sh --delete    # deletes it
#
# WHAT IT DELETES: the images of results/v2_s7_m0/images_delete.csv, each by its digest, with the one
# tag that points to it. Nothing by a tag, a pattern or a repository. Artifact Registry has no soft
# delete: an image is gone at once. It can be built again from its commit, which is its tag.
#
# WHEN IT REFUSES, before the first deletion:
#   - one of the two lists is not the committed one, or a digest is on both;
#   - an image that stays (images_keep.csv) is not in the registry;
#   - a Cloud Run service, one of its revisions, or a job runs an image of the delete list;
#   - with --delete: configs/v2/stage7_word.yaml, the user's word, does not name the list with the
#     sha256 it has now.
#
# An image that is gone already is skipped, so the script can be run again. It ends with what the
# registry holds. What it prints names an image by its role and digest, never by its address, so
# its lines can be pasted anywhere.

set -euo pipefail

cd "$(dirname "$0")/.."
KEEP_LIST=results/v2_s7_m0/images_keep.csv
DELETE_LIST=results/v2_s7_m0/images_delete.csv
WORD=configs/v2/stage7_word.yaml

DELETE=no
case "${1:-}" in
  "") ;;
  --delete) DELETE=yes ;;
  *) echo "unknown argument: $1 (only --delete is known)"; exit 1 ;;
esac
if [ ! -f infra/.env ]; then
  echo "infra/.env is missing; nothing is deleted."
  exit 1
fi
set -a
# shellcheck disable=SC1091
. infra/.env
set +a
: "${PROJECT_ID:?}" "${REGION:?}" "${ARTIFACT_REPOSITORY:?}" "${IMAGE_NAME:?}"
REPOSITORY="${REGION}-docker.pkg.dev/${PROJECT_ID}/${ARTIFACT_REPOSITORY}"

refuse() {
  echo "refused: $*; nothing was deleted by this run."
  exit 1
}

# gcloud's answers go into this folder and are read from there.
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# The address of an image's repository, by its role in the lists.
address_of() {
  case "$1" in
    pipeline) echo "${REPOSITORY}/${IMAGE_NAME}" ;;
    GPU) echo "${REPOSITORY}/${IMAGE_NAME}-gpu" ;;
    "v2's service") echo "${REPOSITORY}/${IMAGE_NAME}-serving-v2" ;;
    "v1's service") echo "${REPOSITORY}/${IMAGE_NAME}-serving" ;;
    *) echo "no repository is known for the role $1" >&2; return 1 ;;
  esac
}

# Every image of the registry, a line each: <address of its repository>@<digest>.
list_registry() {
  gcloud artifacts docker images list "$REPOSITORY" --project "$PROJECT_ID" \
    --format 'value(package,version)' 2>"${WORK}/errors" | tr '\t' '@' | sort -u
}

# A list as lines <address of its repository>@<digest>, sorted.
addresses_of_list() {
  tail -n +2 "$1" | while IFS=, read -r role digest _; do
    printf '%s@%s\n' "$(address_of "$role")" "$digest"
  done | sort
}

echo "== 1. The two lists"
for list in "$KEEP_LIST" "$DELETE_LIST"; do
  git ls-files --error-unmatch "$list" >/dev/null 2>&1 || refuse "${list} is not committed"
  git diff --quiet HEAD -- "$list" || refuse "${list} is not the committed one"
  if tail -n +2 "$list" | cut -d, -f2 | grep -Evq '^sha256:[0-9a-f]{64}$'; then
    refuse "${list} holds a line without a digest"
  fi
done
addresses_of_list "$KEEP_LIST" >"${WORK}/keep"
addresses_of_list "$DELETE_LIST" >"${WORK}/delete"
[ -s "${WORK}/keep" ] && [ -s "${WORK}/delete" ] || refuse "a list is empty"
[ -z "$(comm -12 "${WORK}/keep" "${WORK}/delete")" ] || refuse "a digest is on both lists"
sha256="$(shasum -a 256 "$DELETE_LIST" | cut -d' ' -f1)"
echo "$(wc -l <"${WORK}/keep" | tr -d ' ') images stay; $(wc -l <"${WORK}/delete" | tr -d ' ') are on the delete list, sha256 ${sha256}"

echo "== 2. The registry"
list_registry >"${WORK}/registry" || refuse "the registry could not be listed"
[ -z "$(comm -23 "${WORK}/keep" "${WORK}/registry")" ] || refuse "an image that stays is not in the registry"
comm -12 "${WORK}/delete" "${WORK}/registry" >"${WORK}/there"
echo "$(wc -l <"${WORK}/registry" | tr -d ' ') images; $(wc -l <"${WORK}/there" | tr -d ' ') of the delete list are there," \
  "$(comm -23 "${WORK}/delete" "${WORK}/registry" | wc -l | tr -d ' ') are gone already"

echo "== 3. What Cloud Run runs"
# Every service and every job, in every region, and every revision of a service of our region:
# traffic can go to an older one. Anything that names an image without a digest stops the script.
{
  gcloud run services list --project "$PROJECT_ID" --quiet \
    --format 'value(spec.template.spec.containers[].image)' &&
    gcloud run revisions list --project "$PROJECT_ID" --region "$REGION" --quiet \
      --format 'value(spec.containers[].image)' &&
    gcloud run jobs list --project "$PROJECT_ID" --quiet \
      --format 'value(spec.template.spec.template.spec.containers[].image)'
} >"${WORK}/images_run" 2>"${WORK}/errors" || refuse "Cloud Run could not be asked"
tr ';' '\n' <"${WORK}/images_run" | grep . | sort -u >"${WORK}/running" || true
[ -s "${WORK}/running" ] || refuse "Cloud Run named no image at all"
! grep -vq '@sha256:' "${WORK}/running" || refuse "something runs an image that is named without a digest"
cut -d@ -f2 "${WORK}/running" | sort -u >"${WORK}/running_digests"
runs_and_goes="$(cut -d@ -f2 "${WORK}/delete" | sort | comm -12 - "${WORK}/running_digests" | tr '\n' ' ')"
[ -z "$runs_and_goes" ] || refuse "a service or a job runs an image of the delete list: ${runs_and_goes% }"
echo "$(wc -l <"${WORK}/running_digests" | tr -d ' ') digests are run; none is on the delete list"

echo "== 4. The images to delete"
while IFS=, read -r role digest tag _; do
  if grep -Fxq "$(address_of "$role")@${digest}" "${WORK}/there"; then
    echo "${role}, ${digest}, built from ${tag}"
  fi
done < <(tail -n +2 "$DELETE_LIST")
if [ "$DELETE" = no ]; then
  echo "This was a dry run: nothing was deleted. With --delete the images above go."
  exit 0
fi
[ -f "$WORD" ] || refuse "${WORD} does not exist: the user's word is not recorded"
grep -Eq "^  images_delete\.csv: \"?${sha256}\"?\$" "$WORD" || refuse "the user's word names another sha256 than the list has"

echo "== 5. Deleting"
count=0
while IFS= read -r image; do
  # --delete-tags: an image whose tag still points to it cannot be deleted without it.
  if ! gcloud artifacts docker images delete "$image" --project "$PROJECT_ID" --delete-tags --quiet \
    >"${WORK}/answer" 2>&1 </dev/null; then
    # An answer can name the project, the account that asked, and both again inside a coded link.
    grep -Eiv 'troubleshoot|error_?info' "${WORK}/answer" |
      sed -E "s#${REPOSITORY}#<repository>#g; s#${PROJECT_ID}#<project>#g; s#[^ ]+@[^ ]+\\.[^ ]+#<account>#g" || true
    echo "stopped after ${count} images: ${image#*@} was not deleted. Run the script again."
    exit 1
  fi
  count=$((count + 1))
  echo "${count}: ${image#*@} is deleted"
done <"${WORK}/there"

echo "== 6. What the registry holds now"
list_registry >"${WORK}/registry"
while IFS=, read -r role digest tag _; do
  if grep -Fxq "$(address_of "$role")@${digest}" "${WORK}/registry"; then
    echo "${role}, ${digest}, built from ${tag}"
  fi
done < <(tail -n +2 "$KEEP_LIST")
others="$(comm -13 "${WORK}/keep" "${WORK}/registry" | wc -l | tr -d ' ')"
missing="$(comm -23 "${WORK}/keep" "${WORK}/registry" | wc -l | tr -d ' ')"
echo "deleted by this run: ${count}; in the registry: $(wc -l <"${WORK}/registry" | tr -d ' ') images;" \
  "of the images that stay ${missing} are missing; others: ${others}"
[ "$others" -eq 0 ] && [ "$missing" -eq 0 ]
