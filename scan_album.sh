#!/bin/bash
# Scan one album's URL list and build its people index.
#
# Usage: [EVENT_LABEL="<race>"] ./scan_album.sh <reports_dir>/<name>.urls.json [workers]
#   writes into index.db, then <reports_dir>/<name>.json and <name>.persons.json,
#   and finally imports those people into the database, which is what the site
#   reads. A gallery that is only a sidecar file is invisible to the site.
#
# EVENT_LABEL is which event the photos belong to, and must match the label in
# config.yaml's race_reports. Several albums of one race (the Redmond locations)
# share a label on purpose. Without it the album title in the URL list is used,
# which is right for a one-album race and wrong for everything else.
#
# Three workers at two threads each measured fastest on this 8-vCPU box, with
# and without bib OCR; onnxruntime would otherwise give each worker's models a
# thread per core, so three workers asked for 24. See README, "Parallelism sweep".
#
# Runs at low priority inside a memory-capped cgroup: this box also serves other
# people's applications, and an uncapped scan of 24MP originals once grew to 13 GB
# and set off the kernel's OOM killer. Exits non-zero, without publishing anything,
# if any step fails.
set -euo pipefail
cd /home/paulsun/face_bib_photo_matcher

URLS="$1"
WORKERS="${2:-3}"
REPORT="${URLS%.urls.json}.json"
PART="$REPORT.part"
DIR="$(dirname "$URLS")"

[ -f "$URLS" ] || { echo "no such url list: $URLS"; exit 2; }
echo "[$(date -Is)] scanning $(python3 -c "import json;print(len(json.load(open('$URLS'))['urls']))") photos -> $REPORT"

sudo -n systemd-run --scope --quiet -p MemoryMax=7G --uid="$(id -un)" \
  --working-directory="$PWD" \
  nice -n 15 .venv/bin/python src/scan_url_list.py "$URLS" "$PART" \
  --workers "$WORKERS" --intra-op-threads "${INTRA_OP_THREADS:-2}" --provider cpu \
  ${EVENT_LABEL:+--event-label "$EVENT_LABEL"} 2>&1 \
  | grep --line-buffered -vE 'FutureWarning|tform\.estimate|find model|model ignore|Applied providers|set det-size'

# The scan's own record is in the database now; this file is the export it
# writes at the end, so its absence means the scan did not reach the end.
# Re-running resumes from what the database already holds.
grep -q '"summary"' "$PART" 2>/dev/null || { echo "[$(date -Is)] scan did not finish; re-run to resume (progress is in index.db)"; exit 1; }
mv "$PART" "$REPORT"

echo "[$(date -Is)] building people index"
SIDECAR="${REPORT%.json}.persons.json"
PREVIOUS=""
if [ -f "$SIDECAR" ]; then
  # Keep a copy: the import reads it to hand the same person ids back out, so
  # that bookmarks and shared links survive a re-clustering.
  PREVIOUS="$(mktemp)"
  cp "$SIDECAR" "$PREVIOUS"
fi

.venv/bin/python src/build_person_index.py "$DIR/" --face-crops --provider cpu --min-samples 2 2>&1 \
  | grep -E 'ignoring|owners|merges|persons \('

# Where this event's gallery is built. A race photographed at several
# locations has a merged sidecar elsewhere (publish_merged.sh), and importing
# this one album's people would add a second, overlapping set of people to
# the same event.
GALLERY_DIR="$(.venv/bin/python src/event_gallery_dir.py "${EVENT_LABEL:-}")"

if [ -z "${EVENT_LABEL:-}" ]; then
  echo "[$(date -Is)] no EVENT_LABEL, so these people stay in the sidecar only"
elif [ -n "$GALLERY_DIR" ] && [ "${GALLERY_DIR%/}" != "${DIR%/}" ]; then
  echo "[$(date -Is)] $EVENT_LABEL's gallery comes from $GALLERY_DIR; run publish_merged.sh"
else
  echo "[$(date -Is)] importing people into index.db"
  .venv/bin/python src/index_db.py ingest-persons "$SIDECAR" \
    --event-label "$EVENT_LABEL" \
    ${PREVIOUS:+--inherit-ids "$PREVIOUS"} 2>&1 | tail -3
fi

if [ -n "$PREVIOUS" ]; then rm -f "$PREVIOUS"; fi

echo "[$(date -Is)] album ready: $REPORT"
