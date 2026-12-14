#!/bin/bash
# Cluster one album's faces into people and import them into index.db.
#
# Usage: [EVENT_LABEL="<race>"] ./cluster_album.sh <reports_dir>/<name>.json
#
# Split out of scan_album.sh, which no longer does this by default: a scan is
# worth publishing on its own -- the gallery shows an album while it is still
# being scanned -- and clustering is a separate decision, made once the
# photographs are all in rather than at the end of every partial run.
#
# EVENT_LABEL must match the label in config.yaml's race_reports. Without it
# the people stay in the sidecar and never reach the site.
set -euo pipefail
cd /home/paulsun/face_bib_photo_matcher

REPORT="$1"
DIR="$(dirname "$REPORT")"
[ -f "$REPORT" ] || { echo "no such report: $REPORT"; exit 2; }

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
echo "[$(date -Is)] people ready for $REPORT"
