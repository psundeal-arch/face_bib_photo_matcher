#!/bin/bash
# Rebuild the merged Redmond gallery from every album scanned so far.
#
# Clustering pools all albums, so a runner photographed at several locations is
# one card carrying their whole course. Re-run this after each album finishes;
# person ids are derived from the face, not from rank, so saved favorites and
# share links survive the rebuild.
#
# Warming matters: without it the first visitor makes the server fetch every
# source photo (GBs) while they wait.
set -e
cd /home/paulsun/face_bib_photo_matcher

LABEL="Redmond Harvest Half 2026"
OUT=reports_redmond_all/redmond-merged.persons.json

DIRS=()
for D in reports_redmond_startline reports_redmond_bearcreek reports_redmond_85thstbridge \
         reports_redmond_redmondcityhall reports_redmond_116thbridge reports_redmond_finishline4; do
  # A directory counts only once its scan has published a report.
  if ls "$D"/*.json >/dev/null 2>&1 && \
     ls "$D"/*.json | grep -qv -e '\.persons\.json$' -e '\.urls\.json$'; then
    DIRS+=("$D/")
  fi
done

[ ${#DIRS[@]} -gt 0 ] || { echo "no scanned albums yet"; exit 1; }
echo "[$(date -Is)] merging ${#DIRS[@]} albums: ${DIRS[*]}"

mkdir -p reports_redmond_all
.venv/bin/python src/build_person_index.py "${DIRS[@]}" \
  --merge-out "$OUT" --face-crops --provider cpu \
  --cosine-min 0.65 --min-samples 2 2>&1 | grep -E 'faces|clustering|face crops|merge|ignoring|owners'

echo "[$(date -Is)] warming crops"
.venv/bin/python src/warm_face_crops.py "$LABEL" --workers 6 2>&1 | tail -2

sudo -n systemctl restart face-bib-photo-matcher
sleep 2
echo "[$(date -Is)] published: $LABEL"
