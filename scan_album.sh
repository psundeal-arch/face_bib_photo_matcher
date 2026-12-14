#!/bin/bash
# Scan one album's URL list into index.db.
#
# Usage: [EVENT_LABEL="<race>"] [CLUSTER=1] ./scan_album.sh <reports_dir>/<name>.urls.json [workers]
#   writes into index.db and then <reports_dir>/<name>.json.
#
# Clustering faces into people is NOT part of a scan: the site shows an album
# while it is still being scanned, and whether to group this album's faces into
# people is a separate decision, taken once the photographs are all in. Run
# ./cluster_album.sh on the report when you want it, or pass CLUSTER=1 here to
# chain it onto a scan that finishes cleanly.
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

if [ "${CLUSTER:-0}" = "1" ]; then
  EVENT_LABEL="${EVENT_LABEL:-}" ./cluster_album.sh "$REPORT"
else
  echo "[$(date -Is)] people not clustered (default). To group this album's faces:"
  echo "    EVENT_LABEL=\"${EVENT_LABEL:-<race>}\" ./cluster_album.sh $REPORT"
fi

echo "[$(date -Is)] album ready: $REPORT"
