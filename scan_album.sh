#!/bin/bash
# Scan one album's URL list and build its people index.
#
# Usage: ./scan_album.sh <reports_dir>/<name>.urls.json [workers]
#   writes <reports_dir>/<name>.json and <name>.persons.json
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
  --workers "$WORKERS" --provider cpu 2>&1 \
  | grep --line-buffered -vE 'FutureWarning|tform\.estimate|find model|Applied providers|set det-size'

grep -q '"summary"' "$PART" || { echo "[$(date -Is)] scan did not finish; checkpoint kept at $PART"; exit 1; }
mv "$PART" "$REPORT"

echo "[$(date -Is)] building people index"
.venv/bin/python src/build_person_index.py "$DIR/" --face-crops --provider cpu --min-samples 2 2>&1 \
  | grep -E 'ignoring|owners|merges|persons \('
echo "[$(date -Is)] album ready: $REPORT"
