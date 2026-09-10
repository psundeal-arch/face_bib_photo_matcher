#!/bin/bash
# Re-scan the photos a bib change could affect, fold them back, republish.
# Runs at low priority: this box also serves other people's applications.
set -e
cd /home/paulsun/face_bib_photo_matcher

URLS=/tmp/rescan.urls.json
OUT=/tmp/rescan_report.json
DIRS="reports_redmond_startline reports_redmond_bearcreek reports_redmond_85thstbridge
      reports_redmond_redmondcityhall reports_redmond_116thbridge reports_redmond_finishline4"

echo "[$(date -Is)] re-scanning $(python3 -c "import json;print(len(json.load(open('$URLS'))['urls']))") photos"
nice -n 15 .venv/bin/python src/scan_url_list.py "$URLS" "$OUT" \
  --workers 3 --provider cpu 2>&1 | grep --line-buffered -E '^\[|checkpoint|DONE|Traceback'

echo "[$(date -Is)] folding results back into the album reports"
.venv/bin/python src/apply_rescan.py "$OUT" $DIRS

echo "[$(date -Is)] rebuilding the gallery"
./publish_merged.sh
echo "[$(date -Is)] rescan complete"
