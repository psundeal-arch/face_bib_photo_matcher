#!/bin/bash
# Sequential scan queue for the remaining Redmond albums.
# Smallest first, so a problem surfaces in an hour instead of twelve.
# Skips any album whose report already exists, so it is safe to re-run.
cd /home/paulsun/face_bib_photo_matcher

echo "[$(date -Is)] waiting for any running scan to finish"
while pgrep -f scan_url_list >/dev/null; do sleep 60; done
echo "[$(date -Is)] queue starting"

for SLUG in bearcreek 85thstbridge redmondcityhall 116thbridge finishline4; do
  DIR=reports_redmond_$SLUG
  URLS=$DIR/redmond-$SLUG.urls.json
  OUT=$DIR/redmond-$SLUG.json
  if [ -s "$OUT" ]; then echo "[$(date -Is)] SKIP $SLUG (report exists)"; continue; fi
  N=$(python3 -c "import json;print(len(json.load(open('$URLS'))['urls']))")
  echo "[$(date -Is)] === $SLUG: $N photos ==="
  .venv/bin/python src/scan_url_list.py "$URLS" "$OUT.part" --workers 4 --provider cpu \
    --event-label "Redmond Harvest Half 2026" 2>&1 \
    | grep --line-buffered -E '^\[|DONE|Error|Traceback'
  if [ -s "$OUT.part" ]; then
    mv "$OUT.part" "$OUT"     # only publish a complete report
    echo "[$(date -Is)] $SLUG done -> $OUT"
  else
    echo "[$(date -Is)] $SLUG FAILED (no report written)"
  fi
done
echo "[$(date -Is)] queue complete"
