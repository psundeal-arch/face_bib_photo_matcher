#!/bin/bash
# Wait for the scan queue to drain, then rebuild and publish the merged gallery.
# Detached so a long scan does not depend on anyone watching it.
cd /home/paulsun/face_bib_photo_matcher

echo "[$(date -Is)] waiting for the scan queue"
while pgrep -f scan_queue.sh >/dev/null || pgrep -f scan_url_list >/dev/null; do
  sleep 120
done

echo "[$(date -Is)] queue drained, publishing"
./publish_merged.sh
echo "[$(date -Is)] auto-publish finished"
