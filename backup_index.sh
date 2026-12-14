#!/bin/bash
# Back up the index database and its vectors.
#
# The site reads nothing else now: lose these two files and the galleries,
# the person ids people have bookmarked, and every manual correction go with
# them. The scan reports can rebuild the photos and faces, but not the ids.
#
# sqlite3's .backup is used rather than cp because the database is live: a
# copied file can land mid-transaction, and WAL means the data may not even
# be in the file yet. The vector file is append-only, so rsync moves only
# the new tail.
#
#   ./backup_index.sh                     # local snapshot under backups/
#   ./backup_index.sh /mnt/elsewhere      # and a copy somewhere else
set -euo pipefail
cd "$(dirname "$0")"

DB=${INDEX_DB:-index.db}
VECTORS=${VECTORS:-embeddings.f32}
KEEP=${KEEP:-7}
DEST=${1:-}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=backups
mkdir -p "$OUT"

[ -f "$DB" ] || { echo "no database at $DB"; exit 1; }

echo "[$(date -Is)] backing up $DB"
.venv/bin/python - "$DB" "$OUT/index-$STAMP.db" <<'PY'
import sqlite3, sys
source, target = sys.argv[1], sys.argv[2]
# .backup copies a consistent snapshot of a database that is being written to.
with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as src, sqlite3.connect(target) as dst:
    src.backup(dst)
    rows = dst.execute("SELECT COUNT(*) FROM face").fetchone()[0]
print(f"  {target}: {rows} faces")
PY

if [ -f "$VECTORS" ]; then
  cp -f "$VECTORS.meta.json" "$OUT/embeddings-$STAMP.meta.json" 2>/dev/null || true
  # One copy of the vectors, updated in place: it is 336 MB and append-only,
  # so keeping a dated copy of each run would fill the disk for nothing.
  rsync -a --inplace "$VECTORS" "$OUT/embeddings.f32"
  echo "  $OUT/embeddings.f32: $(du -h "$OUT/embeddings.f32" | cut -f1)"
fi

# A backup is only a backup once it is somewhere else.
if [ -n "$DEST" ]; then
  echo "[$(date -Is)] copying to $DEST"
  rsync -a --inplace "$OUT/index-$STAMP.db" "$OUT/embeddings.f32" "$OUT/embeddings-$STAMP.meta.json" "$DEST/"
fi

ls -1t "$OUT"/index-*.db | tail -n +$((KEEP + 1)) | xargs -r rm -f
ls -1t "$OUT"/embeddings-*.meta.json | tail -n +$((KEEP + 1)) | xargs -r rm -f
echo "[$(date -Is)] done, keeping $KEEP snapshots"
