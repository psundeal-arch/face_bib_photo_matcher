#!/usr/bin/env python3
"""Fetch our own copy of photographs we scanned before we started keeping one.

The scan now stores each preview while it holds the pixels, so this is for
albums scanned before that, and for filling gaps. It paces itself and stops
when the source starts refusing: Google's abuse guard answers a burst of
downloads with a 403 that is not about any particular file, and hammering it
only makes the block last longer.

    python src/warm_photo_cache.py --event "Drive Test"
    python src/warm_photo_cache.py --event "Drive Test" --delay 2 --limit 50
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import photo_cache
from image_io import decode_image_bgr

# Stop after this many refusals in a row: the source has cut us off, and the
# rest of the run would only be a longer block.
GIVE_UP_AFTER = 3


def photos_to_warm(conn, event_label: str, limit: int = 0) -> List[Tuple[str, str]]:
    """(external_id, file_name) for photos of this event with no copy yet."""
    rows = conn.execute(
        """SELECT p.external_id, p.file_name
             FROM photo p
             JOIN album a ON a.album_id = p.album_id
             JOIN event e ON e.event_id = a.event_id
            WHERE e.label = ? AND p.external_id IS NOT NULL AND p.external_id != ''
              AND p.unavailable_at IS NULL
            ORDER BY p.photo_id""",
        (event_label,),
    ).fetchall()
    out = [
        (str(row[0]), str(row[1] or ""))
        for row in rows
        if not photo_cache.path_for(str(row[0]), "preview").is_file()
    ]
    return out[:limit] if limit else out


def warm(
    external_ids: List[Tuple[str, str]],
    delay: float = 1.0,
    give_up_after: int = GIVE_UP_AFTER,
    client=None,
) -> dict:
    import drive_source

    client = client or drive_source.default_client()
    counts = {"stored": 0, "failed": 0, "bytes": 0}
    refused = 0
    for index, (external_id, name) in enumerate(external_ids):
        if index and delay:
            time.sleep(delay)
        try:
            raw = client.download(external_id)
        except drive_source.DriveThrottled as exc:
            refused += 1
            print(f"  refused ({refused}/{give_up_after}): {exc}", flush=True)
            if refused >= give_up_after:
                print("  the source has cut us off; stopping. Re-run later.", flush=True)
                counts["stopped_early"] = True
                break
            continue
        except Exception as exc:  # noqa: BLE001
            counts["failed"] += 1
            print(f"  {name or external_id}: {exc}", flush=True)
            continue
        refused = 0
        image = decode_image_bgr(raw, max_long_edge=photo_cache.PREVIEW_LONG_EDGE)
        payload = photo_cache.encode_preview(image) if image is not None else None
        if not payload:
            counts["failed"] += 1
            continue
        photo_cache.write(external_id, "preview", payload)
        counts["stored"] += 1
        counts["bytes"] += len(payload)
        if counts["stored"] % 25 == 0:
            print(f"  {counts['stored']} stored", flush=True)
    return counts


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default="index.db")
    ap.add_argument("--event", required=True)
    ap.add_argument("--delay", type=float, default=1.0,
                    help="seconds between downloads (default 1)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    import sqlite3

    db_path = Path(args.db)
    if not db_path.is_file():
        print(f"no database at {db_path}")
        return 1
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)

    todo = photos_to_warm(conn, args.event, args.limit)
    print(f"{args.event}: {len(todo)} photos without a local copy -> {photo_cache.cache_dir()}")
    if not todo:
        return 0
    counts = warm(todo, delay=args.delay)
    print(
        f"stored {counts['stored']} ({counts['bytes'] / 1048576:.0f} MB), "
        f"{counts['failed']} failed"
        + (", stopped early" if counts.get("stopped_early") else "")
    )
    return 1 if counts.get("stopped_early") else 0


if __name__ == "__main__":
    raise SystemExit(main())
