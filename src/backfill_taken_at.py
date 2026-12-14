"""Recover when each already-indexed photograph was taken.

The album is the only place that knows. The bytes we fetch carry no date
we can trust, and the album's own order is only roughly chronological --
one item in seven sits out of order, mostly bursts a second apart -- so
the position in the album cannot stand in for the time.

This is a listing, not a scan: no photograph is downloaded. Only albums
whose source can be listed are visited, and a photograph the album no
longer holds keeps whatever it had.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import index_db  # noqa: E402
import photos_album_api as album_api  # noqa: E402

LISTABLE = {"google_photos"}


def albums_to_visit(
    conn: sqlite3.Connection, event_label: Optional[str]
) -> List[Dict[str, object]]:
    where = ["a.provider IN ({})".format(",".join("?" * len(LISTABLE)))]
    params: List[object] = sorted(LISTABLE)
    if event_label:
        where.append("a.event_id = (SELECT event_id FROM event WHERE label = ?)")
        params.append(event_label)
    return [
        dict(r)
        for r in conn.execute(
            f"""SELECT a.album_id, a.title, a.source_url,
                       (SELECT COUNT(*) FROM photo p
                         WHERE p.album_id = a.album_id AND p.taken_at IS NULL) AS undated
                  FROM album a
                 WHERE {' AND '.join(where)}
                 ORDER BY a.album_id""",
            params,
        )
    ]


def apply_times(
    conn: sqlite3.Connection, album_id: int, times: Dict[str, str]
) -> int:
    """Write a time onto every photograph of this album the album dated."""
    written = 0
    for url, when in times.items():
        cur = conn.execute(
            """UPDATE photo SET taken_at = ?
                WHERE album_id = ? AND source_url = ?
                  AND (taken_at IS NULL OR taken_at != ?)""",
            (when, album_id, url, when),
        )
        written += cur.rowcount
    conn.commit()
    return written


def run(conn: sqlite3.Connection, event_label: Optional[str]) -> Dict[str, int]:
    albums = albums_to_visit(conn, event_label)
    print(f"  {len(albums)} albums can be listed", flush=True)
    totals = {"albums": 0, "dated": 0, "failed": 0}
    for album in albums:
        title = str(album["title"] or "")[:34]
        try:
            _name, items = album_api.enumerate_album(str(album["source_url"]))
        except Exception as exc:  # noqa: BLE001
            print(f"  [{album['album_id']:>3}] {title:34s} could not be listed: {exc}", flush=True)
            totals["failed"] += 1
            continue
        times = {
            album_api.media_url(it): album_api.taken_at(it)
            for it in items
            if album_api.media_url(it) and album_api.taken_at(it)
        }
        written = apply_times(conn, int(album["album_id"]), times)
        totals["albums"] += 1
        totals["dated"] += written
        print(
            f"  [{album['album_id']:>3}] {title:34s} album dates {len(times):>5} items, "
            f"{written:>5} photographs given a time ({album['undated']} had none)",
            flush=True,
        )
        time.sleep(1)
    return totals


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-label", default=None)
    parser.add_argument("--db", default=None)
    args = parser.parse_args(argv)

    db_path, _ = index_db.default_paths(args.db, None)
    conn = index_db.open_db(db_path)
    totals = run(conn, args.event_label)
    print(
        f"  {totals['dated']} photographs now carry a time, from "
        f"{totals['albums']} albums ({totals['failed']} could not be listed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
