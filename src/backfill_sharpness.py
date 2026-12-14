"""Measure how much detail each already-indexed face holds.

Faces scanned before `face_quality` existed have no sharpness recorded, and
the measure needs the photograph itself. Fetching every photograph again is
the price of not re-running detection on all of them: one download, every
face in that picture measured at once.

Resumable by construction -- it only ever looks at faces whose sharpness is
still null, so interrupting it and starting again continues where it was.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

import face_quality  # noqa: E402
import index_db  # noqa: E402
import photo_urls  # noqa: E402

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def photos_to_measure(
    conn: sqlite3.Connection, event_label: Optional[str], album_id: Optional[int]
) -> List[Dict[str, object]]:
    """Photographs that still hold a face nobody has measured."""
    where = ["f.sharpness IS NULL", "f.bbox_l IS NOT NULL", "p.unavailable_at IS NULL"]
    params: List[object] = []
    if album_id is not None:
        where.append("p.album_id = ?")
        params.append(album_id)
    if event_label:
        where.append("a.event_id = (SELECT event_id FROM event WHERE label = ?)")
        params.append(event_label)
    rows = conn.execute(
        f"""SELECT p.photo_id, p.source_url, COUNT(*) AS faces
              FROM face f
              JOIN photo p ON p.photo_id = f.photo_id
              JOIN album a ON a.album_id = p.album_id
             WHERE {' AND '.join(where)}
             GROUP BY p.photo_id
             ORDER BY p.photo_id""",
        params,
    ).fetchall()
    return [dict(r) for r in rows]


def faces_by_photo(
    conn: sqlite3.Connection, photo_ids: List[int]
) -> Dict[int, List[Dict[str, object]]]:
    """Every unmeasured face, in one pass and on this thread.

    A sqlite3 connection belongs to the thread that made it, and the download
    pool is where the waiting happens -- so the database work all happens
    here, before any of it starts.
    """
    out: Dict[int, List[Dict[str, object]]] = {}
    for chunk_start in range(0, len(photo_ids), 500):
        chunk = photo_ids[chunk_start:chunk_start + 500]
        marks = ",".join("?" * len(chunk))
        for row in conn.execute(
            f"""SELECT photo_id, face_id, bbox_l, bbox_t, bbox_r, bbox_b
                  FROM face
                 WHERE photo_id IN ({marks})
                   AND sharpness IS NULL AND bbox_l IS NOT NULL""",
            chunk,
        ):
            out.setdefault(int(row["photo_id"]), []).append(dict(row))
    return out


def measure_photo(
    session: requests.Session, url: str, faces: List[Dict[str, object]]
) -> List[Tuple[int, Optional[float]]]:
    """Every unmeasured face in one photograph, from one download."""
    if cv2 is None:
        return []
    try:
        raw = session.get(photo_urls.photo_scan_url(url), timeout=90).content
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return []
    if image is None:
        return []
    out: List[Tuple[int, Optional[float]]] = []
    for face in faces:
        value = face_quality.sharpness_of(
            image,
            (face["bbox_l"], face["bbox_t"], face["bbox_r"], face["bbox_b"]),
        )
        if value is not None:
            out.append((int(face["face_id"]), value))
    return out


def run(
    conn: sqlite3.Connection,
    event_label: Optional[str],
    album_id: Optional[int],
    workers: int = 8,
    progress_every: int = 200,
) -> Dict[str, int]:
    photos = photos_to_measure(conn, event_label, album_id)
    todo = sum(int(p["faces"]) for p in photos)
    print(f"  {len(photos)} photographs hold {todo} faces nobody has measured", flush=True)
    stats = {"photographs": 0, "measured": 0, "unreadable": 0}
    if not photos:
        return stats

    session = requests.Session()
    session.headers["user-agent"] = USER_AGENT
    started = time.time()
    by_photo = faces_by_photo(conn, [int(p["photo_id"]) for p in photos])

    def work(photo: Dict[str, object]) -> Tuple[int, List[Tuple[int, Optional[float]]]]:
        photo_id = int(photo["photo_id"])
        return photo_id, measure_photo(
            session, str(photo["source_url"]), by_photo.get(photo_id, [])
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for photo_id, results in pool.map(work, photos):
            stats["photographs"] += 1
            if not results:
                stats["unreadable"] += 1
            for face_id, value in results:
                conn.execute(
                    "UPDATE face SET sharpness = ? WHERE face_id = ?", (value, face_id)
                )
                stats["measured"] += 1
            if stats["photographs"] % progress_every == 0:
                conn.commit()
                rate = stats["photographs"] / max(1e-9, time.time() - started)
                left = (len(photos) - stats["photographs"]) / max(1e-9, rate)
                print(
                    f"  {stats['photographs']}/{len(photos)} photographs, "
                    f"{stats['measured']} faces, {rate:.1f}/s, "
                    f"about {left/60:.0f} min left",
                    flush=True,
                )
    conn.commit()
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-label", default=None)
    parser.add_argument("--album", type=int, default=None, help="album_id")
    parser.add_argument("--db", default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    db_path, _ = index_db.default_paths(args.db, None)
    conn = index_db.open_db(db_path)
    stats = run(conn, args.event_label, args.album, workers=args.workers)
    print(
        f"  measured {stats['measured']} faces in {stats['photographs']} photographs"
        f" ({stats['unreadable']} could not be read)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
