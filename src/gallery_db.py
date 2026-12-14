"""Read-side queries for the website.

The site used to answer every request out of the scan reports: each album's
JSON parsed once and then kept in memory for the life of the process (2.3 GB
across twelve albums, growing by about that much a season), with face matching
as a Python loop over every embedding in it.

Here the relational part is SQL and the embeddings are one matrix multiply
over a memmap, so the process holds page cache it can drop rather than a heap
it cannot. Nothing in this module imports Flask: it can be exercised from a
shell or a test.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import bursts
import identity_merge
from face_quality import MIN_SHARPNESS

_LOCAL = threading.local()

# An album the site may show. A scan writes its photographs as it goes, so a
# half-scanned album holds fewer photographs than it will -- not wrong ones --
# and waiting for 'ready' meant a 2,081-photo album was invisible for the hours
# it took. The pages that show one say it is still being scanned; nothing here
# pretends it is finished.
VISIBLE_SCAN_STATES = ("ready", "scanning")

# A cap on how many faces one query may pull back, so a blurred selfie that
# sits near thousands of faces costs a fixed amount of work.
MATCH_LIMIT = 20000


# --------------------------------------------------------------------------
# connections


def connect(db_path: Path) -> sqlite3.Connection:
    """A read-only connection for this thread.

    Read-only because a scan may be writing: WAL lets readers through, and
    opening read-only makes it impossible for a request to take a write lock
    by accident.
    """
    key = str(db_path)
    cache = getattr(_LOCAL, "connections", None)
    if cache is None:
        cache = {}
        _LOCAL.connections = cache
    conn = cache.get(key)
    if conn is not None:
        try:
            conn.execute("SELECT 1")
        except sqlite3.ProgrammingError:
            conn = None  # closed elsewhere; open a fresh one
            cache.pop(key, None)
    if conn is None:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        # A reader waits rather than failing a visitor's page when a scan is
        # holding the write lock.
        conn.execute("PRAGMA busy_timeout = 5000")
        cache[key] = conn
    return conn


def database_exists(db_path: Path) -> bool:
    return Path(db_path).is_file()


# --------------------------------------------------------------------------
# events and albums


def event_by_label(conn: sqlite3.Connection, label: str) -> Optional[sqlite3.Row]:
    return conn.execute("SELECT * FROM event WHERE label = ?", (label,)).fetchone()


def event_labels(conn: sqlite3.Connection) -> List[str]:
    return [str(r["label"]) for r in conn.execute("SELECT label FROM event ORDER BY label")]


def event_has_bibs(conn: sqlite3.Connection, event_id: int) -> bool:
    """Whether this event's photos carry numbers at all.

    A picnic album has none, and the number search box, the badges and the
    division filter are dead weight on its pages.
    """
    row = conn.execute(
        "SELECT bib_ocr_enabled FROM event WHERE event_id = ?", (event_id,)
    ).fetchone()
    return bool(row["bib_ocr_enabled"]) if row else True


def album_row_blocks(conn: sqlite3.Connection, event_id: int) -> Optional[List[Tuple[int, int]]]:
    """The vector-file row ranges of this event's albums.

    An album's faces are written in one run, so its rows are contiguous and a
    search over them is a slice rather than a gather. None means at least one
    album is not contiguous -- then the caller must fall back to listing rows.
    """
    blocks: List[Tuple[int, int]] = []
    for row in conn.execute(
        """SELECT emb_row_start, emb_row_end FROM album
            WHERE event_id = ? AND scan_state IN ('ready', 'scanning')""",
        (event_id,),
    ):
        start, end = row["emb_row_start"], row["emb_row_end"]
        if start is None or end is None:
            return None
        blocks.append((int(start), int(end)))
    return blocks or None


def event_face_rows(conn: sqlite3.Connection, event_id: int) -> List[int]:
    """Every vector row in this event, for albums that are not contiguous."""
    return [
        int(r["emb_row"])
        for r in conn.execute(
            """SELECT f.emb_row FROM face f
                 JOIN photo p ON p.photo_id = f.photo_id
                 JOIN album a ON a.album_id = p.album_id
                WHERE a.event_id = ? AND f.emb_row IS NOT NULL""",
            (event_id,),
        )
    ]


# --------------------------------------------------------------------------
# matching


def cosine_floor(l2_threshold: float) -> float:
    """The cosine score equal to an L2 distance, for unit-length vectors.

    The site has always been configured in L2 distance (`|a-b|`), and the
    numbers it shows are distances. Embeddings are L2-normalised, so
    `|a-b|^2 = 2 - 2cos`: the two orderings are the same and the threshold
    converts exactly, which is what lets the search move to a dot product
    without the results or the displayed numbers changing.
    """
    return 1.0 - (float(l2_threshold) ** 2) / 2.0


def l2_from_cosine(score: float) -> float:
    return math.sqrt(max(0.0, 2.0 - 2.0 * float(score)))


def _faces_of_photos(
    conn: sqlite3.Connection, photo_ids: Iterable[int]
) -> Dict[int, sqlite3.Row]:
    """Every face in a set of photos, keyed by face.

    A photo found by its number reports all of its faces, not only the ones
    the query matched -- that is what the report scan did, and the results
    page counts on it.
    """
    out: Dict[int, sqlite3.Row] = {}
    sharpness = _sharpness_column(conn)
    ids = sorted({int(i) for i in photo_ids})
    for chunk_start in range(0, len(ids), 500):
        chunk = ids[chunk_start : chunk_start + 500]
        placeholders = ",".join("?" * len(chunk))
        for row in conn.execute(
            f"""SELECT f.face_id, f.face_ref, f.face_hash, f.emb_row, p.photo_id,
                       p.source_url, p.file_name, p.media_index,
                       p.taken_at, p.album_id, {sharpness} AS sharpness,
                       f.bbox_l, f.bbox_t, f.bbox_r, f.bbox_b,
                       a.title AS album_title, a.source_url AS album_url, a.report_file
                  FROM face f
                  JOIN photo p ON p.photo_id = f.photo_id
                  JOIN album a ON a.album_id = p.album_id
                 WHERE f.photo_id IN ({placeholders})
                   AND a.scan_state IN ('ready', 'scanning') AND p.unavailable_at IS NULL
                 ORDER BY f.face_id""",
            chunk,
        ):
            out[int(row["face_id"])] = row
    return out


def _photo_context(conn: sqlite3.Connection, photo_id: int) -> Optional[sqlite3.Row]:
    """A photo with no face in it, shaped like a face row so it renders the same."""
    return conn.execute(
        """SELECT NULL AS face_ref, NULL AS face_hash, NULL AS emb_row, p.photo_id,
                  p.source_url,
                  p.file_name, p.media_index, p.taken_at, p.album_id,
                  NULL AS sharpness, NULL AS bbox_l, NULL AS bbox_t,
                  NULL AS bbox_r, NULL AS bbox_b,
                  a.title AS album_title,
                  a.source_url AS album_url, a.report_file
             FROM photo p
             JOIN album a ON a.album_id = p.album_id
            WHERE p.photo_id = ? AND a.scan_state IN ('ready', 'scanning')
              AND p.unavailable_at IS NULL""",
        (photo_id,),
    ).fetchone()


def _face_context(conn: sqlite3.Connection, face_ids: Iterable[int]) -> Dict[int, sqlite3.Row]:
    """Photo and album details for a set of faces, in one query per batch."""
    out: Dict[int, sqlite3.Row] = {}
    sharpness = _sharpness_column(conn)
    ids = [int(i) for i in face_ids]
    for chunk_start in range(0, len(ids), 500):
        chunk = ids[chunk_start : chunk_start + 500]
        placeholders = ",".join("?" * len(chunk))
        for row in conn.execute(
            f"""SELECT f.face_id, f.face_ref, f.face_hash, f.emb_row, p.photo_id,
                       p.source_url, p.file_name, p.media_index,
                       p.taken_at, p.album_id, {sharpness} AS sharpness,
                       f.bbox_l, f.bbox_t, f.bbox_r, f.bbox_b,
                       a.title AS album_title, a.source_url AS album_url, a.report_file
                  FROM face f
                  JOIN photo p ON p.photo_id = f.photo_id
                  JOIN album a ON a.album_id = p.album_id
                 WHERE f.face_id IN ({placeholders})
                   AND a.scan_state IN ('ready', 'scanning') AND p.unavailable_at IS NULL""",
            chunk,
        ):
            out[int(row["face_id"])] = row
    return out


def _sharpness_column(conn: sqlite3.Connection) -> str:
    """`f.sharpness` where the database has it, otherwise a literal NULL.

    The column arrived later and is added on the next write-open; a read-only
    site has to keep serving until then.
    """
    names = {r["name"] for r in conn.execute("PRAGMA table_info(face)")}
    return "f.sharpness" if "sharpness" in names else "NULL"


def _match_record(row: sqlite3.Row, **flags: Any) -> Dict[str, Any]:
    """One row of the match result, in the shape the templates already read."""
    record = {
        "report_file": Path(str(row["report_file"] or "")).name,
        "album_url": row["album_url"],
        "album_title": row["album_title"],
        "image_name": row["file_name"],
        "source_url": row["source_url"],
        "media_index": row["media_index"],
        "bib_match": False,
        "face_id": row["face_ref"],
        "candidate_face_hash": row["face_hash"],
        "hash_match": False,
        "embedding_match": False,
        "embedding_distance": None,
        # What it takes to tell one burst from the next, carried through so
        # the results page can fold them the way a person's page does.
        "album_id": _column(row, "album_id"),
        "taken_at": _column(row, "taken_at"),
        "face_sharpness": _column(row, "sharpness"),
        "face_left": _column(row, "bbox_l"),
        "face_top": _column(row, "bbox_t"),
        "face_right": _column(row, "bbox_r"),
        "face_bottom": _column(row, "bbox_b"),
    }
    record.update(flags)
    return record


def photos_with_bib(
    conn: sqlite3.Connection, event_id: int, bib_number: str
) -> List[sqlite3.Row]:
    """Photos carrying a number, whether it was read on a torso or the frame."""
    return list(
        conn.execute(
            """SELECT p.photo_id, p.source_url, p.file_name, p.media_index,
                      a.title AS album_title, a.source_url AS album_url, a.report_file
                 FROM photo p
                 JOIN album a ON a.album_id = p.album_id
                WHERE a.event_id = ? AND a.scan_state IN ('ready', 'scanning')
                  AND p.unavailable_at IS NULL
                  AND (EXISTS (SELECT 1 FROM photo_bib b
                                WHERE b.photo_id = p.photo_id AND b.number = ?)
                    OR EXISTS (SELECT 1 FROM face_bib fb
                                 JOIN face f ON f.face_id = fb.face_id
                                WHERE f.photo_id = p.photo_id AND fb.number = ?))""",
            (event_id, bib_number, bib_number),
        )
    )


def match_in_event(
    conn: sqlite3.Connection,
    store: Any,
    event_id: int,
    bib_number: str,
    query_face_hashes: Sequence[str],
    query_embeddings: Sequence[np.ndarray],
    embedding_threshold: float,
) -> Dict[str, Any]:
    """Photos in one event matching a number, a known face, or a likeness.

    Same three ways in and same records out as the report scan it replaces, so
    the pages above it do not change.
    """
    matches: List[Dict[str, Any]] = []
    seen_faces: Dict[int, Dict[str, Any]] = {}

    # 1. the number. A photo whose number was read off a back may hold no face
    #    at all, so this path cannot go through faces.
    bib_photo_ids = set()
    if bib_number:
        bib_photo_ids = {
            int(row["photo_id"]) for row in photos_with_bib(conn, event_id, bib_number)
        }

    # 2. the same face seen before: an exact hash is cheaper than any search
    if query_face_hashes:
        placeholders = ",".join("?" * len(query_face_hashes))
        for row in conn.execute(
            f"""SELECT f.face_id FROM face f
                  JOIN photo p ON p.photo_id = f.photo_id
                  JOIN album a ON a.album_id = p.album_id
                 WHERE a.event_id = ? AND a.scan_state IN ('ready', 'scanning')
                   AND p.unavailable_at IS NULL
                   AND f.face_hash IN ({placeholders})""",
            (event_id, *query_face_hashes),
        ):
            seen_faces[int(row["face_id"])] = {"hash_match": True}

    # 3. likeness, as one matrix multiply over this event's rows
    if query_embeddings is not None and len(query_embeddings):
        floor = cosine_floor(embedding_threshold)
        blocks = album_row_blocks(conn, event_id)
        searches: List[Any] = []
        if blocks is None:
            rows = event_face_rows(conn, event_id)
            if rows:
                searches.append(rows)
        else:
            searches.extend(blocks)

        best_by_row: Dict[int, float] = {}
        for rows in searches:
            for query in query_embeddings:
                for row_id, score in store.search_above(
                    query, min_score=floor, rows=rows, limit=MATCH_LIMIT
                ):
                    if score > best_by_row.get(row_id, -2.0):
                        best_by_row[row_id] = score

        if best_by_row:
            for face_id, row_id in _face_ids_for_rows(conn, best_by_row.keys()):
                entry = seen_faces.setdefault(face_id, {})
                entry["embedding_match"] = True
                entry["embedding_distance"] = round(l2_from_cosine(best_by_row[row_id]), 6)

    # One record per face, as the report scan produced them: in a photo whose
    # number matched, every face is reported, because the visitor searching
    # that number wants the photo whoever is in it.
    face_rows = _faces_of_photos(conn, bib_photo_ids) if bib_photo_ids else {}
    if seen_faces:
        for face_id, row in _face_context(conn, seen_faces.keys()).items():
            face_rows.setdefault(face_id, row)

    # In a photo found by its number, the other faces still carry how far they
    # are from the query. The results page orders by that distance, so leaving
    # it out would reshuffle a number search.
    if bib_photo_ids and query_embeddings is not None and len(query_embeddings):
        pending = [
            (face_id, int(row["emb_row"]))
            for face_id, row in face_rows.items()
            if row["emb_row"] is not None
            and "embedding_distance" not in seen_faces.get(face_id, {})
        ]
        if pending:
            vectors = store.read([row for _, row in pending])
            queries = np.vstack([np.asarray(q, dtype=np.float32) for q in query_embeddings])
            for (face_id, _), vector in zip(pending, vectors):
                distance = float(np.min(np.linalg.norm(queries - vector, axis=1)))
                entry = seen_faces.setdefault(face_id, {})
                entry["embedding_distance"] = round(distance, 6)
                entry.setdefault("embedding_match", distance <= embedding_threshold)

    photos_with_faces = set()
    for face_id, row in face_rows.items():
        photo_id = int(row["photo_id"])
        photos_with_faces.add(photo_id)
        flags = seen_faces.get(face_id, {})
        bib_match = photo_id in bib_photo_ids
        if not (bib_match or flags):
            continue
        matches.append(_match_record(row, bib_match=bib_match, **flags))

    # A number read off a photo with no face in it still answers.
    for photo_id in sorted(bib_photo_ids - photos_with_faces):
        row = _photo_context(conn, photo_id)
        if row is not None:
            matches.append(_match_record(row, bib_match=True))

    return {
        "reports_scanned": _album_count(conn, event_id),
        "candidate_faces_scanned": _face_count(conn, event_id),
        "matches": matches,
    }


def _face_ids_for_rows(
    conn: sqlite3.Connection, rows: Iterable[int]
) -> List[Tuple[int, int]]:
    row_ids = [int(r) for r in rows]
    out: List[Tuple[int, int]] = []
    for chunk_start in range(0, len(row_ids), 500):
        chunk = row_ids[chunk_start : chunk_start + 500]
        placeholders = ",".join("?" * len(chunk))
        for row in conn.execute(
            f"SELECT face_id, emb_row FROM face WHERE emb_row IN ({placeholders})", chunk
        ):
            out.append((int(row["face_id"]), int(row["emb_row"])))
    return out


def _album_count(conn: sqlite3.Connection, event_id: int) -> int:
    return int(
        conn.execute(
            "SELECT COUNT(*) FROM album WHERE event_id = ?", (event_id,)
        ).fetchone()[0]
    )


def _face_count(conn: sqlite3.Connection, event_id: int) -> int:
    return int(
        conn.execute(
            """SELECT COUNT(*) FROM face f
                 JOIN photo p ON p.photo_id = f.photo_id
                 JOIN album a ON a.album_id = p.album_id
                WHERE a.event_id = ?""",
            (event_id,),
        ).fetchone()[0]
    )


# --------------------------------------------------------------------------
# serving photos


def photo_by_external_id(
    conn: sqlite3.Connection, external_id: str
) -> Optional[sqlite3.Row]:
    """A photo by its id at the source, e.g. a Drive file id.

    The /photo route answers only for ids found here. Taking a URL from the
    query string instead would make this server fetch anything anyone asked
    it to.
    """
    if not external_id:
        return None
    return conn.execute(
        """SELECT p.*, a.event_id FROM photo p
             JOIN album a ON a.album_id = p.album_id
            WHERE p.external_id = ? LIMIT 1""",
        (external_id,),
    ).fetchone()


# --------------------------------------------------------------------------
# the event gallery


# Photos are listed in the order they were discovered: album by album, and
# inside an album in the order the source listed them. `photo_id` already is
# that order, because a row is inserted once and updated in place on a
# re-scan, so a keyset on it needs no second sort column and no OFFSET --
# which matters when one event holds 27,043 photos.
_EVENT_PHOTOS_SQL = """
SELECT p.photo_id, p.source_url, p.external_id, p.file_name, p.width, p.height,
       p.media_index, p.taken_at, p.kind, p.duration_ms,
       a.title AS album_title, a.source_url AS album_url,
       (SELECT COUNT(*) FROM face f WHERE f.photo_id = p.photo_id) AS face_count
  FROM photo p
  JOIN album a ON a.album_id = p.album_id
 WHERE a.event_id = ? AND a.scan_state IN ('ready', 'scanning') AND p.unavailable_at IS NULL
   AND p.photo_id > ?
   AND (? IS NULL OR p.kind = ?)
 ORDER BY p.photo_id
 LIMIT ?
"""

# The same, for a database the migration has not reached yet: a read-only
# site keeps serving rather than failing the page over a missing column. Such
# a database holds no videos either, so asking it for the photographs is the
# same as asking it for everything.
_EVENT_PHOTOS_SQL_NO_KIND = _EVENT_PHOTOS_SQL.replace(
    "p.kind, p.duration_ms,", "NULL AS kind, NULL AS duration_ms,"
).replace("AND (? IS NULL OR p.kind = ?)", "AND (? IS NULL OR ? = 'image')")


_ONE_PHOTO_SQL = """
SELECT p.photo_id, p.source_url, p.external_id, p.file_name, p.width, p.height,
       p.media_index, p.taken_at, p.kind, p.duration_ms,
       a.title AS album_title, a.source_url AS album_url,
       (SELECT COUNT(*) FROM face f WHERE f.photo_id = p.photo_id) AS face_count
  FROM photo p
  JOIN album a ON a.album_id = p.album_id
 WHERE a.event_id = ? AND a.scan_state IN ('ready', 'scanning') AND p.unavailable_at IS NULL
   AND p.photo_id = ?
"""

_ONE_PHOTO_SQL_NO_KIND = _ONE_PHOTO_SQL.replace(
    "p.kind, p.duration_ms,", "NULL AS kind, NULL AS duration_ms,"
)


def albums_being_scanned(conn: sqlite3.Connection, event_id: int) -> int:
    """How many of this event's albums are still being written."""
    return int(
        conn.execute(
            "SELECT COUNT(*) FROM album WHERE event_id = ? AND scan_state = 'scanning'",
            (event_id,),
        ).fetchone()[0]
    )


def event_media_counts(conn: sqlite3.Connection, event_id: int) -> Dict[str, int]:
    """How many photographs and how many videos this event can show."""
    counts = {"image": 0, "video": 0}
    try:
        rows = conn.execute(
            """SELECT p.kind AS kind, COUNT(*) AS n FROM photo p
                 JOIN album a ON a.album_id = p.album_id
                WHERE a.event_id = ? AND a.scan_state IN ('ready', 'scanning')
                  AND p.unavailable_at IS NULL
                GROUP BY p.kind""",
            (event_id,),
        )
        for row in rows:
            counts[str(row["kind"] or "image")] = int(row["n"])
    except sqlite3.OperationalError:
        counts["image"] = event_photo_count(conn, event_id)
    return counts


def event_face_count(conn: sqlite3.Connection, event_id: int) -> int:
    """How many faces this event's photographs have given up.

    It is the number that says what the gallery is actually for: 9,574
    photographs is a pile, 30,000 faces in them is what makes a person
    findable. While a scan runs it climbs, which is also the clearest sign
    that the scan is getting somewhere.
    """
    return int(
        conn.execute(
            """SELECT COUNT(*) FROM face f
                 JOIN photo p ON p.photo_id = f.photo_id
                 JOIN album a ON a.album_id = p.album_id
                WHERE a.event_id = ? AND a.scan_state IN ('ready', 'scanning')
                  AND p.unavailable_at IS NULL""",
            (event_id,),
        ).fetchone()[0]
        or 0
    )


def event_photo_count(conn: sqlite3.Connection, event_id: int) -> int:
    """How many photos and videos of this event the site can show."""
    return int(
        conn.execute(
            """SELECT COUNT(*) FROM photo p
                 JOIN album a ON a.album_id = p.album_id
                WHERE a.event_id = ? AND a.scan_state IN ('ready', 'scanning')
                  AND p.unavailable_at IS NULL""",
            (event_id,),
        ).fetchone()[0]
    )


_MEDIA_SUFFIXES = (
    ".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff", ".gif", ".bmp",
    ".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp", ".mts", ".m2ts",
)


def display_label(file_name: Any, media_index: Any) -> str:
    """What to call a photograph on screen.

    A Google Photos album hands out no file names: the only name a photo has
    is the opaque id in its URL, and "AP1GczOXS7C8aJsVJWmbVbxcIxnQ..." as a
    tile's label is worse than useless -- it is what a screen reader reads out
    and what the alt text says when an image fails to load.
    """
    name = str(file_name or "").rsplit("/", 1)[-1].strip()
    if name.lower().endswith(_MEDIA_SUFFIXES):
        return name
    try:
        index = int(media_index)
    except (TypeError, ValueError):
        index = 0
    return f"Photo {index}" if index else "Photo"


def _media_record(row: sqlite3.Row) -> Dict[str, Any]:
    """One tile, with every URL the grid and the viewer need."""
    from photo_urls import (
        photo_download_url,
        photo_preview_url,
        photo_thumb_url,
        video_page_url,
        video_player_url,
    )

    source_url = str(row["source_url"] or "")
    kind = str(_column(row, "kind") or "image")
    duration = _column(row, "duration_ms")
    record = {
        "photo_id": int(row["photo_id"]),
        "kind": kind,
        "duration_ms": int(duration) if duration else None,
        "image_name": row["file_name"],
        "label": display_label(row["file_name"], row["media_index"]),
        "source_url": source_url,
        "thumb_url": photo_thumb_url(source_url),
        "preview_url": photo_preview_url(source_url),
        "download_url": photo_download_url(source_url),
        "album_title": row["album_title"],
        "album_url": row["album_url"],
        "face_count": int(row["face_count"] or 0),
        "width": row["width"],
        "height": row["height"],
        "player_url": "",
    }
    if kind == "video":
        # Its poster is cached like any other image; the file itself is played
        # at the source and never passes through us.
        record["player_url"] = video_player_url(source_url)
        record["download_url"] = video_page_url(
            source_url,
            str(row["album_url"] or ""),
            str(_column(row, "external_id") or ""),
        )
    return record


def photo_kind(row: Any) -> str:
    """'image' or 'video', from a row an older database may not have."""
    return str(_column(row, "kind") or "image")


def photos_for_event(
    conn: sqlite3.Connection,
    event_id: int,
    after: int = 0,
    limit: int = 120,
    kind: Optional[str] = "image",
) -> List[Dict[str, Any]]:
    """One page of an event's photos, in discovery order.

    `after` is the last `photo_id` of the previous page, so paging costs the
    same whether it is the first page or the two-hundredth.

    `kind` is 'image' (the default, and what the gallery shows), 'video', or
    None for both. Photographs and videos are not mixed into one grid: a
    forty-minute video sitting between two snapshots is not a tile anyone
    wants to scroll past, and the two are looked at for different reasons.
    """
    limit = max(1, min(int(limit), 500))
    args = (event_id, int(after or 0), kind, kind, limit)
    try:
        rows = conn.execute(_EVENT_PHOTOS_SQL, args)
    except sqlite3.OperationalError:
        rows = conn.execute(_EVENT_PHOTOS_SQL_NO_KIND, args)
    return [_media_record(row) for row in rows]


_VISIBLE = """p2.photo_id %s :photo
   AND a2.event_id = :event AND a2.scan_state IN ('ready', 'scanning')
   AND p2.unavailable_at IS NULL%s"""


def _neighbours_sql(by_kind: bool) -> str:
    same_kind = " AND p2.kind = :kind" if by_kind else ""
    where = lambda op: _VISIBLE % (op, same_kind)  # noqa: E731
    return f"""
SELECT (SELECT MAX(p2.photo_id) FROM photo p2
          JOIN album a2 ON a2.album_id = p2.album_id
         WHERE {where('<')}) AS prev_id,
       (SELECT MIN(p2.photo_id) FROM photo p2
          JOIN album a2 ON a2.album_id = p2.album_id
         WHERE {where('>')}) AS next_id,
       (SELECT COUNT(*) FROM photo p2
          JOIN album a2 ON a2.album_id = p2.album_id
         WHERE {where('<=')}) AS position
"""


_NEIGHBOURS_SQL = _neighbours_sql(by_kind=True)
_NEIGHBOURS_SQL_NO_KIND = _neighbours_sql(by_kind=False)


def photo_detail(
    conn: sqlite3.Connection, event_id: int, photo_id: int
) -> Optional[Dict[str, Any]]:
    """One photo, with who is in it and what numbers were read.

    This is what the site has that a pure search front end does not: the
    photograph knows which people it holds, so the viewer can link to them.
    """
    photo_id = int(photo_id)
    try:
        row = conn.execute(_ONE_PHOTO_SQL, (event_id, photo_id)).fetchone()
    except sqlite3.OperationalError:
        row = conn.execute(_ONE_PHOTO_SQL_NO_KIND, (event_id, photo_id)).fetchone()
    if row is None:
        return None

    record = _media_record(row)
    record["persons"] = [
        {
            "person_id": str(r["person_id"]),
            "pid": str(r["person_id"]),
            "photo_count": int(r["photo_count"] or 0),
            # Where this person's face can be seen. Google's CDN crops to a
            # face from the URL itself, and for those photographs our own
            # /face-crop has nothing to serve -- it exists for the hosts that
            # cannot crop. Saying which one applies is this query's job; the
            # page cannot tell by looking at a person id.
            "face_url": _face_url(_column(r, "rep_json")),
        }
        for r in conn.execute(
            # Through any merge: a face that belongs to a grouping somebody
            # folded into another person is that person's face now, and the
            # chip has to point somewhere that opens.
            """SELECT DISTINCT COALESCE(p.merged_into, pf.person_id) AS person_id,
                      pe.photo_count, pe.rep_json
                 FROM person_face pf
                 JOIN face f ON f.face_id = pf.face_id
                 JOIN person p ON p.person_id = pf.person_id
                 LEFT JOIN person_event pe
                        ON pe.person_id = COALESCE(p.merged_into, pf.person_id)
                       AND pe.event_id = ?
                WHERE f.photo_id = ? AND p.status IN ('active', 'merged')
                ORDER BY pe.photo_count DESC""",
            (event_id, photo_id),
        )
    ]
    record["bibs"] = (
        [
            str(r["number"])
            for r in conn.execute(
                """SELECT number FROM photo_bib WHERE photo_id = ?
                   UNION
                   SELECT fb.number FROM face_bib fb
                     JOIN face f ON f.face_id = fb.face_id
                    WHERE f.photo_id = ?
                   ORDER BY number""",
                (photo_id, photo_id),
            )
        ]
        if event_has_bibs(conn, event_id)
        else []
    )

    # The arrows stay inside what the visitor is looking at: paging out of a
    # video into a photograph would contradict the switch above the grid.
    try:
        neighbours = conn.execute(
            _NEIGHBOURS_SQL,
            {"event": event_id, "photo": photo_id, "kind": record["kind"]},
        ).fetchone()
    except sqlite3.OperationalError:
        neighbours = conn.execute(
            _NEIGHBOURS_SQL_NO_KIND, {"event": event_id, "photo": photo_id}
        ).fetchone()
    record["prev_id"] = neighbours["prev_id"]
    record["next_id"] = neighbours["next_id"]
    record["position"] = int(neighbours["position"] or 0)
    return record


# --------------------------------------------------------------------------
# people


# The face on somebody's card: the one the detector was surest of, among
# those with something actually in them.
#
# The quality floor is the only change from asking the detector alone, and
# it earns its place: 16 of this gallery's 319 cards sat on a face below the
# bar -- a projection screen, a photograph of a photograph -- and no other
# card moves.
#
# Size looked like the better measure and is not. Choosing the biggest face
# above the bar raises the median card face from 98 to 156 pixels but moves
# 266 of the 319 cards and drops the median detection score from 0.88 to
# 0.81: big faces turned away, looking down, or thrown on a wall. What makes
# a card is a face looking at the camera, which is what the detector is
# surest of.
#
# Sharpness cannot do the choosing either, only the floor: it is measured on
# a crop shrunk to 112 pixels, so a crisp 41-pixel face scores 2551 where a
# 173-pixel one scores 728. A face nobody measured gets the benefit of the
# doubt, as everywhere else.
BEST_FACE_FIRST = (
    "(f.bbox_l IS NULL), "
    f"(COALESCE(f.sharpness, 1e9) < {MIN_SHARPNESS}), "
    "f.det_score DESC, f.face_id"
)


def _column(row: sqlite3.Row, name: str) -> Any:
    """A column that an older database may not have yet.

    The migration adds columns on the next write-open, and a read-only site
    should keep serving until then rather than fail the page.
    """
    try:
        return row[name]
    except (IndexError, KeyError):
        return None


def person_count(conn: sqlite3.Connection, event_id: int) -> int:
    """How many people this event offers -- the hidden ones are not offered."""
    return int(
        conn.execute(
            """SELECT COUNT(*) FROM person_event pe
                 JOIN person p ON p.person_id = pe.person_id
                WHERE pe.event_id = ? AND p.status = 'active'""",
            (event_id,),
        ).fetchone()[0]
    )


# One row per person: their best face, preferring one with a stored box, since
# only those can be cropped to a head and shoulders.
_REPRESENTATIVE_SQL = f"""
WITH ranked AS (
  SELECT COALESCE(pr.merged_into, pf.person_id) AS person_id,
         f.face_id, f.det_score,
         f.bbox_l, f.bbox_t, f.bbox_r, f.bbox_b,
         p.source_url, p.file_name, p.width, p.height,
         ROW_NUMBER() OVER (
           -- By the person they are now, so a merge shows the best face of
           -- the two halves. Merging always points at a final survivor, so
           -- one step is the whole chain.
           PARTITION BY COALESCE(pr.merged_into, pf.person_id)
           ORDER BY {BEST_FACE_FIRST}
         ) AS rn
    FROM person_face pf
    JOIN person pr ON pr.person_id = pf.person_id
    JOIN face f  ON f.face_id = pf.face_id
    JOIN photo p ON p.photo_id = f.photo_id
    JOIN album a ON a.album_id = p.album_id
   WHERE a.event_id = ? AND a.scan_state IN ('ready', 'scanning') AND p.unavailable_at IS NULL
)
SELECT * FROM ranked WHERE rn = 1
"""


def _face_url(rep_json: Optional[str]) -> str:
    """The ready-made crop of this person's face, where there is one."""
    if not rep_json:
        return ""
    try:
        rep = json.loads(rep_json)
    except Exception:
        return ""
    if not isinstance(rep, dict):
        return ""
    return str(rep.get("face_preview_url") or "")


def _cards_on_an_empty_face(
    conn: sqlite3.Connection, event_id: int, person_id: Optional[str] = None
) -> set:
    """People whose stored card face has nothing in it.

    The clustering chose each card before faces were measured, and it chose
    by the detector alone -- so 16 of this gallery's 319 cards sat on a
    projection screen or a photograph of a photograph, which the detector is
    perfectly sure of. Where its choice is below the bar the card falls back
    to the best measured face instead.
    """
    where = ["pe.event_id = ?", "pe.rep_json IS NOT NULL"]
    params: List[Any] = [event_id]
    if person_id is not None:
        where.append("pe.person_id = ?")
        params.append(person_id)
    try:
        rows = conn.execute(
            f"""SELECT pe.person_id
                  FROM person_event pe
                  JOIN photo p ON p.source_url = json_extract(pe.rep_json, '$.source_url')
                  JOIN face f ON f.photo_id = p.photo_id
                  JOIN person_face pf
                    ON pf.face_id = f.face_id AND pf.person_id = pe.person_id
                 WHERE {' AND '.join(where)}
                 GROUP BY pe.person_id
                HAVING MAX(COALESCE(f.sharpness, 1e9)) < ?""",
            params + [MIN_SHARPNESS],
        ).fetchall()
    except sqlite3.OperationalError:
        return set()  # a build without JSON1: leave every card as it is
    return {str(r["person_id"]) for r in rows}


def _representative(
    row: Optional[sqlite3.Row], stored: Optional[str] = None
) -> Dict[str, Any]:
    """The card's face: the photo, plus how to crop to just this face.

    Prefers what the clustering stored. The albums scanned before face boxes
    were persisted have no box to crop from, and for the rest it is the same
    crop computed from the same box -- so preferring it keeps every card
    exactly as it looks today.
    """
    if stored:
        try:
            kept = json.loads(stored)
            if isinstance(kept, dict) and kept:
                return kept
        except Exception:
            pass
    if row is None:
        return {}
    from face_crops import crop_for_face
    from photo_urls import photo_download_url, photo_preview_url

    source_url = str(row["source_url"])
    rep: Dict[str, Any] = {
        "image_name": row["file_name"],
        "source_url": source_url,
        "preview_url": photo_preview_url(source_url),
        "download_url": photo_download_url(source_url),
        "det_score": round(float(row["det_score"] or 0.0), 4),
    }
    box = (row["bbox_l"], row["bbox_t"], row["bbox_r"], row["bbox_b"])
    width, height = row["width"], row["height"]
    if None not in box and width and height:
        rep.update(
            crop_for_face(
                source_url,
                photo_download_url(source_url),
                float(box[0]),
                float(box[1]),
                float(box[2]),
                float(box[3]),
                int(width),
                int(height),
            )
        )
    # Without a stored box there is nothing to crop to, and the card falls
    # back to the whole photo -- as it did when these came from the sidecars.
    return rep


def persons_for_event(conn: sqlite3.Connection, event_id: int) -> List[Dict[str, Any]]:
    """Everyone in one event, as the gallery renders them.

    Same fields the `*.persons.json` sidecars carried, in the same order
    (most photographed first), so the pages above do not change.

    An event with no numbers to read carries no numbers out of here, whatever
    an older clustering wrote: at a picnic every "number" is a year on a
    T-shirt.
    """
    has_bibs = event_has_bibs(conn, event_id)
    representatives = {
        str(row["person_id"]): row for row in conn.execute(_REPRESENTATIVE_SQL, (event_id,))
    }

    empty_faced = _cards_on_an_empty_face(conn, event_id)
    persons: List[Dict[str, Any]] = []
    for row in conn.execute(
        """SELECT pe.*, p.status FROM person_event pe
             JOIN person p ON p.person_id = pe.person_id
            WHERE pe.event_id = ? AND p.status = 'active'""",
        (event_id,),
    ):
        person_id = str(row["person_id"])
        rep = representatives.get(person_id)
        persons.append(
            {
                "person_id": person_id,
                "pid": person_id,
                "face_count": int(row["face_count"] or 0),
                "photo_count": int(row["photo_count"] or 0),
                "bib": (
                    {"number": row["bib"], "support": int(_column(row, "bib_support") or 0)}
                    if row["bib"] and has_bibs
                    else None
                ),
                "division": row["division"] if has_bibs else None,
                "representative": _representative(
                    rep,
                    None
                    if person_id in empty_faced
                    else identity_merge.group_rep_json(
                        conn, person_id, _column(row, "rep_json")
                    ),
                ),
            }
        )

    persons.sort(key=lambda p: (-p["photo_count"], -p["face_count"], p["person_id"]))
    return persons


def _photographs_of(
    conn: sqlite3.Connection, person_id: str
) -> List[Dict[str, Any]]:
    """Every photograph this person is in, newest first.

    Newest first is what someone looking for themselves wants. Only the album
    knows when a photograph was taken, so where it was never recorded -- a
    RunSignup race, anything scanned before the time was kept -- those fall in
    behind, in the order they have always had, rather than scattering through
    the page as if they had no date because they were old.

    One row per face, folded here to one per photograph keeping the sharpest:
    `MAX(f.sharpness)` with a GROUP BY would hand back a sharpness from one
    row and a face box from another, and the box is what tells a burst from a
    second photographer's angle.
    """
    from photo_urls import photo_download_url, photo_preview_url

    sharpness = _sharpness_column(conn)
    best: Dict[int, Dict[str, Any]] = {}
    # Someone merged by hand brings their photographs with them.
    group = identity_merge.merged_group(conn, person_id)
    held = ",".join("?" * len(group))
    for row in conn.execute(
        f"""SELECT p.photo_id, p.source_url, p.file_name, p.taken_at, p.album_id,
                   {sharpness} AS face_sharpness,
                   f.bbox_l, f.bbox_t, f.bbox_r, f.bbox_b
              FROM person_face pf
              JOIN face f  ON f.face_id = pf.face_id
              JOIN photo p ON p.photo_id = f.photo_id
              JOIN album a ON a.album_id = p.album_id
             WHERE pf.person_id IN ({held}) AND a.scan_state IN ('ready', 'scanning')
               AND p.unavailable_at IS NULL
             ORDER BY (p.taken_at IS NULL), p.taken_at DESC, p.file_name""",
        group,
    ):
        photo_id = int(row["photo_id"])
        held = best.get(photo_id)
        sharp = row["face_sharpness"]
        if held is not None and (
            sharp is None or (held["face_sharpness"] or 0) >= float(sharp)
        ):
            continue
        entry = {
            "image_name": row["file_name"],
            "source_url": row["source_url"],
            "preview_url": photo_preview_url(str(row["source_url"])),
            "download_url": photo_download_url(str(row["source_url"])),
            "taken_at": _column(row, "taken_at"),
            "album_id": row["album_id"],
            "face_sharpness": float(sharp) if sharp is not None else None,
            "face_left": row["bbox_l"],
            "face_top": row["bbox_t"],
            "face_right": row["bbox_r"],
            "face_bottom": row["bbox_b"],
        }
        # A dict keeps the key where it first landed, so replacing a photo's
        # entry with a sharper face does not move it out of time order.
        best[photo_id] = entry
    return list(best.values())


def person_detail(
    conn: sqlite3.Connection, event_id: int, person_id: str
) -> Optional[Dict[str, Any]]:
    """One person with their photos.

    `person_id` may arrive as the old composite `<report stem>::<id>`: those
    links are in circulation, and the id after the separator is the whole
    identity now.
    """
    from photo_urls import photo_download_url, photo_preview_url

    person_id = str(person_id or "").strip()
    if "::" in person_id:
        person_id = person_id.rsplit("::", 1)[-1]
    if not person_id:
        return None
    # A link to someone who has since been merged into another person opens
    # that person's page rather than nothing: the link is already in
    # circulation, and it still points at a real human being.
    person_id = identity_merge.resolve(conn, person_id)

    # A hidden person is hidden from their own page too: the gallery link is
    # gone, but the link people already have is the one that matters.
    row = conn.execute(
        """SELECT pe.* FROM person_event pe
             JOIN person p ON p.person_id = pe.person_id
            WHERE pe.event_id = ? AND pe.person_id = ? AND p.status = 'active'""",
        (event_id, person_id),
    ).fetchone()
    if row is None:
        return None
    has_bibs = event_has_bibs(conn, event_id)

    photos, moment_count = bursts.fold_into_cards(_photographs_of(conn, person_id))

    group = identity_merge.merged_group(conn, person_id)
    held = ",".join("?" * len(group))
    candidate = conn.execute(
        f"""SELECT f.face_id, f.det_score, f.bbox_l, f.bbox_t, f.bbox_r, f.bbox_b,
                   p.source_url, p.file_name, p.width, p.height
              FROM person_face pf
              JOIN face f  ON f.face_id = pf.face_id
              JOIN photo p ON p.photo_id = f.photo_id
              JOIN album a ON a.album_id = p.album_id
             WHERE pf.person_id IN ({held}) AND a.scan_state IN ('ready', 'scanning')
               AND p.unavailable_at IS NULL
             ORDER BY {BEST_FACE_FIRST}
             LIMIT 1""",
        group,
    ).fetchone()
    stored = (
        None
        if person_id in _cards_on_an_empty_face(conn, event_id, person_id)
        else identity_merge.group_rep_json(conn, person_id, _column(row, "rep_json"))
    )
    representative = _representative(candidate, stored)

    return {
        "person_id": person_id,
        "pid": person_id,
        "face_count": int(row["face_count"] or 0),
        "photo_count": int(row["photo_count"] or 0),
        "bib": (
            {"number": row["bib"], "support": int(_column(row, "bib_support") or 0)}
            if row["bib"] and has_bibs
            else None
        ),
        "division": row["division"] if has_bibs else None,
        "representative": representative,
        "photos": photos,
        "moment_count": moment_count,
    }
