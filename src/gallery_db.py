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

_LOCAL = threading.local()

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
            WHERE event_id = ? AND scan_state = 'ready'""",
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
    ids = sorted({int(i) for i in photo_ids})
    for chunk_start in range(0, len(ids), 500):
        chunk = ids[chunk_start : chunk_start + 500]
        placeholders = ",".join("?" * len(chunk))
        for row in conn.execute(
            f"""SELECT f.face_id, f.face_ref, f.face_hash, f.emb_row, p.photo_id,
                       p.source_url, p.file_name, p.media_index,
                       a.title AS album_title, a.source_url AS album_url, a.report_file
                  FROM face f
                  JOIN photo p ON p.photo_id = f.photo_id
                  JOIN album a ON a.album_id = p.album_id
                 WHERE f.photo_id IN ({placeholders})
                   AND a.scan_state = 'ready' AND p.unavailable_at IS NULL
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
                  p.file_name, p.media_index, a.title AS album_title,
                  a.source_url AS album_url, a.report_file
             FROM photo p
             JOIN album a ON a.album_id = p.album_id
            WHERE p.photo_id = ? AND a.scan_state = 'ready'
              AND p.unavailable_at IS NULL""",
        (photo_id,),
    ).fetchone()


def _face_context(conn: sqlite3.Connection, face_ids: Iterable[int]) -> Dict[int, sqlite3.Row]:
    """Photo and album details for a set of faces, in one query per batch."""
    out: Dict[int, sqlite3.Row] = {}
    ids = [int(i) for i in face_ids]
    for chunk_start in range(0, len(ids), 500):
        chunk = ids[chunk_start : chunk_start + 500]
        placeholders = ",".join("?" * len(chunk))
        for row in conn.execute(
            f"""SELECT f.face_id, f.face_ref, f.face_hash, f.emb_row, p.photo_id,
                       p.source_url, p.file_name, p.media_index,
                       a.title AS album_title, a.source_url AS album_url, a.report_file
                  FROM face f
                  JOIN photo p ON p.photo_id = f.photo_id
                  JOIN album a ON a.album_id = p.album_id
                 WHERE f.face_id IN ({placeholders})
                   AND a.scan_state = 'ready' AND p.unavailable_at IS NULL""",
            chunk,
        ):
            out[int(row["face_id"])] = row
    return out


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
                WHERE a.event_id = ? AND a.scan_state = 'ready'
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
                 WHERE a.event_id = ? AND a.scan_state = 'ready'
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
# people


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
    return int(
        conn.execute(
            "SELECT COUNT(*) FROM person_event WHERE event_id = ?", (event_id,)
        ).fetchone()[0]
    )


# One row per person: their best face, preferring one with a stored box, since
# only those can be cropped to a head and shoulders.
_REPRESENTATIVE_SQL = """
WITH ranked AS (
  SELECT pf.person_id, f.face_id, f.det_score,
         f.bbox_l, f.bbox_t, f.bbox_r, f.bbox_b,
         p.source_url, p.file_name, p.width, p.height,
         ROW_NUMBER() OVER (
           PARTITION BY pf.person_id
           ORDER BY (f.bbox_l IS NULL), f.det_score DESC, f.face_id
         ) AS rn
    FROM person_face pf
    JOIN face f  ON f.face_id = pf.face_id
    JOIN photo p ON p.photo_id = f.photo_id
    JOIN album a ON a.album_id = p.album_id
   WHERE a.event_id = ? AND a.scan_state = 'ready' AND p.unavailable_at IS NULL
)
SELECT * FROM ranked WHERE rn = 1
"""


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
                "representative": _representative(rep, _column(row, "rep_json")),
            }
        )

    persons.sort(key=lambda p: (-p["photo_count"], -p["face_count"], p["person_id"]))
    return persons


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

    row = conn.execute(
        """SELECT pe.* FROM person_event pe
            WHERE pe.event_id = ? AND pe.person_id = ?""",
        (event_id, person_id),
    ).fetchone()
    if row is None:
        return None
    has_bibs = event_has_bibs(conn, event_id)

    photos = [
        {
            "image_name": photo["file_name"],
            "source_url": photo["source_url"],
            "preview_url": photo_preview_url(str(photo["source_url"])),
            "download_url": photo_download_url(str(photo["source_url"])),
        }
        for photo in conn.execute(
            """SELECT DISTINCT p.photo_id, p.source_url, p.file_name
                 FROM person_face pf
                 JOIN face f  ON f.face_id = pf.face_id
                 JOIN photo p ON p.photo_id = f.photo_id
                 JOIN album a ON a.album_id = p.album_id
                WHERE pf.person_id = ? AND a.scan_state = 'ready'
                  AND p.unavailable_at IS NULL
                ORDER BY p.file_name""",
            (person_id,),
        )
    ]

    candidate = conn.execute(
        """SELECT f.face_id, f.det_score, f.bbox_l, f.bbox_t, f.bbox_r, f.bbox_b,
                  p.source_url, p.file_name, p.width, p.height
             FROM person_face pf
             JOIN face f  ON f.face_id = pf.face_id
             JOIN photo p ON p.photo_id = f.photo_id
             JOIN album a ON a.album_id = p.album_id
            WHERE pf.person_id = ? AND a.scan_state = 'ready'
              AND p.unavailable_at IS NULL
            ORDER BY (f.bbox_l IS NULL), f.det_score DESC, f.face_id
            LIMIT 1""",
        (person_id,),
    ).fetchone()
    representative = _representative(candidate, _column(row, "rep_json"))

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
    }
