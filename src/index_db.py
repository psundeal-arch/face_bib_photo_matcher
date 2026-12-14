#!/usr/bin/env python3
"""The relational index: photos, faces, bib readings, events — and the ETL.

The scan reports (`reports*/<album>.json`) were both the archive and the query
layer. At 44,727 photos / 184,553 faces that is 2.3 GB of JSON the website had
to parse and hold in memory, and it grows by about that much every season. This
module moves the queryable part into SQLite (`index.db`) with the embeddings
beside it in a flat float32 file (`embeddings.f32`, see vector_store.py).

Commands:

    index_db.py ingest <reports_dir> [...]   import scan reports (idempotent)
    index_db.py verify [<reports_dir> ...]   internal checks, plus JSON counts
    index_db.py export <album> <out.json>    write a report back out
    index_db.py events                       what the database holds

Ingest is idempotent: photos key on (album, source_url) and faces on (photo,
face_hash), so re-running after a re-scan adds what is new and leaves the rest
— including the embedding row numbers other tables point at — untouched.

Memory: a report is parsed whole (341 MB of JSON peaks around 2-3 GB of Python
objects), one file at a time. On the shared server run the migration the way
scans run, under `systemd-run --scope -p MemoryMax=7G`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import identity_merge  # noqa: E402
from app_config import get_section, load_yaml_config  # noqa: E402
from photo_urls import drive_file_id, photo_provider, resolve_image_name  # noqa: E402
from vector_store import VectorStore  # noqa: E402

DEFAULT_DB_NAME = "index.db"
DEFAULT_VECTORS_NAME = "embeddings.f32"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

BIB_PATTERN_FILE = "bib_pattern.txt"
DIVISIONS_FILE = "divisions.txt"

# Sidecars and inputs that share the reports directory but are not reports.
NON_REPORT_SUFFIXES = (".persons.json", ".urls.json")

SCHEMA_VERSION = "1"


# --------------------------------------------------------------------------
# connection
# --------------------------------------------------------------------------


def open_db(db_path: Path) -> sqlite3.Connection:
    """Open (creating if needed) the index database with the schema applied."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    # WAL lets the website keep reading while a scan writes.
    conn.execute("PRAGMA journal_mode = WAL")
    # Two writers do meet: listing an album's videos, or adding a column the
    # migration brings, while a scan is committing its next batch. Without a
    # timeout the loser is told "database is locked" straight away, and the
    # one that dies is as likely to be the twelve-hour scan as the one-second
    # import.
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    _add_missing_columns(conn)
    conn.execute(
        "INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('schema_version', ?)",
        (SCHEMA_VERSION,),
    )
    conn.commit()
    return conn


# Columns added after a database was first created. CREATE TABLE IF NOT EXISTS
# leaves an existing table alone, so a new column has to be added by hand; each
# entry must be nullable and constraint-free, which is what ALTER TABLE allows.
LATER_COLUMNS = (
    ("photo", "external_id", "TEXT"),
    ("photo", "unavailable_at", "TEXT"),
    ("photo", "kind", "TEXT NOT NULL DEFAULT 'image'"),
    ("photo", "duration_ms", "INTEGER"),
    ("album", "unavailable_at", "TEXT"),
    ("person_event", "bib_support", "INTEGER"),
    ("person_event", "rep_json", "TEXT"),
    ("face", "sharpness", "REAL"),
    ("person", "merged_into", "TEXT"),
)


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    for table, column, decl in LATER_COLUMNS:
        existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        if existing and column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")


def default_paths(db_arg: Optional[str], vectors_arg: Optional[str]) -> Tuple[Path, Path]:
    """Where the database and the vector file live (beside each other)."""
    db_path = Path(db_arg) if db_arg else Path(DEFAULT_DB_NAME)
    vec_path = Path(vectors_arg) if vectors_arg else db_path.parent / DEFAULT_VECTORS_NAME
    return db_path, vec_path


def _clean_text(value) -> Optional[str]:
    text = str(value or "").strip()
    return text or None


def _as_float(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


# --------------------------------------------------------------------------
# reports on disk
# --------------------------------------------------------------------------


def report_files(reports_dir: Path) -> List[Path]:
    """The scan reports in a directory, excluding sidecars and URL lists."""
    if not reports_dir.is_dir():
        return []
    out = []
    for path in sorted(reports_dir.glob("*.json")):
        if not path.is_file():
            continue
        if any(path.name.endswith(suffix) for suffix in NON_REPORT_SUFFIXES):
            continue
        out.append(path)
    return out


def read_bib_pattern(reports_dir: Path) -> Optional[str]:
    """The race's bib format, kept beside its reports (see build_person_index)."""
    candidate = reports_dir / BIB_PATTERN_FILE
    if not candidate.is_file():
        return None
    pattern = candidate.read_text(encoding="utf-8").strip()
    if not pattern:
        return None
    re.compile(pattern)  # fail loudly on a typo rather than filter nothing
    return pattern


def read_divisions(reports_dir: Path) -> Optional[List[List[str]]]:
    """`KEYWORD = Division` rules, in the order they must be matched."""
    candidate = reports_dir / DIVISIONS_FILE
    if not candidate.is_file():
        return None
    rules: List[List[str]] = []
    for line in candidate.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        keyword, sep, name = line.partition("=")
        if not sep or not keyword.strip() or not name.strip():
            raise ValueError(f"{candidate}: expected 'KEYWORD = Division', got {line!r}")
        rules.append([keyword.strip().upper(), name.strip()])
    return rules or None


def race_labels_by_dir(config_path: Path) -> Dict[str, str]:
    """reports directory -> race label, as config.yaml already maps them."""
    config = load_yaml_config(config_path)
    website = get_section(config, "website")
    mapping = website.get("race_reports")
    out: Dict[str, str] = {}
    if isinstance(mapping, dict):
        for label, directory in mapping.items():
            if isinstance(label, str) and isinstance(directory, str):
                out[directory.strip().rstrip("/")] = label.strip()
    return out


def slugify(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
    return slug or "event"


def report_key(report_path: Path) -> str:
    """How a report is identified in the database: `<dir>/<file>`.

    Not an absolute path: the same repository is checked out at different
    places on the laptop and the server, and an absolute key would make a
    database non-portable between them.
    """
    return f"{report_path.parent.name}/{report_path.name}"


# --------------------------------------------------------------------------
# upserts
# --------------------------------------------------------------------------


def upsert_event(
    conn: sqlite3.Connection,
    label: str,
    bib_pattern: Optional[str] = None,
    divisions: Optional[List[List[str]]] = None,
    event_date: Optional[str] = None,
    cover_image: Optional[str] = None,
) -> int:
    row = conn.execute("SELECT event_id FROM event WHERE label = ?", (label,)).fetchone()
    divisions_json = json.dumps(divisions, ensure_ascii=False) if divisions else None
    if row is None:
        cur = conn.execute(
            """INSERT INTO event (slug, label, event_date, cover_image,
                                  bib_pattern, divisions_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (slugify(label), label, event_date, cover_image, bib_pattern, divisions_json),
        )
        return int(cur.lastrowid)

    event_id = int(row["event_id"])
    # Only overwrite with something: a later ingest of a directory without the
    # config files must not wipe a pattern an earlier one found.
    if bib_pattern:
        conn.execute("UPDATE event SET bib_pattern = ? WHERE event_id = ?", (bib_pattern, event_id))
    if divisions_json:
        conn.execute(
            "UPDATE event SET divisions_json = ? WHERE event_id = ?", (divisions_json, event_id)
        )
    if event_date:
        conn.execute("UPDATE event SET event_date = ? WHERE event_id = ?", (event_date, event_id))
    if cover_image:
        conn.execute(
            "UPDATE event SET cover_image = ? WHERE event_id = ?", (cover_image, event_id)
        )
    return event_id


def upsert_album(
    conn: sqlite3.Connection,
    event_id: int,
    key: str,
    title: Optional[str],
    source_url: Optional[str],
    provider: str,
    scanned_at: Optional[str],
) -> int:
    row = conn.execute("SELECT album_id FROM album WHERE report_file = ?", (key,)).fetchone()
    if row is not None:
        album_id = int(row["album_id"])
        conn.execute(
            """UPDATE album SET event_id = ?, title = COALESCE(?, title),
                                source_url = COALESCE(?, source_url),
                                provider = ?, scanned_at = COALESCE(?, scanned_at)
               WHERE album_id = ?""",
            (event_id, title, source_url, provider, scanned_at, album_id),
        )
        return album_id
    cur = conn.execute(
        """INSERT INTO album (event_id, title, source_url, provider, report_file,
                              scan_state, scanned_at)
           VALUES (?, ?, ?, ?, ?, 'ready', ?)""",
        (event_id, title, source_url, provider, key, scanned_at),
    )
    return int(cur.lastrowid)


def _bib_items(raw: Any) -> List[Dict[str, Any]]:
    """Bib readings as dicts, whether the report stored strings or objects."""
    items: List[Dict[str, Any]] = []
    if not isinstance(raw, list):
        return items
    for item in raw:
        if isinstance(item, dict) and item.get("number") is not None:
            items.append(item)
        elif isinstance(item, str) and item.strip():
            items.append({"number": item.strip()})
    return items


def _bbox_ints(raw: Any) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]:
    if not isinstance(raw, (list, tuple)) or len(raw) < 4:
        return (None, None, None, None)
    try:
        return tuple(int(round(float(v))) for v in raw[:4])  # type: ignore[return-value]
    except (TypeError, ValueError):
        return (None, None, None, None)


def _face_embedding(face: Dict[str, Any]) -> Optional[List[float]]:
    """The embedding, under either name.

    A scan in flight carries it as `_embedding` (full precision, not yet
    rounded for JSON); a stored report carries it as `embedding`.
    """
    for key in ("embedding", "_embedding"):
        value = face.get(key)
        if isinstance(value, (list, tuple)) and len(value):
            return list(value)
        if isinstance(value, np.ndarray) and value.size:
            return value.tolist()
    return None


def write_videos(
    conn: sqlite3.Connection, album_id: int, videos: Iterable[Dict[str, Any]]
) -> Dict[str, int]:
    """List an album's videos. Idempotent, and it reads none of them.

    A video gets a row so the gallery can show it in its place among the
    photographs, with its poster and its length. It gets no faces: a face in a
    moving frame is blurrier than any photograph of the same person, so
    scanning one would add noise to the clustering and nothing to the search.
    """
    known: Dict[str, int] = {
        str(r["source_url"]): int(r["photo_id"])
        for r in conn.execute(
            "SELECT photo_id, source_url FROM photo WHERE album_id = ?", (album_id,)
        )
    }
    stats = {"videos": 0, "videos_new": 0, "faces_dropped": 0}
    for index, video in enumerate(videos, start=1):
        if not isinstance(video, dict):
            continue
        source_url = str(video.get("url") or "").strip()
        if not source_url:
            continue
        stats["videos"] += 1
        duration = video.get("duration_ms")
        row = (
            video.get("id") or drive_file_id(source_url) or None,
            video.get("name"),
            video.get("width"),
            video.get("height"),
            int(duration) if duration else None,
        )
        photo_id = known.get(source_url)
        if photo_id is None:
            conn.execute(
                """INSERT INTO photo (album_id, source_url, external_id, file_name,
                                      width, height, duration_ms, media_index,
                                      status, kind)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ok', 'video')""",
                (album_id, source_url, row[0], row[1], row[2], row[3], row[4], index),
            )
            stats["videos_new"] += 1
        else:
            conn.execute(
                """UPDATE photo SET kind = 'video', status = 'ok', unavailable_at = NULL,
                          external_id = COALESCE(?, external_id),
                          file_name = COALESCE(?, file_name),
                          width = COALESCE(?, width), height = COALESCE(?, height),
                          duration_ms = COALESCE(?, duration_ms)
                    WHERE photo_id = ?""",
                row + (photo_id,),
            )
            stats["faces_dropped"] += _forget_faces(conn, photo_id)
    return stats


def _forget_faces(conn: sqlite3.Connection, photo_id: int) -> int:
    """Drop the faces read from a row that turns out to be a video.

    A video listed late -- or a Google Photos video, whose media URL serves
    its poster frame and so scans as an ordinary photograph -- can already
    have faces against it. One frame of a moving person is exactly the noise
    videos are kept out of the index to avoid, so the faces go.

    Their vectors stay in the file: it is append-only, and a row no face
    points at is simply never matched back.
    """
    faces = [int(r[0]) for r in conn.execute(
        "SELECT face_id FROM face WHERE photo_id = ?", (photo_id,)
    )]
    if not faces:
        return 0
    marks = ",".join("?" for _ in faces)
    for table in ("face_bib", "person_face"):
        try:
            conn.execute(f"DELETE FROM {table} WHERE face_id IN ({marks})", faces)
        except sqlite3.OperationalError:
            pass
    conn.execute(f"DELETE FROM face WHERE face_id IN ({marks})", faces)
    return len(faces)


def write_images(
    conn: sqlite3.Connection,
    store: VectorStore,
    album_id: int,
    images: Iterable[Dict[str, Any]],
) -> Dict[str, int]:
    """Write photos, faces and bib readings for one album. Idempotent.

    Shared by the one-off JSON import and by the scanner, which calls it once
    per batch so neither results nor embeddings pile up in memory.
    """
    known_photos: Dict[str, int] = {
        str(r["source_url"]): int(r["photo_id"])
        for r in conn.execute(
            "SELECT photo_id, source_url FROM photo WHERE album_id = ?", (album_id,)
        )
    }
    known_faces = {
        (int(r["photo_id"]), str(r["face_hash"]))
        for r in conn.execute(
            """SELECT f.photo_id, f.face_hash FROM face f
               JOIN photo p ON p.photo_id = f.photo_id WHERE p.album_id = ?""",
            (album_id,),
        )
    }

    stats = {"photos": 0, "photos_new": 0, "faces": 0, "faces_new": 0, "bibs": 0}
    pending: List[Dict[str, Any]] = []  # faces waiting for their embedding rows
    embeddings: List[np.ndarray] = []

    for image in images:
        if not isinstance(image, dict):
            continue
        source_url = image.get("source_url")
        if not isinstance(source_url, str) or not source_url.strip():
            continue
        source_url = source_url.strip()
        stats["photos"] += 1

        status = image.get("status")
        # A file that was deleted or unshared: the gallery hides it instead of
        # serving a broken image, which is what a pulled album used to look like.
        gone = now_iso() if status == "unavailable" else None

        photo_id = known_photos.get(source_url)
        if photo_id is None:
            cur = conn.execute(
                """INSERT INTO photo (album_id, source_url, external_id, file_name,
                                      width, height, media_index, taken_at,
                                      status, unavailable_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    album_id,
                    source_url,
                    image.get("external_id") or drive_file_id(source_url) or None,
                    resolve_image_name(image),
                    image.get("width"),
                    image.get("height"),
                    image.get("media_index"),
                    _clean_text(image.get("taken_at")),
                    status,
                    gone,
                ),
            )
            photo_id = int(cur.lastrowid)
            known_photos[source_url] = photo_id
            stats["photos_new"] += 1
        elif gone:
            conn.execute(
                "UPDATE photo SET status = ?, unavailable_at = ? WHERE photo_id = ?",
                (status, gone, photo_id),
            )
        else:
            # A photograph that failed once and now scans is available again.
            # Leaving the old mark in place meant a successful re-scan could
            # not undo it, and the site answers 410 for a marked photo
            # forever: a source could be marked gone but never recovered.
            #
            # Its size comes back too. A row written while the photo could not
            # be fetched has no width or height, and without those a face box
            # cannot be worked out as a percentage of the frame -- 121 of 197
            # people in one album had no face on their card because of it.
            conn.execute(
                """UPDATE photo
                      SET status = ?,
                          unavailable_at = NULL,
                          width = COALESCE(?, width),
                          height = COALESCE(?, height),
                          file_name = COALESCE(?, file_name),
                          external_id = COALESCE(?, external_id),
                          taken_at = COALESCE(?, taken_at)
                    WHERE photo_id = ?""",
                (
                    status,
                    image.get("width"),
                    image.get("height"),
                    resolve_image_name(image),
                    image.get("external_id") or drive_file_id(source_url) or None,
                    _clean_text(image.get("taken_at")),
                    photo_id,
                ),
            )

        for item in _bib_items(image.get("bib_numbers")):
            conn.execute(
                """INSERT OR REPLACE INTO photo_bib (photo_id, number, confidence)
                   VALUES (?, ?, ?)""",
                (photo_id, str(item["number"]), item.get("confidence")),
            )

        for face in image.get("faces") or []:
            if not isinstance(face, dict):
                continue
            face_hash = face.get("face_hash")
            embedding = _face_embedding(face)
            if not isinstance(face_hash, str) or embedding is None:
                continue
            stats["faces"] += 1
            if (photo_id, face_hash) in known_faces:
                continue
            known_faces.add((photo_id, face_hash))
            left, top, right, bottom = _bbox_ints(face.get("bbox"))
            pending.append(
                {
                    "photo_id": photo_id,
                    "face_ref": face.get("face_id"),
                    "face_hash": face_hash,
                    "det_score": face.get("det_score"),
                    "sharpness": _as_float(face.get("sharpness")),
                    "bbox": (left, top, right, bottom),
                    "bibs": _bib_items(face.get("bib_numbers_near_face")),
                }
            )
            embeddings.append(np.asarray(embedding, dtype=np.float32))

    if pending:
        # The vectors go to disk first: the rows below point at them, and a row
        # pointing at a vector that is not there is the one state we cannot
        # recover from. An orphan tail, the other way round, is harmless --
        # `verify` reports it and `recover_orphan_vectors` cuts it off.
        start, _end = store.append(np.vstack(embeddings))
        for offset, face in enumerate(pending):
            left, top, right, bottom = face["bbox"]
            cur = conn.execute(
                """INSERT INTO face (photo_id, face_ref, face_hash, det_score,
                                     sharpness, bbox_l, bbox_t, bbox_r, bbox_b,
                                     emb_row)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    face["photo_id"],
                    face["face_ref"],
                    face["face_hash"],
                    face["det_score"],
                    face["sharpness"],
                    left,
                    top,
                    right,
                    bottom,
                    start + offset,
                ),
            )
            face_id = int(cur.lastrowid)
            stats["faces_new"] += 1
            for item in face["bibs"]:
                conn.execute(
                    """INSERT OR REPLACE INTO face_bib (face_id, number, confidence, label, dx)
                       VALUES (?, ?, ?, ?, ?)""",
                    (
                        face_id,
                        str(item["number"]),
                        item.get("confidence"),
                        item.get("label"),
                        item.get("dx"),
                    ),
                )
                stats["bibs"] += 1

    return stats


def ingest_report(
    conn: sqlite3.Connection,
    store: VectorStore,
    event_id: int,
    report_path: Path,
    payload: Dict[str, Any],
) -> Dict[str, int]:
    """Write one report's photos, faces and bib readings. Returns counts."""
    images = payload.get("images")
    if not isinstance(images, list):
        raise ValueError(f"{report_path}: no images array")

    album = payload.get("album") if isinstance(payload.get("album"), dict) else {}
    first_url = next(
        (im.get("source_url") for im in images if isinstance(im, dict) and im.get("source_url")),
        "",
    )
    album_id = upsert_album(
        conn,
        event_id,
        report_key(report_path),
        title=album.get("album_title"),
        source_url=album.get("album_url"),
        provider=photo_provider(str(first_url or "")),
        scanned_at=payload.get("generated_at"),
    )
    stats = write_images(conn, store, album_id, images)
    refresh_album_rows(conn, album_id)
    return stats


def refresh_album_rows(conn: sqlite3.Connection, album_id: int) -> None:
    """Record the album's embedding block, when its rows are still contiguous.

    A first ingest allocates one unbroken run, which lets "search this album"
    be a slice of the memmap. A later re-scan appends at the end and breaks the
    run; then the columns are cleared and callers gather by row id instead.
    """
    row = conn.execute(
        """SELECT MIN(f.emb_row) AS lo, MAX(f.emb_row) AS hi, COUNT(f.emb_row) AS n
           FROM face f JOIN photo p ON p.photo_id = f.photo_id
           WHERE p.album_id = ?""",
        (album_id,),
    ).fetchone()
    lo, hi, n = row["lo"], row["hi"], row["n"]
    if lo is None or n == 0 or (hi - lo + 1) != n:
        conn.execute(
            "UPDATE album SET emb_row_start = NULL, emb_row_end = NULL WHERE album_id = ?",
            (album_id,),
        )
        return
    conn.execute(
        "UPDATE album SET emb_row_start = ?, emb_row_end = ? WHERE album_id = ?",
        (int(lo), int(hi) + 1, album_id),
    )


def _unhide_a_regrouped_person(conn: sqlite3.Connection, person_id: str) -> int:
    """A person hidden by hand is shown again once they are a different person.

    Hiding is a statement about a particular grouping of faces -- "these are
    not one person". A clustering run again hands the same ids out to the
    groupings it finds, so that bookmarks survive; what it hands back under
    an id is not what was judged. Carrying the judgement over would hide
    whoever inherits the id, which is how a 730-photograph person went
    missing from the gallery.

    So the hide is lifted and said out loud, rather than left to work
    silently on somebody it was never about.
    """
    row = conn.execute(
        "SELECT status FROM person WHERE person_id = ?", (person_id,)
    ).fetchone()
    if row is None or str(row["status"] or "active") == "active":
        return 0
    was = str(row["status"])
    if was == "merged":
        # A merge is not a judgement about one grouping that a re-clustering
        # could invalidate: it says two people are one, and it is anchored on
        # faces rather than on this id. identity_merge.replay puts it back.
        return 0
    conn.execute(
        "UPDATE person SET status = 'active' WHERE person_id = ?", (person_id,)
    )
    conn.execute(
        "INSERT INTO identity_edit (ts, action, payload_json) VALUES (?, ?, ?)",
        (now_iso(), "status:active",
         json.dumps({"person_id": person_id, "was": was,
                     "why": "re-clustered: this id now holds a different "
                            "grouping, so the earlier judgement no longer "
                            "applies to it"}, ensure_ascii=False)),
    )
    return 1


def cmd_merge_persons(conn: sqlite3.Connection, args) -> int:
    """Say that two groupings are one person."""
    for pid in (args.person_id, args.other):
        if conn.execute(
            "SELECT 1 FROM person WHERE person_id = ?", (pid,)
        ).fetchone() is None:
            print(f"no person {pid!r} in this index")
            return 2
    if args.into and args.into not in (args.person_id, args.other):
        print(f"--into must be one of the two, not {args.into!r}")
        return 2
    out = identity_merge.record_merge(
        conn, args.person_id, args.other, now_iso(), into=args.into, why=args.why
    )
    if not out["applied"]:
        print(f"{args.person_id} and {args.other} were already one person")
        return 0
    counts = conn.execute(
        """SELECT photo_count, face_count FROM person_event
            WHERE person_id = ? ORDER BY photo_count DESC LIMIT 1""",
        (out["survivor"],),
    ).fetchone()
    print(
        f"{out['absorbed']} merged into {out['survivor']}: now "
        f"{counts['photo_count'] if counts else 0} photos / "
        f"{counts['face_count'] if counts else 0} faces"
    )
    print(f"  {out['absorbed']} still opens -- its link lands on {out['survivor']}")
    if args.why:
        print(f"  why: {args.why}")
    return 0


def cmd_unmerge_person(conn: sqlite3.Connection, args) -> int:
    """Take one person back out of a merge."""
    out = identity_merge.record_unmerge(conn, args.person_id, now_iso(), why=args.why)
    if not out["detached"]:
        print(f"{args.person_id} is not merged into anybody")
        return 0
    print(f"{args.person_id} is their own person again (was part of {out['was']})")
    return 0


def cmd_set_person(conn: sqlite3.Connection, args) -> int:
    """Hide one person, or put them back.

    Written down as well as applied. A clustering that is run again builds
    its people from the photographs, and would hand this one straight back;
    the log is what a later re-clustering can replay, and what says why a
    person is missing when somebody asks.
    """
    row = conn.execute(
        "SELECT status FROM person WHERE person_id = ?", (args.person_id,)
    ).fetchone()
    if row is None:
        print(f"no person {args.person_id!r} in this index")
        return 2

    was = str(row["status"] or "active")
    conn.execute(
        "UPDATE person SET status = ? WHERE person_id = ?",
        (args.status, args.person_id),
    )
    conn.execute(
        "INSERT INTO identity_edit (ts, action, payload_json) VALUES (?, ?, ?)",
        (now_iso(), f"status:{args.status}",
         json.dumps({"person_id": args.person_id, "was": was,
                     "why": args.why}, ensure_ascii=False)),
    )
    conn.commit()
    faces = conn.execute(
        "SELECT COUNT(*) FROM person_face WHERE person_id = ?", (args.person_id,)
    ).fetchone()[0]
    print(f"{args.person_id}: {was} -> {args.status} ({faces} faces)")
    if args.why:
        print(f"  why: {args.why}")
    return 0


def ensure_scan_album(
    conn: sqlite3.Connection,
    event_label: str,
    key: str,
    album_title: Optional[str] = None,
    album_url: Optional[str] = None,
    provider: str = "unknown",
    reports_dir: Optional[Path] = None,
) -> Tuple[int, int]:
    """The event and album a scan is about to write into, creating both."""
    event_id = upsert_event(
        conn,
        event_label,
        bib_pattern=read_bib_pattern(reports_dir) if reports_dir else None,
        divisions=read_divisions(reports_dir) if reports_dir else None,
    )
    album_id = upsert_album(
        conn, event_id, key, album_title, album_url, provider, scanned_at=None
    )
    conn.commit()
    return event_id, album_id


def event_bib_ocr_enabled(conn: sqlite3.Connection, event_id: int) -> bool:
    row = conn.execute(
        "SELECT bib_ocr_enabled FROM event WHERE event_id = ?", (event_id,)
    ).fetchone()
    return bool(row["bib_ocr_enabled"]) if row else True


def set_scan_state(conn: sqlite3.Connection, album_id: int, state: str) -> None:
    """Mark where a scan got to, so the gallery can skip half-written albums."""
    conn.execute(
        "UPDATE album SET scan_state = ?, scanned_at = ? WHERE album_id = ?",
        (state, now_iso(), album_id),
    )
    conn.commit()


def scanned_source_urls(
    conn: sqlite3.Connection, album_id: int, include_errors: bool = True
) -> set:
    """What this album already holds — the resume list.

    One query, where resuming used to mean parsing the entire report back in.
    """
    sql = "SELECT source_url FROM photo WHERE album_id = ?"
    if not include_errors:
        sql += " AND (status IS NULL OR status = 'ok')"
    return {str(r["source_url"]) for r in conn.execute(sql, (album_id,))}


def album_counts(conn: sqlite3.Connection, album_id: int) -> str:
    row = conn.execute(
        """SELECT (SELECT COUNT(*) FROM photo WHERE album_id = ?) AS photos,
                  (SELECT COUNT(*) FROM face f JOIN photo p ON p.photo_id = f.photo_id
                    WHERE p.album_id = ?) AS faces""",
        (album_id, album_id),
    ).fetchone()
    return f"{row['photos']} photos / {row['faces']} faces"


def recover_orphan_vectors(conn: sqlite3.Connection, store: VectorStore) -> int:
    """Cut vectors a killed scan wrote but never referenced.

    Vectors are fsynced before the rows that point at them are committed, so
    the file can run ahead of the database. The database is the authority.
    """
    rows = store.rows
    if rows == 0:
        return 0
    max_row = conn.execute("SELECT MAX(emb_row) FROM face").fetchone()[0]
    committed = 0 if max_row is None else int(max_row) + 1
    if committed >= rows:
        return 0
    return store.truncate(committed)


def persons_sidecars(path: Path) -> List[Path]:
    """The persons sidecars at a path, whether it names one or a directory."""
    if path.is_file():
        return [path]
    return sorted(path.glob("*.persons.json"))


def inherited_ids(old_sidecar: Path, persons: List[Dict[str, Any]]) -> Dict[str, str]:
    """Map a re-clustering's person ids back onto the ids already in circulation.

    Person ids used to be derived from the clustering itself -- first by rank,
    later from the representative face's hash -- so re-running it renames
    everyone, and every bookmark and shared link stops resolving. Two runs of
    the same clustering over the same album produce the same groups, though,
    so a cluster is matched to its predecessor by the set of photos it covers,
    and keeps that person's id.

    Only an exact match counts. A cluster that gained or lost a photo is a
    different group, and guessing which old person it continues would hand one
    visitor's link to someone else.
    """
    try:
        old = json.loads(old_sidecar.read_text(encoding="utf-8")).get("persons") or []
    except Exception as exc:
        raise ValueError(f"{old_sidecar}: cannot read ({exc})") from exc

    def photo_set(person: Dict[str, Any]) -> frozenset:
        return frozenset(
            str(photo.get("source_url") or "")
            for photo in person.get("photos") or []
            if photo.get("source_url")
        )

    by_photos: Dict[frozenset, str] = {}
    for person in old:
        if not isinstance(person, dict):
            continue
        key = photo_set(person)
        person_id = str(person.get("person_id") or "")
        if key and person_id and key not in by_photos:
            by_photos[key] = person_id

    mapping: Dict[str, str] = {}
    taken = set()
    for person in persons:
        new_id = str(person.get("person_id") or "")
        old_id = by_photos.get(photo_set(person))
        if new_id and old_id and old_id not in taken:
            mapping[new_id] = old_id
            taken.add(old_id)
    return mapping


def ingest_persons(
    conn: sqlite3.Connection,
    sidecar: Path,
    event_id: int,
    inherit_from: Optional[Path] = None,
    replace: bool = True,
) -> Dict[str, int]:
    """Import a people gallery into the database, ids and all.

    The person ids in these files are already in circulation -- a visitor's
    bookmark or a shared link carries one -- so they are kept exactly as they
    are. From here the database owns them: a re-scan or a re-clustering no
    longer changes a person's id, which it did when the id was derived from
    whichever face happened to score highest.
    """
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    persons = payload.get("persons")
    if not isinstance(persons, list):
        raise ValueError(f"{sidecar}: no persons array")

    # (photo url, face hash) -> face row, for this event. A hash alone is not
    # enough: two frames of a burst can round to the same embedding.
    face_ids: Dict[Tuple[str, str], int] = {}
    for row in conn.execute(
        """SELECT p.source_url, f.face_hash, f.face_id
             FROM face f
             JOIN photo p ON p.photo_id = f.photo_id
             JOIN album a ON a.album_id = p.album_id
            WHERE a.event_id = ?""",
        (event_id,),
    ):
        face_ids[(str(row["source_url"]), str(row["face_hash"]))] = int(row["face_id"])

    renames = inherited_ids(inherit_from, persons) if inherit_from else {}

    if replace:
        clear_auto_links(conn, event_id)

    stats = {"persons": 0, "faces": 0, "unmatched": 0, "no_hashes": 0,
             "inherited": 0, "retired": 0, "unhidden": 0}
    kept_ids: set = set()
    for person in persons:
        if not isinstance(person, dict):
            continue
        person_id = str(person.get("person_id") or "").strip()
        if not person_id:
            continue
        if person_id in renames:
            person_id = renames[person_id]
            stats["inherited"] += 1
        kept_ids.add(person_id)
        stats["persons"] += 1
        conn.execute(
            "INSERT OR IGNORE INTO person (person_id, created_at) VALUES (?, ?)",
            (person_id, now_iso()),
        )
        stats["unhidden"] += _unhide_a_regrouped_person(conn, person_id)

        linked = 0
        for photo in person.get("photos") or []:
            if not isinstance(photo, dict):
                continue
            url = str(photo.get("source_url") or "").strip()
            hashes = photo.get("face_hashes")
            if not hashes:
                stats["no_hashes"] += 1
                continue
            for face_hash in hashes:
                face_id = face_ids.get((url, str(face_hash)))
                if face_id is None:
                    stats["unmatched"] += 1
                    continue
                conn.execute(
                    """INSERT OR IGNORE INTO person_face (person_id, face_id, source)
                       VALUES (?, ?, 'auto')""",
                    (person_id, face_id),
                )
                linked += 1
        stats["faces"] += linked

        bib = person.get("bib")
        # A re-clustering without --face-crops produces a representative with
        # no crop in it. That must not erase the one already stored: for the
        # older albums it is the only record of where that face was.
        representative = person.get("representative")
        rep_json = json.dumps(representative, sort_keys=True) if representative else None
        if rep_json and not any(
            k in representative for k in ("face_crop", "face_box", "face_preview_url")
        ):
            kept = conn.execute(
                "SELECT rep_json FROM person_event WHERE person_id = ? AND event_id = ?",
                (person_id, event_id),
            ).fetchone()
            if kept and kept["rep_json"] and any(
                k in kept["rep_json"] for k in ("face_crop", "face_box", "face_preview_url")
            ):
                rep_json = kept["rep_json"]
        conn.execute(
            """INSERT INTO person_event (person_id, event_id, photo_count, face_count,
                                        bib, bib_support, division, rep_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (person_id, event_id) DO UPDATE SET
                 photo_count = excluded.photo_count,
                 face_count  = excluded.face_count,
                 bib         = excluded.bib,
                 bib_support = excluded.bib_support,
                 division    = excluded.division,
                 rep_json    = excluded.rep_json""",
            (
                person_id,
                event_id,
                int(person.get("photo_count") or 0),
                int(person.get("face_count") or 0),
                str(bib.get("number")) if isinstance(bib, dict) and bib.get("number") else None,
                int(bib.get("support")) if isinstance(bib, dict) and bib.get("support") else None,
                person.get("division"),
                rep_json,
            ),
        )

    if replace:
        stats["retired"] = drop_stale_persons(conn, event_id, kept_ids)
    stats["kept_ids"] = kept_ids  # the caller retires the rest when there are several files
    conn.commit()
    return stats


def clear_auto_links(conn: sqlite3.Connection, event_id: int) -> int:
    """Forget which person each of this event's faces belonged to.

    person_face.face_id is unique, so a face already claimed by the previous
    clustering cannot be claimed by the new one -- the insert is ignored and
    the face silently keeps its old owner, or loses one entirely when that
    person is retired. A re-clustering reported "1948 faces linked" while
    linking none of them.

    Hand-made links are left alone: those are the one thing here that cannot
    be recomputed.
    """
    return conn.execute(
        """DELETE FROM person_face
            WHERE source = 'auto'
              AND face_id IN (SELECT f.face_id FROM face f
                                JOIN photo p ON p.photo_id = f.photo_id
                                JOIN album a ON a.album_id = p.album_id
                               WHERE a.event_id = ?)""",
        (event_id,),
    ).rowcount


def drop_stale_persons(
    conn: sqlite3.Connection, event_id: int, kept_ids: Iterable[str]
) -> int:
    """Remove this event's people who are not in the new clustering.

    Importing used to only add. Re-clustering an album therefore left the
    previous run's people behind, and the gallery showed both: 246 cards for
    197 people, the extra ones pointing at a grouping that no longer exists.
    It stayed hidden while re-clusterings inherited nearly every id.

    A person in several events only loses this event: the row goes, and the
    person themselves only when no event holds them any more.
    """
    kept = set(kept_ids)
    stale = [
        str(row["person_id"])
        for row in conn.execute(
            "SELECT person_id FROM person_event WHERE event_id = ?", (event_id,)
        )
        if str(row["person_id"]) not in kept
    ]
    if not stale:
        return 0

    for person_id in stale:
        # Only the faces that belong to this event: another event's links are
        # that event's business.
        conn.execute(
            """DELETE FROM person_face
                WHERE person_id = ?
                  AND face_id IN (SELECT f.face_id FROM face f
                                    JOIN photo p ON p.photo_id = f.photo_id
                                    JOIN album a ON a.album_id = p.album_id
                                   WHERE a.event_id = ?)""",
            (person_id, event_id),
        )
        conn.execute(
            "DELETE FROM person_event WHERE person_id = ? AND event_id = ?",
            (person_id, event_id),
        )
        conn.execute(
            """DELETE FROM person
                WHERE person_id = ?
                  AND NOT EXISTS (SELECT 1 FROM person_event pe
                                   WHERE pe.person_id = person.person_id)""",
            (person_id,),
        )
    return len(stale)


def cmd_ingest_persons(args: argparse.Namespace, conn: sqlite3.Connection) -> int:
    path = Path(args.path)
    sidecars = persons_sidecars(path)
    if not sidecars:
        print(f"no *.persons.json under {path}")
        return 1
    event_id = upsert_event(conn, args.event_label)
    total = {"persons": 0, "faces": 0, "unmatched": 0, "no_hashes": 0,
             "inherited": 0, "retired": 0, "unhidden": 0}
    inherit_from = Path(args.inherit_ids) if getattr(args, "inherit_ids", "") else None
    if inherit_from and len(sidecars) > 1:
        print("--inherit-ids takes one sidecar at a time")
        return 1
    several = len(sidecars) > 1
    if several:
        clear_auto_links(conn, event_id)
    kept_ids: set = set()
    for sidecar in sidecars:
        stats = ingest_persons(
            conn, sidecar, event_id, inherit_from=inherit_from, replace=not several
        )
        kept_ids |= stats["kept_ids"]
        for key in total:
            total[key] += stats[key]
        print(f"  {sidecar.name}: {stats['persons']} persons, {stats['faces']} faces linked")
    if several:
        total["retired"] = drop_stale_persons(conn, event_id, kept_ids)
        conn.commit()
    if total["no_hashes"]:
        # Written before the sidecar carried face hashes: re-run
        # build_person_index to get face-level links.
        print(f"  {total['no_hashes']} photo entries carry no face hashes")
    if total["unmatched"]:
        print(f"  {total['unmatched']} faces not found in this event's photos")
    if total["retired"]:
        print(
            f"  {total['retired']} people from the previous clustering retired "
            f"(their grouping no longer exists)"
        )
    if inherit_from:
        print(
            f"  {total['inherited']} of {total['persons']} kept the id they already "
            f"had (links stay valid)"
        )
    if total["unhidden"]:
        print(
            f"  {total['unhidden']} people hidden by hand are shown again: this "
            f"clustering gave their ids to different groupings, which the earlier "
            f"judgement was not about"
        )
    # Merges are judgements about people, not about one clustering's
    # groupings, so they are put back onto whatever this run produced.
    merges = identity_merge.replay(conn)
    if merges["merged"] or merges["kept"] or merges["detached"]:
        print(
            f"  {merges['merged']} merges by hand put back, "
            f"{merges['kept']} still in force and counted again"
            + (f", {merges['detached']} taken apart again" if merges["detached"] else "")
        )
    for lost in merges["lost"]:
        print(
            f"  a merge from {lost['ts']} could not be put back: its faces are "
            f"not in this clustering any more ({lost['sides']})"
        )
    print(f"{args.event_label!r}: {total['persons']} persons, {total['faces']} faces linked")
    return 0


def ingest_dir(
    conn: sqlite3.Connection,
    store: VectorStore,
    reports_dir: Path,
    event_label: Optional[str] = None,
    config_path: Optional[Path] = None,
    bib_ocr: Optional[bool] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Import every report in one directory as one event."""
    files = report_files(reports_dir)
    if not files:
        raise SystemExit(f"no reports in {reports_dir}")

    dir_key = str(reports_dir).rstrip("/")
    labels = race_labels_by_dir(config_path) if config_path else {}
    label = event_label or labels.get(dir_key) or labels.get(Path(dir_key).name) or Path(dir_key).name

    event_id = upsert_event(
        conn,
        label,
        bib_pattern=read_bib_pattern(reports_dir),
        divisions=read_divisions(reports_dir),
    )

    totals = {"photos": 0, "photos_new": 0, "faces": 0, "faces_new": 0, "bibs": 0, "albums": 0}
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"  skip {path.name}: not valid JSON ({exc})")
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("images"), list):
            # Comparison dumps and fixtures share the directory with reports.
            print(f"  skip {path.name}: not a scan report")
            continue
        stats = ingest_report(conn, store, event_id, path, payload)
        del payload
        conn.commit()
        totals["albums"] += 1
        for k in ("photos", "photos_new", "faces", "faces_new", "bibs"):
            totals[k] += stats[k]
        if verbose:
            print(
                f"  {path.name}: {stats['photos']} photos "
                f"(+{stats['photos_new']}), {stats['faces']} faces (+{stats['faces_new']}), "
                f"{stats['bibs']} bib reads"
            )

    apply_bib_ocr_flag(conn, event_id, bib_ocr, verbose=verbose)
    conn.commit()
    totals["event"] = label
    totals["event_id"] = event_id
    return totals


def apply_bib_ocr_flag(
    conn: sqlite3.Connection, event_id: int, bib_ocr: Optional[bool], verbose: bool = True
) -> None:
    """Set whether this event wears bib numbers at all.

    Decided from evidence when not told: an album that produced no readings at
    all is a picnic, not a race, and running the torso crops over it next time
    would only cost time and invent numbers out of shirt artwork.
    """
    if bib_ocr is None:
        found = conn.execute(
            """SELECT EXISTS(
                 SELECT 1 FROM face_bib fb
                   JOIN face f ON f.face_id = fb.face_id
                   JOIN photo p ON p.photo_id = f.photo_id
                   JOIN album a ON a.album_id = p.album_id
                  WHERE a.event_id = ?
               ) OR EXISTS(
                 SELECT 1 FROM photo_bib pb
                   JOIN photo p ON p.photo_id = pb.photo_id
                   JOIN album a ON a.album_id = p.album_id
                  WHERE a.event_id = ?
               )""",
            (event_id, event_id),
        ).fetchone()[0]
        bib_ocr = bool(found)
        if verbose and not bib_ocr:
            print("  no bib readings anywhere: marking this event bib_ocr_enabled = 0")
    conn.execute(
        "UPDATE event SET bib_ocr_enabled = ? WHERE event_id = ?", (1 if bib_ocr else 0, event_id)
    )


# --------------------------------------------------------------------------
# verify / export
# --------------------------------------------------------------------------


def count_report(payload: Dict[str, Any]) -> Tuple[int, int]:
    images = [im for im in payload.get("images", []) if isinstance(im, dict) and im.get("source_url")]
    faces = sum(
        1
        for im in images
        for f in (im.get("faces") or [])
        if isinstance(f, dict) and isinstance(f.get("embedding"), list) and f.get("face_hash")
    )
    return len(images), faces


def verify(
    conn: sqlite3.Connection, store: VectorStore, reports_dirs: Iterable[Path] = ()
) -> Dict[str, Any]:
    """Internal consistency, and (optionally) agreement with the JSON reports."""
    problems: List[str] = []

    faces = conn.execute("SELECT COUNT(*) FROM face").fetchone()[0]
    with_row = conn.execute("SELECT COUNT(emb_row) FROM face").fetchone()[0]
    max_row = conn.execute("SELECT MAX(emb_row) FROM face").fetchone()[0]
    rows = store.rows

    if with_row != faces:
        problems.append(f"{faces - with_row} faces have no embedding row")
    if max_row is not None and max_row >= rows:
        problems.append(f"face.emb_row goes up to {max_row} but the store holds {rows} rows")
    orphan_rows = rows - with_row
    if orphan_rows > 0:
        # Expected after an interrupted scan: vectors are written before the
        # rows that reference them.
        problems.append(f"{orphan_rows} vector rows are referenced by no face")

    dangling = conn.execute(
        "SELECT COUNT(*) FROM face f LEFT JOIN photo p ON p.photo_id = f.photo_id WHERE p.photo_id IS NULL"
    ).fetchone()[0]
    if dangling:
        problems.append(f"{dangling} faces point at a missing photo")

    report: Dict[str, Any] = {
        "photos": conn.execute("SELECT COUNT(*) FROM photo").fetchone()[0],
        "faces": faces,
        "vector_rows": rows,
        "events": conn.execute("SELECT COUNT(*) FROM event").fetchone()[0],
        "albums": conn.execute("SELECT COUNT(*) FROM album").fetchone()[0],
        "store": store.verify(),
        "albums_checked": [],
        "problems": problems,
    }

    for reports_dir in reports_dirs:
        for path in report_files(reports_dir):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict) or not isinstance(payload.get("images"), list):
                continue
            want_photos, want_faces = count_report(payload)
            del payload
            key = report_key(path)
            row = conn.execute(
                """SELECT a.album_id,
                          (SELECT COUNT(*) FROM photo p WHERE p.album_id = a.album_id) AS photos,
                          (SELECT COUNT(*) FROM face f JOIN photo p ON p.photo_id = f.photo_id
                            WHERE p.album_id = a.album_id) AS faces
                     FROM album a WHERE a.report_file = ?""",
                (key,),
            ).fetchone()
            if row is None:
                problems.append(f"{key}: not ingested")
                continue
            got = {"photos": int(row["photos"]), "faces": int(row["faces"])}
            ok = got["photos"] == want_photos and got["faces"] == want_faces
            report["albums_checked"].append(
                {"report": key, "json": [want_photos, want_faces],
                 "db": [got["photos"], got["faces"]], "ok": ok}
            )
            if not ok:
                problems.append(
                    f"{key}: JSON has {want_photos} photos / {want_faces} faces, "
                    f"database has {got['photos']} / {got['faces']}"
                )

    report["ok"] = not problems
    return report


def export_report(conn: sqlite3.Connection, store: VectorStore, album_ref: str) -> Dict[str, Any]:
    """Rebuild a scan report in memory. For a large album prefer the streaming
    `export_report_to_file`; this exists for tests and small exports."""
    row = conn.execute(
        "SELECT * FROM album WHERE report_file = ? OR album_id = ?",
        (album_ref, album_ref if album_ref.isdigit() else -1),
    ).fetchone()
    if row is None:
        raise SystemExit(f"no album {album_ref!r}")
    images = list(iter_album_images(conn, store, int(row["album_id"])))
    return {
        "generated_at": now_iso(),
        "exported_from": "index.db",
        "album": {"album_title": row["title"], "album_url": row["source_url"]},
        "summary": {
            "total_images_seen": len(images),
            "images_ok": sum(1 for im in images if im["status"] == "ok"),
            "total_faces_detected": sum(len(im["faces"]) for im in images),
        },
        "images": images,
    }


def export_report_to_file(
    conn: sqlite3.Connection, store: VectorStore, album_ref: str, out_path: Path
) -> int:
    """Write a report as JSON one image at a time.

    Building the whole document first is what the old checkpoint did, and a
    14,383-photo album is 341 MB of it; streaming keeps memory flat.
    """
    row = conn.execute(
        "SELECT * FROM album WHERE report_file = ? OR album_id = ?",
        (album_ref, album_ref if album_ref.isdigit() else -1),
    ).fetchone()
    if row is None:
        raise SystemExit(f"no album {album_ref!r}")
    album_id = int(row["album_id"])

    counts = conn.execute(
        """SELECT COUNT(*) AS photos,
                  SUM(CASE WHEN status IS NULL OR status = 'ok' THEN 1 ELSE 0 END) AS ok,
                  (SELECT COUNT(*) FROM face f JOIN photo p2 ON p2.photo_id = f.photo_id
                    WHERE p2.album_id = ?) AS faces
             FROM photo WHERE album_id = ?""",
        (album_id, album_id),
    ).fetchone()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        head = {
            "generated_at": now_iso(),
            "exported_from": "index.db",
            "album": {"album_title": row["title"], "album_url": row["source_url"]},
            "summary": {
                "total_images_seen": int(counts["photos"] or 0),
                "images_ok": int(counts["ok"] or 0),
                "images_error": int((counts["photos"] or 0) - (counts["ok"] or 0)),
                "total_faces_detected": int(counts["faces"] or 0),
            },
        }
        fh.write(json.dumps(head)[:-1])  # open the object, keep writing into it
        fh.write(', "images": [')
        written = 0
        for image in iter_album_images(conn, store, album_id):
            fh.write(("" if written == 0 else ", ") + json.dumps(image))
            written += 1
        fh.write("]}")
    tmp.replace(out_path)
    return written


def iter_album_images(conn: sqlite3.Connection, store: VectorStore, album_id: int):
    """Report-shaped image dicts, one at a time."""
    for photo in conn.execute(
        "SELECT * FROM photo WHERE album_id = ? ORDER BY media_index, photo_id", (album_id,)
    ).fetchall():
        photo_id = int(photo["photo_id"])
        faces = []
        for face in conn.execute(
            "SELECT * FROM face WHERE photo_id = ? ORDER BY face_id", (photo_id,)
        ).fetchall():
            near = [
                {
                    "number": b["number"],
                    "confidence": b["confidence"],
                    **({"label": b["label"]} if b["label"] is not None else {}),
                    **({"dx": b["dx"]} if b["dx"] is not None else {}),
                }
                for b in conn.execute(
                    "SELECT * FROM face_bib WHERE face_id = ? ORDER BY number",
                    (int(face["face_id"]),),
                )
            ]
            entry: Dict[str, Any] = {
                "face_id": face["face_ref"] or f"face_{int(face['face_id']):04d}",
                "face_hash": face["face_hash"],
                "det_score": face["det_score"],
                "embedding": [round(float(v), 6) for v in store.read(int(face["emb_row"]))],
            }
            if face["bbox_l"] is not None:
                entry["bbox"] = [face["bbox_l"], face["bbox_t"], face["bbox_r"], face["bbox_b"]]
            if near:
                entry["bib_numbers_near_face"] = near
            faces.append(entry)

        image: Dict[str, Any] = {
            "status": photo["status"] or "ok",
            "face_count": len(faces),
            "faces": faces,
            "bib_numbers": [
                {"number": b["number"], "confidence": b["confidence"]}
                for b in conn.execute(
                    "SELECT * FROM photo_bib WHERE photo_id = ? ORDER BY number", (photo_id,)
                )
            ],
            "source_url": photo["source_url"],
            "file_name": photo["file_name"],
        }
        for key in ("width", "height", "media_index"):
            if photo[key] is not None:
                image[key] = photo[key]
        yield image


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------


def cmd_set_event(args: argparse.Namespace, conn: sqlite3.Connection) -> int:
    """Change what an event says about itself.

    Number reading is per event, not global: a picnic album has no bibs in it,
    and every "number" OCR finds there is a year printed on a T-shirt.
    """
    row = conn.execute(
        "SELECT event_id, bib_ocr_enabled, bib_pattern FROM event WHERE label = ?",
        (args.event_label,),
    ).fetchone()
    if row is None:
        print(f"no event labelled {args.event_label!r}")
        return 1

    changes = []
    if args.bib_ocr is not None:
        conn.execute(
            "UPDATE event SET bib_ocr_enabled = ? WHERE event_id = ?",
            (int(args.bib_ocr), int(row["event_id"])),
        )
        changes.append(f"bib_ocr_enabled {row['bib_ocr_enabled']} -> {int(args.bib_ocr)}")
    if args.bib_pattern is not None:
        pattern = args.bib_pattern or None
        conn.execute(
            "UPDATE event SET bib_pattern = ? WHERE event_id = ?",
            (pattern, int(row["event_id"])),
        )
        changes.append(f"bib_pattern {row['bib_pattern']!r} -> {pattern!r}")
    if not changes:
        print("nothing to change; pass --bib-ocr or --bib-pattern")
        return 1
    conn.commit()
    print(f"{args.event_label!r}: " + ", ".join(changes))
    return 0


def cmd_events(conn: sqlite3.Connection, store: VectorStore) -> int:
    rows = conn.execute(
        """SELECT e.event_id, e.label, e.bib_ocr_enabled, e.bib_pattern,
                  COUNT(DISTINCT a.album_id) AS albums,
                  (SELECT COUNT(*) FROM photo p JOIN album a2 ON a2.album_id = p.album_id
                    WHERE a2.event_id = e.event_id) AS photos,
                  (SELECT COUNT(*) FROM face f JOIN photo p ON p.photo_id = f.photo_id
                     JOIN album a3 ON a3.album_id = p.album_id
                    WHERE a3.event_id = e.event_id) AS faces
             FROM event e LEFT JOIN album a ON a.event_id = e.event_id
            GROUP BY e.event_id ORDER BY e.label"""
    ).fetchall()
    if not rows:
        print("(no events)")
        return 0
    for row in rows:
        flags = "bibs" if row["bib_ocr_enabled"] else "no bibs"
        if row["bib_pattern"]:
            flags += f" {row['bib_pattern']}"
        print(
            f"{row['event_id']:>3}  {row['label']:<34} {row['albums']:>2} albums "
            f"{row['photos']:>6} photos {row['faces']:>7} faces  [{flags}]"
        )
    print(f"\nvector store: {store.rows} rows ({store.meta().get('model_name') or 'model unknown'})")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--db", help=f"index database (default {DEFAULT_DB_NAME})")
    parser.add_argument("--vectors", help=f"vector file (default {DEFAULT_VECTORS_NAME} beside it)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="import scan reports from one or more directories")
    p_ingest.add_argument("reports_dir", nargs="+")
    p_ingest.add_argument("--event-label", help="name this event (default: from config.yaml)")
    p_ingest.add_argument("--config", default="config.yaml")
    p_ingest.add_argument("--model-name", default="buffalo_l")
    bib = p_ingest.add_mutually_exclusive_group()
    bib.add_argument("--bib-ocr", dest="bib_ocr", action="store_true", default=None)
    bib.add_argument("--no-bib-ocr", dest="bib_ocr", action="store_false", default=None)

    p_verify = sub.add_parser("verify", help="check the database against itself and the reports")
    p_verify.add_argument("reports_dir", nargs="*")
    p_verify.add_argument("--json", action="store_true", help="print the full report as JSON")

    p_export = sub.add_parser("export", help="write a report back out as JSON")
    p_export.add_argument("album", help="report key (<dir>/<file>.json) or album id")
    p_export.add_argument("out")

    p_persons = sub.add_parser(
        "ingest-persons", help="import a people gallery sidecar, keeping its person ids"
    )
    p_persons.add_argument("path", help="a *.persons.json file, or a directory of them")
    p_persons.add_argument("--event-label", required=True, help="which event these people are from")
    p_event = sub.add_parser("set-event", help="change an event's settings")
    p_event.add_argument("--event-label", required=True)
    p_event.add_argument(
        "--bib-ocr", type=int, choices=(0, 1), default=None,
        help="whether this event has numbers to read at all",
    )
    p_event.add_argument(
        "--bib-pattern", default=None,
        help="regex a number must match for this event (empty string clears it)",
    )

    p_persons.add_argument(
        "--inherit-ids",
        default="",
        help="an earlier sidecar whose person ids to keep where the clusters match",
    )

    p_hide = sub.add_parser(
        "set-person",
        help="hide a person from the gallery, or put them back",
    )
    p_hide.add_argument("person_id")
    p_hide.add_argument(
        "--status", choices=("active", "hidden"), required=True,
        help="hidden takes them out of the gallery, the count and their own page",
    )
    p_hide.add_argument("--why", default="", help="recorded with the change")

    p_merge = sub.add_parser(
        "merge-persons",
        help="say that two groupings are one person, and keep it through re-clustering",
    )
    p_merge.add_argument("person_id")
    p_merge.add_argument("other")
    p_merge.add_argument(
        "--into", default="",
        help="which of the two keeps its id; the one with more faces by default",
    )
    p_merge.add_argument("--why", default="", help="recorded with the change")

    p_unmerge = sub.add_parser(
        "unmerge-persons", help="take one person back out of a merge"
    )
    p_unmerge.add_argument("person_id")
    p_unmerge.add_argument("--why", default="", help="recorded with the change")

    sub.add_parser("events", help="list what the database holds")

    args = parser.parse_args(argv)
    db_path, vec_path = default_paths(args.db, args.vectors)
    conn = open_db(db_path)
    store = VectorStore(vec_path)

    if args.command == "set-person":
        return cmd_set_person(conn, args)

    if args.command == "merge-persons":
        return cmd_merge_persons(conn, args)

    if args.command == "unmerge-persons":
        return cmd_unmerge_person(conn, args)

    if args.command == "ingest":
        store.set_model(args.model_name)
        config_path = Path(args.config) if args.config else None
        for directory in args.reports_dir:
            reports_dir = Path(directory)
            print(f"{reports_dir}:")
            totals = ingest_dir(
                conn,
                store,
                reports_dir,
                event_label=args.event_label,
                config_path=config_path,
                bib_ocr=args.bib_ocr,
            )
            print(
                f"  -> event {totals['event']!r}: {totals['albums']} albums, "
                f"{totals['photos_new']} new photos, {totals['faces_new']} new faces"
            )
        print(f"vector store: {store.rows} rows")
        return 0

    if args.command == "verify":
        report = verify(conn, store, [Path(d) for d in args.reports_dir])
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"{report['events']} events, {report['albums']} albums, "
                f"{report['photos']} photos, {report['faces']} faces, "
                f"{report['vector_rows']} vector rows"
            )
            for album in report["albums_checked"]:
                mark = "ok" if album["ok"] else "MISMATCH"
                print(f"  {mark:<8} {album['report']}  json={album['json']} db={album['db']}")
            for problem in report["problems"]:
                print(f"  problem: {problem}")
        return 0 if report["ok"] else 1

    if args.command == "export":
        written = export_report_to_file(conn, store, args.album, Path(args.out))
        print(f"{args.out}: {written} images")
        return 0

    if args.command == "ingest-persons":
        return cmd_ingest_persons(args, conn)

    if args.command == "set-event":
        return cmd_set_event(args, conn)

    if args.command == "events":
        return cmd_events(conn, store)

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
