#!/usr/bin/env python3
"""Simple web UI to match uploaded/captured photo against report JSON entries by hash + embedding."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse
from urllib.request import Request, urlopen

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app_config import get_section, load_yaml_config
import bursts
import gallery_db
from image_io import DEFAULT_MAX_LONG_EDGE, decode_image_bgr
from vector_store import VectorStore
import photo_cache
from photo_urls import (
    drive_file_id,
    photo_download_url,
    photo_preview_url,
    resolve_image_name,
)

try:
    from insightface.app import FaceAnalysis
except Exception:  # pragma: no cover
    FaceAnalysis = None


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent.parent
DEFAULT_REPORTS_DIR = REPO_ROOT / "reports"
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"
STATIC_IMAGES_DIR = APP_DIR / "static" / "images"

# Gallery tiles render a face crop cut from the full photo. Serving the crop
# instead of the photo takes each tile from ~1.2MB to ~15KB.
FACE_CROP_CACHE_DIR = Path(tempfile.gettempdir()) / "fbpm_face_crops"
# Drive serves no usable image URL, so previews are fetched once and kept here.
PHOTO_CACHE_DIR = photo_cache.cache_dir()
FACE_CROP_PX = 320  # tile is ~166 CSS px; 320 stays sharp at 2x DPR
FACE_CROP_JPEG_QUALITY = 82
_face_crop_locks: Dict[str, threading.Lock] = {}
_face_crop_locks_guard = threading.Lock()
# Neighbours in a group photo share a source image; keep a few decoded around so
# a burst of tiles from one photo downloads it once.
_source_bytes_cache: "OrderedDict[str, bytes]" = OrderedDict()
_source_bytes_cache_guard = threading.Lock()
SOURCE_CACHE_MAX = 24

app = Flask(__name__, template_folder=str(APP_DIR / "templates"), static_folder=str(APP_DIR / "static"))

# Asking for a ZIP means posting the list of photographs to pack, and Werkzeug
# refuses a form field over half a megabyte by default. A search that matched
# 727 photographs went over that line, and the only thing the visitor was told
# was a page of HTML about a capacity limit. The list is now trimmed to what
# the packer reads, but somebody with thousands of photographs would still have
# reached it, so say the ceiling out loud -- the same 25 MB nginx already
# allows in a request body, so this is the proxy's limit and not a second one
# hiding behind it.
MAX_FORM_BYTES = 25 * 1024 * 1024
app.config["MAX_FORM_MEMORY_SIZE"] = MAX_FORM_BYTES


@app.template_filter("duration")
def duration(value: Any) -> str:
    """Milliseconds as a clock: 0:14, 3:07, 1:02:33."""
    try:
        total = int(value) // 1000
    except (TypeError, ValueError):
        return ""
    if total <= 0:
        return ""
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


@app.template_filter("shortname")
def shortname(value: Any) -> str:
    """Display-friendly short photo name (does not affect the download URL).

    RunSignup names like ``race_147339_335324_<uuid>.jpg`` collapse to the first
    UUID segment; other long stems are middle-truncated; short names pass through.
    """
    base = str(value or "").rsplit("/", 1)[-1]
    stem, dot, ext = base.rpartition(".")
    if not dot:
        stem, ext = base, ""
    m = re.match(r"race_\d+_\d+_([0-9a-fA-F]{8})", stem)
    if m:
        short = m.group(1)
    elif len(stem) > 18:
        short = f"{stem[:8]}…{stem[-5:]}"
    else:
        short = stem
    return f"{short}.{ext}" if ext else short


_face_app_lock = threading.Lock()
_face_app: Optional[object] = None
_VECTOR_STORE: Any = None
_download_jobs_lock = threading.Lock()
_download_jobs: Dict[str, Dict[str, Any]] = {}
DOWNLOAD_JOB_TTL_SECONDS = 60 * 60


def _load_website_config() -> Dict[str, Any]:
    config_path_text = os.environ.get("APP_CONFIG_PATH", str(DEFAULT_CONFIG_PATH)).strip()
    config_path = Path(config_path_text)
    if not config_path.is_absolute():
        config_path = (REPO_ROOT / config_path).resolve()
    else:
        config_path = config_path.resolve()
    config = load_yaml_config(config_path)
    return get_section(config, "website")


WEBSITE_CONFIG = _load_website_config()


def _cfg_str(env_name: str, cfg_key: str, default: str) -> str:
    env_val = os.environ.get(env_name)
    if isinstance(env_val, str) and env_val.strip():
        return env_val.strip()
    cfg_val = WEBSITE_CONFIG.get(cfg_key)
    if isinstance(cfg_val, str) and cfg_val.strip():
        return cfg_val.strip()
    return default


def _cfg_float(env_name: str, cfg_key: str, default: float) -> float:
    env_val = os.environ.get(env_name)
    if isinstance(env_val, str) and env_val.strip():
        try:
            return float(env_val.strip())
        except Exception:
            return default
    cfg_val = WEBSITE_CONFIG.get(cfg_key)
    try:
        return float(cfg_val)  # type: ignore[arg-type]
    except Exception:
        return default


def _cfg_int(env_name: str, cfg_key: str, default: int) -> int:
    env_val = os.environ.get(env_name)
    if isinstance(env_val, str) and env_val.strip():
        try:
            return int(env_val.strip())
        except Exception:
            return default
    cfg_val = WEBSITE_CONFIG.get(cfg_key)
    try:
        return int(cfg_val)  # type: ignore[arg-type]
    except Exception:
        return default


def load_race_reports_config() -> tuple[Dict[str, Path], str]:
    """Load race->reports folder mapping.

    Env options:
    - WEBSITE_RACE_REPORTS_JSON: JSON object {"Label": "/abs/or/rel/path", ...}
    - WEBSITE_REPORTS_DIR: fallback single reports dir
    """
    raw_json = os.environ.get("WEBSITE_RACE_REPORTS_JSON", "").strip()
    mapping: Dict[str, Path] = {}

    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                for label, path_text in parsed.items():
                    if not isinstance(label, str) or not label.strip():
                        continue
                    if not isinstance(path_text, str) or not path_text.strip():
                        continue
                    p = Path(path_text.strip())
                    if not p.is_absolute():
                        p = (REPO_ROOT / p).resolve()
                    else:
                        p = p.resolve()
                    mapping[label.strip()] = p
        except Exception:
            mapping = {}

    if not mapping:
        cfg_mapping = WEBSITE_CONFIG.get("race_reports")
        if isinstance(cfg_mapping, dict):
            for label, path_text in cfg_mapping.items():
                if not isinstance(label, str) or not label.strip():
                    continue
                if not isinstance(path_text, str) or not path_text.strip():
                    continue
                p = Path(path_text.strip())
                if not p.is_absolute():
                    p = (REPO_ROOT / p).resolve()
                else:
                    p = p.resolve()
                mapping[label.strip()] = p

    if not mapping:
        reports_dir = Path(_cfg_str("WEBSITE_REPORTS_DIR", "reports_dir", str(DEFAULT_REPORTS_DIR)))
        if not reports_dir.is_absolute():
            reports_dir = (REPO_ROOT / reports_dir).resolve()
        else:
            reports_dir = reports_dir.resolve()
        mapping = {"2026 Boston Marathon": reports_dir}

    default_label = _cfg_str("WEBSITE_DEFAULT_RACE", "default_race", "")
    if default_label not in mapping:
        default_label = next(iter(mapping.keys()))
    return mapping, default_label


def slugify_label(label: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "-", label.lower()).strip("-")
    return normalized or "race"


def static_image_url_for_name(name: str) -> str:
    clean = Path(str(name)).name
    return f"static/images/{clean}"


def resolve_race_cover_image_url(race_label: str) -> str:
    cfg_map = WEBSITE_CONFIG.get("race_cover_images")
    if isinstance(cfg_map, dict):
        raw = cfg_map.get(race_label)
        if isinstance(raw, str) and raw.strip():
            configured = raw.strip()
            if configured.startswith("http://") or configured.startswith("https://"):
                return configured
            if configured.startswith("static/"):
                return configured
            if configured.startswith("images/"):
                return f"static/{configured}"
            return static_image_url_for_name(configured)

    slug = slugify_label(race_label)
    for ext in ("jpg", "jpeg", "png", "webp"):
        candidate = STATIC_IMAGES_DIR / f"{slug}.{ext}"
        if candidate.is_file():
            return static_image_url_for_name(candidate.name)
    return ""


def resolve_reports_dir_by_race(race_label: Optional[str]) -> tuple[Path, str]:
    mapping, default_label = load_race_reports_config()
    selected = (race_label or "").strip()
    if selected and selected in mapping:
        return mapping[selected], selected
    return mapping[default_label], default_label


def create_insightface_app(det_size: int) -> object:
    if FaceAnalysis is None:
        raise RuntimeError("InsightFace is not installed. Install with: pip install insightface onnxruntime")

    providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"] if sys.platform == "darwin" else None
    face_app = FaceAnalysis(name="buffalo_l", providers=providers)
    if providers is None:
        try:
            face_app.prepare(ctx_id=0, det_size=(det_size, det_size))
        except Exception:
            face_app.prepare(ctx_id=-1, det_size=(det_size, det_size))
    else:
        face_app.prepare(ctx_id=-1, det_size=(det_size, det_size))
    return face_app


def get_face_app(det_size: int) -> object:
    global _face_app
    with _face_app_lock:
        if _face_app is None:
            _face_app = create_insightface_app(det_size)
        return _face_app


def encoding_hash(encoding: np.ndarray) -> str:
    rounded = np.round(encoding.astype(np.float32), 4)
    return hashlib.sha256(rounded.tobytes()).hexdigest()


def to_bbox_dict(raw_bbox: Any) -> Optional[Dict[str, float]]:
    if raw_bbox is None:
        return None
    if isinstance(raw_bbox, dict):
        keys = {"left", "top", "right", "bottom"}
        if keys.issubset(raw_bbox.keys()):
            try:
                return {
                    "left": float(raw_bbox["left"]),
                    "top": float(raw_bbox["top"]),
                    "right": float(raw_bbox["right"]),
                    "bottom": float(raw_bbox["bottom"]),
                }
            except Exception:
                return None
        return None

    arr = np.asarray(raw_bbox, dtype=np.float32)
    if arr.shape[0] < 4:
        return None
    return {
        "left": float(arr[0]),
        "top": float(arr[1]),
        "right": float(arr[2]),
        "bottom": float(arr[3]),
    }


def bbox_area(bbox: Dict[str, float]) -> float:
    return max(0.0, bbox["right"] - bbox["left"]) * max(0.0, bbox["bottom"] - bbox["top"])


def choose_primary_face(detected_faces: List[Any]) -> Optional[Any]:
    if not detected_faces:
        return None

    def area(face: Any) -> float:
        bbox = to_bbox_dict(getattr(face, "bbox", None))
        return bbox_area(bbox) if bbox else 0.0

    return max(detected_faces, key=area)


def get_face_hash(face: Any) -> Optional[str]:
    embedding_raw = getattr(face, "normed_embedding", None)
    if embedding_raw is None:
        embedding_raw = getattr(face, "embedding", None)
    if embedding_raw is None:
        return None
    embedding = np.asarray(embedding_raw, dtype=np.float32)
    return encoding_hash(embedding)


def get_face_embedding(face: Any) -> Optional[np.ndarray]:
    embedding_raw = getattr(face, "normed_embedding", None)
    if embedding_raw is None:
        embedding_raw = getattr(face, "embedding", None)
    if embedding_raw is None:
        return None
    return np.asarray(embedding_raw, dtype=np.float32)


def index_db_path() -> Path:
    """Where the index database lives (beside the reports, by default)."""
    raw = _cfg_str("WEBSITE_INDEX_DB", "index_db", "index.db")
    path = Path(raw)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def gallery_connection() -> Any:
    path = index_db_path()
    if not gallery_db.database_exists(path):
        raise RuntimeError(
            f"index database not found at {path}; build it with src/index_db.py ingest"
        )
    return gallery_db.connect(path)


def vector_store() -> Any:
    global _VECTOR_STORE
    if _VECTOR_STORE is None:
        _VECTOR_STORE = VectorStore(index_db_path().parent / "embeddings.f32")
    return _VECTOR_STORE


def sort_matches(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Number first, then an exact face, then likeness by distance."""
    return sorted(
        matches,
        key=lambda m: (
            not bool(m["bib_match"]),
            not bool(m["hash_match"]),
            not bool(m["embedding_match"]),
            m["embedding_distance"] is None,
            float(m["embedding_distance"]) if m["embedding_distance"] is not None else 999.0,
        ),
    )


def match_in_race(
    race_label: str,
    bib_number: str,
    query_face_hashes: List[str],
    query_embeddings: List[np.ndarray],
    embedding_threshold: float,
) -> Dict[str, Any]:
    """Every photo in one race matching a number, a known face, or a likeness.

    This used to parse every album's JSON into memory and loop over every
    embedding in Python. The relational part is SQL now and the likeness part
    is one matrix multiply; the records it returns are unchanged.
    """
    conn = gallery_connection()
    event = gallery_db.event_by_label(conn, race_label)
    if event is None:
        return {"reports_scanned": 0, "candidate_faces_scanned": 0, "matches": []}

    result = gallery_db.match_in_event(
        conn,
        vector_store(),
        int(event["event_id"]),
        bib_number=bib_number,
        query_face_hashes=query_face_hashes,
        query_embeddings=query_embeddings,
        embedding_threshold=embedding_threshold,
    )
    # Not truncated here: cutting before images are aggregated can hide a
    # face-only match behind a crowd of number matches.
    result["matches"] = sort_matches(result["matches"])
    return result


def event_for_race(race_label: Optional[str]) -> tuple[Optional[Any], str]:
    """The event row for a race label, and the label actually used."""
    race_map, default_race = load_race_reports_config()
    resolved = race_label if race_label in race_map else default_race
    try:
        conn = gallery_connection()
    except Exception:
        return None, resolved
    return gallery_db.event_by_label(conn, resolved), resolved


def load_race_persons(race_label: Optional[str]) -> tuple[List[Dict[str, Any]], str]:
    """Everyone in a race, most photographed first.

    These came from `*.persons.json` sidecars, which the site parsed and held
    in memory. The sidecars are still written, as an archive and as the input
    to the import, but the gallery reads the database now -- which is also
    what makes a person id permanent instead of a value recomputed from
    whichever face happened to score highest.
    """
    event, resolved = event_for_race(race_label)
    if event is None:
        return [], resolved
    return (
        gallery_db.persons_for_event(gallery_connection(), int(event["event_id"])),
        resolved,
    )


def find_race_person(race_label: Optional[str], pid: str) -> tuple[Optional[Dict[str, Any]], str]:
    event, resolved = event_for_race(race_label)
    if event is None:
        return None, resolved
    return (
        gallery_db.person_detail(gallery_connection(), int(event["event_id"]), pid),
        resolved,
    )


def race_has_bibs(race_label: str) -> bool:
    """Whether this race reads numbers at all.

    A picnic album has no bibs in it, so the number box, the badges and the
    division filter are not just empty there -- they are misleading, and the
    search form refuses to submit without one.
    """
    event, _ = event_for_race(race_label)
    if event is None:
        return True
    try:
        return gallery_db.event_has_bibs(gallery_connection(), int(event["event_id"]))
    except Exception:
        return True


def count_race_media_for_label(race_label: str) -> Dict[str, int]:
    """Photographs and videos counted apart, as the gallery shows them."""
    event, _ = event_for_race(race_label)
    if event is None:
        return {"image": 0, "video": 0}
    try:
        return gallery_db.event_media_counts(gallery_connection(), int(event["event_id"]))
    except Exception:  # noqa: BLE001
        return {"image": 0, "video": 0}


def count_race_persons_for_label(race_label: str) -> int:
    event, _ = event_for_race(race_label)
    if event is None:
        return 0
    return gallery_db.person_count(gallery_connection(), int(event["event_id"]))


def _carry_burst_fields(entry: Dict[str, Any], match: Dict[str, Any]) -> None:
    """Keep what it takes to tell one burst from the next.

    A photograph can match on several faces; the sharpest is the one whose
    box says whether the camera held still, so that is the one kept.
    """
    held = entry.get("face_sharpness")
    offered = match.get("face_sharpness")
    if "album_id" not in entry:
        entry["album_id"] = match.get("album_id")
        entry["taken_at"] = match.get("taken_at")
    if offered is None:
        entry.setdefault("face_sharpness", None)
        for key in ("face_left", "face_top", "face_right", "face_bottom"):
            entry.setdefault(key, match.get(key))
        return
    if held is not None and float(held) >= float(offered):
        return
    entry["face_sharpness"] = float(offered)
    for key in ("face_left", "face_top", "face_right", "face_bottom"):
        entry[key] = match.get(key)


def build_match_images(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    by_source: Dict[str, Dict[str, Any]] = {}
    for m in matches:
        source_url = m.get("source_url")
        image_name = m.get("image_name")
        if not isinstance(source_url, str) or not source_url.strip():
            continue
        source_url = source_url.strip()
        entry = by_source.get(source_url)
        if entry is None:
            name = str(image_name).strip() if isinstance(image_name, str) and image_name.strip() else "unknown.jpg"
            entry = {
                "image_name": name,
                "source_url": source_url,
                "album_title": m.get("album_title") or "",
                "album_url": m.get("album_url") or "",
                "preview_url": photo_preview_url(source_url),
                "download_url": photo_download_url(source_url),
                "_bib_match": False,
                "_hash_match": False,
                "_embedding_match": False,
            }
            _carry_burst_fields(entry, m)
            by_source[source_url] = entry
        else:
            # Several faces in one photograph can match. The sharpest of them
            # is the one that decides where this photograph sits in a burst.
            _carry_burst_fields(entry, m)
            # Fill missing album metadata from any matching record.
            if not entry.get("album_title") and m.get("album_title"):
                entry["album_title"] = m.get("album_title")
            if not entry.get("album_url") and m.get("album_url"):
                entry["album_url"] = m.get("album_url")

        entry["_bib_match"] = bool(entry["_bib_match"] or bool(m.get("bib_match")))
        entry["_hash_match"] = bool(entry["_hash_match"] or bool(m.get("hash_match")))
        entry["_embedding_match"] = bool(entry["_embedding_match"] or bool(m.get("embedding_match")))

    for entry in by_source.values():
        # Which test caught the photograph is still on the match record the
        # page is built from. It is no longer said on the card: it read the
        # same on nearly every one of them.
        entry.pop("_bib_match", None)
        entry.pop("_hash_match", None)
        entry.pop("_embedding_match", None)
        items.append(entry)

    # Newest first, as on a person's page. Photographs nobody dated -- every
    # RunSignup race -- keep the file-name order they have always had and
    # fall in behind, rather than scattering through the page.
    items.sort(key=lambda x: str(x.get("image_name", "")))
    return bursts.newest_first(items)


def decode_uploaded_image(file_storage: Any) -> np.ndarray:
    """Decode an uploaded selfie, upright and within size limits.

    This used to be cv2.imdecode, which -- unlike cv2.imread -- ignores the
    EXIF orientation tag, so a phone selfie held upright arrived at the
    detector on its side. It also could not read HEIC at all.
    """
    image = decode_image_bgr(file_storage.read(), max_long_edge=DEFAULT_MAX_LONG_EDGE)
    if image is None:
        raise RuntimeError("Failed to decode uploaded image")
    return image


IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif",
}


def image_suffix_from_bytes(content: bytes) -> str:
    """Sniff an image type from its magic bytes.

    Album scans store file_name as the tail of the source URL, and a Google
    Photos URL ends in an opaque id with no extension, so the ZIP entry name
    has to get its suffix from the file itself.
    """
    if content[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if content[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if content[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return ".webp"
    if content[:2] == b"BM":
        return ".bmp"
    if content[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tif"
    if content[4:8] == b"ftyp" and content[8:12] in (b"heic", b"heix", b"hevc", b"heim", b"mif1"):
        return ".heic"
    return ""


def has_image_suffix(name: str) -> bool:
    return Path(name).suffix.lower() in IMAGE_SUFFIXES


def filename_from_content_disposition(header: Any) -> str:
    """Pull filename="..." out of a Content-Disposition header."""
    if not isinstance(header, str) or not header:
        return ""
    match = re.search(r'filename\*?=(?:UTF-8\'\'|")?([^";]+)', header, re.IGNORECASE)
    if not match:
        return ""
    return unquote(match.group(1).strip().strip('"'))


def sanitize_zip_entry_name(
    image_name: Any,
    index: int,
    used_names: set[str],
    content: bytes = b"",
    header_name: str = "",
) -> str:
    raw_name = str(image_name).strip() if isinstance(image_name, str) else ""
    # Album scans store file_name as the tail of the source URL, which for a
    # Google Photos link is an opaque id; the server's own filename is better.
    if not has_image_suffix(raw_name) and has_image_suffix(header_name.strip()):
        raw_name = header_name.strip()
    file_name = Path(raw_name).name if raw_name else ""
    if not file_name:
        file_name = f"photo_{index:03d}.jpg"

    # Strip path traversal and normalize whitespace for a safer ZIP entry name.
    file_name = file_name.replace("\\", "_").replace("/", "_")
    file_name = re.sub(r"\s+", " ", file_name).strip()
    if not file_name:
        file_name = f"photo_{index:03d}.jpg"

    stem = Path(file_name).stem or f"photo_{index:03d}"
    suffix = Path(file_name).suffix
    if suffix.lower() not in IMAGE_SUFFIXES:
        # No usable extension (e.g. a Google Photos id) - keep the whole name
        # as the stem and take the extension from the downloaded bytes.
        stem = file_name
        suffix = image_suffix_from_bytes(content) or ".jpg"
    candidate = f"{stem}{suffix}"
    dedupe_idx = 2
    while candidate in used_names:
        candidate = f"{stem}_{dedupe_idx}{suffix}"
        dedupe_idx += 1
    used_names.add(candidate)
    return candidate


def download_url_with_name(url: str, timeout_seconds: int = 20) -> tuple[bytes, str]:
    # A Drive photograph is addressed by our own route, which is a path and
    # not something urlopen can fetch. Without this the ZIP button failed
    # every Drive photo and handed the visitor an archive of nothing but an
    # error report.
    file_id = _drive_id_from_any(url)
    if file_id:
        import drive_source

        return drive_source.default_client().download(file_id), ""
    req = Request(url, headers={"User-Agent": "face-bib-photo-matcher/1.0"})
    with urlopen(req, timeout=timeout_seconds) as resp:  # nosec B310
        header_name = filename_from_content_disposition(resp.headers.get("Content-Disposition"))
        return bytes(resp.read()), header_name


def download_url_bytes(url: str, timeout_seconds: int = 20) -> bytes:
    return download_url_with_name(url, timeout_seconds)[0]


def parse_match_images_json(raw_items: str) -> tuple[Optional[List[Dict[str, Any]]], Optional[str], int]:
    raw = raw_items.strip()
    if not raw:
        return None, "match_images_json is required", 400
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None, "match_images_json must be valid JSON", 400
    if not isinstance(parsed, list):
        return None, "match_images_json must be a JSON list", 400
    normalized: List[Dict[str, Any]] = []
    for item in parsed:
        if isinstance(item, dict):
            normalized.append(item)
    return normalized, None, 200


def build_download_report_text(downloaded_count: int, failed_items: List[Dict[str, str]]) -> str:
    lines = [
        "Some photos could not be added to this ZIP.",
        "",
        f"Downloaded: {downloaded_count}",
        f"Failed: {len(failed_items)}",
        "",
        "Failures:",
    ]
    for i, failed in enumerate(failed_items, start=1):
        lines.append(f"{i}. image_name: {failed['image_name']}")
        lines.append(f"   download_url: {failed['download_url'] or '(missing)'}")
        lines.append(f"   error: {failed['error']}")
    lines.append("")
    return "\n".join(lines)


def build_zip_from_match_items(
    match_items: List[Dict[str, Any]],
    zf: zipfile.ZipFile,
    progress_callback: Optional[Callable[[int, int, int], None]] = None,
) -> tuple[int, List[Dict[str, str]]]:
    downloaded_count = 0
    failed_items: List[Dict[str, str]] = []
    used_names: set[str] = set()

    for idx, item in enumerate(match_items, start=1):
        download_url = item.get("download_url")
        if not isinstance(download_url, str) or not download_url.strip():
            failed_items.append(
                {
                    "image_name": str(item.get("image_name") or f"photo_{idx:03d}.jpg"),
                    "download_url": "",
                    "error": "missing download_url",
                }
            )
            if progress_callback is not None:
                progress_callback(idx, downloaded_count, len(failed_items))
            continue

        try:
            content, header_name = download_url_with_name(download_url.strip())
        except Exception as exc:
            failed_items.append(
                {
                    "image_name": str(item.get("image_name") or f"photo_{idx:03d}.jpg"),
                    "download_url": download_url.strip(),
                    "error": str(exc),
                }
            )
            if progress_callback is not None:
                progress_callback(idx, downloaded_count, len(failed_items))
            continue

        entry_name = sanitize_zip_entry_name(item.get("image_name"), idx, used_names, content, header_name)
        zf.writestr(entry_name, content)
        downloaded_count += 1
        if progress_callback is not None:
            progress_callback(idx, downloaded_count, len(failed_items))

    if failed_items:
        zf.writestr("_download_report.txt", build_download_report_text(downloaded_count, failed_items))
    return downloaded_count, failed_items


def download_zip_dir() -> Path:
    """Where a prepared download waits to be fetched.

    Not the system temp directory: on the server that is a tmpfs, so a
    three-gigabyte zip of somebody's photographs is three gigabytes of the
    machine's memory, on a machine that runs other people's services too.
    Beside the photo cache instead, which is on a disk with room.
    """
    configured = os.environ.get("DOWNLOAD_ZIP_DIR", "").strip()
    base = Path(configured).expanduser() if configured else photo_cache.cache_dir().parent / "download_zips"
    base.mkdir(parents=True, exist_ok=True)
    return base


ZIP_NAME_PREFIX = "matched_photos_"


def sweep_stale_download_zips(now: Optional[float] = None) -> int:
    """Throw away prepared downloads nobody can fetch any more.

    Which jobs exist is remembered in this process and nowhere else, so a
    restart forgets every one of them -- and the zips they left behind were
    then deleted by nothing at all. Six gigabytes of a tmpfs had collected
    that way, until a download failed with no space left.

    So the sweep works from what is on the disk rather than from what the
    process remembers, and anything past its life is removed whether a job
    still knows about it or not.
    """
    now = time.time() if now is None else now
    removed = 0
    try:
        entries = list(download_zip_dir().glob(f"{ZIP_NAME_PREFIX}*.zip"))
    except OSError:
        return 0
    with _download_jobs_lock:
        live = {
            str(job.get("zip_path") or "")
            for job in _download_jobs.values()
            if now - float(job.get("updated_at", job.get("created_at", now)))
            < DOWNLOAD_JOB_TTL_SECONDS
        }
    for entry in entries:
        if str(entry) in live:
            continue
        try:
            if now - entry.stat().st_mtime < DOWNLOAD_JOB_TTL_SECONDS:
                continue
            entry.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def cleanup_download_jobs() -> None:
    now = time.time()
    to_remove: List[str] = []
    with _download_jobs_lock:
        for job_id, job in _download_jobs.items():
            updated_at = float(job.get("updated_at", job.get("created_at", now)))
            if now - updated_at < DOWNLOAD_JOB_TTL_SECONDS:
                continue
            zip_path = job.get("zip_path")
            if isinstance(zip_path, str) and zip_path:
                try:
                    Path(zip_path).unlink(missing_ok=True)
                except Exception:
                    pass
            to_remove.append(job_id)
        for job_id in to_remove:
            _download_jobs.pop(job_id, None)
    sweep_stale_download_zips(now)


def run_download_zip_job(job_id: str, match_items: List[Dict[str, Any]], zip_path: Path) -> None:
    with _download_jobs_lock:
        job = _download_jobs.get(job_id)
        if job is None:
            return
        job["status"] = "running"
        job["updated_at"] = time.time()

    def on_progress(processed: int, downloaded: int, failed: int) -> None:
        with _download_jobs_lock:
            job2 = _download_jobs.get(job_id)
            if job2 is None:
                return
            job2["processed"] = processed
            job2["downloaded"] = downloaded
            job2["failed"] = failed
            job2["updated_at"] = time.time()

    try:
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            downloaded_count, failed_items = build_zip_from_match_items(match_items, zf, progress_callback=on_progress)

        if downloaded_count == 0:
            try:
                zip_path.unlink(missing_ok=True)
            except Exception:
                pass
            with _download_jobs_lock:
                job3 = _download_jobs.get(job_id)
                if job3 is not None:
                    job3["status"] = "failed"
                    job3["error"] = "Unable to download any images for ZIP export."
                    job3["failed_items"] = failed_items
                    job3["updated_at"] = time.time()
            return

        with _download_jobs_lock:
            job4 = _download_jobs.get(job_id)
            if job4 is not None:
                job4["status"] = "completed"
                job4["processed"] = len(match_items)
                job4["downloaded"] = downloaded_count
                job4["failed"] = len(failed_items)
                job4["zip_path"] = str(zip_path)
                job4["updated_at"] = time.time()
    except Exception as exc:
        try:
            zip_path.unlink(missing_ok=True)
        except Exception:
            pass
        with _download_jobs_lock:
            job5 = _download_jobs.get(job_id)
            if job5 is not None:
                job5["status"] = "failed"
                job5["error"] = str(exc)
                job5["updated_at"] = time.time()


def create_download_zip_job(match_items: List[Dict[str, Any]]) -> str:
    cleanup_download_jobs()
    job_id = uuid.uuid4().hex
    zip_path = download_zip_dir() / f"{ZIP_NAME_PREFIX}{job_id}.zip"
    now = time.time()
    with _download_jobs_lock:
        _download_jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "created_at": now,
            "updated_at": now,
            "total": len(match_items),
            "processed": 0,
            "downloaded": 0,
            "failed": 0,
            "zip_path": "",
            "error": "",
        }
    t = threading.Thread(target=run_download_zip_job, args=(job_id, match_items, zip_path), daemon=True)
    t.start()
    return job_id


@app.get("/")
def cover_page() -> Any:
    race_map, default_race = load_race_reports_config()
    race_options = []
    for label, path in race_map.items():
        race_options.append(
            {
                "label": label,
                "path": str(path),
                "has_bibs": race_has_bibs(label),
                "cover_image_url": resolve_race_cover_image_url(label),
                "person_count": count_race_persons_for_label(label),
                "photo_count": count_race_media_for_label(label)["image"],
                "video_count": count_race_media_for_label(label)["video"],
            }
        )
    return render_template(
        "cover.html",
        race_options=race_options,
        default_race=default_race,
    )


def _face_crop_square(face_box: Dict[str, Any], img_w: int) -> tuple[float, float, float]:
    """Recover the square crop in source pixels from the stored CSS box.

    Inverse of build_person_index._css_face_box: `width_pct` says how many times
    the crop square fits across the image, and the offsets say where it starts.
    """
    width_pct = float(face_box["width_pct"])
    side = img_w * 100.0 / width_pct
    left = -float(face_box["left_pct"]) / 100.0 * side
    top = -float(face_box["top_pct"]) / 100.0 * side
    return left, top, side


def _render_face_crop(image: "np.ndarray", left: float, top: float, side: float) -> Optional[bytes]:
    """Cut the square (padding where it runs off the photo) and encode a JPEG."""
    height, width = image.shape[:2]
    size = int(round(side))
    if size < 8 or size > 8192:
        return None
    x0, y0 = int(round(left)), int(round(top))
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(width, x0 + size), min(height, y0 + size)
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = image[iy0:iy1, ix0:ix1]
    interp = cv2.INTER_AREA if size >= FACE_CROP_PX else cv2.INTER_CUBIC
    resized = cv2.resize(canvas, (FACE_CROP_PX, FACE_CROP_PX), interpolation=interp)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), FACE_CROP_JPEG_QUALITY])
    return bytes(buf) if ok else None


def _fetch_source_bytes(url: str) -> bytes:
    """The bytes behind a stored photo URL, whoever serves it.

    Drive photos are stored as our own /photo?id=... link, because Drive
    serves no usable image URL; those bytes come back through the API with
    credentials.
    """
    file_id = _drive_id_from_any(url)
    if file_id:
        import drive_source

        return drive_source.default_client().download(file_id)
    return download_url_bytes(url, timeout_seconds=30)


def _drive_id_from_any(url: str) -> str:
    """The Drive file id, from either a Drive URL or our own /photo link."""
    if not isinstance(url, str):
        return ""
    # Written relative so it survives the site's path prefix; older rows and
    # older sidecars hold the absolute form.
    if url.startswith("photo?") or url.startswith("/photo?") or "/photo?" in url:
        return parse_qs(urlparse(url).query).get("id", [""])[0]
    return drive_file_id(url)


def _source_image_bytes(url: str) -> bytes:
    with _source_bytes_cache_guard:
        hit = _source_bytes_cache.get(url)
        if hit is not None:
            _source_bytes_cache.move_to_end(url)
            return hit
    try:
        data = _fetch_source_bytes(url)
    except Exception:
        # The source can refuse us -- throttling, or the folder pulled. Our own
        # preview is lower resolution than the original, and a soft crop beats
        # a broken tile.
        fallback = _cached_preview_bytes(url)
        if fallback is None:
            raise
        data = fallback
    with _source_bytes_cache_guard:
        _source_bytes_cache[url] = data
        _source_bytes_cache.move_to_end(url)
        while len(_source_bytes_cache) > SOURCE_CACHE_MAX:
            _source_bytes_cache.popitem(last=False)
    return data


def _cached_preview_bytes(url: str) -> Optional[bytes]:
    """The copy we kept when this photograph was scanned, if we kept one."""
    external_id = _drive_id_from_any(url)
    if not external_id:
        return None
    path = photo_cache.path_for(external_id, "preview")
    try:
        return path.read_bytes() if path.is_file() else None
    except OSError:
        return None


def _face_crop_lock(key: str) -> threading.Lock:
    with _face_crop_locks_guard:
        lock = _face_crop_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _face_crop_locks[key] = lock
        return lock


def build_face_crop(face_box: Dict[str, Any]) -> Optional[bytes]:
    src = face_box.get("src")
    if not isinstance(src, str):
        return None
    if not (src.startswith("https://") or _drive_id_from_any(src)):
        return None
    raw = _source_image_bytes(src)
    # Decoded the same way the scan decoded it: the stored box is in the pixel
    # space of an upright image, so ignoring the orientation tag here would
    # crop the wrong part of a portrait photo.
    image = decode_image_bgr(raw)
    if image is None:
        return None
    left, top, side = _face_crop_square(face_box, image.shape[1])
    return _render_face_crop(image, left, top, side)


def face_crop_cache_path(face_box: Dict[str, Any]) -> Path:
    """Cache location for a crop. Keyed on geometry so a rebuilt index misses."""
    key = hashlib.sha256(
        "|".join(
            str(face_box.get(k)) for k in ("src", "width_pct", "left_pct", "top_pct")
        ).encode("utf-8")
    ).hexdigest()
    return FACE_CROP_CACHE_DIR / f"{key}.jpg"


def write_face_crop_cache(path: Path, payload: bytes) -> None:
    FACE_CROP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)  # atomic: readers never see a partial file


@app.get("/face-crop")
def face_crop() -> Any:
    """Serve a person's face as a small square JPEG, cached on disk."""
    selected_race = (request.args.get("race_label") or "").strip()
    pid = (request.args.get("pid") or "").strip()
    person, _ = find_race_person(selected_race, pid)
    if person is None:
        return ("not found", 404)
    face_box = (person.get("representative") or {}).get("face_box")
    if not isinstance(face_box, dict):
        return ("no crop for this person", 404)

    cache_file = face_crop_cache_path(face_box)
    if not cache_file.exists():
        with _face_crop_lock(cache_file.name):
            if not cache_file.exists():  # another thread may have won the race
                try:
                    payload = build_face_crop(face_box)
                except Exception:
                    payload = None
                if payload is None:
                    return ("crop unavailable", 502)
                write_face_crop_cache(cache_file, payload)

    response = send_file(cache_file, mimetype="image/jpeg", conditional=True)
    response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return response


PHOTO_PREVIEW_LONG_EDGE = photo_cache.PREVIEW_LONG_EDGE


def photo_cache_path(external_id: str, size: str) -> Path:
    return photo_cache.path_for(external_id, size)


PHOTO_SIZES = ("thumb", "preview", "full")


def build_photo_bytes(external_id: str, size: str, kind: str = "image") -> Optional[bytes]:
    """One photo at one of our sizes, from the cheapest source we have.

    A grid tile is cut from the preview already on our disk, so a screen of a
    hundred tiles costs no downloads at all in a scanned album. Only a size we
    hold nothing for reaches the source.
    """
    if kind == "video":
        # Drive renders a poster for every video it holds. Downloading the
        # video to make one would be a gigabyte for a 26 KB tile.
        import drive_source

        image = decode_image_bgr(drive_source.poster_bytes(external_id, long_edge=800))
        return photo_cache.encode(image, size) if image is not None else None

    if size == "thumb":
        preview_file = photo_cache.path_for(external_id, "preview")
        if preview_file.is_file():
            image = decode_image_bgr(preview_file.read_bytes())
            payload = photo_cache.encode(image, "thumb") if image is not None else None
            if payload:
                return payload

    import drive_source

    raw = drive_source.default_client().download(external_id)
    if size == "full":
        return raw  # the original, untouched, for downloads
    image = decode_image_bgr(raw, max_long_edge=PHOTO_PREVIEW_LONG_EDGE)
    if image is None:
        return None
    if size == "thumb":
        # We just paid for the original; keep the preview too rather than
        # fetch the same megabytes again the moment someone opens the photo.
        try:
            photo_cache.store(external_id, image, "preview")
        except Exception:  # noqa: BLE001
            pass
    return photo_cache.encode(image, size)


@app.get("/photo")
def photo() -> Any:
    """Serve a photo this server has to fetch itself.

    Drive offers no usable image URL -- see src/drive_source.py -- so its
    photos are served from here and cached on disk.

    Only ids that exist in the index database are answered. Accepting a URL
    instead would turn this route into something that fetches whatever anyone
    asks it to.
    """
    external_id = (request.args.get("id") or "").strip()
    size = (request.args.get("size") or "preview").strip()
    if size not in PHOTO_SIZES:
        size = "preview"
    if not external_id:
        return ("id is required", 400)

    try:
        row = gallery_db.photo_by_external_id(gallery_connection(), external_id)
    except Exception as exc:  # noqa: BLE001
        return (f"index unavailable: {exc}", 503)
    if row is None:
        return ("not found", 404)
    if row["unavailable_at"]:
        return ("photo is no longer available at its source", 410)

    kind = gallery_db.photo_kind(row)
    if kind == "video" and size == "full":
        # There is no "original" of a video here: the file is played at its
        # source. The poster is what this route has to offer.
        size = "preview"

    cache_file = photo_cache_path(external_id, size)
    if not cache_file.exists():
        with _face_crop_lock(cache_file.name):
            if not cache_file.exists():
                try:
                    payload = build_photo_bytes(external_id, size, kind)
                except Exception:
                    payload = None
                if payload is None and size in ("full", "thumb"):
                    # Hand over the preview rather than nothing: the source is
                    # refusing us, and this is the copy we have.
                    cached_preview = photo_cache.path_for(external_id, "preview")
                    if cached_preview.is_file():
                        return send_file(
                            cached_preview, mimetype="image/jpeg", conditional=True
                        )
                if payload is None:
                    return ("photo unavailable", 502)
                PHOTO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                tmp = cache_file.with_suffix(".part")
                tmp.write_bytes(payload)
                tmp.replace(cache_file)

    response = send_file(
        cache_file,
        mimetype="image/jpeg",
        conditional=True,
        as_attachment=(size == "full"),
        download_name=str(row["file_name"] or f"{external_id}.jpg"),
    )

    response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return response


@app.get("/persons")
def persons_page() -> Any:
    race_map, default_race = load_race_reports_config()
    selected_race = (request.args.get("race_label") or "").strip()
    if selected_race not in race_map:
        selected_race = default_race
    persons, resolved_race = load_race_persons(selected_race)
    return render_template(
        "persons.html",
        persons=persons,
        race_label=resolved_race,
        person_count=len(persons),
        has_bibs=race_has_bibs(resolved_race),
        cover_image_url=resolve_race_cover_image_url(resolved_race),
    )


@app.get("/person")
def person_page() -> Any:
    race_map, default_race = load_race_reports_config()
    selected_race = (request.args.get("race_label") or "").strip()
    if selected_race not in race_map:
        selected_race = default_race
    pid = (request.args.get("pid") or "").strip()
    person, resolved_race = find_race_person(selected_race, pid)
    return render_template(
        "person.html",
        person=person,
        race_label=resolved_race,
        cover_image_url=resolve_race_cover_image_url(resolved_race),
    )


# One screen of the grid is about 40 tiles at desktop widths, so a page of 120
# is three screens ahead of the scroll and one request per three screens.
EVENT_PAGE_SIZE = 120


# The grid shows one kind at a time, photographs by default. A forty-minute
# video between two snapshots is not a tile anyone wants to scroll past, and
# the two are looked at for different reasons.
SHOW_KINDS = {"photos": "image", "videos": "video"}


def media_kind_for(show: str) -> str:
    return SHOW_KINDS.get((show or "").strip().lower(), "image")


def event_media(
    race_label: Optional[str], after: int, limit: int, kind: str = "image"
) -> tuple[List[Dict[str, Any]], str, Optional[Any]]:
    """One page of an event's photos, with the event row that produced it."""
    event, resolved = event_for_race(race_label)
    if event is None:
        return [], resolved, None
    photos = gallery_db.photos_for_event(
        gallery_connection(), int(event["event_id"]), after=after, limit=limit, kind=kind
    )
    return photos, resolved, event


@app.get("/event")
def event_page() -> Any:
    """An event's photographs, the way a visitor who has no selfie browses.

    Until now entering an event went straight to the number/selfie search, and
    the only way to see the photographs themselves was through a person's
    page. The grid is the event; finding yourself and the people gallery are
    links on it.
    """
    selected_race = (request.args.get("race_label") or "").strip()
    show = (request.args.get("show") or "photos").strip().lower()
    if show not in SHOW_KINDS:
        show = "photos"

    opened = None
    item = (request.args.get("item") or "").strip()
    try:
        event, resolved_race = event_for_race(selected_race)
        if event is not None and item.isdigit():
            opened = gallery_db.photo_detail(
                gallery_connection(), int(event["event_id"]), int(item)
            )
            # A link to a video belongs with the videos, whatever the switch
            # said when it was shared.
            if opened and opened["kind"] == "video":
                show = "videos"
        photos, resolved_race, event = event_media(
            selected_race, 0, EVENT_PAGE_SIZE, media_kind_for(show)
        )
    except Exception as exc:  # noqa: BLE001
        return (f"index unavailable: {exc}", 503)

    counts = {"image": 0, "video": 0}
    person_count = scanning = face_count = 0
    if event is not None:
        conn = gallery_connection()
        counts = gallery_db.event_media_counts(conn, int(event["event_id"]))
        person_count = gallery_db.person_count(conn, int(event["event_id"]))
        scanning = gallery_db.albums_being_scanned(conn, int(event["event_id"]))
        face_count = gallery_db.event_face_count(conn, int(event["event_id"]))
    photo_count = counts["image"] if show == "photos" else counts["video"]

    return render_template(
        "event.html",
        race_label=resolved_race,
        photos=photos,
        photo_count=photo_count,
        person_count=person_count,
        has_bibs=race_has_bibs(resolved_race),
        cover_image_url=resolve_race_cover_image_url(resolved_race),
        next_after=photos[-1]["photo_id"] if len(photos) == EVENT_PAGE_SIZE else None,
        opened=opened,
        event_missing=event is None,
        scanning=scanning,
        show=show,
        image_count=counts["image"],
        video_count=counts["video"],
        face_count=face_count,
    )


@app.get("/api/event/photos")
def event_photos_api() -> Any:
    """The next page of tiles, for the scroll."""
    selected_race = (request.args.get("race_label") or "").strip()
    after = (request.args.get("after") or "0").strip()
    kind = media_kind_for(request.args.get("show") or "photos")
    try:
        photos, _, event = event_media(
            selected_race, int(after) if after.isdigit() else 0, EVENT_PAGE_SIZE, kind
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"index unavailable: {exc}"}), 503
    if event is None:
        return jsonify({"error": "no such event"}), 404
    return jsonify(
        {
            "photos": photos,
            "next_after": photos[-1]["photo_id"] if len(photos) == EVENT_PAGE_SIZE else None,
        }
    )


@app.get("/api/event/photo")
def event_photo_api() -> Any:
    """One photo, with the people in it and the numbers read off it."""
    selected_race = (request.args.get("race_label") or "").strip()
    photo_id = (request.args.get("id") or "").strip()
    if not photo_id.isdigit():
        return jsonify({"error": "id is required"}), 400
    try:
        event, _ = event_for_race(selected_race)
        if event is None:
            return jsonify({"error": "no such event"}), 404
        detail = gallery_db.photo_detail(
            gallery_connection(), int(event["event_id"]), int(photo_id)
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"index unavailable: {exc}"}), 503
    if detail is None:
        return jsonify({"error": "not found"}), 404
    return jsonify(detail)


@app.get("/input")
def input_page() -> Any:
    race_map, default_race = load_race_reports_config()
    race_options = []
    for label, path in race_map.items():
        race_options.append(
            {
                "label": label,
                "path": str(path),
                "has_bibs": race_has_bibs(label),
                "cover_image_url": resolve_race_cover_image_url(label),
            }
        )
    selected_race = (request.args.get("race_label") or "").strip()
    if selected_race not in race_map:
        selected_race = default_race
    return render_template(
        "index.html",
        race_options=race_options,
        default_race=selected_race,
        has_bibs=race_has_bibs(selected_race),
    )


def _face_area(face: Any) -> float:
    box = getattr(face, "bbox", None)
    if box is None or len(box) < 4:
        return 0.0
    return float(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))


def centroid_of(embeddings: List[np.ndarray]) -> Optional[np.ndarray]:
    """One query standing for several photos of the same person.

    Averaging unit vectors pulls a blurred or turned-away face back toward
    what the person usually looks like, which is why several selfies beat
    one. Only worth doing when there is more than one photo to average.
    """
    usable = [e for e in embeddings if e is not None and e.size]
    if len(usable) < 2:
        return None
    stacked = np.vstack([e / (np.linalg.norm(e) or 1.0) for e in usable])
    mean = stacked.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    return (mean / norm).astype(np.float32) if norm else None


def build_match_payload_from_request() -> tuple[Optional[Dict[str, Any]], Optional[str], int]:
    bib_number = (request.form.get("bib_number") or "").strip()
    selected_race_for_bib = (request.form.get("race_label") or "").strip()
    # Say what is actually wrong. Whether a race reads numbers is a question
    # for the index, and when the index could not be opened that question
    # answered "yes" by default -- so a search for an album with no numbers
    # came back asking for a number, which is not a thing the visitor can
    # provide or understand.
    try:
        gallery_connection()
    except Exception as exc:  # noqa: BLE001
        return None, f"index unavailable: {exc}", 503
    if not bib_number and race_has_bibs(selected_race_for_bib):
        return None, "bib_number is required", 400
    embedding_threshold_raw = (request.form.get("embedding_threshold") or "").strip()
    if embedding_threshold_raw:
        try:
            embedding_threshold = float(embedding_threshold_raw)
        except ValueError:
            return None, "embedding_threshold must be a positive float", 400
    else:
        embedding_threshold = _cfg_float(
            "WEBSITE_DEFAULT_EMBEDDING_THRESHOLD",
            "default_embedding_threshold",
            1.0,
        )
    if embedding_threshold <= 0.0:
        return None, "embedding_threshold must be > 0", 400

    photos = [f for f in request.files.getlist("photo") if f is not None]
    if not photos:
        return None, "photo is required", 400

    det_size = _cfg_int("WEBSITE_INSIGHTFACE_DET_SIZE", "insightface_det_size", 640)
    try:
        face_app = get_face_app(det_size)
    except Exception as exc:
        return None, f"InsightFace failed: {exc}", 500

    detected: List[Any] = []
    primary_faces: List[Any] = []  # the biggest face in each photo: the subject
    for photo in photos:
        try:
            image = decode_uploaded_image(photo)
        except Exception as exc:
            return None, f"Invalid image: {exc}", 400
        try:
            found = face_app.get(image)
        except Exception as exc:
            return None, f"InsightFace failed: {exc}", 500
        if found:
            detected.extend(found)
            primary_faces.append(max(found, key=_face_area))

    if not detected:
        return None, "No face detected in uploaded photo", 400

    query_hashes: List[str] = []
    query_hash_set = set()
    query_embeddings: List[np.ndarray] = []
    for face in detected:
        qh = get_face_hash(face)
        if isinstance(qh, str) and qh and qh not in query_hash_set:
            query_hashes.append(qh)
            query_hash_set.add(qh)
        qe = get_face_embedding(face)
        if qe is not None:
            query_embeddings.append(qe)

    # Several photos of one person average into a steadier query than any
    # one of them; the individual faces stay as queries of their own, so a
    # photo of two people still finds both.
    centroid = centroid_of([get_face_embedding(f) for f in primary_faces])
    if centroid is not None:
        query_embeddings.append(centroid)

    selected_race = (request.form.get("race_label") or "").strip()
    reports_dir, resolved_race = resolve_reports_dir_by_race(selected_race)
    max_results = _cfg_int("WEBSITE_MAX_RESULTS", "max_results", 30)

    try:
        result = match_in_race(
            race_label=resolved_race,
            bib_number=bib_number,
            query_face_hashes=query_hashes,
            query_embeddings=query_embeddings,
            embedding_threshold=embedding_threshold,
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"Match failed: {exc}", 500

    payload: Dict[str, Any] = {
        "bib_number": bib_number,
        "race_label": resolved_race,
        "reports_dir": str(reports_dir),
        "embedding_threshold": embedding_threshold,
        "query": {
            "photos": len(photos),
            "detected_faces": len(detected),
            "query_face_hash_count": len(query_hashes),
            "query_embedding_count": len(query_embeddings),
            "selected_embedding_dim": int(query_embeddings[0].shape[0]) if query_embeddings else 0,
        },
        **result,
    }
    all_match_images = build_match_images(payload.get("matches", []))
    payload["match_images_total"] = len(all_match_images)
    folded, moment_count = bursts.fold_into_cards(all_match_images)
    payload["match_moment_total"] = moment_count
    if max_results > 0:
        # The cap counts cards, not frames. Thirty frames of one burst used
        # to fill the page and hide every other photograph behind them.
        folded = [p for p in folded if int(p.get("moment", 0)) < max_results]
        moment_count = min(moment_count, max_results)
    payload["match_images"] = folded
    payload["match_moment_count"] = moment_count
    return payload, None, 200


@app.post("/api/match")
def api_match() -> Any:
    payload, error, status = build_match_payload_from_request()
    if error is not None:
        return jsonify({"error": error}), status
    return jsonify(payload), status


@app.post("/results")
def results_page() -> Any:
    payload, error, status = build_match_payload_from_request()
    return render_template("results.html", payload=payload, error=error, status_code=status), status


@app.post("/download-zip/start")
@app.post("/results/download-zip/start")
def download_zip_start() -> Any:
    match_items, error, status = parse_match_images_json(request.form.get("match_images_json", ""))
    if error is not None or match_items is None:
        return jsonify({"error": error}), status
    job_id = create_download_zip_job(match_items)
    return jsonify({"job_id": job_id}), 202


@app.get("/download-zip/status/<job_id>")
@app.get("/results/download-zip/status/<job_id>")
def download_zip_status(job_id: str) -> Any:
    cleanup_download_jobs()
    with _download_jobs_lock:
        job = _download_jobs.get(job_id)
        if job is None:
            return jsonify({"error": "job not found or expired"}), 404
        return jsonify(
            {
                "job_id": job["job_id"],
                "status": job["status"],
                "total": int(job.get("total", 0)),
                "processed": int(job.get("processed", 0)),
                "downloaded": int(job.get("downloaded", 0)),
                "failed": int(job.get("failed", 0)),
                "error": str(job.get("error", "")),
            }
        )


@app.get("/download-zip/file/<job_id>")
@app.get("/results/download-zip/file/<job_id>")
def download_zip_file(job_id: str) -> Any:
    cleanup_download_jobs()
    with _download_jobs_lock:
        job = _download_jobs.get(job_id)
        if job is None:
            return "job not found or expired", 404
        status = str(job.get("status", ""))
        zip_path_text = str(job.get("zip_path", ""))
        if status != "completed":
            return "zip is not ready yet", 409
    zip_path = Path(zip_path_text)
    if not zip_path.exists():
        return "zip file no longer exists", 404
    return send_file(
        zip_path,
        mimetype="application/zip",
        as_attachment=True,
        download_name="matched_photos.zip",
    )


@app.post("/download-zip")
@app.post("/results/download-zip")
def download_zip() -> Any:
    match_items, error, status = parse_match_images_json(request.form.get("match_images_json", ""))
    if error is not None or match_items is None:
        return error or "invalid request", status

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        downloaded_count, _failed_items = build_zip_from_match_items(match_items, zf)

    if downloaded_count == 0:
        return "Unable to download any images for ZIP export. See server logs/report for details.", 502

    zip_buffer.seek(0)
    return send_file(
        zip_buffer,
        mimetype="application/zip",
        as_attachment=True,
        download_name="matched_photos.zip",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run website for bib + face embedding report matching")
    parser.add_argument("--host", default=_cfg_str("WEBSITE_HOST", "host", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=_cfg_int("WEBSITE_PORT", "port", 8000))
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug)
    return 0


# A restart is exactly when the zips of the process before this one became
# unreachable, so it is exactly when they should go.
try:
    _swept = sweep_stale_download_zips()
    if _swept:
        print(f"cleared {_swept} prepared downloads nobody can fetch any more")
except Exception:  # noqa: BLE001 - never let housekeeping stop the site starting
    pass


if __name__ == "__main__":
    raise SystemExit(main())
