#!/usr/bin/env python3
"""Scan a plain list of image URLs with the face + bib pipeline (parallel).

For photo sources that are not Google Photos shared albums (e.g. RunSignup S3
galleries), URL discovery happens elsewhere (see runsignup_discover.py); this
tool takes the resulting URL list and scans it.

Results go straight into the index database, a batch at a time, and the report
JSON is written once at the end for the tools that still read it. The reports
used to be the live record: every checkpoint re-serialized everything scanned
so far, so a 14,383-photo album rewrote an ever-growing file about 29 times and
kept every embedding in memory for the whole run (that album's 27,832 faces are
roughly 300 MB as Python lists, part of what once hit the OOM killer).

Input JSON: {"album_title": str, "album_url": str, "urls": [str, ...]}
Usage: python src/scan_url_list.py <urls.json> <out_report.json> [--workers N] [--no-bib-ocr] [--provider auto|cpu|coreml]
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
import index_db  # noqa: E402
from image_io import DEFAULT_MAX_LONG_EDGE, decode_image_bgr  # noqa: E402
import photo_cache  # noqa: E402
from photo_urls import (  # noqa: E402
    drive_file_id,
    is_google_drive,
    photo_provider,
    photo_scan_url,
)
from vector_store import VectorStore  # noqa: E402
from face_scanner import (  # noqa: E402
    create_insightface_app,
    process_image_bgr,
    set_intra_op_threads,
)

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
_tls = threading.local()
_print_lock = threading.Lock()


def _face_app(provider: str):
    app = getattr(_tls, "app", None)
    if app is None:
        app = create_insightface_app(det_size=640, provider_mode=provider)
        _tls.app = app
    return app


def _fetch_image_bytes(url: str) -> bytes:
    """The bytes to scan, however this host serves them.

    A bare Google Photos URL serves a small preview, too low-resolution for
    faces and bibs; photo_scan_url picks a size that is sharp enough without
    the memory cost of the original. Drive serves no usable image URL at all,
    so its bytes come through the API with credentials. The report keeps the
    bare URL either way, from which every other size is derived.
    """
    if is_google_drive(url):
        import drive_source

        return drive_source.fetch_image_bytes(url)
    return urlopen(Request(photo_scan_url(url), headers=UA), timeout=120).read()


def _scan_one(
    i: int, url: str, enable_bib_ocr: bool, provider: str, file_name: str = ""
) -> dict:
    try:
        data = _fetch_image_bytes(url)
        # Drive hands back the original, which can be 24 megapixels; everything
        # else is already at scanning size, so this only bites where it must.
        bgr = decode_image_bgr(data, max_long_edge=DEFAULT_MAX_LONG_EDGE)
        res = process_image_bgr(bgr, _face_app(provider), enable_bib_ocr, name=url)
        # Keep our own preview now, rather than making the site ask the source
        # for a 14 MB original once per card.
        file_id = drive_file_id(url)
        if file_id:
            photo_cache.store_preview(file_id, bgr)
    except Exception as exc:  # noqa: BLE001
        # A file that was deleted or unshared is this photo's problem, not the
        # album's: record it and carry on, so one pulled file cannot end a scan.
        status = "unavailable" if _is_gone(exc) else "error"
        res = {"file": url, "status": status, "error": str(exc),
               "face_count": 0, "faces": [], "bib_numbers": []}
    res["media_index"] = i
    res["source_url"] = url
    res["file_name"] = file_name or url.rsplit("/", 1)[-1]
    return res


# How many refusals in a row mean the source has cut us off rather than this
# one file being awkward.
THROTTLE_GIVE_UP = 10


def _is_throttled_result(res: Dict[str, Any]) -> bool:
    return res.get("status") == "error" and "throttl" in str(res.get("error", "")).lower()


def _is_gone(exc: BaseException) -> bool:
    name = type(exc).__name__
    if name == "DriveThrottled":
        # Being told to slow down says nothing about the file. Marking it
        # gone hides a photograph that is still there, and the site then
        # answers 410 for it forever.
        return False
    if name == "DriveUnavailable":
        return True
    code = getattr(exc, "code", None)
    return code in (403, 404, 410)


def taken_at_by_url(src: Dict[str, Any]) -> Dict[str, str]:
    """When each photograph was taken, where the URL list says.

    Only the album knows: the bytes we fetch carry no date we can trust,
    and the album's own order is only roughly chronological.
    """
    stamps = src.get("taken_at")
    if not isinstance(stamps, dict):
        return {}
    return {
        str(url).strip(): str(when).strip()
        for url, when in stamps.items()
        if isinstance(url, str) and str(url).strip() and str(when or "").strip()
    }


def file_names_by_url(src: Dict[str, Any]) -> Dict[str, str]:
    """Real file names, where the URL list carries them.

    A Drive listing knows each file's name; without it a photo would be named
    after an opaque id, which is how ZIP downloads came out extensionless.
    """
    out: Dict[str, str] = {}
    for item in src.get("files") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        file_id = str(item.get("id") or "").strip()
        if name and file_id:
            out[file_id] = name
    return out


def album_key(out_path: Path) -> str:
    """How this album is named in the database: `<dir>/<report>.json`.

    Scans write to `<report>.json.part` and rename on success, so the suffix is
    stripped -- the album must keep one identity across a resumed scan.
    """
    name = out_path.name
    if name.endswith(".part"):
        name = name[: -len(".part")]
    return f"{out_path.parent.name}/{name}"


def scan(
    urls_json: Path,
    out_path: Path,
    enable_bib_ocr: Optional[bool],
    provider: str,
    workers: int,
    checkpoint_batch: int = 500,
    db: Optional[str] = None,
    vectors: Optional[str] = None,
    event_label: Optional[str] = None,
    retry_errors: bool = False,
    write_report: bool = True,
    intra_op_threads: Optional[int] = None,
) -> int:
    # Each worker holds its own models, and onnxruntime gives every model a
    # thread per core unless told otherwise: 3 workers on 8 cores asked for 24.
    set_intra_op_threads(intra_op_threads)
    src = json.loads(urls_json.read_text(encoding="utf-8"))
    urls = src.get("urls", [])
    if not urls:
        print("No urls in input.")
        return 2

    db_path, vectors_path = index_db.default_paths(db, vectors)
    conn = index_db.open_db(db_path)
    store = VectorStore(vectors_path)

    # A previous run may have been killed between writing vectors and
    # committing the rows that point at them.
    dropped = index_db.recover_orphan_vectors(conn, store)
    if dropped:
        print(f"recovered: dropped {dropped} vector rows no face referenced", flush=True)

    key = album_key(out_path)
    label = event_label or src.get("album_title") or out_path.stem
    event_id, album_id = index_db.ensure_scan_album(
        conn,
        label,
        key,
        album_title=src.get("album_title"),
        album_url=src.get("album_url"),
        provider=photo_provider(str(urls[0])),
        reports_dir=out_path.parent,
    )
    if enable_bib_ocr is None:
        # Bib OCR follows the event: a picnic album has no numbers to read, and
        # reading anyway invents them out of shirt artwork.
        enable_bib_ocr = index_db.event_bib_ocr_enabled(conn, event_id)
        print(f"bib OCR: {'on' if enable_bib_ocr else 'off'} (from event {label!r})", flush=True)
    index_db.set_scan_state(conn, album_id, "scanning")

    names = file_names_by_url(src)
    taken = taken_at_by_url(src)
    processed = index_db.scanned_source_urls(conn, album_id, include_errors=not retry_errors)
    todo = [(i, u) for i, u in enumerate(urls, start=1) if u not in processed]
    if processed:
        print(f"Resume: {len(processed)} already scanned, {len(todo)} to go", flush=True)

    done = len(processed)
    batch: list = []
    totals = {"photos_new": 0, "faces_new": 0}

    def flush() -> None:
        if not batch:
            return
        stats = index_db.write_images(conn, store, album_id, batch)
        conn.commit()
        totals["photos_new"] += stats["photos_new"]
        totals["faces_new"] += stats["faces_new"]
        with _print_lock:
            print(
                f"  saved: {stats['photos_new']} photos, {stats['faces_new']} faces "
                f"({totals['photos_new']} / {totals['faces_new']} this run)",
                flush=True,
            )
        batch.clear()

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = {
                ex.submit(
                    _scan_one, i, u, enable_bib_ocr, provider, names.get(drive_file_id(u), "")
                ): i
                for i, u in todo
            }
            refused = 0
            for fut in as_completed(futs):
                res = fut.result()
                if _is_throttled_result(res):
                    refused += 1
                    if refused >= THROTTLE_GIVE_UP:
                        raise RuntimeError(
                            f"the source refused {refused} downloads in a row; "
                            "stopping so the rest of the album is not recorded "
                            "as failed. Wait and re-run -- progress is in the "
                            "database."
                        )
                else:
                    refused = 0
                when = taken.get(str(res.get("source_url") or ""))
                if when:
                    res["taken_at"] = when
                batch.append(res)
                done += 1
                if len(batch) >= checkpoint_batch:
                    flush()
                if done % 25 == 0 or done == len(urls):
                    with _print_lock:
                        print(f"[{done}/{len(urls)}]", flush=True)
        flush()
    except BaseException:
        flush()  # keep what finished; the rest resumes
        index_db.set_scan_state(conn, album_id, "failed")
        raise

    index_db.set_scan_state(conn, album_id, "ready")
    print(
        f"\nDONE +{totals['photos_new']} photos +{totals['faces_new']} faces "
        f"(album now {index_db.album_counts(conn, album_id)})",
        flush=True,
    )

    if write_report:
        written = index_db.export_report_to_file(conn, store, key, out_path)
        print(f"report -> {out_path} ({written} images)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Scan a URL list into the index database.")
    ap.add_argument("urls_json")
    ap.add_argument("out_report", help="report JSON written once at the end")
    ap.add_argument("--workers", type=int, default=4)
    bib = ap.add_mutually_exclusive_group()
    bib.add_argument("--no-bib-ocr", dest="bib_ocr", action="store_false", default=None,
                     help="override the event's setting for this run")
    bib.add_argument("--bib-ocr", dest="bib_ocr", action="store_true", default=None)
    ap.add_argument("--provider", default="auto", choices=["auto", "cpu", "coreml"])
    ap.add_argument("--checkpoint-batch", type=int, default=500,
                    help="Commit every N photos so a killed scan resumes (0 disables)")
    ap.add_argument("--db", help="index database (default index.db)")
    ap.add_argument("--vectors", help="vector file (default embeddings.f32 beside it)")
    ap.add_argument("--event-label", help="which event these photos belong to")
    ap.add_argument("--retry-errors", action="store_true",
                    help="re-scan photos a previous run could not download")
    ap.add_argument("--intra-op-threads", type=int, default=None,
                    help="threads per model (default: one per core, onnxruntime's own)")
    ap.add_argument("--no-report", action="store_true",
                    help="skip the JSON export (the database already has everything)")
    args = ap.parse_args()
    return scan(Path(args.urls_json), Path(args.out_report),
                enable_bib_ocr=args.bib_ocr, provider=args.provider, workers=args.workers,
                checkpoint_batch=args.checkpoint_batch if args.checkpoint_batch > 0 else 10**9,
                db=args.db, vectors=args.vectors, event_label=args.event_label,
                retry_errors=args.retry_errors, write_report=not args.no_report,
                intra_op_threads=args.intra_op_threads)


if __name__ == "__main__":
    raise SystemExit(main())
