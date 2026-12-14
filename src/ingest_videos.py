#!/usr/bin/env python3
"""List an album's videos in the index, and keep each one's poster frame.

A video is never scanned. A face caught mid-movement is blurrier than any
photograph of the same person, so reading one would add noise to the
clustering and nothing to the search. What a visitor wants from a video is to
see that it is there and to play it, and both are cheap: Drive already holds a
poster frame for every video it has, and plays the file itself.

So this writes a row per video and fetches its poster once. No download of the
file, no frame extraction, no ffmpeg, and no video bytes through our server.

Usage:
    python src/ingest_videos.py <reports_dir>/<name>.urls.json --event-label "<race>"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import drive_source
import index_db
import photo_cache
import photo_urls
from image_io import decode_image_bgr
from scan_url_list import album_key

# The player is an iframe onto Drive, so a file nobody but us can open would
# meet a visitor with a sign-in wall. Better to find that out here.
PREVIEW_URL = "https://drive.google.com/file/d/{file_id}/preview"


def videos_in(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    videos = payload.get("videos")
    return [v for v in videos if isinstance(v, dict)] if isinstance(videos, list) else []


def poster_bytes_for(video: dict) -> bytes:
    """This video's poster frame, asked for the way its source gives it.

    Drive hands out a thumbnail of its own. Google Photos needs no thumbnail
    call at all: a video's media URL already serves its poster frame, which is
    why a content-type probe mistakes every video there for a photograph.
    """
    url = str(video.get("url") or "")
    file_id = str(video.get("id") or "")
    if photo_urls.is_google_drive(url) or not url:
        return drive_source.poster_bytes(file_id, long_edge=800)

    import requests

    reply = requests.get(photo_urls.photo_preview_url(url), timeout=60)
    reply.raise_for_status()
    return reply.content


def store_poster(video: dict) -> bool:
    """Keep this video's poster at both of our sizes. Never raises."""
    external_id = str(video.get("id") or "")
    if not external_id:
        return False
    if photo_cache.path_for(external_id, "thumb").exists():
        return False
    try:
        image = decode_image_bgr(poster_bytes_for(video))
        if image is None:
            return False
        photo_cache.store(external_id, image, "preview")
        photo_cache.store(external_id, image, "thumb")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  poster unavailable for {external_id}: {exc}")
        return False


def anyone_can_play(file_id: str, file_name: str) -> Optional[bool]:
    """Whether a visitor who is not signed in gets the player or a wall.

    Asked the way a visitor asks: no credentials attached. The giveaway is the
    page title -- Drive's player is titled after the file, and a sign-in wall
    is not. "Sign in" appears in the chrome of both, so it says nothing.

    None means we could not tell.
    """
    import re

    import requests

    stem = Path(str(file_name or "")).stem.strip()
    if not file_id or not stem:
        return None
    try:
        response = requests.get(PREVIEW_URL.format(file_id=file_id), timeout=30)
    except Exception:  # noqa: BLE001
        return None
    if response.status_code != 200:
        return False
    match = re.search(r"<title>(.*?)</title>", response.text, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    return stem[:24].lower() in match.group(1).lower()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urls_json", help="the url list written by drive_source list")
    parser.add_argument("--event-label", default="", help="which event these belong to")
    parser.add_argument("--db", default=None)
    parser.add_argument("--vectors", default=None)
    parser.add_argument(
        "--skip-posters", action="store_true", help="list the videos without fetching posters"
    )
    args = parser.parse_args(argv)

    urls_path = Path(args.urls_json)
    payload = json.loads(urls_path.read_text(encoding="utf-8"))
    videos = videos_in(payload)
    if not videos:
        print(f"no videos listed in {urls_path}")
        return 0

    db_path, _ = index_db.default_paths(args.db, args.vectors)
    conn = index_db.open_db(db_path)
    label = args.event_label or payload.get("album_title") or urls_path.stem
    report = urls_path.with_name(urls_path.name.replace(".urls.json", ".json"))
    first = str(videos[0].get("url") or "")
    provider = "google_drive" if photo_urls.is_google_drive(first) else "google_photos"
    _, album_id = index_db.ensure_scan_album(
        conn,
        label,
        album_key(report),
        album_title=payload.get("album_title"),
        album_url=payload.get("album_url"),
        provider=provider,
        reports_dir=urls_path.parent,
    )

    stats = index_db.write_videos(conn, album_id, videos)
    conn.commit()
    print(f"{stats['videos']} videos listed ({stats['videos_new']} new) in {label!r}")

    if not args.skip_posters:
        kept = sum(store_poster(v) for v in videos)
        print(f"posters: {kept} fetched, {len(videos) - kept} already held or unavailable")

    # Only Drive can meet a visitor with a sign-in wall per file. A Google
    # Photos album is shared or it is not, and if it were not we could not
    # have listed it at all.
    unplayable = [
        str(v.get("name"))
        for v in videos
        if provider == "google_drive"
        and anyone_can_play(str(v.get("id") or ""), str(v.get("name") or "")) is False
    ]
    if unplayable:
        print(
            f"WARNING: {len(unplayable)} of these are not playable by a visitor who is not "
            f"signed in -- share the folder with anyone who has the link, or they will meet "
            f"a sign-in page: {', '.join(unplayable[:3])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
