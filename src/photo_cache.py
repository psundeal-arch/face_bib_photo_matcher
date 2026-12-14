#!/usr/bin/env python3
"""Our own copy of each photo, so a visitor's page never waits on the source.

Drive hands back originals and nothing else: no thumbnail we are allowed to
use, no server-side resize. Fetching one on demand means a 14 MB download per
card, and -- the way this was found -- Google's abuse guard refusing us after
a few hundred of them, with a 403 that looks exactly like "this file is gone".

The scan already holds every photograph's pixels. Writing the preview then
costs nothing extra, and it means the gallery is served from our disk even
when the source is throttling us or the folder has been unshared. The same
conclusion a comparable system reached: it mirrors every original into its
own storage at ingest and never serves bytes from Drive.

Not /tmp. This cache is the only copy of a photograph the site can still show
after a folder is pulled, and /tmp is cleared on reboot.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

PREVIEW_LONG_EDGE = 1600
PREVIEW_JPEG_QUALITY = 85

# A gallery tile is ~150 CSS px, so 400 stays sharp at 2x DPR. Serving the
# preview there instead would be 330 KB a tile: a screen of a hundred tiles
# is 33 MB, which is the whole point of having a second size.
THUMB_LONG_EDGE = 400
THUMB_JPEG_QUALITY = 80

SIZES = {
    "thumb": (THUMB_LONG_EDGE, THUMB_JPEG_QUALITY),
    "preview": (PREVIEW_LONG_EDGE, PREVIEW_JPEG_QUALITY),
}


def cache_dir() -> Path:
    """Where the copies live. Beside the index unless told otherwise."""
    configured = os.environ.get("PHOTO_CACHE_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[1] / "photo_cache"


def path_for(external_id: str, size: str) -> Path:
    key = hashlib.sha256(f"{external_id}|{size}".encode("utf-8")).hexdigest()
    return cache_dir() / f"{key}.jpg"


def encode(image: "np.ndarray", size: str = "preview") -> Optional[bytes]:
    """A JPEG of an already decoded photograph, at one of our stored sizes."""
    if image is None or getattr(image, "size", 0) == 0:
        return None
    long_edge, quality = SIZES.get(size, SIZES["preview"])
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > long_edge:
        scale = long_edge / float(longest)
        image = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return encoded.tobytes() if ok else None


def encode_preview(image: "np.ndarray") -> Optional[bytes]:
    """A gallery-sized JPEG of an already decoded photograph."""
    return encode(image, "preview")


def write(external_id: str, size: str, payload: bytes) -> Path:
    """Put bytes in the cache, so a reader never sees a half-written file."""
    target = path_for(external_id, size)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    tmp.write_bytes(payload)
    tmp.replace(target)
    return target


def store(external_id: str, image: "np.ndarray", size: str = "preview") -> bool:
    """Keep one size of this photograph while we have its pixels.

    Called from the scan, where failing to cache must never fail the scan.
    """
    if not external_id:
        return False
    try:
        if path_for(external_id, size).exists():
            return False
        payload = encode(image, size)
        if not payload:
            return False
        write(external_id, size, payload)
        return True
    except Exception:
        return False


def store_preview(external_id: str, image: "np.ndarray") -> bool:
    """Keep this photograph's preview and its gallery tile in one pass."""
    kept = store(external_id, image, "preview")
    store(external_id, image, "thumb")
    return kept
