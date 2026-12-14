"""Source-aware preview/download URL construction for report photos.

Google Photos serves resized/cropped variants via `=w...`/`=d` URL suffixes.
RunSignup serves S3 objects at fixed size prefixes (thumbs_v3 / large_v3), so
those suffixes must not be appended. Any other host is used verbatim.

Google Drive is the exception: it serves no usable image URL at all (see
`drive_source`), so its photos point at our own `/photo` route, which fetches
the bytes with credentials and caches them. That makes these two functions
return a site-relative path for Drive and an absolute URL for everything else
-- which is fine where they are used, in `src` and `href` attributes.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

GOOGLE_HOST = "lh3.googleusercontent.com"
RSU_HOST = "rsu-photos"
DRIVE_HOSTS = ("drive.google.com", "docs.google.com")

# /file/d/<id>/view, /d/<id>, or ?id=<id>
_DRIVE_ID_RE = re.compile(r"/(?:file/)?d/([A-Za-z0-9_-]{6,})|[?&]id=([A-Za-z0-9_-]{6,})")


def is_google_photo(url: str) -> bool:
    return GOOGLE_HOST in url


def is_runsignup_photo(url: str) -> bool:
    return RSU_HOST in url


def is_google_drive(url: str) -> bool:
    if not isinstance(url, str):
        return False
    host = urlparse(url).netloc.lower()
    return any(host == h or host.endswith("." + h) for h in DRIVE_HOSTS)


def drive_file_id(url: str) -> str:
    """The file id in a Drive URL, or "" if there is none."""
    if not is_google_drive(url):
        return ""
    match = _DRIVE_ID_RE.search(url)
    if not match:
        return ""
    return match.group(1) or match.group(2) or ""


# Our own route, written the way every other link on these pages is: without
# a leading slash. The site is served under a path prefix (/albums/), so an
# absolute path leaves that prefix behind and the request never reaches the
# application -- which is what turned a Drive album into a page of broken
# tiles while every URL answered perfectly well on the server itself.
PHOTO_ROUTE = "photo"


def photo_preview_url(source_url: str) -> str:
    """A smaller image suitable for grid thumbnails."""
    if is_google_drive(source_url):
        return f"{PHOTO_ROUTE}?id={drive_file_id(source_url)}&size=preview"
    if is_runsignup_photo(source_url):
        return source_url.replace("/large_v3/", "/thumbs_v3/")
    if is_google_photo(source_url):
        return f"{source_url}=w800-h560-no"
    return source_url


# Drive plays the file itself, in an iframe. The alternative was streaming a
# gigabyte of video through this server for every viewer, with range requests
# and a disk cache to build and keep; Drive already does it, for free, from
# the folder the photographs came from.
DRIVE_PLAYER = "https://drive.google.com/file/d/{file_id}/preview"
DRIVE_PAGE = "https://drive.google.com/file/d/{file_id}/view"


def video_player_url(source_url: str) -> str:
    """The embeddable player for a video, or "" if we cannot play it.

    Drive plays in a frame. Google Photos does not: its page refuses to be
    framed, and the stream its media URL redirects to is tied to the client
    that asked for it -- fetched from anywhere else it answers 500. So a
    Google Photos video shows its poster and its length here, and plays where
    it lives.
    """
    file_id = drive_file_id(source_url) if is_google_drive(source_url) else ""
    return DRIVE_PLAYER.format(file_id=file_id) if file_id else ""


_SHARE_ALBUM_RE = re.compile(r"^(https://photos\.google\.com/share/[A-Za-z0-9_-]+)")
_SHARE_KEY_RE = re.compile(r"[?&](key=[A-Za-z0-9_-]+)")


def photos_item_url(album_url: str, external_id: str) -> str:
    """The page at Google Photos where one item of a shared album lives.

    Built from the album's own share link, because the item page needs the
    album and its key as well as the item: there is no URL for the item alone.
    """
    album = _SHARE_ALBUM_RE.match(str(album_url or ""))
    if not album or not external_id:
        return ""
    key = _SHARE_KEY_RE.search(str(album_url or ""))
    tail = f"?{key.group(1)}" if key else ""
    return f"{album.group(1)}/photo/{external_id}{tail}"


def video_page_url(source_url: str, album_url: str = "", external_id: str = "") -> str:
    """Where a visitor goes to download or open a video at its source."""
    file_id = drive_file_id(source_url) if is_google_drive(source_url) else ""
    if file_id:
        return DRIVE_PAGE.format(file_id=file_id)
    item = photos_item_url(album_url, external_id)
    return item or source_url


def photo_thumb_url(source_url: str) -> str:
    """A square-ish tile for the event grid.

    The grid crops every tile to a square anyway, so asking the source for a
    square costs the least bytes of all: a Google Photos tile at `=w400-h400-c`
    is a few tens of KB where the preview is several hundred.
    """
    if is_google_drive(source_url):
        return f"{PHOTO_ROUTE}?id={drive_file_id(source_url)}&size=thumb"
    if is_runsignup_photo(source_url):
        return source_url.replace("/large_v3/", "/thumbs_v3/")
    if is_google_photo(source_url):
        return f"{source_url}=w400-h400-c"
    return source_url


def photo_download_url(source_url: str) -> str:
    """The best full-resolution image for download."""
    if is_google_drive(source_url):
        return f"{PHOTO_ROUTE}?id={drive_file_id(source_url)}&size=full"
    if is_runsignup_photo(source_url):
        return source_url  # large_v3 is the highest public size
    if is_google_photo(source_url):
        return f"{source_url}=d"
    return source_url


def photo_scan_url(source_url: str) -> str:
    """The size to run face detection and OCR on.

    Google originals from a DSLR are 6000x4000; OCR over the whole frame at that
    size ran one scan to 13 GB and an out-of-memory kill. A 2400px long side keeps
    faces and bib digits well above what the models need, at a sixth of the pixels.
    Stored face boxes are paired with this image's size, so crops derived from them
    stay correct against any other size.
    """
    if is_runsignup_photo(source_url):
        return source_url
    if is_google_photo(source_url):
        return f"{source_url}=s2400"
    # Drive has no server-side resizing: the scanner fetches the original
    # through the API and downsamples before anything looks at it.
    return source_url


def supports_face_crop(source_url: str) -> bool:
    """Whether the host itself can crop a region for us.

    Only Google Photos, via fcrop64. Everything else is cropped by our own
    /face-crop route from bytes we fetch -- Drive included, which is why Drive
    needs no special case here.
    """
    return is_google_photo(source_url)


def photo_provider(source_url: str) -> str:
    """Which service serves this photo, as stored on the album row."""
    if is_google_photo(source_url):
        return "google_photos"
    if is_runsignup_photo(source_url):
        return "runsignup"
    if is_google_drive(source_url):
        return "google_drive"
    return "unknown"


def resolve_image_name(image: Dict[str, Any]) -> str:
    """A displayable file name for a report image, however it was scanned.

    Albums scanned from a URL list name the file after the tail of the URL,
    which for Google Photos is an opaque id; albums downloaded first carry the
    real name. Falls back to the media index so a name is always available.
    """
    file_name = image.get("file_name")
    if isinstance(file_name, str) and file_name.strip():
        return file_name.strip()

    file_path = image.get("file")
    if isinstance(file_path, str) and file_path.strip():
        name = Path(file_path.strip()).name
        if name:
            return name

    source_url = image.get("source_url")
    if isinstance(source_url, str) and source_url.strip():
        parsed = urlparse(source_url.strip())
        tail = Path(parsed.path).name
        if tail:
            return tail

    media_index = image.get("media_index")
    if isinstance(media_index, int):
        return f"media_{media_index:05d}"
    return "unknown"
