"""Source-aware preview/download URL construction for report photos.

Google Photos serves resized/cropped variants via `=w...`/`=d` URL suffixes.
RunSignup serves S3 objects at fixed size prefixes (thumbs_v3 / large_v3), so
those suffixes must not be appended. Any other host is used verbatim.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

GOOGLE_HOST = "lh3.googleusercontent.com"
RSU_HOST = "rsu-photos"


def is_google_photo(url: str) -> bool:
    return GOOGLE_HOST in url


def is_runsignup_photo(url: str) -> bool:
    return RSU_HOST in url


def photo_preview_url(source_url: str) -> str:
    """A smaller image suitable for grid thumbnails."""
    if is_runsignup_photo(source_url):
        return source_url.replace("/large_v3/", "/thumbs_v3/")
    if is_google_photo(source_url):
        return f"{source_url}=w800-h560-no"
    return source_url


def photo_download_url(source_url: str) -> str:
    """The best full-resolution image for download."""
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
    return source_url


def supports_face_crop(source_url: str) -> bool:
    """Only Google's CDN supports the fcrop64 region-crop parameter."""
    return is_google_photo(source_url)


def photo_provider(source_url: str) -> str:
    """Which service serves this photo, as stored on the album row."""
    if is_google_photo(source_url):
        return "google_photos"
    if is_runsignup_photo(source_url):
        return "runsignup"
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
