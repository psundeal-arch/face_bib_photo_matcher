#!/usr/bin/env python3
"""Google Drive as a photo source: find the files, then fetch their bytes.

Drive is a better discovery path than a Google Photos shared album -- a real
API with paging, instead of driving a browser -- but it cannot be used as an
image host:

- `uc?export=view` stopped serving images in January 2024.
- `thumbnailLink` is a signed URL that expires in about an hour, and Google
  asks that it not be cached.
- `thumbnail?sz=` caps out near 1600px and gets rate limited.
- Files over 100 MB answer with a virus-scan interstitial, not the image.

So every byte goes through us: the scanner downloads originals through this
module, and the website serves previews from its own cache (see /photo-preview).
There is also no server-side resizing, so the scanner downsamples locally --
`image_io.DEFAULT_MAX_LONG_EDGE` -- which matters because a full-size original
run through whole-frame OCR is what once reached 13 GB and an OOM kill.

Credentials never live in the repo. config.yaml points at a file under
~/.config/face_bib/; see README, "Google Drive source".

Usage:
  python src/drive_source.py list <folder-url-or-id> <out.urls.json> [--album-title T] [--recursive]
  python src/drive_source.py check
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

DRIVE_API = "https://www.googleapis.com/drive/v3"
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

# Drive hands HEIC and some camera files to clients as octet-stream, so the
# mime type alone would drop photos. The extension is the backstop.
IMAGE_MIME_PREFIX = "image/"
IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif",
}

VIDEO_MIME_PREFIX = "video/"
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp", ".mts", ".m2ts"}

_SHARED_FIELDS = (
    "id,name,mimeType,size,md5Checksum,modifiedTime,"
    "imageMediaMetadata(width,height,time),"
    # A video's poster and length come from Drive itself, so listing a video
    # costs nothing beyond this: no download, no frame extraction, no ffmpeg.
    "videoMediaMetadata(width,height,durationMillis),thumbnailLink,hasThumbnail"
)

LIST_FIELDS = f"nextPageToken,files({_SHARED_FIELDS})"
FILE_FIELDS = _SHARED_FIELDS

FOLDER_MIME = "application/vnd.google-apps.folder"


class DriveError(RuntimeError):
    """Drive said no, in a way that is not about one missing file."""


class DriveUnavailable(DriveError):
    """This file is gone, or no longer shared with us.

    Scanning records it against the photo rather than failing the album: a
    shared album being pulled is exactly how the 8hr Relay gallery broke.
    """


class DriveThrottled(DriveError):
    """Drive is refusing us for now, and the file is fine.

    Downloading a thousand originals in a few minutes earns Google's abuse
    page: an HTML "Sorry..." body under a 403, not a JSON error. It used to
    be read as "this file is gone", which marked 177 live photographs
    unavailable in one scan -- and the site answers 410 for those forever
    after, without ever retrying. A throttle must stay retryable.
    """


# --------------------------------------------------------------------------
# ids and urls


def folder_id_from(value: str) -> str:
    """The folder id out of whatever form it was pasted in."""
    value = (value or "").strip()
    if not value:
        raise ValueError("empty folder reference")
    if "://" not in value:
        return value
    match = re.search(r"/folders/([A-Za-z0-9_-]+)", value)
    if match:
        return match.group(1)
    match = re.search(r"[?&]id=([A-Za-z0-9_-]+)", value)
    if match:
        return match.group(1)
    raise ValueError(f"no folder id in {value!r}")


def file_url(file_id: str) -> str:
    """The canonical form stored as a photo's source_url."""
    return f"https://drive.google.com/file/d/{file_id}/view"


# --------------------------------------------------------------------------
# credentials


def api_key_from(config: Optional[Dict[str, Any]] = None) -> str:
    """The API key, from wherever it is kept.

    config.yaml is committed, so a key written there would be committed with
    it. The environment comes first, then a file outside the repository; an
    inline key still works for a throwaway, which is why it is last and not
    an error.
    """
    config = drive_config() if config is None else config
    from_env = os.environ.get("DRIVE_API_KEY", "").strip()
    if from_env:
        return from_env
    key_file = str(config.get("api_key_file") or "").strip()
    if key_file:
        path = Path(key_file).expanduser()
        if not path.is_file():
            raise DriveError(f"drive.api_key_file not found: {path}")
        return path.read_text(encoding="utf-8").strip()
    return str(config.get("api_key") or "").strip()


def load_credentials(config: Optional[Dict[str, Any]] = None) -> Any:
    """Credentials for an unattended process.

    A service account key, optionally impersonating a user in the Workspace
    domain (domain-wide delegation), which sees everything that user sees and
    needs no folder shared with the service account's own address. Failing
    that, a saved user refresh token.

    Returns None when only an API key is configured: a folder shared with
    anyone who has the link needs no account at all.
    """
    config = drive_config() if config is None else config

    # What is configured is checked before anything is imported, so a missing
    # path or an empty config says so plainly instead of blaming a dependency.
    sa_file = str(config.get("service_account_file") or "").strip()
    token_file = str(config.get("oauth_token_file") or "").strip()
    if not sa_file and not token_file:
        if api_key_from(config):
            return None
        raise DriveError(
            "no Drive credentials configured: set drive.api_key for a folder shared "
            "with anyone who has the link, or drive.service_account_file / "
            "drive.oauth_token_file for a private one"
        )
    path = Path(sa_file or token_file).expanduser()
    if not path.is_file():
        kind = "service account key" if sa_file else "oauth token file"
        raise DriveError(f"{kind} not found: {path}")

    try:
        if sa_file:
            from google.oauth2 import service_account  # type: ignore
        else:
            from google.oauth2.credentials import Credentials  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise DriveError(
            "google-auth is not installed (pip install -r requirements-server.txt)"
        ) from exc

    if sa_file:
        creds = service_account.Credentials.from_service_account_file(
            str(path), scopes=SCOPES
        )
        subject = str(config.get("subject") or "").strip()
        if subject:
            # Domain-wide delegation: act as this Workspace user, so folders
            # need not be shared with the service account's own address.
            creds = creds.with_subject(subject)
        return creds

    return Credentials.from_authorized_user_file(str(path), SCOPES)


def drive_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """The `drive:` section of config.yaml."""
    import yaml

    path = config_path or Path(__file__).resolve().parents[1] / "config.yaml"
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    section = loaded.get("drive")
    return section if isinstance(section, dict) else {}


# --------------------------------------------------------------------------
# requests


class DriveClient:
    """Thin REST client. Holds the token and retries the retryable."""

    def __init__(
        self,
        credentials: Any = None,
        session: Any = None,
        max_retries: int = 5,
        api_key: str = "",
    ) -> None:
        self._credentials = credentials
        self._session = session
        self.max_retries = max_retries
        # A folder shared with anyone who has the link can be read with an API
        # key alone -- no account, no token, nothing to refresh. Private
        # folders still need credentials.
        self.api_key = str(api_key or "").strip()

    def _request(self, method: str, url: str, **kwargs: Any) -> Any:
        if self._session is None:
            import requests

            self._session = requests.Session()

        if self.api_key:
            params = dict(kwargs.pop("params", {}) or {})
            params.setdefault("key", self.api_key)
            kwargs["params"] = params

        delay = 1.0
        last_error = ""
        for attempt in range(self.max_retries):
            headers = dict(kwargs.pop("headers", {}) or {})
            headers.update(self._auth_header())
            response = self._session.request(method, url, headers=headers, **kwargs)
            status = int(getattr(response, "status_code", 0))
            if status == 403 and _is_throttle(response):
                last_error = "403 (throttled)"
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
                continue
            if status in (403, 404) and _is_file_scope(url):
                raise DriveUnavailable(f"{status} for {url}")
            if status == 429 or 500 <= status < 600:
                last_error = f"{status}"
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
                continue
            if status >= 400:
                raise DriveError(f"Drive {status}: {_short_body(response)}")
            return response
        if "throttled" in last_error:
            raise DriveThrottled(
                f"Drive is throttling us after {self.max_retries} tries: {url}"
            )
        raise DriveError(f"Drive kept failing ({last_error}) after {self.max_retries} tries: {url}")

    def _auth_header(self) -> Dict[str, str]:
        creds = self._credentials
        if creds is None:
            return {}  # an API key travels in the query string, not a header
        token = getattr(creds, "token", None)
        if not getattr(creds, "valid", True) or token is None:
            try:
                from google.auth.transport.requests import Request  # type: ignore

                creds.refresh(Request())
            except Exception as exc:  # pragma: no cover - network path
                raise DriveError(f"could not get a Drive token: {exc}") from exc
            token = getattr(creds, "token", None)
        return {"Authorization": f"Bearer {token}"} if token else {}

    def list_children(self, folder_id: str, page_token: Optional[str] = None) -> Dict[str, Any]:
        params = {
            "q": f"'{folder_id}' in parents and trashed = false",
            "fields": LIST_FIELDS,
            "pageSize": 1000,
            "orderBy": "name_natural",
            # Without these two a folder on a shared drive lists as empty.
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        if page_token:
            params["pageToken"] = page_token
        return self._request("GET", f"{DRIVE_API}/files", params=params).json()

    def get_file(self, file_id: str) -> Dict[str, Any]:
        return self._request(
            "GET",
            f"{DRIVE_API}/files/{file_id}",
            params={"fields": FILE_FIELDS, "supportsAllDrives": "true"},
        ).json()

    def download(self, file_id: str) -> bytes:
        response = self._request(
            "GET",
            f"{DRIVE_API}/files/{file_id}",
            params={"alt": "media", "supportsAllDrives": "true"},
        )
        return response.content


def _is_file_scope(url: str) -> bool:
    return "/files/" in url and not url.endswith("/files")


# Google says "slow down" in two dialects: a JSON error with one of these
# reasons, or -- for the network-level abuse guard -- an HTML page.
THROTTLE_REASONS = frozenset(
    {
        "ratelimitexceeded",
        "userratelimitexceeded",
        "dailylimitexceeded",
        "quotaexceeded",
        "sharingratelimitexceeded",
        "downloadquotaexceeded",
    }
)


def _is_throttle(response: Any) -> bool:
    """Is this 403 about pace rather than permission?"""
    content_type = ""
    headers = getattr(response, "headers", None)
    if headers is not None:
        try:
            content_type = str(headers.get("content-type", "") or "")
        except Exception:
            content_type = ""
    if "html" in content_type.lower():
        return True

    try:
        payload = response.json()
    except Exception:
        text = (getattr(response, "text", "") or "").lstrip().lower()
        return text.startswith("<html") or text.startswith("<!doctype html")

    error = (payload or {}).get("error") or {}
    reasons = {
        str(item.get("reason", "")).lower() for item in (error.get("errors") or [])
    }
    if reasons & THROTTLE_REASONS:
        return True
    message = str(error.get("message", "")).lower()
    return "rate limit" in message or "quota" in message


def _short_body(response: Any) -> str:
    text = getattr(response, "text", "") or ""
    return text[:200].replace("\n", " ")


# --------------------------------------------------------------------------
# listing


def is_image(entry: Dict[str, Any]) -> bool:
    mime = str(entry.get("mimeType") or "")
    if mime == FOLDER_MIME:
        return False
    if mime.startswith(IMAGE_MIME_PREFIX):
        return True
    return Path(str(entry.get("name") or "")).suffix.lower() in IMAGE_SUFFIXES


def is_video(entry: Dict[str, Any]) -> bool:
    mime = str(entry.get("mimeType") or "")
    if mime == FOLDER_MIME:
        return False
    if mime.startswith(VIDEO_MIME_PREFIX):
        return True
    return Path(str(entry.get("name") or "")).suffix.lower() in VIDEO_SUFFIXES


def media_kind(entry: Dict[str, Any]) -> str:
    """'image', 'video', or '' for anything we neither scan nor show."""
    if is_video(entry):
        return "video"
    return "image" if is_image(entry) else ""


def video_record(entry: Dict[str, Any]) -> Dict[str, Any]:
    """One video, as the gallery needs it.

    A video is never scanned: a face in a moving frame is blurrier than any
    photograph of the same person, so reading one would add noise to the
    clustering and nothing to the search. It is listed, given its poster and
    its length, and played from Drive.
    """
    meta = entry.get("videoMediaMetadata") or {}
    duration = meta.get("durationMillis")
    return {
        "id": entry.get("id"),
        "name": entry.get("name"),
        "mime_type": entry.get("mimeType"),
        "size": entry.get("size"),
        "modified_time": entry.get("modifiedTime"),
        "duration_ms": int(duration) if str(duration or "").isdigit() else None,
        "width": meta.get("width"),
        "height": meta.get("height"),
        "url": file_url(str(entry.get("id"))),
    }


def list_media(
    client: DriveClient, folder_id: str, recursive: bool = False
) -> Iterator[Dict[str, Any]]:
    """Every photograph and video in a folder, in one pass."""
    pending: List[str] = [folder_id]
    seen: set = set()
    while pending:
        current = pending.pop(0)
        if current in seen:
            continue
        seen.add(current)
        token = None
        while True:
            page = client.list_children(current, page_token=token)
            for entry in page.get("files", []):
                if str(entry.get("mimeType") or "") == FOLDER_MIME:
                    if recursive:
                        pending.append(str(entry.get("id")))
                    continue
                if media_kind(entry):
                    yield entry
            token = page.get("nextPageToken")
            if not token:
                break


def list_images(
    client: DriveClient, folder_id: str, recursive: bool = False
) -> Iterator[Dict[str, Any]]:
    """Every image in a folder, and optionally in the folders under it."""
    pending: List[str] = [folder_id]
    seen: set = set()
    while pending:
        current = pending.pop(0)
        if current in seen:
            continue
        seen.add(current)
        page_token: Optional[str] = None
        while True:
            payload = client.list_children(current, page_token)
            for entry in payload.get("files") or []:
                if str(entry.get("mimeType") or "") == FOLDER_MIME:
                    if recursive:
                        pending.append(str(entry.get("id")))
                    continue
                if is_image(entry):
                    yield entry
            page_token = payload.get("nextPageToken")
            if not page_token:
                break


def url_list_payload(
    entries: Iterable[Dict[str, Any]], folder_id: str, album_title: str
) -> Dict[str, Any]:
    """The same shape runsignup_discover writes, so scanning is unchanged.

    `files` carries the name and id alongside, so the scan can store a real
    file name instead of naming photos after an opaque id.
    """
    everything = list(entries)
    items = [e for e in everything if not is_video(e)]
    videos = [video_record(e) for e in everything if is_video(e)]
    return {
        "album_title": album_title,
        "album_url": f"https://drive.google.com/drive/folders/{folder_id}",
        "provider": "google_drive",
        # `urls` is what gets scanned, so videos are deliberately not in it.
        "urls": [file_url(str(e.get("id"))) for e in items],
        "videos": videos,
        "files": [
            {
                "id": e.get("id"),
                "name": e.get("name"),
                "mime_type": e.get("mimeType"),
                "size": e.get("size"),
                "modified_time": e.get("modifiedTime"),
            }
            for e in items
        ],
    }


# --------------------------------------------------------------------------
# fetching, for the scanner and the website


def fetch_image_bytes(source_url: str, client: Optional[DriveClient] = None) -> bytes:
    """The original bytes behind a Drive photo URL."""
    from photo_urls import drive_file_id

    file_id = drive_file_id(source_url)
    if not file_id:
        raise DriveError(f"not a Drive url: {source_url}")
    return (client or default_client()).download(file_id)


def poster_bytes(
    file_id: str, long_edge: int = 800, client: Optional[DriveClient] = None
) -> bytes:
    """A video's poster frame, rendered by Drive.

    This is the whole of our video handling on the ingest side: Drive already
    holds a thumbnail for every video it has, so there is no download of the
    file itself, no frame extraction and no ffmpeg. The link is signed and
    expires in about an hour -- which is why the bytes are what we keep, and
    never the URL.
    """
    import requests

    client = client or default_client()
    meta = client.get_file(file_id)
    link = str(meta.get("thumbnailLink") or "")
    if not link:
        raise DriveUnavailable(f"Drive has no thumbnail for {file_id}")
    # The link comes sized for a file-list row (=s220); ask for a tile.
    link = re.sub(r"=s\d+(-[a-z]+)?$", f"=s{int(long_edge)}", link)
    response = requests.get(link, timeout=60)
    if response.status_code != 200:
        raise DriveUnavailable(f"{response.status_code} fetching the poster for {file_id}")
    return response.content


_DEFAULT_CLIENT: Optional[DriveClient] = None


def default_client() -> DriveClient:
    """One client per process, built on first use."""
    global _DEFAULT_CLIENT
    if _DEFAULT_CLIENT is None:
        config = drive_config()
        credentials = load_credentials(config)
        # With a real credential the request is attributed to an account and
        # gets that account's quota. Sending an API key alongside it only
        # makes it ambiguous which of the two Google is counting against.
        _DEFAULT_CLIENT = DriveClient(
            credentials,
            api_key="" if credentials is not None else api_key_from(config),
        )
    return _DEFAULT_CLIENT


def set_default_client(client: Optional[DriveClient]) -> None:
    global _DEFAULT_CLIENT
    _DEFAULT_CLIENT = client


# --------------------------------------------------------------------------
# cli


def cmd_list(args: argparse.Namespace) -> int:
    folder_id = folder_id_from(args.folder)
    client = default_client()
    entries = list(list_media(client, folder_id, recursive=args.recursive))
    if not entries:
        print(f"nothing to show in folder {folder_id}")
        return 1
    title = args.album_title or f"Drive folder {folder_id}"
    payload = url_list_payload(entries, folder_id, title)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    photo_bytes = sum(int(e.get("size") or 0) for e in entries if not is_video(e))
    video_bytes = sum(int(e.get("size") or 0) for e in entries if is_video(e))
    print(f"{len(payload['urls'])} images ({photo_bytes / 1e9:.2f} GB) to scan -> {out}")
    if payload["videos"]:
        print(
            f"{len(payload['videos'])} videos ({video_bytes / 1e9:.2f} GB) listed, not scanned"
            f" -- import them with src/ingest_videos.py"
        )
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Say whether the credentials work, before a scan finds out the hard way."""
    config = drive_config()
    print(f"config: {config or '(no drive section in config.yaml)'}")
    creds = load_credentials(config)
    key = api_key_from(config)
    client = DriveClient(creds, api_key=key)
    if creds is None:
        # An API key belongs to no account, so there is no "who am I" to ask;
        # reading the folder is the only check that means anything.
        print("using an API key (no account): the folder must be shared with anyone")
        if not args.folder:
            print("pass --folder to check that the key can read it")
    else:
        who = client._request(
            "GET", f"{DRIVE_API}/about", params={"fields": "user(emailAddress)"}
        )
        email = (who.json().get("user") or {}).get("emailAddress", "?")
        print(f"authenticated as {email}")
    if args.folder:
        folder_id = folder_id_from(args.folder)
        first = next(iter(list_images(client, folder_id)), None)
        print(f"folder {folder_id}: {'first image ' + str(first.get('name')) if first else 'no images visible'}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Google Drive photo source.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="write a URL list for a Drive folder")
    p_list.add_argument("folder", help="folder URL or id")
    p_list.add_argument("out", help="output <name>.urls.json")
    p_list.add_argument("--album-title", default="")
    p_list.add_argument("--recursive", action="store_true", help="include subfolders")
    p_list.set_defaults(func=cmd_list)

    p_check = sub.add_parser("check", help="verify credentials (and optionally a folder)")
    p_check.add_argument("--folder", default="")
    p_check.set_defaults(func=cmd_check)

    args = ap.parse_args(argv)
    try:
        return int(args.func(args))
    except DriveError as exc:
        print(f"drive error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
