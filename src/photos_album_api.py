"""Ask a Google Photos shared album for its contents, page by page.

The old way was to open the album in a headless browser and scroll until no
new URL appeared for a few rounds. That is not enumeration, it is sampling:
the grid is a virtualised scroller, so what a pass collects is whatever the
browser happened to render, and a stall looks exactly like the end of the
album. Three passes over one 9,593-item album returned 2,081, 3,384 and
6,098 URLs; the first two shared only 947. Each pass was a subset and each
one looked finished.

The album page itself does not scrape its own grid. It calls an endpoint
with a page token and gets 300 items at a time, each with its id, its media
URL, its dimensions, when it was taken, and -- for a video -- how long it
runs. Asking the same way takes 32 requests for that album, returns the same
9,593 every time, and needs no browser: plain HTTP, so it runs on the server
instead of only on a laptop with Playwright installed.

The browser path stays in `shared_album_downloader` as a fallback for the day
this endpoint changes shape.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ENDPOINT = "https://photos.google.com/_/PhotosUi/data/batchexecute"
RPC = "snAcKc"
DEFAULT_BOOT = "boq_photosuiserver_20261209.08_p0"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# The item's extras dict carries this key only for a video. Its first element
# is the length in milliseconds, then width and height, and at the end the
# poster frame's URL.
VIDEO_KEY = "76647426"

_SHARE_RE = re.compile(r"/share/([A-Za-z0-9_-]+)")
_KEY_RE = re.compile(r"[?&]key=([A-Za-z0-9_-]+)")
_BOOT_RE = re.compile(r'"(boq_photosuiserver_[0-9a-zA-Z._-]+)"')
_TITLE_RE = re.compile(r"<title>([^<]*)</title>", re.I)


class AlbumError(RuntimeError):
    """The album could not be read."""


def parse_share_url(share_url: str) -> Tuple[str, str]:
    """The album id and the share key, as the endpoint wants them."""
    album = _SHARE_RE.search(share_url or "")
    if not album:
        raise AlbumError(f"not a shared-album URL: {share_url!r}")
    key = _KEY_RE.search(share_url or "")
    return album.group(1), (key.group(1) if key else "")


def parse_response(text: str) -> Dict[str, Any]:
    """One page out of the endpoint's chunked reply.

    The body is a `)]}'` guard, then length-prefixed JSON envelopes. Only the
    envelope for our RPC matters; its third element is itself JSON.
    """
    for line in (text or "").split("\n"):
        line = line.strip()
        if not line.startswith("[["):
            continue
        try:
            envelope = json.loads(line)
        except ValueError:
            continue
        for entry in envelope:
            if isinstance(entry, list) and len(entry) > 2 and entry[0] == "wrb.fr" and entry[1] == RPC:
                try:
                    payload = json.loads(entry[2])
                except (ValueError, TypeError) as exc:
                    raise AlbumError(f"unreadable page: {exc}") from exc
                return {
                    "items": payload[1] or [] if len(payload) > 1 else [],
                    "token": payload[2] if len(payload) > 2 else None,
                }
    raise AlbumError("no page in the reply")


def is_video(item: Sequence[Any]) -> bool:
    """A video is marked by its own metadata, not by its URL.

    Fetching the media URL cannot tell you: a video's URL serves its poster
    frame, so a content-type probe calls every video a JPEG. Asking the URL
    for a video stream can tell you -- `=m18` redirects for a video and 404s
    for a photograph -- but that is one request per item, and the listing
    already knows.
    """
    return bool(
        item
        and len(item) > 9
        and isinstance(item[9], dict)
        and VIDEO_KEY in item[9]
    )


def media_url(item: Sequence[Any]) -> str:
    if not item or len(item) < 2 or not item[1]:
        return ""
    return str(item[1][0] or "")


def taken_at(item: Sequence[Any]) -> Optional[str]:
    """When the photograph was taken, as an ISO string, if the album says."""
    if not item or len(item) < 3 or not isinstance(item[2], (int, float)):
        return None
    try:
        return dt.datetime.fromtimestamp(item[2] / 1000, dt.timezone.utc).isoformat()
    except (ValueError, OverflowError, OSError):
        return None


def video_record(item: Sequence[Any]) -> Dict[str, Any]:
    """One video, shaped the way `index_db.write_videos` reads it."""
    meta = item[9][VIDEO_KEY] if is_video(item) else []
    duration = meta[0] if meta else None
    return {
        "id": str(item[0]) if item else "",
        "name": str(item[0]) if item else "",
        "mime_type": "video/mp4",
        "size": None,
        "modified_time": taken_at(item),
        "duration_ms": int(duration) if isinstance(duration, (int, float)) and duration else None,
        "width": meta[2] if len(meta) > 2 and isinstance(meta[2], int) else None,
        "height": meta[3] if len(meta) > 3 and isinstance(meta[3], int) else None,
        "url": media_url(item),
    }


def url_list_payload(
    album_title: str, share_url: str, items: Iterable[Sequence[Any]]
) -> Dict[str, Any]:
    """The `.urls.json` the scanner reads, with videos kept out of it.

    A video's URL serves its poster frame, so leaving one among the photo
    URLs would have the scanner read that frame and file it as a photograph.
    """
    urls: List[str] = []
    videos: List[Dict[str, Any]] = []
    # When each photograph was taken. The album knows, and it is the only
    # place that does -- nothing in the image we fetch says it, and the
    # album's own order is only roughly chronological (one in seven items
    # sits out of order, mostly bursts a second apart). Thrown away here
    # once, it cost a re-listing of every album to get back.
    taken: Dict[str, str] = {}
    for item in items:
        url = media_url(item)
        if not url:
            continue
        if is_video(item):
            videos.append(video_record(item))
        else:
            urls.append(url)
        when = taken_at(item)
        if when:
            taken[url] = when
    return {
        "album_title": album_title,
        "album_url": share_url,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "urls": urls,
        "taken_at": taken,
        "videos": videos,
    }


def _session():
    import requests  # lazy: the website process never needs it

    session = requests.Session()
    session.headers["user-agent"] = USER_AGENT
    return session


def _album_page(session, share_url: str) -> Tuple[str, str]:
    """The album's title, and the build id its own requests carry."""
    reply = session.get(share_url, timeout=60)
    reply.raise_for_status()
    boot = _BOOT_RE.search(reply.text)
    title = _TITLE_RE.search(reply.text)
    clean = (title.group(1) if title else "").replace("- Google Photos", "").strip()
    return clean or "Untitled album", (boot.group(1) if boot else DEFAULT_BOOT)


SHORT_HOST = "photos.app.goo.gl"
_FULL_SHARE_RE = re.compile(
    r"https://photos\.google\.com/share/AF1Qip[\w-]+\?key=[\w-]+"
)


def resolve_share_url(session, share_url: str) -> str:
    """The full share URL, for a link in whatever form it was passed on in.

    What people hand round is the short photos.app.goo.gl form, and it
    carries neither the album id nor the key. It does not redirect either:
    it answers with a Firebase dynamic-link page that decides where to go in
    its own script, so following it lands nowhere new. Asking that page for
    its own debug view (`?d=1`) is what makes it say where it points.
    """
    if _SHARE_RE.search(share_url or ""):
        return share_url
    if SHORT_HOST not in (share_url or ""):
        raise AlbumError(f"not a shared-album URL: {share_url!r}")
    joiner = "&" if "?" in share_url else "?"
    reply = session.get(f"{share_url}{joiner}d=1", timeout=60)
    reply.raise_for_status()
    text = reply.text.replace("\\u003d", "=").replace("\\u0026", "&")
    found = _FULL_SHARE_RE.search(text)
    if not found:
        raise AlbumError(f"{share_url!r} does not say which album it points at")
    return found.group(0)


def _fetch_page(
    session, album_id: str, key: str, token: Optional[str], boot: str
) -> Dict[str, Any]:
    inner = json.dumps([album_id, token, None, key])
    params = {
        "rpcids": RPC,
        "source-path": f"/share/{album_id}",
        "bl": boot,
        "hl": "en-US",
        "soc-app": "165",
        "soc-platform": "1",
        "soc-device": "1",
        "_reqid": str(int(time.time() * 1000) % 1000000),
        "rt": "c",
    }
    body = {"f.req": json.dumps([[[RPC, inner, None, "generic"]]])}
    reply = session.post(ENDPOINT, params=params, data=body, timeout=60)
    reply.raise_for_status()
    return parse_response(reply.text)


def enumerate_album(
    share_url: str, max_pages: int = 400, progress=None
) -> Tuple[str, List[Any]]:
    """Every item in the album, in the album's own order."""
    session = _session()
    share_url = resolve_share_url(session, share_url)
    album_id, key = parse_share_url(share_url)
    title, boot = _album_page(session, share_url)

    items: List[Any] = []
    token: Optional[str] = None
    for page in range(1, max_pages + 1):
        reply = _fetch_page(session, album_id, key, token, boot)
        batch = reply["items"]
        items.extend(batch)
        token = reply["token"]
        if progress:
            progress(page, len(batch), len(items))
        if not token or not batch:
            return title, items
    raise AlbumError(
        f"still paging after {max_pages} pages ({len(items)} items); "
        "raise --max-pages if the album really is this large"
    )


def _urls_in(path: str) -> int:
    """How many urls a list already holds, 0 if there is no list yet."""
    try:
        with open(path, encoding="utf-8") as handle:
            held = json.load(handle)
    except (OSError, ValueError):
        return 0
    return len(held.get("urls") or []) + len(held.get("videos") or [])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("album_url", help="the shared-album URL, key and all")
    ap.add_argument("out", help="output <name>.urls.json")
    ap.add_argument("--max-pages", type=int, default=400)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument(
        "--allow-empty",
        action="store_true",
        help="write an empty list over a list that had urls in it",
    )
    args = ap.parse_args(argv)

    def say(page: int, got: int, total: int) -> None:
        if not args.quiet:
            print(f"  page {page}: {got} items, {total} so far", flush=True)

    try:
        title, items = enumerate_album(args.album_url, args.max_pages, say)
    except AlbumError as exc:
        print(f"album error: {exc}", file=sys.stderr)
        return 2

    payload = url_list_payload(title, args.album_url, items)

    # An album that answers with nothing is usually an album that has been
    # unshared or emptied, not one that is genuinely empty -- and writing []
    # over a good list would throw away the only record of what it held.
    held = _urls_in(args.out)
    if not payload["urls"] and not payload["videos"]:
        print(
            f"{args.album_url} lists nothing. The album is unshared, emptied, "
            "or asking the wrong way.",
            file=sys.stderr,
        )
        if held and not args.allow_empty:
            print(
                f"refusing to replace {held} urls in {args.out} with an empty "
                "list; pass --allow-empty if the album really is empty now",
                file=sys.stderr,
            )
            return 3

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(
        f"{len(payload['urls'])} photographs to scan, "
        f"{len(payload['videos'])} videos listed -> {args.out}"
    )
    if payload["videos"]:
        print("  import the videos with src/ingest_videos.py -- they are not scanned")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
