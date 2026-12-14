"""Find the photographs that are no longer there, and stop showing them.

A shared album can be unshared, emptied or partly deleted at any time, and
nothing tells us: the rows stay in the index, the gallery keeps laying them
out, and a visitor gets a page of broken tiles. One event here opens on 120
of them, because the album its first page comes from was unshared and every
URL in it now answers 403.

The only evidence worth acting on is the photograph itself. An album's
listing is not it: a listing that hiccups would hide photographs that are
perfectly fine, which is a worse failure than showing a few broken ones. So
this asks for the photographs, the way a visitor's browser asks.

Sampling first, because most albums are fine and probing 27,000 photographs
to learn that would be rude to both ends. If a sample comes back whole, the
album is left alone. If a sample comes back entirely gone, a second, larger
sample has to agree before the album is written off. Anything in between is
a partly-deleted album, and there is no shortcut: every photograph in it is
asked for.

Nothing is written without --apply.
"""

from __future__ import annotations

import argparse
import datetime as dt
import random
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import index_db  # noqa: E402
import photo_urls  # noqa: E402

FIRST_SAMPLE = 12
CONFIRM_SAMPLE = 40
WORKERS = 8
GONE_CODES = {403, 404, 410}
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

ALIVE, GONE, UNKNOWN = "alive", "gone", "unknown"


def _session():
    import requests

    session = requests.Session()
    session.headers["user-agent"] = USER_AGENT
    return session


def can_probe(source_url: str) -> bool:
    """Whether asking the source directly means anything.

    A Drive photograph's thumbnail is served by us, from our own cache, so
    asking for it says whether our cache is warm -- not whether the file is
    still in the folder. Drive has its own way of being asked, and until that
    is wired up, saying so beats 274 requests that prove nothing.
    """
    return str(photo_urls.photo_thumb_url(source_url)).startswith("http")


def probe(session, source_url: str) -> str:
    """Alive, gone, or we could not tell.

    Asked at thumbnail size: the smallest thing the source will serve, and
    the same thing the grid asks for. Anything that is not a clear refusal
    counts as unknown, because a timeout is not evidence that a photograph
    has been deleted.
    """
    try:
        reply = session.get(photo_urls.photo_thumb_url(source_url), timeout=30)
    except Exception:  # noqa: BLE001
        return UNKNOWN
    if reply.status_code == 200:
        return ALIVE
    if reply.status_code in GONE_CODES:
        return GONE
    return UNKNOWN


def probe_many(session, urls: Sequence[str], workers: int = WORKERS) -> Dict[str, str]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(urls, pool.map(lambda u: probe(session, u), urls)))


def verdict(results: Dict[str, str]) -> str:
    """What a set of answers says about the album as a whole."""
    seen = set(results.values())
    if seen <= {ALIVE, UNKNOWN} and ALIVE in seen:
        return ALIVE
    if seen == {GONE}:
        return GONE
    return "mixed"


def album_photos(conn: sqlite3.Connection, album_id: int) -> List[str]:
    return [
        str(r["source_url"])
        for r in conn.execute(
            """SELECT source_url FROM photo
                WHERE album_id = ? AND unavailable_at IS NULL AND kind = 'image'""",
            (album_id,),
        )
    ]


def sweep_album(
    session, conn: sqlite3.Connection, album_id: int, title: str, seed: int = 7
) -> Tuple[str, List[str]]:
    """What is gone in one album, and the urls to mark."""
    urls = album_photos(conn, album_id)
    if not urls:
        return "empty", []
    if not can_probe(urls[0]):
        return "not asked", []

    rng = random.Random(seed)
    first = rng.sample(urls, min(FIRST_SAMPLE, len(urls)))
    call = verdict(probe_many(session, first))
    if call == ALIVE:
        return "whole", []

    if call == GONE:
        # A whole album written off on twelve answers is too cheap. Ask again,
        # wider, and only agree if the second sample agrees too.
        confirm = rng.sample(urls, min(CONFIRM_SAMPLE, len(urls)))
        if verdict(probe_many(session, confirm)) != GONE:
            call = "mixed"
        else:
            return "gone", urls

    results = probe_many(session, urls)
    return "partly gone", [u for u, state in results.items() if state == GONE]


def mark_gone(conn: sqlite3.Connection, urls: Sequence[str], when: str) -> int:
    """Hide these photographs, and the faces read from them with them."""
    marked = 0
    for chunk_start in range(0, len(urls), 400):
        chunk = list(urls[chunk_start : chunk_start + 400])
        marks = ",".join("?" for _ in chunk)
        cur = conn.execute(
            f"""UPDATE photo SET unavailable_at = ?
                 WHERE source_url IN ({marks}) AND unavailable_at IS NULL""",
            [when, *chunk],
        )
        marked += cur.rowcount or 0
    return marked


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--event", default="", help="only this event's albums")
    ap.add_argument("--album", default="", help="only albums whose title contains this")
    ap.add_argument("--apply", action="store_true", help="write the verdict to the index")
    ap.add_argument("--db", default=None)
    ap.add_argument("--vectors", default=None)
    args = ap.parse_args(argv)

    db_path, _ = index_db.default_paths(args.db, args.vectors)
    conn = index_db.open_db(db_path)
    conn.row_factory = sqlite3.Row

    where, params = ["a.provider != 'runsignup'"], []
    if args.event:
        where.append("e.label = ?")
        params.append(args.event)
    if args.album:
        where.append("a.title LIKE ?")
        params.append(f"%{args.album}%")
    albums = list(conn.execute(
        f"""SELECT a.album_id, a.title, e.label FROM album a
              JOIN event e ON e.event_id = a.event_id
             WHERE {' AND '.join(where)}
             ORDER BY a.album_id""",
        params,
    ))
    if not albums:
        print("no albums matched")
        return 0

    session = _session()
    when = dt.datetime.now(dt.timezone.utc).isoformat()
    total_gone = total_marked = 0
    for row in albums:
        state, gone = sweep_album(session, conn, int(row["album_id"]), str(row["title"]))
        total_gone += len(gone)
        note = f"  {state:12s} {len(gone):>6} gone   {row['label'][:22]:22s} {str(row['title'])[:34]}"
        if gone and args.apply:
            marked = mark_gone(conn, gone, when)
            conn.commit()
            total_marked += marked
            note += f"   marked {marked}"
        print(note, flush=True)

    print()
    print(f"  {total_gone} photographs are no longer served")
    if args.apply:
        print(f"  {total_marked} marked unavailable; the gallery and the search skip them now")
    else:
        print("  nothing written -- pass --apply to hide them")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
