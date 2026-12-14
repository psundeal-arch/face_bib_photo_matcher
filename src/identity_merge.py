"""Two groupings that are one person.

The clustering splits a person whenever something hides the face it learned.
Both pairs the gallery turned up first were the same person in a hat and
sunglasses: the two halves sat 0.51 and 0.55 apart by centroid, and no face
of one reached 0.62 against the other. No threshold reaches that -- bringing
those together automatically would need a bar that glues genuinely different
people to each other. It takes somebody who knows the person to say so.

What they say has to outlive a re-clustering, and that is the hard part. A
person id is derived from their representative face, so running the
clustering again renames people, and an id that survives may hold a
different grouping than the one somebody judged -- which is how a
730-photograph person once went missing from the gallery behind a hide meant
for somebody else.

So a merge is written down against face hashes, which come from the
embedding and do not move, and replayed onto whatever people the newest
clustering produced. Applying it sets a pointer and a status; no face is
reassigned, so the record of what the clustering actually found stays
intact and the merge can be taken back whole.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# How many faces of each side are remembered. One would do until that face
# falls out of its cluster as noise, or lands somewhere else entirely; a
# handful survives a re-clustering that moves a few of them.
ANCHOR_FACES = 8


def anchor_faces(conn: sqlite3.Connection, person_id: str) -> List[str]:
    """The faces that will still point at this person after a re-clustering.

    The clearest ones: a sharp, well-detected face is the one most likely to
    land in the same group again.
    """
    rows = conn.execute(
        """SELECT f.face_hash
             FROM person_face pf
             JOIN face f ON f.face_id = pf.face_id
            WHERE pf.person_id = ? AND f.face_hash IS NOT NULL
            ORDER BY COALESCE(f.sharpness, 0) DESC, f.det_score DESC, f.face_id
            LIMIT ?""",
        (person_id, ANCHOR_FACES),
    ).fetchall()
    return [str(r["face_hash"]) for r in rows]


def person_holding(conn: sqlite3.Connection, hashes: Sequence[str]) -> Optional[str]:
    """Which person holds most of these faces now, if any.

    Most, not all: a re-clustering that moved one face of eight has not made
    this a different person.
    """
    if not hashes:
        return None
    placeholders = ",".join("?" * len(hashes))
    row = conn.execute(
        f"""SELECT pf.person_id, COUNT(*) AS held
              FROM person_face pf
              JOIN face f ON f.face_id = pf.face_id
             WHERE f.face_hash IN ({placeholders})
             GROUP BY pf.person_id
             ORDER BY held DESC, pf.person_id
             LIMIT 1""",
        list(hashes),
    ).fetchone()
    return str(row["person_id"]) if row else None


def resolve(conn: sqlite3.Connection, person_id: str) -> str:
    """Who this person is now, following any merge to its end."""
    seen = {person_id}
    while True:
        row = conn.execute(
            "SELECT merged_into FROM person WHERE person_id = ?", (person_id,)
        ).fetchone()
        if row is None:
            return person_id
        nxt = str(row["merged_into"] or "").strip()
        if not nxt or nxt in seen:
            return person_id
        seen.add(nxt)
        person_id = nxt


def merged_group(conn: sqlite3.Connection, person_id: str) -> List[str]:
    """Everyone whose faces belong to this person: them and all they absorbed."""
    survivor = resolve(conn, person_id)
    group = [survivor]
    frontier = [survivor]
    while frontier:
        placeholders = ",".join("?" * len(frontier))
        found = [
            str(r["person_id"])
            for r in conn.execute(
                f"SELECT person_id FROM person WHERE merged_into IN ({placeholders})",
                frontier,
            )
            if str(r["person_id"]) not in group
        ]
        group.extend(found)
        frontier = found
    return group


def recount(conn: sqlite3.Connection, survivor: str) -> None:
    """The survivor's counts, over the whole group and each photo once.

    A photograph holding both halves of a split person would otherwise be
    counted twice, and the page would promise more than it shows.
    """
    group = merged_group(conn, survivor)
    placeholders = ",".join("?" * len(group))
    for row in conn.execute(
        f"""SELECT a.event_id,
                   COUNT(DISTINCT p.photo_id) AS photos,
                   COUNT(*) AS faces
              FROM person_face pf
              JOIN face f  ON f.face_id = pf.face_id
              JOIN photo p ON p.photo_id = f.photo_id
              JOIN album a ON a.album_id = p.album_id
             WHERE pf.person_id IN ({placeholders})
             GROUP BY a.event_id""",
        group,
    ).fetchall():
        conn.execute(
            """INSERT INTO person_event (person_id, event_id, photo_count, face_count)
                    VALUES (?, ?, ?, ?)
               ON CONFLICT(person_id, event_id)
                 DO UPDATE SET photo_count = excluded.photo_count,
                               face_count = excluded.face_count""",
            (survivor, int(row["event_id"]), int(row["photos"]), int(row["faces"])),
        )


def apply_merge(conn: sqlite3.Connection, survivor: str, absorbed: str) -> bool:
    """Point one person at another. No face moves, so this comes back whole."""
    survivor, absorbed = resolve(conn, survivor), resolve(conn, absorbed)
    if survivor == absorbed:
        # Already in force, but still worth counting again: importing a
        # sidecar rewrites person_event from what the clustering found, and
        # the clustering knows only the halves. Without this the gallery
        # card goes back to promising 237 photographs of somebody whose
        # page holds 457.
        recount(conn, survivor)
        return False
    conn.execute(
        "UPDATE person SET status = 'merged', merged_into = ? WHERE person_id = ?",
        (survivor, absorbed),
    )
    recount(conn, survivor)
    return True


def detach(conn: sqlite3.Connection, person_id: str) -> bool:
    """Take one person back out of the group they were merged into."""
    row = conn.execute(
        "SELECT merged_into FROM person WHERE person_id = ?", (person_id,)
    ).fetchone()
    if row is None or not str(row["merged_into"] or "").strip():
        return False
    was = str(row["merged_into"])
    conn.execute(
        """UPDATE person SET status = 'active', merged_into = NULL
            WHERE person_id = ?""",
        (person_id,),
    )
    # Anyone who was merged into the one leaving goes with them, not with the
    # group it is leaving: they were judged against this person, not that one.
    recount(conn, person_id)
    recount(conn, resolve(conn, was))
    return True


def bigger_of(conn: sqlite3.Connection, a: str, b: str) -> Tuple[str, str]:
    """The one with more faces survives: more links point at them already."""
    counts = {
        str(r["person_id"]): int(r["n"])
        for r in conn.execute(
            """SELECT person_id, COUNT(*) AS n FROM person_face
                WHERE person_id IN (?, ?) GROUP BY person_id""",
            (a, b),
        )
    }
    return (a, b) if counts.get(a, 0) >= counts.get(b, 0) else (b, a)


def _log(conn: sqlite3.Connection, action: str, payload: Dict[str, Any], now: str) -> None:
    conn.execute(
        "INSERT INTO identity_edit (ts, action, payload_json) VALUES (?, ?, ?)",
        (now, action, json.dumps(payload, ensure_ascii=False)),
    )


def record_merge(
    conn: sqlite3.Connection, a: str, b: str, now: str,
    into: Optional[str] = None, why: str = "",
) -> Dict[str, Any]:
    """Say that two groupings are one person, and make it so."""
    survivor, absorbed = (into, b if into == a else a) if into else bigger_of(conn, a, b)
    sides = [anchor_faces(conn, survivor), anchor_faces(conn, absorbed)]
    _log(conn, "merge", {"into": survivor, "absorbed": absorbed,
                         "sides": sides, "why": why}, now)
    applied = apply_merge(conn, survivor, absorbed)
    conn.commit()
    return {"survivor": survivor, "absorbed": absorbed, "applied": applied}


def record_unmerge(
    conn: sqlite3.Connection, person_id: str, now: str, why: str = ""
) -> Dict[str, Any]:
    """Take one person back out of a merge."""
    anchors = anchor_faces(conn, person_id)
    was = resolve(conn, person_id)
    _log(conn, "unmerge", {"person_id": person_id, "was": was,
                           "anchors": anchors, "why": why}, now)
    detached = detach(conn, person_id)
    conn.commit()
    return {"person_id": person_id, "was": was, "detached": detached}


def replay(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Put every merge back onto whatever people the newest clustering found.

    In the order they were made, so a later unmerge undoes an earlier merge.
    A side whose faces cannot be found at all is reported rather than passed
    over: the alternative is a judgement quietly going missing.
    """
    stats: Dict[str, Any] = {"merged": 0, "kept": 0, "detached": 0, "lost": []}
    for row in conn.execute(
        "SELECT ts, action, payload_json FROM identity_edit "
        "WHERE action IN ('merge', 'unmerge') ORDER BY id"
    ).fetchall():
        try:
            payload = json.loads(str(row["payload_json"]))
        except ValueError:
            continue
        if str(row["action"]) == "merge":
            sides = payload.get("sides") or []
            if len(sides) != 2:
                continue
            found = [person_holding(conn, side) for side in sides]
            if not all(found):
                stats["lost"].append({"ts": row["ts"], "sides": found})
                continue
            survivor, absorbed = found[0], found[1]
            if apply_merge(conn, survivor, absorbed):
                stats["merged"] += 1
            else:
                stats["kept"] += 1
        else:
            who = person_holding(conn, payload.get("anchors") or [])
            if who and detach(conn, who):
                stats["detached"] += 1
    conn.commit()
    return stats


def closest_photographed(conn: sqlite3.Connection, person_id: str) -> str:
    """Which half of a merged person was photographed closest.

    The clustering stores the face it chose for each grouping it found, and
    a merged person inherits the survivor's -- which is half of them. Both
    pairs the gallery turned up first split along the same line: one half
    always in sunglasses, and that half also the one shot from further away
    (56 pixels against 130, 43 against 118). So the card takes the face the
    clustering chose for whichever half the camera was nearest to.
    """
    group = merged_group(conn, person_id)
    if len(group) == 1:
        return group[0]
    widest, best = group[0], -1.0
    for pid in group:
        widths = sorted(
            float(r["w"])
            for r in conn.execute(
                """SELECT f.bbox_r - f.bbox_l AS w
                     FROM person_face pf JOIN face f ON f.face_id = pf.face_id
                    WHERE pf.person_id = ? AND f.bbox_l IS NOT NULL""",
                (pid,),
            )
        )
        if not widths:
            continue
        median = widths[len(widths) // 2]
        if median > best:
            widest, best = pid, median
    return widest


def group_rep_json(
    conn: sqlite3.Connection, person_id: str, own: Optional[str]
) -> Optional[str]:
    """The stored card face for a person, through any merge."""
    chosen = closest_photographed(conn, person_id)
    if chosen == person_id:
        return own
    row = conn.execute(
        """SELECT rep_json FROM person_event
            WHERE person_id = ? AND rep_json IS NOT NULL
            ORDER BY photo_count DESC LIMIT 1""",
        (chosen,),
    ).fetchone()
    return str(row["rep_json"]) if row and row["rep_json"] else own
