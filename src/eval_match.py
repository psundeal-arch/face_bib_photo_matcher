#!/usr/bin/env python3
"""Measure how well a face finds its own photos, using bibs as the answer key.

Mature systems learn from visitors pressing "that's me" / "that isn't". We
have something cheaper and already in the database: a number read under a
face. Two faces wearing the same number are the same runner; two faces
wearing different numbers are not. That makes a labelled set we can
regenerate at any time, at no human cost.

What it cannot do: an event with no numbers (a picnic) has no free ground
truth, so those are reported separately or not at all -- never averaged into
one score. And a number read is itself fallible, so the precision here is a
lower bound, not a certificate.

Nor do the scores compare across events. Boston scores 0.44 against its own
numbers and 0.60 once the answer key is filtered to numbers read often and
confidently -- most of that gap was noise in the key, not in the matching.
Confidence means different things in albums scanned in different eras, so a
filter that leaves 555 numbers in one event leaves 7 in another. Use this to
compare a change against no change, on one event, with the same settings on
both sides.

    python src/eval_match.py --event "Redmond Harvest Half 2026"
    python src/eval_match.py --event "..." --threshold 0.9 --out before.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gallery_db
from vector_store import VectorStore

DEFAULT_TOP_K = 20
DEFAULT_THRESHOLD = 1.0
DEFAULT_MIN_SUPPORT = 3
DEFAULT_MIN_CONFIDENCE = 0.5


def face_labels(
    conn: sqlite3.Connection, event_id: int, min_confidence: float
) -> Dict[int, Tuple[str, int]]:
    """Each face's number and vector row, where one was read under it.

    A face can carry more than one reading; the most confident wins, and a
    face whose best reading is weak is left unlabelled rather than guessed.
    """
    labels: Dict[int, Tuple[str, int]] = {}
    for row in conn.execute(
        """SELECT f.face_id, f.emb_row, fb.number, fb.confidence
             FROM face_bib fb
             JOIN face f  ON f.face_id = fb.face_id
             JOIN photo p ON p.photo_id = f.photo_id
             JOIN album a ON a.album_id = p.album_id
            WHERE a.event_id = ? AND a.scan_state = 'ready'
              AND p.unavailable_at IS NULL AND f.emb_row IS NOT NULL
            ORDER BY fb.confidence""",
        (event_id,),
    ):
        if float(row["confidence"] or 0.0) < min_confidence:
            continue
        # Ordered by confidence ascending, so the last write is the best one.
        labels[int(row["face_id"])] = (str(row["number"]), int(row["emb_row"]))
    return labels


def group_by_number(labels: Dict[int, Tuple[str, int]]) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {}
    for face_id, (number, _) in labels.items():
        groups.setdefault(number, []).append(face_id)
    return groups


def evaluate(
    conn: sqlite3.Connection,
    store: VectorStore,
    event_id: int,
    top_k: int,
    threshold: float,
    min_support: int,
    min_confidence: float,
    limit: int,
    queries_per_number: int,
) -> Dict[str, Any]:
    """Query with one face, ask what came back, score it against the numbers."""
    labels = face_labels(conn, event_id, min_confidence)
    groups = {n: f for n, f in group_by_number(labels).items() if len(f) >= min_support}
    rows_for_face = {face_id: row for face_id, (_, row) in labels.items()}
    face_of_row = {row: face_id for face_id, row in rows_for_face.items()}

    blocks = gallery_db.album_row_blocks(conn, event_id)
    search_rows = blocks if blocks is not None else [gallery_db.event_face_rows(conn, event_id)]
    floor = gallery_db.cosine_floor(threshold)

    det_scores = {
        int(r["face_id"]): float(r["det_score"] or 0.0)
        for r in conn.execute(
            """SELECT f.face_id, f.det_score FROM face f
                 JOIN photo p ON p.photo_id = f.photo_id
                 JOIN album a ON a.album_id = p.album_id
                WHERE a.event_id = ?""",
            (event_id,),
        )
    }

    results: List[Dict[str, Any]] = []
    for number in sorted(groups)[:limit]:
        members = sorted(groups[number], key=lambda fid: -det_scores.get(fid, 0.0))
        for query_face in members[:queries_per_number]:
            others = [f for f in members if f != query_face]
            if not others:
                continue
            query = store.read(rows_for_face[query_face])

            started = time.perf_counter()
            hits: List[Tuple[int, float]] = []
            for rows in search_rows:
                if rows is None:
                    continue
                hits.extend(
                    store.search_above(query, min_score=floor, rows=rows, limit=20000)
                )
            hits.sort(key=lambda h: -h[1])
            elapsed_ms = (time.perf_counter() - started) * 1000.0

            ranked = [face_of_row.get(row) for row, _ in hits if face_of_row.get(row) != query_face]
            top = [f for f in ranked if f is not None][:top_k]
            labelled_top = [f for f in top if f in labels]
            correct_top = [f for f in labelled_top if labels[f][0] == number]

            retrieved = {f for f in ranked if f is not None}
            found = len(retrieved & set(others))

            results.append(
                {
                    "number": number,
                    "query_face": query_face,
                    "positives": len(others),
                    "retrieved": len(retrieved),
                    "recall": found / len(others),
                    "top_k_labelled": len(labelled_top),
                    "top_k_correct": len(correct_top),
                    "precision_at_k": (
                        len(correct_top) / len(labelled_top) if labelled_top else None
                    ),
                    "first_hit_rank": next(
                        (i + 1 for i, f in enumerate(top) if f in others), None
                    ),
                    "search_ms": round(elapsed_ms, 3),
                }
            )

    precisions = [r["precision_at_k"] for r in results if r["precision_at_k"] is not None]
    recalls = [r["recall"] for r in results]
    ranks = [r["first_hit_rank"] for r in results if r["first_hit_rank"]]
    summary = {
        "queries": len(results),
        "numbers": len(groups),
        "labelled_faces": len(labels),
        f"precision_at_{top_k}": round(statistics.fmean(precisions), 4) if precisions else None,
        "recall": round(statistics.fmean(recalls), 4) if recalls else None,
        "recall_median": round(statistics.median(recalls), 4) if recalls else None,
        "found_in_first_place": (
            round(sum(1 for r in ranks if r == 1) / len(results), 4) if results else None
        ),
        "never_found_in_top_k": (
            round(sum(1 for r in results if not r["first_hit_rank"]) / len(results), 4)
            if results
            else None
        ),
        "search_ms_median": (
            round(statistics.median(r["search_ms"] for r in results), 3) if results else None
        ),
    }
    return {"summary": summary, "queries": results}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--event", required=True, help="event label, as the site shows it")
    ap.add_argument("--db", default="index.db")
    ap.add_argument("--vectors", default="embeddings.f32")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="L2 distance")
    ap.add_argument("--min-support", type=int, default=DEFAULT_MIN_SUPPORT,
                    help="how many faces must carry a number for it to be an answer key")
    ap.add_argument("--min-confidence", type=float, default=DEFAULT_MIN_CONFIDENCE)
    ap.add_argument("--limit", type=int, default=200, help="how many numbers to try")
    ap.add_argument("--queries-per-number", type=int, default=1)
    ap.add_argument("--out", default="", help="write the full report here")
    args = ap.parse_args(argv)

    db_path = Path(args.db)
    if not gallery_db.database_exists(db_path):
        print(f"no database at {db_path}")
        return 1
    conn = gallery_db.connect(db_path)
    event = gallery_db.event_by_label(conn, args.event)
    if event is None:
        print(f"no event labelled {args.event!r}")
        return 1
    if not gallery_db.event_has_bibs(conn, int(event["event_id"])):
        print(
            f"{args.event!r} reads no numbers, so it has no free answer key; "
            "judge it by hand instead of by this score"
        )
        return 1

    store = VectorStore(Path(args.vectors))
    report = evaluate(
        conn,
        store,
        int(event["event_id"]),
        top_k=args.top_k,
        threshold=args.threshold,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        limit=args.limit,
        queries_per_number=args.queries_per_number,
    )
    report["event"] = args.event
    report["params"] = {
        "top_k": args.top_k,
        "threshold": args.threshold,
        "min_support": args.min_support,
        "min_confidence": args.min_confidence,
        "limit": args.limit,
        "queries_per_number": args.queries_per_number,
    }
    report["model"] = store.meta()

    s = report["summary"]
    print(f"{args.event}: {s['queries']} queries over {s['numbers']} numbers "
          f"({s['labelled_faces']} faces carry one)")
    print(f"  precision@{args.top_k}      {s[f'precision_at_{args.top_k}']}  "
          f"(of the retrieved faces that carry a number)")
    print(f"  recall at {args.threshold:<4}       {s['recall']}  (median {s['recall_median']})")
    print(f"  right at rank 1      {s['found_in_first_place']}")
    print(f"  missed entirely      {s['never_found_in_top_k']}")
    print(f"  search              {s['search_ms_median']} ms median")

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"  written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
