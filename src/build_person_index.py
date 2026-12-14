#!/usr/bin/env python3
"""Cluster faces in an album report into distinct persons and write a persons index.

Reads a per-album report JSON (produced by shared_album_downloader.py) and groups
face embeddings into distinct people using DBSCAN on cosine distance. DBSCAN's
min_samples core-point rule avoids the single-link "chaining" that made the old
greedy face_id assignment explode into thousands of clusters.

Output: a sidecar file `<report_stem>.persons.json` next to the report.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.request import Request, urlopen

import numpy as np

from face_crops import FACE_CROP_THUMB, crop_for_face
from face_quality import MIN_SHARPNESS, is_sharp_enough
from photo_urls import photo_download_url, photo_preview_url, supports_face_crop

DEFAULT_DET_MIN = 0.6
# Below ~0.60 buffalo_l embeddings chain distinct people into one cluster
# (at 0.50 the Redmond album collapsed 1101 of 3005 photos into a single "person").
DEFAULT_COSINE_MIN = 0.65  # two faces are neighbors when cosine similarity >= this
DEFAULT_MIN_SAMPLES = 3
# Rejoining two clusters that share a bib: random cluster pairs sit at 0.02
# median similarity (0.26 at p99), same-bib pairs at 0.50, so 0.45 separates
# them with a ~0.15% chance of fusing unrelated people.
DEFAULT_BIB_MERGE_SIMILARITY = 0.45
DEFAULT_BIB_MERGE_SUPPORT = 2
# A number read for more than this share of people is a candidate for bib artwork
# (confirmed only if nobody owns it — see OWNED_BIB_CONCENTRATION). The floor keeps
# a small album from even considering its own bibs. It is 10, not 20: a running
# club's shirt logo reads "00" and shows up for ~17 people, under 20.
DEFAULT_BIB_STOPWORD_SHARE = 0.01
DEFAULT_BIB_STOPWORD_FLOOR = 10
# Share of a number's reads that must belong to its top claimant for it to be
# somebody's bib. Measured on Redmond: artwork and OCR noise land at 0.02-0.19
# (2026 at 0.02, 00 at 0.14), real numbers at 0.50-0.99 (200 at 0.75).
OWNED_BIB_CONCENTRATION = 0.35
# When one person reads a number in this many photos, it is theirs; anyone else
# who read it in at most STRAY_BIB_SUPPORT photos caught it from a neighbour's
# bib at the edge of their torso crop. After the wider crop, 58 of 73 shared
# numbers had exactly that shape.
OWNER_BIB_SUPPORT = 5
STRAY_BIB_SUPPORT = 2
# A face this narrow carries no usable identity: the embedding washes out and
# sits close to every other blurred face, so admitting them fused unrelated
# runners into a single 1257-photo "person" (median face width there: 29px).
# 40px is the floor where clusters still hold: the largest is ~118 photos and
# spot-checks as one runner, while 30px collapses into a 634-photo blend of
# different people. It covers 10109 photos against 7435 at 50px. Raise it if
# false merges reappear; check by cropping members at their stored bbox, since
# picking the highest-scoring face in a group photo shows the wrong person and
# makes clean clusters look blended.
DEFAULT_MIN_FACE_PX = 40
PREVIEW_SUFFIX = "=w800-h560-no"
DOWNLOAD_SUFFIX = "=d"
# Detection sample width for locating a face box; bbox is stored as fractions so
# the resolution used here does not affect the final crop.
FACE_CROP_SAMPLE_WIDTH = 1600
FACE_CROP_MATCH_MIN = 0.35  # min cosine to accept the detected face as this person


def _preview_url(source_url: str) -> str:
    return photo_preview_url(source_url)


def _download_url(source_url: str) -> str:
    return photo_download_url(source_url)


def collect_faces(
    report: Dict[str, Any],
    det_min: float,
    min_face_px: int = DEFAULT_MIN_FACE_PX,
    bib_pattern: Optional[str] = None,
    division_rules: Optional[List[Tuple[str, str]]] = None,
) -> List[Dict[str, Any]]:
    """Flatten report images into face records that pass the quality filter.

    det_score says "this is a face", not "this face is identifiable"; the size
    check is what keeps unrecognisable faces out (see DEFAULT_MIN_FACE_PX).
    Reports without stored bboxes skip the size check.

    `bib_pattern` (a full-match regex) keeps only readings in the race's bib
    format — e.g. ``[A-Z]\\d{2}`` for a relay numbered A04, E02. Filtering here,
    where reads enter the index, keeps voting, bib merging and the artwork and
    ownership rules all working from the same readings.
    """
    bib_re = re.compile(bib_pattern) if bib_pattern else None
    faces: List[Dict[str, Any]] = []
    images = report.get("images", [])
    if not isinstance(images, list):
        return faces

    for image in images:
        if not isinstance(image, dict) or image.get("status") != "ok":
            continue
        source_url = image.get("source_url")
        if not isinstance(source_url, str) or not source_url.strip():
            continue
        image_name = image.get("file_name") or "unknown.jpg"
        image_bibs = image.get("bib_numbers", [])
        image_bibs = image_bibs if isinstance(image_bibs, list) else []
        image_w = image.get("width")
        image_h = image.get("height")

        for face in image.get("faces", []):
            if not isinstance(face, dict):
                continue
            emb = face.get("embedding")
            det_score = face.get("det_score")
            if not isinstance(emb, list) or not emb:
                continue
            if not isinstance(det_score, (int, float)) or float(det_score) < det_min:
                continue
            bbox = face.get("bbox")
            if bbox and min_face_px > 0 and (float(bbox[2]) - float(bbox[0])) < min_face_px:
                continue
            near_bibs = face.get("bib_numbers_near_face", [])
            if not isinstance(near_bibs, list):
                near_bibs = []
            if bib_re is not None:
                fitted = []
                for item in near_bibs:
                    if not isinstance(item, dict):
                        continue
                    number = _fit_bib_format(str(item.get("number", "")), bib_re)
                    if number:
                        fitted.append(item if number == item.get("number") else {**item, "number": number})
                near_bibs = fitted
            if division_rules:
                mapped = []
                for item in near_bibs:
                    if not isinstance(item, dict):
                        continue
                    label = str(item.get("label") or "").upper()
                    division = next((name for keyword, name in division_rules if keyword in label), None)
                    mapped.append({**item, "division": division} if division else item)
                near_bibs = mapped
            faces.append(
                {
                    "embedding": np.asarray(emb, dtype=np.float32),
                    "det_score": float(det_score),
                    "source_url": source_url.strip(),
                    "image_name": str(image_name),
                    "image_bibs": image_bibs,
                    # Numbers OCR'd from the torso crop directly under THIS face.
                    "near_bibs": near_bibs,
                    # Absent in reports scanned before bbox was persisted; the
                    # crop pass falls back to re-detecting when these are None.
                    "bbox": bbox,
                    "image_width": image_w,
                    "image_height": image_h,
                    # Seeds a stable person_id (see build_persons).
                    "face_hash": face.get("face_hash"),
                }
            )
    return faces


def _vote_division(member_faces: List[Dict[str, Any]], number: Optional[str]) -> Optional[str]:
    """The division most often printed under this person's own bib number."""
    if not number:
        return None
    counts = Counter(
        item["division"]
        for face in member_faces
        for item in face.get("near_bibs", [])
        if isinstance(item, dict) and str(item.get("number")) == number and item.get("division")
    )
    return counts.most_common(1)[0][0] if counts else None


def _divisions_differ(a: Optional[str], b: Optional[str]) -> bool:
    """Two claimants of one number are different runners when both divisions are
    known and not the same — the relay reuses team letters across divisions."""
    return bool(a and b and a != b)


def _vote_bib(
    member_faces: List[Dict[str, Any]], ignore: Optional[set] = None
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Pick a person's bib by voting the per-face torso-crop reads across photos.

    Ranks by number of distinct photos the number was read under this person's
    face (support), then by summed OCR confidence. Returns (best, candidates).
    A bib confirmed in >=2 photos is far more reliable than a single read.
    """
    score: Dict[str, float] = {}
    photos: Dict[str, set] = {}
    for face in member_faces:
        for item in face.get("near_bibs", []):
            if not isinstance(item, dict) or item.get("number") is None:
                continue
            number = str(item["number"])
            if ignore and number in ignore:
                continue
            try:
                conf = float(item.get("confidence", 0) or 0)
            except Exception:
                conf = 0.0
            score[number] = score.get(number, 0.0) + conf
            photos.setdefault(number, set()).add(face["source_url"])
    if not score:
        return None, []
    ranked = sorted(score, key=lambda n: (len(photos[n]), score[n]), reverse=True)
    candidates = [
        {
            "number": n,
            "support": len(photos[n]),
            "confidence": round(score[n] / max(1, len(photos[n])), 2),
        }
        for n in ranked[:3]
    ]
    return candidates[0], candidates


def dbscan_cosine(
    embeddings: np.ndarray,
    cosine_min: float,
    min_samples: int,
    chunk_size: int = 1024,
) -> np.ndarray:
    """DBSCAN over unit-normalized embeddings using cosine similarity.

    Returns an int label array; -1 marks noise. Neighbor queries are chunked so
    the full N*N similarity matrix is never materialized at once.
    """
    n = int(embeddings.shape[0])
    labels = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return labels

    norm = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)

    neighbors: List[np.ndarray] = [np.empty(0, dtype=np.int64)] * n
    is_core = np.zeros(n, dtype=bool)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        sims = norm[start:end] @ norm.T  # (chunk, n)
        adj = sims >= cosine_min
        for row in range(end - start):
            idx = np.flatnonzero(adj[row])
            i = start + row
            neighbors[i] = idx
            if idx.size >= min_samples:
                is_core[i] = True

    cluster_id = 0
    for i in range(n):
        if labels[i] != -1 or not is_core[i]:
            continue
        labels[i] = cluster_id
        stack = [i]
        while stack:
            u = stack.pop()
            for v in neighbors[u]:
                if labels[v] == -1:
                    labels[v] = cluster_id
                    if is_core[v]:
                        stack.append(v)
        cluster_id += 1
    return labels


def merge_clusters_by_bib(
    faces: List[Dict[str, Any]],
    labels: np.ndarray,
    embeddings: np.ndarray,
    min_similarity: float = DEFAULT_BIB_MERGE_SIMILARITY,
    min_support: int = DEFAULT_BIB_MERGE_SUPPORT,
) -> Tuple[np.ndarray, int]:
    """Rejoin clusters that a pose or lighting change split apart.

    DBSCAN groups on appearance alone, so one runner shot from the front and
    from the side can end up as two people who each vote the same bib. Merging
    on a shared bib alone would fuse genuinely different people whenever a
    number is misread or an OCR crop catches a neighbour's bib, so the bib only
    lowers the face bar to `min_similarity` rather than removing it, and both
    sides must have read the number in `min_support` distinct photos.

    Returns (labels, merges_applied); `labels` is a relabelled copy.
    """
    if labels.size == 0:
        return labels, 0

    norm = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
    members: Dict[int, List[int]] = {}
    for i, label in enumerate(labels):
        if label >= 0:
            members.setdefault(int(label), []).append(i)

    # Text printed on every bib would otherwise be evidence that two strangers
    # are the same runner.
    ignored = printed_on_every_bib(faces, members)

    centroids: Dict[int, np.ndarray] = {}
    voted: Dict[int, Tuple[str, int]] = {}
    division_of: Dict[int, Optional[str]] = {}
    for cid, idx in members.items():
        centroid = norm[idx].mean(axis=0)
        centroids[cid] = centroid / (np.linalg.norm(centroid) + 1e-12)
        best, _ = _vote_bib([faces[i] for i in idx], ignore=ignored)
        if best and int(best["support"]) >= min_support:
            voted[cid] = (str(best["number"]), int(best["support"]))
            division_of[cid] = _vote_division([faces[i] for i in idx], str(best["number"]))

    by_number: Dict[str, List[int]] = {}
    for cid, (number, _support) in voted.items():
        by_number.setdefault(number, []).append(cid)

    parent: Dict[int, int] = {cid: cid for cid in members}

    def find(cid: int) -> int:
        while parent[cid] != cid:
            parent[cid] = parent[parent[cid]]
            cid = parent[cid]
        return cid

    merges = 0
    for number, cids in by_number.items():
        if len(cids) < 2:
            continue
        for a_pos in range(len(cids)):
            for b_pos in range(a_pos + 1, len(cids)):
                a, b = cids[a_pos], cids[b_pos]
                ra, rb = find(a), find(b)
                if ra == rb:
                    continue
                if float(centroids[a] @ centroids[b]) < min_similarity:
                    continue
                if _divisions_differ(division_of.get(a), division_of.get(b)):
                    continue
                parent[rb] = ra
                merges += 1

    if not merges:
        return labels, 0

    out = labels.copy()
    for i, label in enumerate(labels):
        if label >= 0:
            out[i] = find(int(label))
    return out, merges


def _top_bibs(bib_lists: Iterable[List[Any]], limit: int = 3) -> List[Dict[str, Any]]:
    best: Dict[str, float] = {}
    for bibs in bib_lists:
        for item in bibs:
            if not isinstance(item, dict):
                continue
            number = item.get("number")
            conf = item.get("confidence", 0)
            if number is None:
                continue
            try:
                conf_f = float(conf)
            except Exception:
                conf_f = 0.0
            key = str(number)
            if conf_f > best.get(key, -1.0):
                best[key] = conf_f
    ranked = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{"number": n, "confidence": round(c, 2)} for n, c in ranked[:limit]]


def printed_on_every_bib(
    faces: List[Dict[str, Any]],
    clusters: Dict[int, List[int]],
    max_share: float = DEFAULT_BIB_STOPWORD_SHARE,
    floor: int = DEFAULT_BIB_STOPWORD_FLOOR,
) -> set:
    """Numbers that are part of the bib artwork rather than anyone's identity.

    Race bibs carry printed text — "Labor Day 2026" on the Redmond bibs — which
    OCR reads just like the number. A real bib belongs to one runner (a handful
    at most, if clustering split them), while printed text turns up under
    everybody: 2026 appeared for 427 of 1616 people, 2025 for 164, against 15
    for the next number down. Rather than blocklisting years by hand, drop
    whatever shows up across an implausible share of people.
    """
    seen_by = Counter()
    for members in clusters.values():
        numbers = {
            str(item["number"])
            for i in members
            for item in faces[i].get("near_bibs", [])
            if isinstance(item, dict) and item.get("number") is not None
        }
        seen_by.update(numbers)

    limit = max(floor, int(len(clusters) * max_share))
    spread = {number for number, count in seen_by.items() if count >= limit}
    if not spread:
        return set()

    # Being read widely is not enough — #200 turned up in 21 clusters, and
    # blocklisting it on spread alone deleted a real runner's number. What
    # separates artwork is having no owner: printed text is read once or twice
    # under everybody, so no single person holds much of it, while a real bib is
    # concentrated in the photos of the one runner wearing it.
    # Per candidate number, how many photos each cluster read it in.
    support: Dict[str, List[int]] = {n: [] for n in spread}
    for members in clusters.values():
        photos_for: Dict[str, set] = {}
        for i in members:
            url = faces[i]["source_url"]
            for item in faces[i].get("near_bibs", []):
                if not isinstance(item, dict):
                    continue
                number = str(item.get("number"))
                if number in spread:
                    photos_for.setdefault(number, set()).add(url)
        for number, urls in photos_for.items():
            support[number].append(len(urls))

    owned = {
        number
        for number, counts in support.items()
        if counts and max(counts) / sum(counts) >= OWNED_BIB_CONCENTRATION
    }
    return spread - owned


def give_bibs_to_owners(
    persons: List[Dict[str, Any]], faces: List[Dict[str, Any]], ignored: set
) -> int:
    """Take a number away from people who only caught it off a neighbour.

    A torso crop wide enough not to clip a bib also reaches the runner alongside,
    so a well-photographed runner's number turns up once or twice under the
    people near them. Those people fall back to their own next candidate, or to
    no bib. Returns how many people lost a number.
    """
    changed = 0
    for _ in range(5):  # a fallback can itself be someone else's number
        claims: Dict[str, List[Tuple[int, int]]] = {}
        for k, person in enumerate(persons):
            bib = person.get("bib")
            if bib:
                claims.setdefault(str(bib["number"]), []).append((int(bib["support"]), k))
        moved = 0
        for number, claimants in claims.items():
            if len(claimants) < 2:
                continue
            top, top_k = max(claimants)
            if top < OWNER_BIB_SUPPORT:
                continue
            for support, k in claimants:
                if support == top or support > STRAY_BIB_SUPPORT:
                    continue
                if _divisions_differ(persons[k].get("division"), persons[top_k].get("division")):
                    continue
                person = persons[k]
                person["_lost"].add(number)
                best, candidates = _vote_bib(
                    [faces[i] for i in person["_members"]], ignore=ignored | person["_lost"]
                )
                person["bib"], person["bib_candidates"] = best, candidates
                person["division"] = _vote_division(
                    [faces[i] for i in person["_members"]], best["number"] if best else None
                )
                moved += 1
        changed += moved
        if not moved:
            break
    return changed


# How alike a weak face must be to a person before it is hung on them. Within
# one real person, members sit at 0.75 from their own centre on the median and
# 0.55 at the 5th percentile (measured on the gala); between different people,
# only 2% of pairs of centres reach 0.70. A weak face has a degraded vector, so
# it will sit lower than a good one even against its rightful owner -- 0.55
# therefore leaves some faces unattached rather than hanging them on a
# stranger, which is the bias we want: a face nobody claims is still indexed
# and still found by a search.
DEFAULT_ATTACH_MIN = 0.55


def load_sharpness(db_path: Path) -> Dict[Tuple[str, str], float]:
    """What has been measured about each face, keyed the way a report is.

    The measure lives in the index, because it needs the photograph; the
    clustering reads a report. This is the join between them.
    """
    import sqlite3

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            """SELECT p.source_url, f.face_hash, f.sharpness
                 FROM face f JOIN photo p ON p.photo_id = f.photo_id
                WHERE f.sharpness IS NOT NULL"""
        ).fetchall()
    finally:
        conn.close()
    return {(str(url), str(h)): float(s) for url, h, s in rows}


def cluster_with_quality_gate(
    faces: List[Dict[str, Any]],
    embeddings: np.ndarray,
    cosine_min: float,
    min_samples: int,
    sharpness: Dict[Tuple[str, str], float],
    min_sharpness: float,
    attach_min: float = DEFAULT_ATTACH_MIN,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Cluster on the faces worth clustering, then hang the rest on.

    Only faces that hold enough detail may start or join a cluster. A face
    with no detail is not a face of nobody -- it is a face we cannot read,
    and letting it cluster does damage twice over: weak vectors resemble each
    other, so they gather into one "person" who is nobody and pull a real
    person in; and the ones that do not, settle into hundreds of two-face
    people who can never be joined to their owner.

    What they may still do is join a person they clearly belong to, at a
    threshold far stricter than clustering uses. Anything that clears neither
    bar stays out of the gallery -- but stays in the index, where a search
    can still find it.
    """
    strong = np.array(
        [
            is_sharp_enough(
                sharpness.get((f["source_url"], f.get("face_hash") or "")), min_sharpness
            )
            for f in faces
        ],
        dtype=bool,
    )
    stats = {
        "faces": len(faces),
        "strong": int(strong.sum()),
        "weak": int((~strong).sum()),
        "attached": 0,
        "left_out": 0,
    }
    labels = np.full(len(faces), -1, dtype=np.int64)
    if not strong.any():
        return labels, stats

    strong_idx = np.flatnonzero(strong)
    labels[strong_idx] = dbscan_cosine(
        embeddings[strong_idx], cosine_min=cosine_min, min_samples=min_samples
    )

    weak_idx = np.flatnonzero(~strong)
    if weak_idx.size == 0:
        return labels, stats

    # One centre per cluster, then every weak face against every centre.
    centres: Dict[int, np.ndarray] = {}
    for label in set(int(v) for v in labels[strong_idx] if v >= 0):
        members = strong_idx[labels[strong_idx] == label]
        centre = embeddings[members].mean(axis=0)
        norm = float(np.linalg.norm(centre))
        if norm > 0:
            centres[label] = centre / norm
    if not centres:
        stats["left_out"] = int(weak_idx.size)
        return labels, stats

    order = sorted(centres)
    C = np.vstack([centres[label] for label in order])
    W = embeddings[weak_idx]
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    W = W / np.where(norms > 0, norms, 1.0)
    sims = W @ C.T
    best = sims.argmax(axis=1)
    for row, face_idx in enumerate(weak_idx):
        if float(sims[row, best[row]]) >= attach_min:
            labels[face_idx] = order[int(best[row])]
            stats["attached"] += 1
        else:
            stats["left_out"] += 1
    return labels, stats


def build_persons(
    faces: List[Dict[str, Any]],
    labels: np.ndarray,
) -> List[Dict[str, Any]]:
    clusters: Dict[int, List[int]] = {}
    for face_idx, label in enumerate(labels):
        label_int = int(label)
        if label_int < 0:
            continue
        clusters.setdefault(label_int, []).append(face_idx)

    ignored_bibs = printed_on_every_bib(faces, clusters)
    if ignored_bibs:
        print(f"  ignoring bib artwork: {sorted(ignored_bibs)}", flush=True)

    persons: List[Dict[str, Any]] = []
    for members in clusters.values():
        # Representative = highest detection score in the cluster.
        rep_idx = max(members, key=lambda i: faces[i]["det_score"])
        rep = faces[rep_idx]
        best_bib, bib_candidates = _vote_bib(
            [faces[i] for i in members], ignore=ignored_bibs
        )
        division = _vote_division([faces[i] for i in members], best_bib["number"] if best_bib else None)

        photos_by_url: Dict[str, Dict[str, Any]] = {}
        for i in members:
            face = faces[i]
            url = face["source_url"]
            entry = photos_by_url.get(url)
            if entry is None:
                photos_by_url[url] = {
                    "image_name": face["image_name"],
                    "source_url": url,
                    "preview_url": _preview_url(url),
                    "download_url": _download_url(url),
                    # Which face in this photo is this person's. The sidecar used
                    # to say only that they appear in it, which is not enough to
                    # link a person to a face row in the database.
                    "face_hashes": [face.get("face_hash")],
                    "_best_det": face["det_score"],
                }
            else:
                entry["_best_det"] = max(entry["_best_det"], face["det_score"])
                entry["face_hashes"].append(face.get("face_hash"))

        photos = sorted(photos_by_url.values(), key=lambda p: str(p["image_name"]))
        for p in photos:
            p.pop("_best_det", None)
            p["face_hashes"] = sorted(h for h in p["face_hashes"] if h)

        persons.append(
            {
                "face_count": len(members),
                "photo_count": len(photos),
                "representative": {
                    "image_name": rep["image_name"],
                    "source_url": rep["source_url"],
                    "preview_url": _preview_url(rep["source_url"]),
                    "download_url": _download_url(rep["source_url"]),
                    "det_score": round(rep["det_score"], 4),
                },
                # Legacy: every number seen anywhere in this person's photos (noisy).
                "bib_numbers": _top_bibs((faces[i]["image_bibs"] for i in members)),
                # Voted: the number read under THIS person's own face across photos.
                "bib": best_bib,
                "bib_candidates": bib_candidates,
                # From the text under the bib, mapped by the race's divisions.json.
                "division": division,
                "photos": photos,
                # Transient: index of the representative face, used by the optional
                # face-crop pass. Removed before serialization.
                "_rep_face_index": rep_idx,
                # Transient: used to re-vote a person who loses a stray number.
                "_members": members,
                "_lost": set(),
            }
        )

    stripped = give_bibs_to_owners(persons, faces, ignored_bibs)
    if stripped:
        print(f"  bibs returned to their owners: {stripped}", flush=True)
    for person in persons:
        person.pop("_members", None)
        person.pop("_lost", None)

    # Most-photographed people first.
    persons.sort(key=lambda p: (-p["photo_count"], -p["face_count"]))
    # The id is derived from the representative face, NOT from rank: adding an
    # album reshuffles ranks, and a rank-based id would invalidate every saved
    # favorite and share link on each rebuild.
    for person in persons:
        rep = faces[person["_rep_face_index"]]
        seed = rep.get("face_hash") or f"{rep['source_url']}|{rep.get('bbox')}"
        person["person_id"] = "p" + hashlib.sha1(str(seed).encode("utf-8")).hexdigest()[:12]
    # Move person_id to the front for readability.
    return [
        {"person_id": p.pop("person_id"), **p} for p in persons
    ]


def _download_bytes(url: str, timeout: int = 60) -> bytes:
    # A Drive photo is served by our own route, which is a path and not
    # something urlopen can fetch. Ask Drive directly instead -- otherwise
    # this raised, the caller swallowed it, and the person got no face.
    if not url.startswith(("http://", "https://")):
        from photo_urls import drive_file_id

        file_id = drive_file_id(url) or _drive_id_from_route(url)
        if file_id:
            import drive_source

            return drive_source.default_client().download(file_id)
    req = Request(url, headers={"User-Agent": "face-bib-photo-matcher/1.0"})
    with urlopen(req, timeout=timeout) as resp:  # nosec B310
        return bytes(resp.read())


def _drive_id_from_route(url: str) -> str:
    """The file id out of our own /photo?id=... route."""
    from urllib.parse import parse_qs, urlparse

    try:
        return (parse_qs(urlparse(url).query).get("id") or [""])[0].strip()
    except Exception:
        return ""


def _store_face_crop(
    person: Dict[str, Any],
    source_url: str,
    l: float,
    t: float,
    r: float,
    b: float,
    w: float,
    h: float,
) -> None:
    """Record the face-only thumbnail for a person from a face box in image pixels."""
    person["representative"].update(
        crop_for_face(source_url, photo_download_url(source_url), l, t, r, b, w, h)
    )


def compute_face_crops(
    persons: List[Dict[str, Any]],
    faces: List[Dict[str, Any]],
    provider_mode: str = "auto",
    det_size: int = 640,
) -> Tuple[int, int]:
    """Store each person's face-only thumbnail (no local cropping).

    Uses the bbox the scan recorded for the representative face. Reports scanned
    before bbox was persisted fall back to re-downloading that photo and
    re-detecting, picking the face whose embedding matches the person so a group
    photo yields this person rather than the largest/nearest face.

    Returns (resolved, attempted).
    """
    import cv2  # local import: only needed for the optional crop pass

    face_app = None  # built lazily; unneeded when every bbox comes from the report

    resolved = 0
    attempted = 0
    for person in persons:
        rep_idx = person.get("_rep_face_index")
        if rep_idx is None:
            continue
        source_url = person["representative"]["source_url"]
        attempted += 1

        rep = faces[rep_idx]
        stored_box = rep.get("bbox")
        stored_w, stored_h = rep.get("image_width"), rep.get("image_height")
        if stored_box and stored_w and stored_h:
            l, t, r, b = [float(v) for v in stored_box[:4]]
            _store_face_crop(person, source_url, l, t, r, b, float(stored_w), float(stored_h))
            resolved += 1
            continue

        ref = rep["embedding"].astype(np.float32)
        ref = ref / (np.linalg.norm(ref) + 1e-12)
        try:
            if face_app is None:
                from face_scanner import create_insightface_app

                face_app = create_insightface_app(det_size=det_size, provider_mode=provider_mode)
            # Google can transform via URL; other hosts serve a fixed image.
            if supports_face_crop(source_url):
                det_url = f"{source_url}=w{FACE_CROP_SAMPLE_WIDTH}"
            else:
                det_url = photo_download_url(source_url)  # e.g. RunSignup large_v3
            data = _download_bytes(det_url)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            detected = face_app.get(img)
            if not detected:
                continue
            best_face = None
            best_cos = -1.0
            for det in detected:
                emb = getattr(det, "normed_embedding", None)
                if emb is None:
                    emb = getattr(det, "embedding", None)
                if emb is None:
                    continue
                emb = np.asarray(emb, np.float32)
                emb = emb / (np.linalg.norm(emb) + 1e-12)
                cos = float(np.dot(ref, emb))
                if cos > best_cos:
                    best_cos = cos
                    best_face = det
            if best_face is None or best_cos < FACE_CROP_MATCH_MIN:
                continue
            l, t, r, b = [float(v) for v in np.asarray(best_face.bbox, np.float32)[:4]]
            _store_face_crop(person, source_url, l, t, r, b, float(w), float(h))
            resolved += 1
        except Exception:
            continue
    return resolved, attempted


def build_person_index(
    report_path: Path,
    det_min: float,
    cosine_min: float,
    min_samples: int,
    face_crops: bool = False,
    provider_mode: str = "auto",
    bib_merge: bool = True,
    min_face_px: int = DEFAULT_MIN_FACE_PX,
    bib_pattern: Optional[str] = None,
    division_rules: Optional[List[Tuple[str, str]]] = None,
    sharpness: Optional[Dict[Tuple[str, str], float]] = None,
    min_sharpness: float = MIN_SHARPNESS,
    attach_min: float = DEFAULT_ATTACH_MIN,
) -> Dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    faces = collect_faces(report, det_min=det_min, min_face_px=min_face_px, bib_pattern=bib_pattern, division_rules=division_rules)

    bib_merges = 0
    gate: Dict[str, int] = {}
    if faces:
        embeddings = np.vstack([f["embedding"] for f in faces])
        if sharpness:
            labels, gate = cluster_with_quality_gate(
                faces, embeddings, cosine_min=cosine_min, min_samples=min_samples,
                sharpness=sharpness, min_sharpness=min_sharpness, attach_min=attach_min,
            )
            print(
                f"  quality gate: {gate['strong']} faces clear enough to cluster, "
                f"{gate['weak']} too weak -- {gate['attached']} of those hung on "
                f"a person, {gate['left_out']} left out",
                flush=True,
            )
        else:
            labels = dbscan_cosine(embeddings, cosine_min=cosine_min, min_samples=min_samples)
        if bib_merge:
            labels, bib_merges = merge_clusters_by_bib(faces, labels, embeddings)
    else:
        labels = np.empty(0, dtype=np.int64)

    persons = build_persons(faces, labels)
    clustered = int((labels >= 0).sum()) if labels.size else 0
    noise = int((labels < 0).sum()) if labels.size else 0

    crops_resolved = 0
    if face_crops and persons:
        crops_resolved, crops_attempted = compute_face_crops(persons, faces, provider_mode=provider_mode)
        print(f"  face crops: {crops_resolved}/{crops_attempted} resolved")

    # Drop transient fields before serialization.
    for person in persons:
        person.pop("_rep_face_index", None)

    album = report.get("album", {}) if isinstance(report.get("album"), dict) else {}
    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_report": report_path.name,
        "album_title": album.get("album_title"),
        "album_url": album.get("album_url"),
        "params": {
            "det_min": det_min,
            "cosine_min": cosine_min,
            "min_samples": min_samples,
            "method": "dbscan_cosine",
            "face_crops": bool(face_crops),
            "bib_merge": bool(bib_merge),
            "min_face_px": min_face_px,
            "bib_pattern": bib_pattern,
            "division_rules": division_rules,
            "min_sharpness": min_sharpness if sharpness else None,
            "attach_min": attach_min if sharpness else None,
        },
        "quality_gate": gate or None,
        "person_count": len(persons),
        "faces_considered": len(faces),
        "faces_clustered": clustered,
        "faces_noise": noise,
        "face_crops_resolved": crops_resolved,
        "bib_merges": bib_merges,
        "persons": persons,
    }


def build_merged_index(
    report_files: List[Path],
    det_min: float,
    cosine_min: float,
    min_samples: int,
    face_crops: bool = False,
    provider_mode: str = "auto",
    bib_merge: bool = True,
    min_face_px: int = DEFAULT_MIN_FACE_PX,
    bib_pattern: Optional[str] = None,
    division_rules: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """Cluster every report together so one person spans albums.

    Per-report clustering makes the same runner a separate person at each
    photo location. Pooling the faces first gives one card carrying their whole
    course. Reports are read one at a time and released, since holding several
    200MB+ reports at once would dwarf the face records we keep.
    """
    faces: List[Dict[str, Any]] = []
    sources: List[Dict[str, Any]] = []
    for report_path in report_files:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        found = collect_faces(report, det_min=det_min, min_face_px=min_face_px, bib_pattern=bib_pattern, division_rules=division_rules)
        faces.extend(found)
        album = report.get("album", {}) if isinstance(report.get("album"), dict) else {}
        sources.append(
            {
                "report": report_path.name,
                "album_title": album.get("album_title"),
                "album_url": album.get("album_url"),
                "faces": len(found),
            }
        )
        del report
        print(f"  {report_path.name}: {len(found)} faces", flush=True)

    bib_merges = 0
    if faces:
        embeddings = np.vstack([f["embedding"] for f in faces])
        print(f"  clustering {len(faces)} faces…", flush=True)
        labels = dbscan_cosine(embeddings, cosine_min=cosine_min, min_samples=min_samples)
        if bib_merge:
            labels, bib_merges = merge_clusters_by_bib(faces, labels, embeddings)
            print(f"  bib merges: {bib_merges}", flush=True)
    else:
        labels = np.empty(0, dtype=np.int64)

    persons = build_persons(faces, labels)
    clustered = int((labels >= 0).sum()) if labels.size else 0
    noise = int((labels < 0).sum()) if labels.size else 0

    crops_resolved = 0
    if face_crops and persons:
        crops_resolved, crops_attempted = compute_face_crops(persons, faces, provider_mode=provider_mode)
        print(f"  face crops: {crops_resolved}/{crops_attempted} resolved")

    for person in persons:
        person.pop("_rep_face_index", None)

    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "merged_from": sources,
        "album_title": None,
        "album_url": None,
        "params": {
            "det_min": det_min,
            "cosine_min": cosine_min,
            "min_samples": min_samples,
            "method": "dbscan_cosine",
            "face_crops": bool(face_crops),
            "bib_merge": bool(bib_merge),
            "min_face_px": min_face_px,
            "bib_pattern": bib_pattern,
            "division_rules": division_rules,
            "merged": True,
        },
        "person_count": len(persons),
        "faces_considered": len(faces),
        "faces_clustered": clustered,
        "faces_noise": noise,
        "face_crops_resolved": crops_resolved,
        "bib_merges": bib_merges,
        "persons": persons,
    }


BIB_PATTERN_FILE = "bib_pattern.txt"
DIVISIONS_FILE = "divisions.txt"


def race_divisions(report_files: List[Path]) -> Optional[List[Tuple[str, str]]]:
    """A race's division keywords, kept beside its reports like bib_pattern.txt.

    One rule per line, ``KEYWORD = Division``, matched in order against the text
    printed under the bib — so "MIX = Open Mix" must come before "OPEN = Open",
    or OPEN-MIX would be taken for Open. Not a .json file: every tool that lists
    a race's reports globs *.json.
    """
    for directory in dict.fromkeys(p.parent for p in report_files):
        candidate = directory / DIVISIONS_FILE
        if not candidate.is_file():
            continue
        rules = []
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            keyword, sep, name = line.partition("=")
            if not sep or not keyword.strip() or not name.strip():
                raise ValueError(f"{candidate}: expected 'KEYWORD = Division', got {line!r}")
            rules.append((keyword.strip().upper(), name.strip()))
        return rules or None
    return None


# Leading characters OCR reads as a look-alike digit. Only the confusion that has
# actually occurred: team I's bibs (I06) read as "106". Deliberately not 2->Z
# and the like — "202" is usually a scrap of a printed year, not bib Z02.
LEADING_LOOKALIKES = {"1": "I"}


def _fit_bib_format(number: str, bib_re: "re.Pattern[str]") -> Optional[str]:
    """The reading as the race's bib format, correcting a look-alike first character."""
    if bib_re.fullmatch(number):
        return number
    letter = LEADING_LOOKALIKES.get(number[:1])
    if letter and bib_re.fullmatch(letter + number[1:]):
        return letter + number[1:]
    return None


def race_bib_pattern(report_files: List[Path]) -> Optional[str]:
    """A race's bib format, kept beside its reports so every rebuild applies it.

    Passing --bib-pattern by hand is easy to forget on a later rebuild, and the
    index would quietly fall back to accepting any number.
    """
    for directory in dict.fromkeys(p.parent for p in report_files):
        candidate = directory / BIB_PATTERN_FILE
        if candidate.is_file():
            pattern = candidate.read_text(encoding="utf-8").strip()
            if pattern:
                re.compile(pattern)  # fail loudly on a typo rather than filter nothing
                return pattern
    return None


def persons_sidecar_path(report_path: Path) -> Path:
    return report_path.with_suffix(".persons.json")


def run(
    paths: List[Path],
    det_min: float,
    cosine_min: float,
    min_samples: int,
    face_crops: bool = False,
    provider_mode: str = "auto",
    merge_out: Optional[Path] = None,
    bib_merge: bool = True,
    min_face_px: int = DEFAULT_MIN_FACE_PX,
    bib_pattern: Optional[str] = None,
    sharpness_db: Optional[Path] = None,
    min_sharpness: float = MIN_SHARPNESS,
    attach_min: float = DEFAULT_ATTACH_MIN,
) -> int:
    sharpness: Dict[Tuple[str, str], float] = {}
    if sharpness_db is not None:
        sharpness = load_sharpness(sharpness_db)
        print(f"  {len(sharpness)} faces have been measured for detail", flush=True)
    report_files: List[Path] = []
    for path in paths:
        if path.is_dir():
            report_files.extend(
                sorted(p for p in path.glob("*.json") if not p.name.endswith((".persons.json", ".urls.json")))
            )
        elif path.is_file():
            report_files.append(path)
        else:
            print(f"WARN: not found: {path}")

    if not report_files:
        print("No report files to process.")
        return 2

    if bib_pattern is None:
        bib_pattern = race_bib_pattern(report_files)
    if bib_pattern:
        print(f"  bib format: {bib_pattern}", flush=True)
    division_rules = race_divisions(report_files)
    if division_rules:
        print(f"  divisions: {sorted({name for _, name in division_rules})}", flush=True)

    if merge_out is not None:
        index = build_merged_index(
            report_files,
            det_min=det_min,
            cosine_min=cosine_min,
            min_samples=min_samples,
            face_crops=face_crops,
            provider_mode=provider_mode,
            bib_merge=bib_merge,
            min_face_px=min_face_px,
            bib_pattern=bib_pattern,
            division_rules=division_rules,
            sharpness=sharpness,
            min_sharpness=min_sharpness,
            attach_min=attach_min,
        )
        merge_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = merge_out.with_suffix(".tmp")
        tmp.write_text(json.dumps(index, indent=2), encoding="utf-8")
        tmp.replace(merge_out)  # the site may be reading the old one
        print(
            f"merged {len(report_files)} reports: {index['person_count']} persons "
            f"({index['faces_clustered']} faces clustered, {index['faces_noise']} noise) "
            f"-> {merge_out}"
        )
        return 0

    for report_path in report_files:
        try:
            index = build_person_index(
                report_path,
                det_min=det_min,
                cosine_min=cosine_min,
                min_samples=min_samples,
                face_crops=face_crops,
                provider_mode=provider_mode,
                bib_merge=bib_merge,
                min_face_px=min_face_px,
                bib_pattern=bib_pattern,
                division_rules=division_rules,
                sharpness=sharpness,
                min_sharpness=min_sharpness,
                attach_min=attach_min,
            )
        except Exception as exc:
            print(f"ERROR: failed to process {report_path.name}: {exc}")
            continue
        out_path = persons_sidecar_path(report_path)
        out_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
        print(
            f"{report_path.name}: {index['person_count']} persons "
            f"({index['faces_clustered']} faces clustered, {index['faces_noise']} noise) "
            f"-> {out_path.name}"
        )
    return 0


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cluster album report faces into distinct persons and write a persons index."
    )
    parser.add_argument("paths", nargs="+", help="Report JSON file(s) or directory of reports")
    parser.add_argument("--det-min", type=float, default=DEFAULT_DET_MIN, help="Min detection score to include a face")
    parser.add_argument("--cosine-min", type=float, default=DEFAULT_COSINE_MIN, help="Min cosine similarity for two faces to be neighbors")
    parser.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES, help="DBSCAN core-point neighbor count")
    parser.add_argument(
        "--face-crops",
        action="store_true",
        help="Locate each person's face (InsightFace + network) and store a Google fcrop64 face-thumbnail URL",
    )
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "cpu", "coreml"],
        help="InsightFace execution provider for the face-crop pass (default: auto)",
    )
    parser.add_argument(
        "--min-face-px",
        type=int,
        default=DEFAULT_MIN_FACE_PX,
        help="Ignore faces narrower than this; they carry no usable identity (0 disables)",
    )
    parser.add_argument(
        "--bib-pattern",
        default=None,
        help=r"Keep only bib readings that fully match this regex, e.g. '[A-Z]\d{2}' for bibs like A04",
    )
    parser.add_argument(
        "--no-bib-merge",
        action="store_true",
        help="Do not rejoin clusters that share a confirmed bib and look alike",
    )
    parser.add_argument(
        "--merge-out",
        default=None,
        help=(
            "Cluster every given report together and write one sidecar here, so a "
            "person photographed at several locations is one card instead of one per album"
        ),
    )
    parser.add_argument(
        "--sharpness-db",
        default=None,
        help=(
            "index.db holding the measured detail of each face. Given one, a face "
            "too weak to read may join a person it clearly belongs to but may not "
            "start one of its own"
        ),
    )
    parser.add_argument(
        "--min-sharpness", type=float, default=MIN_SHARPNESS,
        help="below this, a face may not start a person (see face_quality.py)",
    )
    parser.add_argument(
        "--attach-min", type=float, default=DEFAULT_ATTACH_MIN,
        help="how alike a weak face must be to a person before it is hung on them",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> int:
    args = parse_args()
    return run(
        paths=[Path(p) for p in args.paths],
        det_min=args.det_min,
        cosine_min=args.cosine_min,
        min_samples=args.min_samples,
        face_crops=args.face_crops,
        provider_mode=args.provider,
        merge_out=Path(args.merge_out) if args.merge_out else None,
        bib_merge=not args.no_bib_merge,
        min_face_px=args.min_face_px,
        bib_pattern=args.bib_pattern,
        sharpness_db=Path(args.sharpness_db) if args.sharpness_db else None,
        min_sharpness=args.min_sharpness,
        attach_min=args.attach_min,
    )


if __name__ == "__main__":
    raise SystemExit(main())
