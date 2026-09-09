#!/usr/bin/env python3
"""Pre-generate the gallery's face-crop cache for a race.

The /face-crop route builds crops on demand, but a cold gallery makes the server
pull every representative photo (~1.2MB each) while the visitor waits. Running
this after an index rebuild moves that cost offline.

Persons are visited grouped by source photo so a photo shared by several people
is downloaded once.

Usage: python src/warm_face_crops.py "<race label>" [--workers 4]
"""
from __future__ import annotations

import argparse
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "website"))

import app as web  # noqa: E402  (path set above)

_print_lock = threading.Lock()


def warm(race_label: str, workers: int) -> int:
    persons, resolved = web.load_race_persons(race_label)
    if not persons:
        print(f"No persons for race {race_label!r}")
        return 2

    by_source: dict[str, list] = defaultdict(list)
    skipped = 0
    for person in persons:
        face_box = (person.get("representative") or {}).get("face_box")
        if isinstance(face_box, dict) and face_box.get("src"):
            by_source[face_box["src"]].append(face_box)
        else:
            skipped += 1

    groups = list(by_source.values())
    total = sum(len(g) for g in groups)
    print(f"{resolved}: {total} crops across {len(groups)} photos "
          f"({skipped} persons without a face box)", flush=True)

    done = built = failed = 0
    progress_lock = threading.Lock()

    def run(group: list) -> tuple[int, int, int]:
        nonlocal done, built, failed
        made = fail = 0
        for face_box in group:
            path = web.face_crop_cache_path(face_box)
            if path.exists():
                continue
            try:
                payload = web.build_face_crop(face_box)
            except Exception:
                payload = None
            if payload is None:
                fail += 1
                continue
            web.write_face_crop_cache(path, payload)
            made += 1
        with progress_lock:
            done += len(group)
            built += made
            failed += fail
            if done % 100 < len(group) or done == total:
                with _print_lock:
                    print(f"[{done}/{total}] built={built} failed={failed}", flush=True)
        return len(group), made, fail

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(run, groups))

    print(f"done: built={built} failed={failed} cache={web.FACE_CROP_CACHE_DIR}")
    return 0 if failed == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-build the face-crop cache for a race.")
    parser.add_argument("race_label")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    return warm(args.race_label, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
