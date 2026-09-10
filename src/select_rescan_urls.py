#!/usr/bin/env python3
"""Pick the photos worth re-scanning after an OCR or crop change.

Re-scanning a whole race costs hours, and most of it would confirm bibs that are
already right. The photos that stand to change are those of people the pipeline
could not read a bib for, and of people whose bib is claimed by several others —
a sign it was misread somewhere.

Usage: python src/select_rescan_urls.py <merged.persons.json> <out.urls.json>
                                        [--min-duplicates 4] [--album-url URL]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def select(persons_path: Path, min_duplicates: int) -> tuple[list, dict]:
    payload = json.loads(persons_path.read_text(encoding="utf-8"))
    persons = payload.get("persons", [])

    claimants = collections.Counter()
    for person in persons:
        bib = person.get("bib")
        if bib:
            claimants[str(bib["number"])] += 1

    # A clipped crop reads bib 224 as "22", so a number that is the start of
    # another number in this album is a truncation suspect. Those are not
    # necessarily shared with anyone, so neither rule above would catch them.
    all_numbers = set(claimants)
    truncated_looking = {
        number
        for number in all_numbers
        if any(other != number and other.startswith(number) for other in all_numbers)
    }

    urls: dict = {}
    no_bib = contested = clipped = 0
    for person in persons:
        bib = person.get("bib")
        if bib is None:
            no_bib += 1
        elif claimants[str(bib["number"])] >= min_duplicates:
            contested += 1
        elif str(bib["number"]) in truncated_looking:
            clipped += 1
        else:
            continue
        for photo in person.get("photos", []):
            url = photo.get("source_url")
            if url:
                urls[url] = None  # dict keeps insertion order, dedupes

    stats = {
        "persons_total": len(persons),
        "persons_without_bib": no_bib,
        "persons_with_contested_bib": contested,
        "persons_with_clipped_looking_bib": clipped,
        "photos": len(urls),
    }
    return list(urls), stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("persons_json")
    parser.add_argument("out_urls_json")
    parser.add_argument(
        "--min-duplicates",
        type=int,
        default=4,
        help="Re-scan a bib's people once this many claim it (a pair or three is usually one runner split by clustering)",
    )
    parser.add_argument("--album-url", default=None)
    args = parser.parse_args()

    urls, stats = select(Path(args.persons_json), args.min_duplicates)
    if not urls:
        print("Nothing to re-scan.")
        return 1

    out = Path(args.out_urls_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"album_title": "rescan subset", "album_url": args.album_url, "urls": urls},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"{stats['persons_without_bib']} with no bib + "
        f"{stats['persons_with_contested_bib']} whose bib is claimed by "
        f"{args.min_duplicates}+ people + "
        f"{stats['persons_with_clipped_looking_bib']} whose bib starts another one "
        f"-> {stats['photos']} photos (of {stats['persons_total']} people) -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
