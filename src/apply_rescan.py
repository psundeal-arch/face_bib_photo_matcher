#!/usr/bin/env python3
"""Fold a targeted re-scan back into the album reports it came from.

select_rescan_urls.py picks photos out of several albums, so the resulting
report mixes them. Each photo is matched back by source_url and replaces the
older entry, keeping that report's own media_index so nothing else shifts.

Usage: python src/apply_rescan.py <rescan_report.json> <reports_dir> [<reports_dir> ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def album_reports(paths: List[Path]) -> List[Path]:
    found: List[Path] = []
    for path in paths:
        if path.is_dir():
            found.extend(
                sorted(
                    p
                    for p in path.glob("*.json")
                    if not p.name.endswith((".persons.json", ".urls.json"))
                )
            )
        elif path.is_file():
            found.append(path)
    return found


def apply(rescan_path: Path, report_paths: List[Path]) -> int:
    rescan = json.loads(rescan_path.read_text(encoding="utf-8"))
    fresh: Dict[str, Dict[str, Any]] = {
        item["source_url"]: item
        for item in rescan.get("images", [])
        if isinstance(item, dict) and item.get("source_url")
    }
    if not fresh:
        print("Re-scan report has no images.")
        return 2
    print(f"re-scanned photos: {len(fresh)}")

    unused = set(fresh)
    for report_path in report_paths:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        images = report.get("images", [])
        replaced = 0
        for position, item in enumerate(images):
            if not isinstance(item, dict):
                continue
            url = item.get("source_url")
            new = fresh.get(url)
            if new is None:
                continue
            merged = dict(new)
            # Keep this report's own ordering and naming.
            merged["media_index"] = item.get("media_index", merged.get("media_index"))
            merged["file_name"] = item.get("file_name", merged.get("file_name"))
            images[position] = merged
            unused.discard(url)
            replaced += 1

        if not replaced:
            print(f"  {report_path.name}: unchanged")
            continue

        summary = report.get("summary")
        if isinstance(summary, dict):
            ok = [m for m in images if m.get("status") == "ok"]
            summary["images_ok"] = len(ok)
            summary["images_error"] = len(images) - len(ok)
            summary["total_faces_detected"] = sum(int(m.get("face_count", 0)) for m in ok)

        tmp = report_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(report_path)  # atomic: a crash cannot leave a half-written report
        print(f"  {report_path.name}: {replaced} photos updated")

    if unused:
        print(f"WARN: {len(unused)} re-scanned photos matched no report")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rescan_report")
    parser.add_argument("reports", nargs="+")
    args = parser.parse_args()
    reports = album_reports([Path(p) for p in args.reports])
    if not reports:
        print("No album reports given.")
        return 2
    return apply(Path(args.rescan_report), reports)


if __name__ == "__main__":
    raise SystemExit(main())
