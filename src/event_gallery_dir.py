#!/usr/bin/env python3
"""Where an event's people gallery is built, per config.yaml.

Usually the album's own directory. For a race photographed at several
locations it is the directory holding the merged sidecar, and the individual
albums must not import their own people on top of it.

Prints nothing when the event is not configured, which the caller reads as
"this album's own directory".
"""

import sys
from pathlib import Path

import yaml


def gallery_dir(label: str, config_path: Path) -> str:
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return ""
    mapping = config.get("race_reports")
    if not isinstance(mapping, dict):
        return ""
    return str(mapping.get(label, "") or "")


if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else ""
    root = Path(__file__).resolve().parents[1]
    print(gallery_dir(label, root / "config.yaml"))
