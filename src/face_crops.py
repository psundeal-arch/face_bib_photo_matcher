"""Geometry for a head-and-shoulders crop of one face.

Written by the clustering and read by the website, which is why it lives apart
from either: a crop is either a URL parameter Google's CDN understands, or
numbers the browser positions an image with.
"""

from __future__ import annotations

from typing import Any, Dict

from photo_urls import supports_face_crop

# The size Google's CDN is asked for before it applies the crop rectangle.
FACE_CROP_THUMB = "=w512-h512-p"


def fcrop64_hex(left: float, top: float, right: float, bottom: float) -> str:
    """Google's fcrop64 rectangle: four fractions as 16-bit hex."""

    def enc(v: float) -> str:
        v = min(1.0, max(0.0, v))
        return format(int(round(v * 0xFFFF)), "04x")

    return "".join(enc(v) for v in (left, top, right, bottom))


def face_crop_url(source_url: str, crop_hex: str) -> str:
    return f"{source_url}{FACE_CROP_THUMB}-fcrop64=1,{crop_hex}"


def head_and_shoulders(
    left: float, top: float, right: float, bottom: float
) -> tuple:
    """The crop rectangle around a face box, as fractions of nothing yet."""
    width, height = max(1.0, right - left), max(1.0, bottom - top)
    return (
        left - 0.6 * width,
        top - 0.7 * height,
        right + 0.6 * width,
        bottom + 0.9 * height,
    )


def css_face_box(
    left: float, top: float, right: float, bottom: float, width: int, height: int, src: str
) -> Dict[str, Any]:
    """Positioning for a square head-and-shoulders crop rendered with CSS.

    The image is placed absolutely inside a square tile: `width_pct` scales it so
    the crop square fills the tile width; `left_pct`/`top_pct` shift it (percent of
    the tile) so the crop square's top-left sits at the tile origin. Values are
    resolution-independent, so a smaller display image can be used than the one
    detected on.
    """
    face_w, face_h = max(1.0, right - left), max(1.0, bottom - top)
    cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
    side = max(face_w, face_h) * 2.4  # head + shoulders
    # Keep the square inside the image where it fits.
    half = side / 2.0
    if side <= width:
        cx = min(max(cx, half), width - half)
    if side <= height:
        cy = min(max(cy, half), height - half)
    return {
        "src": src,
        "width_pct": round(width / side * 100.0, 3),
        "left_pct": round(-((cx - half) / side) * 100.0, 3),
        "top_pct": round(-((cy - half) / side) * 100.0, 3),
    }


def crop_for_face(
    source_url: str,
    display_url: str,
    left: float,
    top: float,
    right: float,
    bottom: float,
    width: int,
    height: int,
) -> Dict[str, Any]:
    """How to show just this face, whichever way its host allows.

    Google's CDN crops server-side from a URL parameter; everywhere else the
    crop is done by us (/face-crop) or by the browser from these percentages.
    """
    if supports_face_crop(source_url):
        l, t, r, b = head_and_shoulders(left, top, right, bottom)
        crop_hex = fcrop64_hex(l / width, t / height, r / width, b / height)
        return {
            "face_crop": crop_hex,
            "face_preview_url": face_crop_url(source_url, crop_hex),
        }
    return {"face_box": css_face_box(left, top, right, bottom, width, height, display_url)}
