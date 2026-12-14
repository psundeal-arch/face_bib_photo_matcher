"""One way into pixels, for every image this project reads.

There were three before, and they disagreed in ways that showed up as bad
results rather than errors:

- HEIC only decoded in the scanner, and only from a file whose name ended in
  .heic, with no orientation handling. Phone photos out of Google Drive are
  routinely HEIC.
- Nothing capped the pixel count, so a decompression bomb -- or just a 100 MP
  panorama -- was decoded in full.
- The orientation tag was applied by one path and not the other, depending on
  the OpenCV version in use. Reading it ourselves means it no longer depends
  on which OpenCV is installed. (Measured on OpenCV 5.0.0: imdecode does apply
  it, so on this version the two agree.)

Drive has no server-side resizing, so downsampling also has to happen here:
`max_long_edge` is applied right after decode, before anything sees the array.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - runtime dependency guard
    cv2 = None

try:
    from PIL import Image, ImageOps
except Exception:  # pragma: no cover - runtime dependency guard
    Image = None
    ImageOps = None

try:
    import pillow_heif
except Exception:  # pragma: no cover - optional dependency
    pillow_heif = None

# A 2400px long side keeps faces and bib digits well above what the models
# need. Full-size originals are what drove one scan to 13 GB and an OOM kill.
DEFAULT_MAX_LONG_EDGE = 2400

# Refuse anything that decodes to more than this, whatever its file size says.
MAX_PIXELS = 80_000_000

_HEIF_REGISTERED = False


def _register_heif() -> None:
    global _HEIF_REGISTERED
    if _HEIF_REGISTERED or pillow_heif is None:
        return
    try:
        pillow_heif.register_heif_opener()
        _HEIF_REGISTERED = True
    except Exception:  # pragma: no cover - defensive
        pass


def heif_available() -> bool:
    return pillow_heif is not None


def downscale_bgr(bgr: np.ndarray, max_long_edge: Optional[int]) -> np.ndarray:
    """Shrink so the long side is at most `max_long_edge`. Never enlarges."""
    if not max_long_edge or cv2 is None or bgr is None:
        return bgr
    height, width = bgr.shape[:2]
    longest = max(height, width)
    if longest <= max_long_edge:
        return bgr
    scale = max_long_edge / float(longest)
    return cv2.resize(
        bgr,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def decode_image_bgr(
    data: bytes, max_long_edge: Optional[int] = None
) -> Optional[np.ndarray]:
    """Bytes to a BGR array, upright, within limits. None if undecodable.

    Pillow is the decoder because it reads the orientation tag and, with
    pillow-heif registered, HEIC as well. The result is handed on in OpenCV's
    channel order, which is what the models and the rest of this code expect.
    """
    if not data:
        return None

    if Image is not None and ImageOps is not None:
        _register_heif()
        try:
            import io

            with Image.open(io.BytesIO(data)) as pil_image:
                # A JPEG can be decoded straight to a fraction of its size,
                # which is how a 120-megapixel panorama fits: the cap below
                # is about what we have to hold in memory, not about
                # throwing away a photograph for being large. Without this,
                # a real group photo from a Drive folder decoded to None.
                if max_long_edge:
                    pil_image.draft("RGB", (max_long_edge, max_long_edge))
                width, height = pil_image.size
                if width * height > MAX_PIXELS:
                    return None
                upright = ImageOps.exif_transpose(pil_image)
                rgb = np.asarray(upright.convert("RGB"), dtype=np.uint8)
            bgr = rgb[:, :, ::-1].copy() if cv2 is None else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return downscale_bgr(bgr, max_long_edge)
        except Exception:
            pass

    # Pillow missing or refusing the file: OpenCV still reads the common
    # formats, though without the orientation tag.
    if cv2 is None:
        return None
    try:
        decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None
    if decoded is None:
        return None
    return downscale_bgr(decoded, max_long_edge)


def load_image_bgr(
    path: Path, max_long_edge: Optional[int] = None
) -> Optional[np.ndarray]:
    """Read an image file the same way as bytes from the network."""
    try:
        data = Path(path).read_bytes()
    except Exception:
        return None
    return decode_image_bgr(data, max_long_edge)
